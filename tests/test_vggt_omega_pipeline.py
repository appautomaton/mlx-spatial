import json
import shutil
import struct
import subprocess
import zipfile

import numpy as np
import pytest
from PIL import Image

import mlx_spatial
from mlx_spatial.spatialkit.glb_compare import parse_glb
from mlx_spatial.vggt_omega import main as vggt_omega_main
from mlx_spatial.vggt_omega_assets import VGGT_OMEGA_CHECKPOINT_FILENAME
from mlx_spatial.vggt_omega_calibration import (
    calibrate_vggt_omega_quantization,
    compare_vggt_omega_predictions,
    compute_kl_divergence,
    compute_surface_normal_cosine_similarity,
)
from mlx_spatial.vggt_omega_export import export_vggt_omega_point_cloud_ply
from mlx_spatial.vggt_omega_geometry import unproject_depth_to_world_points
from mlx_spatial.vggt_omega_inference import VggtOmegaInferencePipeline, VggtOmegaPredictions
from mlx_spatial.vggt_omega_preprocess import (
    VggtOmegaPreprocessedInput,
    load_and_preprocess_vggt_omega_images,
)
from mlx_spatial.vggt_omega_video import DEFAULT_VIDEO_MAX_FRAMES
from tests.vggt_omega_test_utils import write_synthetic_vggt_omega_checkpoint


def _write_test_images(directory, count: int = 3):
    paths = []
    for idx in range(count):
        arr = np.zeros((48, 64, 3), dtype=np.uint8)
        arr[:, :, 0] = (idx * 70 + 30) % 255
        arr[:, :, 1] = np.linspace(0, 255, 64, dtype=np.uint8)[None, :]
        arr[:, :, 2] = np.linspace(0, 255, 48, dtype=np.uint8)[:, None]
        path = directory / f"view_{idx:02d}.png"
        Image.fromarray(arr).save(path)
        paths.append(path)
    return paths


@pytest.mark.integration
def test_vggt_omega_pipeline_reconstruct_export_staged_unload_and_calibration(tmp_path):
    weights_dir = tmp_path / "weights"
    write_synthetic_vggt_omega_checkpoint(
        weights_dir / VGGT_OMEGA_CHECKPOINT_FILENAME,
        embed_dim=128,
        num_heads=4,
        patch_embed_depth=2,
        aggregator_depth=4,
        camera_trunk_depth=2,
        seed=55,
    )
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    _write_test_images(img_dir, count=2)

    # 1. Zero-disk in-memory run (output_dir=None) with staged_unload=True
    with VggtOmegaInferencePipeline(weights_dir, precision="bf16", staged_unload=True) as pipe:
        res_mem = pipe.reconstruct(img_dir, image_resolution=48, mode="max_size", output_dir=None)
        assert res_mem.ready
        assert res_mem.blocker is None
        assert res_mem.predictions is not None
        assert res_mem.trace is not None
        assert res_mem.artifacts == {}
        assert res_mem.predictions.extrinsics.shape == (2, 3, 4)
        assert res_mem.predictions.intrinsics.shape == (2, 3, 3)
        assert res_mem.predictions.depth.shape == (2, 32, 48, 1)
        assert res_mem.predictions.depth_conf.shape == (2, 32, 48)
        assert res_mem.predictions.world_points.shape == (2, 32, 48, 3)
        assert res_mem.predictions.camera_and_register_tokens is not None
        assert res_mem.predictions.camera_and_register_tokens.shape == (2, 4, 256)
        assert "cache_bytes" in res_mem.trace.memory_snapshots["after_load_aggregator"]
        assert pipe._aggregator is None
        assert pipe._camera_head is None
        assert pipe._dense_head is None

    # 2. Export run + reusable session (staged_unload=False keeps weights across calls)
    out_dir = tmp_path / "out"
    with VggtOmegaInferencePipeline(weights_dir, precision="int8-backbone", group_size=64) as pipe:
        res_exp = pipe.reconstruct(
            img_dir,
            image_resolution=48,
            mode="max_size",
            output_dir=out_dir,
            max_points=500,
        )
        assert res_exp.ready
        assert pipe._aggregator is not None
        assert pipe._camera_head is not None
        assert pipe._dense_head is not None
        assert set(res_exp.artifacts) == {
            "cameras_json",
            "points_ply",
            "scene_glb",
            "trace_json",
        }
        assert not (out_dir / "scene.npz").exists()
        assert res_exp.trace is not None and res_exp.trace.exported_point_count == 500
        assert res_exp.trace.glb_bytes is not None and res_exp.trace.glb_bytes > 0
        assert res_exp.trace.glb_frustum_depth is not None and res_exp.trace.glb_frustum_depth > 0.0
        assert res_exp.trace.glb_align_to_frame0 is False
        assert res_exp.trace.colmap_space is None
        assert "export_glb" in res_exp.trace.stage_timings_s
        glb_parsed = parse_glb(res_exp.artifacts["scene_glb"].read_bytes())
        assert glb_parsed.document["asset"]["version"] == "2.0"
        assert [node["name"] for node in glb_parsed.document["nodes"]] == [
            "VGGT_Omega_Scene",
            "PointCloud",
            "CameraFrustums",
        ]
        cam_payload = json.loads(res_exp.artifacts["cameras_json"].read_text(encoding="utf-8"))
        assert cam_payload["frame_count"] == 2
        assert cam_payload["precision"] == "int8-backbone"
        assert "crop_box_xyxy" in cam_payload["frames"][0]
        assert "pad_top_left_hw" in cam_payload["frames"][0]
        assert "extrinsics_c2w_4x4" in cam_payload["frames"][0]
        trace_payload = json.loads(res_exp.artifacts["trace_json"].read_text(encoding="utf-8"))
        assert trace_payload["exported_point_count"] == 500
        assert trace_payload["glb_bytes"] == res_exp.trace.glb_bytes
        assert trace_payload["colmap_space"] is None

        ply_bytes = res_exp.artifacts["points_ply"].read_bytes()
        header_end = ply_bytes.index(b"end_header\n") + len(b"end_header\n")
        assert ply_bytes.startswith(b"ply\nformat binary_little_endian 1.0\n")
        assert b"element vertex 500\n" in ply_bytes[:header_end]
        payload = ply_bytes[header_end:]
        assert len(payload) == 500 * 15  # 3*float32 + 3*uint8
        x0, y0, z0, r0, g0, b0 = struct.unpack_from("<fffBBB", payload, 0)
        assert all(np.isfinite([x0, y0, z0]))
        assert all(0 <= ch <= 255 for ch in (r0, g0, b0))

        # Opt-in export_npz=True writes compressed scene.npz with uint8 images, pixel_center_offset,
        # and omits recomputable world_points (which round-trip via unproject_depth_to_world_points).
        out_npz = tmp_path / "out_npz"
        res_npz = pipe.reconstruct(
            img_dir,
            image_resolution=48,
            mode="max_size",
            output_dir=out_npz,
            export_npz=True,
            export_ply=False,
            export_glb=False,
        )
        assert res_npz.ready and res_npz.predictions is not None
        assert set(res_npz.artifacts) == {"cameras_json", "scene_npz", "trace_json"}
        with zipfile.ZipFile(res_npz.artifacts["scene_npz"], "r") as zf:
            assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in zf.infolist())
        with np.load(res_npz.artifacts["scene_npz"]) as bundle:
            assert "world_points" not in bundle.files
            assert bundle["images"].dtype == np.uint8
            expected_u8 = np.clip(
                np.rint(res_npz.predictions.images_nhwc * 255.0), 0.0, 255.0
            ).astype(np.uint8)
            np.testing.assert_array_equal(bundle["images"], expected_u8)
            assert bundle["depth"].shape == (2, 32, 48, 1)
            assert float(bundle["pixel_center_offset"]) == pytest.approx(0.5)
            reconstructed_wp = unproject_depth_to_world_points(
                bundle["depth"],
                bundle["extrinsics"],
                bundle["intrinsics"],
                pixel_center_offset=float(bundle["pixel_center_offset"]),
            )
            np.testing.assert_allclose(reconstructed_wp, res_npz.predictions.world_points, atol=1e-5)

        # Second call reuses loaded weights and honors export_npz=False, export_ply=False, export_glb=False
        out_cam_only = tmp_path / "out_cam"
        res_reuse = pipe.reconstruct(
            img_dir,
            image_resolution=48,
            mode="max_size",
            output_dir=out_cam_only,
            export_npz=False,
            export_ply=False,
            export_glb=False,
        )
        assert res_reuse.ready
        assert set(res_reuse.artifacts) == {"cameras_json", "trace_json"}

        # Third call exercises ALL point exporters together (PLY + Scene GLB + COLMAP)
        # and verifies identical single-pass selected XYZ/RGB across every artifact, plus raw EXIF header.
        out_colmap = tmp_path / "out_colmap"
        pre_raw = load_and_preprocess_vggt_omega_images(
            img_dir, image_resolution=48, mode="max_size", exif_transpose=False
        )
        assert pre_raw.exif_transposed is False
        res_colmap = pipe.reconstruct(
            pre_raw,
            output_dir=out_colmap,
            export_npz=False,
            export_ply=True,
            export_glb=True,
            align_to_frame0=False,
            export_colmap=True,
            colmap_space="original",
            max_points=200,
        )
        assert res_colmap.ready and res_colmap.trace is not None
        assert set(res_colmap.artifacts) == {
            "cameras_json",
            "points_ply",
            "scene_glb",
            "colmap_sparse_dir",
            "colmap_cameras_txt",
            "colmap_images_txt",
            "colmap_points3d_txt",
            "colmap_points3d_ply",
            "trace_json",
        }
        assert res_colmap.trace.exported_point_count == 200
        assert res_colmap.trace.glb_align_to_frame0 is False
        assert res_colmap.trace.colmap_space == "original"
        assert "export_colmap" in res_colmap.trace.stage_timings_s
        assert "space: original (raw)" in res_colmap.artifacts["colmap_cameras_txt"].read_text(encoding="utf-8")

        # Verify points.ply, scene.glb PointCloud, colmap points3D.txt, and colmap points3D.ply
        # all received the EXACT same 200 selected points.
        ply_raw = res_colmap.artifacts["points_ply"].read_bytes()
        ply_body = ply_raw[ply_raw.index(b"end_header\n") + len(b"end_header\n") :]
        cply_raw = res_colmap.artifacts["colmap_points3d_ply"].read_bytes()
        cply_body = cply_raw[cply_raw.index(b"end_header\n") + len(b"end_header\n") :]
        ply_xyz = np.array([struct.unpack_from("<fff", ply_body, i * 15) for i in range(200)], dtype=np.float32)
        ply_rgb = np.array([struct.unpack_from("<BBB", ply_body, i * 15 + 12) for i in range(200)], dtype=np.uint8)
        cply_xyz = np.array([struct.unpack_from("<fff", cply_body, i * 27) for i in range(200)], dtype=np.float32)
        cply_rgb = np.array([struct.unpack_from("<BBB", cply_body, i * 27 + 24) for i in range(200)], dtype=np.uint8)
        np.testing.assert_array_equal(ply_xyz, cply_xyz)
        np.testing.assert_array_equal(ply_rgb, cply_rgb)

        glb_all = parse_glb(res_colmap.artifacts["scene_glb"].read_bytes())
        pt_acc_idx = glb_all.document["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        pt_acc = glb_all.document["accessors"][pt_acc_idx]
        pt_bv = glb_all.document["bufferViews"][pt_acc["bufferView"]]
        glb_xyz = np.frombuffer(
            glb_all.bin_blob, dtype="<f4", count=200 * 3, offset=int(pt_bv["byteOffset"])
        ).reshape(200, 3)
        np.testing.assert_allclose(glb_xyz[:, 0], ply_xyz[:, 0], atol=1e-6)
        np.testing.assert_allclose(glb_xyz[:, 1], -ply_xyz[:, 1], atol=1e-6)
        np.testing.assert_allclose(glb_xyz[:, 2], -ply_xyz[:, 2], atol=1e-6)

        txt_pts = [
            l for l in res_colmap.artifacts["colmap_points3d_txt"].read_text(encoding="utf-8").splitlines()
            if l and not l.startswith("#")
        ]
        assert len(txt_pts) == 200
        assert tuple(int(v) for v in txt_pts[0].split()[4:7]) == tuple(int(v) for v in ply_rgb[0])

    # 3. Missing checkpoint blocker + max_archive_bytes propagation in inspect()
    missing_pipe = VggtOmegaInferencePipeline(tmp_path / "nonexistent")
    missing_res = missing_pipe.reconstruct(img_dir, image_resolution=48, mode="max_size")
    assert not missing_res.ready
    assert missing_res.blocker is not None

    tiny_limit_pipe = VggtOmegaInferencePipeline(weights_dir, max_archive_bytes=1)
    assert not tiny_limit_pipe.inspect().ready

    # 4. Early validation rejects invalid args BEFORE writing any partial output files
    bad_out = tmp_path / "bad_out"
    with VggtOmegaInferencePipeline(weights_dir, precision="bf16", staged_unload=True) as pipe:
        with pytest.raises(ValueError, match="conf_percentile"):
            pipe.reconstruct(
                img_dir,
                image_resolution=48,
                mode="max_size",
                output_dir=bad_out,
                conf_percentile=100.0,
            )
        assert not bad_out.exists()
        with pytest.raises(ValueError, match="frames_chunk_size"):
            pipe.reconstruct(img_dir, image_resolution=48, mode="max_size", frames_chunk_size=0)
        with pytest.raises(ValueError, match="frustum_scale"):
            pipe.reconstruct(
                img_dir,
                image_resolution=48,
                mode="max_size",
                output_dir=bad_out,
                frustum_scale=0.0,
            )
        with pytest.raises(ValueError, match="colmap_space"):
            pipe.reconstruct(
                img_dir,
                image_resolution=48,
                mode="max_size",
                output_dir=bad_out,
                colmap_space="bogus",
            )
        bad_pre = VggtOmegaPreprocessedInput(
            image_paths=(img_dir / "view_00.png",),
            images_nhwc=np.zeros((1, 32, 32, 3), dtype=np.float32),
            valid_masks=np.ones((1, 32, 32), dtype=np.bool_),
            original_sizes=((32, 32),),
            resized_sizes=((32, 32),),
            processed_size=(32, 32),
            patch_grid=(2, 2),
            image_resolution=32,
            mode="balanced",
            crop_boxes_xyxy=((10, 0, 5, 32),),  # right <= left
        )
        with pytest.raises(ValueError, match="crop_boxes_xyxy"):
            pipe.reconstruct(bad_pre, output_dir=bad_out, export_colmap=True)
        with pytest.raises(ValueError, match="window_overlap requires window_size"):
            pipe.reconstruct(
                img_dir, image_resolution=48, mode="max_size", output_dir=bad_out, window_overlap=2
            )
        with pytest.raises(ValueError, match="only valid for video file inputs"):
            pipe.reconstruct(
                img_dir, image_resolution=48, mode="max_size", output_dir=bad_out, video_fps=2.0
            )
        with pytest.raises(ValueError, match="end_sec"):
            pipe.reconstruct(
                img_dir,
                image_resolution=48,
                mode="max_size",
                output_dir=bad_out,
                start_sec=2.0,
                end_sec=1.0,
            )
        assert not bad_out.exists()

    # 5. staged_unload=True cleans up weights if an exception happens mid-run outside `with`
    err_pipe = VggtOmegaInferencePipeline(weights_dir, precision="bf16", staged_unload=True)
    orig_ensure_cam = err_pipe._ensure_camera_head

    def _boom(*args, **kwargs):
        orig_ensure_cam(*args, **kwargs)
        raise RuntimeError("injected head failure")

    err_pipe._ensure_camera_head = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="injected head failure"):
        err_pipe.reconstruct(img_dir, image_resolution=48, mode="max_size")
    assert err_pipe._aggregator is None
    assert err_pipe._camera_head is None
    assert err_pipe._dense_head is None

    # 6. Sequential zero-SSD Calibration v2: camera probes, prefix/patch cos, fp32_prefixes
    report = calibrate_vggt_omega_quantization(
        img_dir,
        source=weights_dir,
        reference_precision="int8-backbone",
        reference_group_size=64,
        candidates=(("int8-backbone", 64), ("int8-backbone", 128), ("int8-trunk", 64)),
        image_resolution=48,
        mode="max_size",
        max_frames=2,
    )
    assert len(report.entries) == 3
    assert report.entries[0].group_size == 64
    assert report.entries[0].attn_kld_mean == 0.0
    assert report.entries[0].conf_mask_iou == 1.0
    assert "camera.0" in report.entries[2].attn_kld_by_layer
    assert "patch.1" in report.entries[2].attn_kld_by_layer
    assert report.entries[2].attn_kld_by_layer["camera.0"] > 0.0
    # Candidate with gs=128 MUST actually run against gs=64 reference, not fake 0 error!
    assert report.entries[1].group_size == 128
    assert report.entries[1].attn_kld_mean > 0.0

    fp32_override_report = calibrate_vggt_omega_quantization(
        img_dir,
        source=weights_dir,
        reference_precision="fp32",
        candidates=(("int8-backbone", 64),),
        fp32_prefixes=("aggregator.patch_embed.blocks.0.",),
        image_resolution=48,
        mode="max_size",
        max_frames=2,
    )
    assert fp32_override_report.entries[0].quantized_tensor_count == 36  # 40 - 4 promoted to fp32
    assert fp32_override_report.entries[0].fp32_prefixes == ("aggregator.patch_embed.blocks.0.",)


def test_ply_edge_cases_and_calibration_nan_detection(tmp_path):
    # Binary PLY exact vertex decode + NaN RGB sanitization + 0-point PLY + max_points=None
    pts = np.array([[[[1.5, -2.0, 3.25], [np.nan, 0.0, 1.0]]]], dtype=np.float32)
    rgb = np.array([[[[0.5, np.nan, 1.0], [1.0, 1.0, 1.0]]]], dtype=np.float32)
    mask = np.array([[[True, True]]], dtype=np.bool_)

    ply_path, count = export_vggt_omega_point_cloud_ply(
        tmp_path / "one.ply", world_points=pts, colors_rgb_float=rgb, mask=mask, max_points=None
    )
    assert count == 1
    raw = ply_path.read_bytes()
    body = raw[raw.index(b"end_header\n") + len(b"end_header\n") :]
    x, y, z, r, g, b = struct.unpack("<fffBBB", body)
    assert (x, y, z) == (1.5, -2.0, 3.25)
    assert (r, g, b) == (128, 0, 255)

    empty_ply, empty_count = export_vggt_omega_point_cloud_ply(
        tmp_path / "empty.ply",
        world_points=pts,
        colors_rgb_float=rgb,
        mask=np.zeros_like(mask),
    )
    assert empty_count == 0
    assert b"element vertex 0\n" in empty_ply.read_bytes()

    # KLD works on unnormalized > 1.0 confidence maps (does not clamp values above 1.0)
    kld_conf = compute_kl_divergence(np.array([2.0, 10.0, 50.0]), np.array([10.0, 2.0, 50.0]))
    assert kld_conf > 0.05

    # Surface normal cosine similarity: <3x3 returns 1.0; NaN candidate scores 0.0 (not 1.0!)
    small = np.zeros((1, 2, 2, 3), dtype=np.float32)
    assert compute_surface_normal_cosine_similarity(small, small, np.ones((1, 2, 2), dtype=bool)) == 1.0

    yy, xx = np.meshgrid(np.arange(5, dtype=np.float32), np.arange(5, dtype=np.float32), indexing="ij")
    plane = np.stack([xx, yy, np.ones_like(xx)], axis=-1)[None]
    valid = np.ones((1, 5, 5), dtype=np.bool_)
    assert compute_surface_normal_cosine_similarity(plane, plane, valid) == pytest.approx(1.0, abs=1e-6)
    nan_plane = np.full_like(plane, np.nan)
    assert compute_surface_normal_cosine_similarity(plane, nan_plane, valid) == 0.0

    # Diverged NaN candidate in compare_vggt_omega_predictions must NOT report perfect metrics!
    ref_pred = VggtOmegaPredictions(
        image_paths=(tmp_path / "a.png",),
        images_nhwc=np.zeros((1, 5, 5, 3), dtype=np.float32),
        valid_masks=valid,
        pose_enc=np.array([[0, 0, 0, 0, 0, 0, 1, 1, 1]], dtype=np.float32),
        extrinsics=np.eye(3, 4, dtype=np.float32)[None],
        intrinsics=np.eye(3, dtype=np.float32)[None],
        depth=np.ones((1, 5, 5, 1), dtype=np.float32),
        depth_conf=np.full((1, 5, 5), 5.0, dtype=np.float32),
        world_points=plane,
        image_size_hw=(5, 5),
        patch_grid=(1, 1),
        pixel_center_offset=0.5,
    )
    nan_pred = VggtOmegaPredictions(
        image_paths=ref_pred.image_paths,
        images_nhwc=ref_pred.images_nhwc,
        valid_masks=valid,
        pose_enc=ref_pred.pose_enc,
        extrinsics=ref_pred.extrinsics,
        intrinsics=ref_pred.intrinsics,
        depth=np.full((1, 5, 5, 1), np.nan, dtype=np.float32),
        depth_conf=np.full((1, 5, 5), np.nan, dtype=np.float32),
        world_points=nan_plane,
        image_size_hw=(5, 5),
        patch_grid=(1, 1),
        pixel_center_offset=0.5,
    )
    from mlx_spatial.vggt_omega_inference import VggtOmegaTrace

    dummy_trace = VggtOmegaTrace(
        precision="int8-backbone",
        group_size=64,
        staged_unload=True,
        quantized_tensor_count=0,
        frame_count=1,
        processed_size_hw=(5, 5),
        patch_grid=(1, 1),
        stage_timings_s={},
        memory_snapshots={},
        model_config={},
    )
    entry = compare_vggt_omega_predictions(ref_pred, nan_pred, cand_trace=dummy_trace)
    assert np.isnan(entry.depth_abs_rel)
    assert np.isnan(entry.conf_spatial_kld)
    assert entry.depth_delta_1_05 == 0.0
    assert entry.depth_delta_1_25 == 0.0
    assert entry.normal_cosine_sim == 0.0


def test_vggt_omega_cli_subcommands_errors_and_lazy_package_exports(tmp_path, capsys):
    assert mlx_spatial.VggtOmegaInferencePipeline is VggtOmegaInferencePipeline
    assert mlx_spatial.OPENCV_Y_DOWN == "opencv-y-down"
    assert callable(mlx_spatial.export_vggt_omega_scene_glb)
    assert callable(mlx_spatial.export_vggt_omega_colmap)
    assert callable(mlx_spatial.remap_vggt_omega_intrinsics_for_colmap)
    assert callable(mlx_spatial.select_vggt_omega_point_cloud)
    assert callable(mlx_spatial.load_and_preprocess_vggt_omega_video)
    assert callable(mlx_spatial.probe_vggt_omega_video)
    assert callable(mlx_spatial.plan_sliding_windows)
    assert mlx_spatial.VGGT_OMEGA_RECOMMENDED_WINDOW_SIZE == 24
    assert mlx_spatial.VGGT_OMEGA_RECOMMENDED_WINDOW_OVERLAP == 6
    # Low-level Metal helpers stay module-scoped under mlx_spatial.vggt_omega_metal ([L2]).
    assert not hasattr(mlx_spatial, "metal_kernels_available")

    missing_root = tmp_path / "missing"
    assert vggt_omega_main(["validate", "--root", str(missing_root)]) == 1
    assert vggt_omega_main(["download-command", "--root", str(missing_root)]) == 0
    assert "facebook/VGGT-Omega" in capsys.readouterr().out

    weights_dir = tmp_path / "weights"
    write_synthetic_vggt_omega_checkpoint(weights_dir / VGGT_OMEGA_CHECKPOINT_FILENAME)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    _write_test_images(img_dir, count=2)

    assert vggt_omega_main(["validate", "--root", str(weights_dir)]) == 0
    capsys.readouterr()

    assert vggt_omega_main(["inspect", "--root", str(weights_dir), "--json"]) == 0
    insp_json = json.loads(capsys.readouterr().out)
    assert insp_json["ready"] is True
    assert insp_json["unexpected_keys"] == []

    assert (
        vggt_omega_main(
            [
                "reconstruct",
                str(img_dir),
                "--root",
                str(weights_dir),
                "--precision",
                "int8-backbone",
                "--resolution",
                "48",
                "--mode",
                "max_size",
                "--json",
            ]
        )
        == 0
    )
    rec_json = json.loads(capsys.readouterr().out)
    assert rec_json["ready"] is True
    assert rec_json["artifacts"] == {}

    assert (
        vggt_omega_main(
            [
                "calibrate",
                str(img_dir),
                "--root",
                str(weights_dir),
                "--reference",
                "bf16",
                "--precisions",
                "bf16,int8-backbone",
                "--resolution",
                "48",
                "--mode",
                "max_size",
                "--json",
            ]
        )
        == 0
    )
    cal_json = json.loads(capsys.readouterr().out)
    assert len(cal_json["entries"]) == 2
    assert cal_json["entries"][0]["attn_kld_mean"] == 0.0

    # CLI validation & clean error exit codes (no uncaught tracebacks)
    with pytest.raises(SystemExit):
        vggt_omega_main(["calibrate", str(img_dir), "--root", str(weights_dir), "--precisions", ""])
    with pytest.raises(SystemExit):
        vggt_omega_main(["calibrate", str(img_dir), "--root", str(weights_dir), "--precisions", "bf16,bogus"])

    assert (
        vggt_omega_main(["reconstruct", str(img_dir), "--root", str(weights_dir), "--stride", "0"])
        == 1
    )
    assert (
        vggt_omega_main(
            ["reconstruct", str(img_dir), "--root", str(weights_dir), "--frames-chunk-size", "0"]
        )
        == 1
    )
    assert (
        vggt_omega_main(["calibrate", str(img_dir), "--root", str(missing_root)])
        == 1
    )
    # Corrupt non-ZIP checkpoint must return a structured blocker (not crash with BadZipFile),
    # including via CLI reconstruct!
    corrupt_dir = tmp_path / "corrupt_weights"
    corrupt_dir.mkdir()
    (corrupt_dir / VGGT_OMEGA_CHECKPOINT_FILENAME).write_bytes(b"definitely not a zip")
    corrupt_res = VggtOmegaInferencePipeline(corrupt_dir).reconstruct(
        img_dir, image_resolution=48, mode="max_size"
    )
    assert not corrupt_res.ready and corrupt_res.blocker is not None
    assert corrupt_res.blocker.stage == "checkpoint"
    assert vggt_omega_main(["reconstruct", str(img_dir), "--root", str(corrupt_dir)]) == 1

    # CLI flags: --max-points 0 (unlimited), --no-edge-filter, --fp32-prefixes, --frame-batch-size 0,
    # --group-sizes sweep + dedup, --resident, and invalid --max-points -1 / --group-sizes
    assert (
        vggt_omega_main(
            [
                "reconstruct",
                str(img_dir),
                "--root",
                str(weights_dir),
                "--precision",
                "int8-trunk",
                "--fp32-prefixes",
                "aggregator.patch_embed.blocks.0.",
                "--resolution",
                "48",
                "--mode",
                "max_size",
                "--frame-batch-size",
                "0",
                "--no-edge-filter",
                "--no-exif-transpose",
                "--max-points",
                "0",
                "--align-to-frame0",
                "--frustum-scale",
                "0.08",
                "--export-colmap",
                "--colmap-space",
                "processed",
                "--output-dir",
                str(tmp_path / "cli_out"),
                "--json",
            ]
        )
        == 0
    )
    cli_out_json = json.loads(capsys.readouterr().out)
    assert "scene_npz" not in cli_out_json["artifacts"]
    assert not (tmp_path / "cli_out" / "scene.npz").exists()
    assert "scene_glb" in cli_out_json["artifacts"]
    assert "colmap_sparse_dir" in cli_out_json["artifacts"]
    assert cli_out_json["trace"]["glb_align_to_frame0"] is True
    assert cli_out_json["trace"]["colmap_space"] == "processed"

    # Opt-in --export-npz writes compressed scene.npz with uint8 images and pixel_center_offset
    cli_npz_dir = tmp_path / "cli_npz_out"
    assert (
        vggt_omega_main(
            [
                "reconstruct",
                str(img_dir),
                "--root",
                str(weights_dir),
                "--resolution",
                "48",
                "--mode",
                "max_size",
                "--export-npz",
                "--no-ply",
                "--no-glb",
                "--output-dir",
                str(cli_npz_dir),
                "--json",
            ]
        )
        == 0
    )
    cli_npz_json = json.loads(capsys.readouterr().out)
    assert set(cli_npz_json["artifacts"]) == {"cameras_json", "scene_npz", "trace_json"}
    with np.load(cli_npz_dir / "scene.npz") as cli_bundle:
        assert "world_points" not in cli_bundle.files
        assert cli_bundle["images"].dtype == np.uint8
        assert float(cli_bundle["pixel_center_offset"]) == pytest.approx(0.5)

    # Backward-compatible --no-npz overrides --export-npz cleanly
    assert (
        vggt_omega_main(
            [
                "reconstruct",
                str(img_dir),
                "--root",
                str(weights_dir),
                "--resolution",
                "48",
                "--mode",
                "max_size",
                "--export-npz",
                "--no-npz",
                "--no-ply",
                "--no-glb",
                "--output-dir",
                str(tmp_path / "cli_no_glb"),
                "--json",
            ]
        )
        == 0
    )
    no_glb_json = json.loads(capsys.readouterr().out)
    assert set(no_glb_json["artifacts"]) == {"cameras_json", "trace_json"}

    with pytest.raises(SystemExit):
        vggt_omega_main(
            ["reconstruct", str(img_dir), "--root", str(weights_dir), "--export-npz"]
        )

    assert (
        vggt_omega_main(
            [
                "reconstruct",
                str(img_dir),
                "--root",
                str(weights_dir),
                "--resolution",
                "48",
                "--mode",
                "max_size",
                "--no-npz",
                "--no-ply",
                "--no-glb",
                "--export-colmap",
                "--output-dir",
                str(tmp_path / "cli_colmap_only"),
                "--json",
            ]
        )
        == 0
    )
    colmap_only_json = json.loads(capsys.readouterr().out)
    assert set(colmap_only_json["artifacts"]) == {
        "cameras_json",
        "colmap_sparse_dir",
        "colmap_cameras_txt",
        "colmap_images_txt",
        "colmap_points3d_txt",
        "colmap_points3d_ply",
        "trace_json",
    }

    with pytest.raises(SystemExit):
        vggt_omega_main(
            ["reconstruct", str(img_dir), "--root", str(weights_dir), "--export-colmap"]
        )

    assert (
        vggt_omega_main(
            [
                "reconstruct",
                str(img_dir),
                "--root",
                str(weights_dir),
                "--frustum-scale",
                "0",
            ]
        )
        == 1
    )
    capsys.readouterr()

    assert (
        vggt_omega_main(
            [
                "calibrate",
                str(img_dir),
                "--root",
                str(weights_dir),
                "--reference",
                "bf16",
                "--precisions",
                "bf16,bf16,int8-trunk",
                "--group-sizes",
                "64,64",
                "--exempt-prefixes",
                "camera_head.trunk.0.",
                "--resident",
                "--resolution",
                "48",
                "--mode",
                "max_size",
                "--json",
            ]
        )
        == 0
    )
    sweep_json = json.loads(capsys.readouterr().out)
    assert len(sweep_json["entries"]) == 2
    assert sweep_json["staged_unload"] is False
    assert sweep_json["entries"][0]["exempt_prefixes"] == ["camera_head.trunk.0."]

    assert (
        vggt_omega_main(["reconstruct", str(img_dir), "--root", str(weights_dir), "--max-points", "-1"])
        == 1
    )
    with pytest.raises(SystemExit):
        vggt_omega_main(
            ["calibrate", str(img_dir), "--root", str(weights_dir), "--group-sizes", "32"]
        )
    capsys.readouterr()


@pytest.mark.integration
def test_vggt_omega_sliding_window_video_single_load_and_cli(tmp_path, monkeypatch, capsys) -> None:
    import mlx_spatial.vggt_omega_inference as vggt_inf

    weights_dir = tmp_path / "weights"
    write_synthetic_vggt_omega_checkpoint(
        weights_dir / VGGT_OMEGA_CHECKPOINT_FILENAME,
        embed_dim=128,
        num_heads=4,
        patch_embed_depth=2,
        aggregator_depth=4,
        camera_trunk_depth=2,
        seed=88,
    )

    # Create an 8-frame synthetic input (real video if ffmpeg exists, else 8 PNG frames)
    has_ffmpeg = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
    if has_ffmpeg:
        video_path = tmp_path / "clip.mp4"
        raw = bytearray()
        for idx in range(8):
            arr = np.zeros((48, 64, 3), dtype=np.uint8)
            arr[:, :, 0] = (idx * 25 + 20) % 255
            arr[:, :, 1] = np.linspace(0, 255, 64, dtype=np.uint8)[None, :]
            arr[:, :, 2] = np.linspace(0, 255, 48, dtype=np.uint8)[:, None]
            raw.extend(arr.tobytes())
        subprocess.run(
            [
                shutil.which("ffmpeg"),  # type: ignore[list-item]
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "64x48",
                "-r",
                "8",
                "-i",
                "pipe:0",
                "-c:v",
                "mpeg4",
                "-q:v",
                "1",
                str(video_path),
            ],
            input=bytes(raw),
            check=True,
        )
        run_input: object = video_path
        expected_source_type = "video"
    else:
        img_dir = tmp_path / "frames8"
        img_dir.mkdir()
        _write_test_images(img_dir, count=8)
        run_input = img_dir
        expected_source_type = "images"

    # Count checkpoint loads across all 3 windows (S=8, window_size=4, window_overlap=2 -> (0,4),(2,6),(4,8))
    load_counts = {"agg": 0, "cam": 0, "dense": 0}
    orig_agg = vggt_inf.load_vggt_omega_aggregator
    orig_cam = vggt_inf.load_vggt_omega_camera_head
    orig_dense = vggt_inf.load_vggt_omega_dense_head

    def _spy_agg(*args, **kwargs):
        load_counts["agg"] += 1
        return orig_agg(*args, **kwargs)

    def _spy_cam(*args, **kwargs):
        load_counts["cam"] += 1
        return orig_cam(*args, **kwargs)

    def _spy_dense(*args, **kwargs):
        load_counts["dense"] += 1
        return orig_dense(*args, **kwargs)

    monkeypatch.setattr(vggt_inf, "load_vggt_omega_aggregator", _spy_agg)
    monkeypatch.setattr(vggt_inf, "load_vggt_omega_camera_head", _spy_cam)
    monkeypatch.setattr(vggt_inf, "load_vggt_omega_dense_head", _spy_dense)

    out_dir = tmp_path / "windowed_out"
    pipe = VggtOmegaInferencePipeline(weights_dir, precision="bf16", staged_unload=True)
    res = pipe.reconstruct(
        run_input,  # type: ignore[arg-type]
        image_resolution=48,
        mode="max_size",
        window_size=4,
        window_overlap=2,
        output_dir=out_dir,
        export_colmap=True,
        max_points=300,
    )
    assert res.ready and res.predictions is not None and res.trace is not None
    # Weights MUST load exactly ONCE across all 3 windows and unload once finished!
    assert load_counts == {"agg": 1, "cam": 1, "dense": 1}
    assert pipe._aggregator is None and pipe._camera_head is None and pipe._dense_head is None
    assert "scene_npz" not in res.artifacts
    assert "after_unload_patch_embed" in res.trace.memory_snapshots
    assert "patch_embed" in res.trace.staged_unload_events
    assert "patch_tokens_chunks" in res.trace.staged_unload_events
    assert "window_cached_tokens" in res.trace.staged_unload_events

    assert res.trace.source_type == expected_source_type
    if has_ffmpeg:
        assert res.trace.video_max_frames == DEFAULT_VIDEO_MAX_FRAMES
        assert res.trace.video_max_frames_policy == "default_cap"
    else:
        assert res.trace.video_max_frames is None
        assert res.trace.video_max_frames_policy is None
    assert res.trace.window_size == 4
    assert res.trace.window_overlap == 2
    assert res.trace.window_count == 3
    assert len(res.trace.window_alignments) == 2
    assert "patch_embed" in res.trace.stage_timings_s
    assert "stitch" in res.trace.stage_timings_s
    assert res.predictions.camera_and_register_tokens is None
    assert res.predictions.extrinsics.shape == (8, 3, 4)
    assert res.predictions.world_points.shape == (8, 32, 48, 3)
    assert np.all(np.isfinite(res.predictions.extrinsics))
    assert np.all(np.isfinite(res.predictions.world_points))

    cams = json.loads(res.artifacts["cameras_json"].read_text(encoding="utf-8"))
    assert cams["source_type"] == expected_source_type
    assert cams["frame_count"] == 8
    if has_ffmpeg:
        assert "source_video_path" in cams
        assert "timestamp_s" in cams["frames"][0]
        img_txt = res.artifacts["colmap_images_txt"].read_text(encoding="utf-8")
        assert "frame_000000.png" in img_txt
        assert "frame_000007.png" in img_txt

    trace_json = json.loads(res.artifacts["trace_json"].read_text(encoding="utf-8"))
    assert trace_json["window_count"] == 3
    assert len(trace_json["window_alignments"]) == 2
    assert parse_glb(res.artifacts["scene_glb"].read_bytes()).document["asset"]["version"] == "2.0"

    # Reject probe_layers / return_final_tokens in multi-window mode
    with pytest.raises(ValueError, match="multi-window"):
        pipe.reconstruct(
            run_input,  # type: ignore[arg-type]
            image_resolution=48,
            mode="max_size",
            window_size=4,
            window_overlap=2,
            probe_layers=("frame.0",),
        )

    # CLI sliding-window + video flags round-trip (zero disk writes with output_dir omitted)
    cli_args = [
        "reconstruct",
        str(run_input),
        "--root",
        str(weights_dir),
        "--resolution",
        "48",
        "--mode",
        "max_size",
        "--window-size",
        "4",
        "--window-overlap",
        "2",
        "--json",
    ]
    if has_ffmpeg:
        cli_args.extend(["--video-fps", "8"])
    assert vggt_omega_main(cli_args) == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["ready"] is True
    assert cli_json["artifacts"] == {}
    assert cli_json["trace"]["window_count"] == 3
    assert cli_json["trace"]["source_type"] == expected_source_type

    # window_size >= frame_count transparently stays single-window (window_count == 1)
    with VggtOmegaInferencePipeline(weights_dir, precision="int8-backbone", staged_unload=False) as reuse_pipe:
        single_res = reuse_pipe.reconstruct(
            run_input,  # type: ignore[arg-type]
            image_resolution=48,
            mode="max_size",
            window_size=16,
            window_overlap=4,
            output_dir=None,
        )
        assert single_res.ready and single_res.trace is not None
        assert single_res.trace.window_count == 1
        assert single_res.trace.window_alignments == ()
        # Second multi-window call on same resident pipeline preserves quantized_tensor_count
        multi_reuse = reuse_pipe.reconstruct(
            run_input,  # type: ignore[arg-type]
            image_resolution=48,
            mode="max_size",
            window_size=4,
            window_overlap=2,
            output_dir=None,
        )
        assert multi_reuse.ready and multi_reuse.trace is not None
        assert multi_reuse.trace.window_count == 3
        assert multi_reuse.trace.quantized_tensor_count == single_res.trace.quantized_tensor_count

        # Direct encode_patches + forward_from_patches bit-exact parity vs aggregator.forward (B=2, tiled, probes)
        agg = reuse_pipe._aggregator
        assert agg is not None
        rng_b2 = np.random.default_rng(7)
        batch2 = rng_b2.random((2, 4, 32, 48, 3), dtype=np.float32)
        direct_out = agg.forward(batch2, probe_layers=("patch.0", "frame.0"), frame_batch_size=2)
        pe_toks, pe_grid, pe_hw, pe_probes = agg.encode_patches(
            batch2, probe_layers=("patch.0", "frame.0"), frame_batch_size=2
        )
        split_out = agg.forward_from_patches(
            pe_toks,
            patch_grid=pe_grid,
            image_size_hw=pe_hw,
            probe_layers=("patch.0", "frame.0"),
            frame_batch_size=2,
            initial_probes=pe_probes,
        )
        import mlx.core as mx

        last_layer = agg.config.cached_layers[-1]
        np.testing.assert_array_equal(
            np.asarray(direct_out.cached_tokens[last_layer].astype(mx.float32)),
            np.asarray(split_out.cached_tokens[last_layer].astype(mx.float32)),
        )
        np.testing.assert_array_equal(
            np.asarray(direct_out.probe_attention_probs["patch.0"].astype(mx.float32)),
            np.asarray(split_out.probe_attention_probs["patch.0"].astype(mx.float32)),
        )

    # Multi-window staged_unload=True releases all weights on mid-window exception
    err_win_pipe = VggtOmegaInferencePipeline(weights_dir, precision="bf16", staged_unload=True)
    orig_align = vggt_inf.align_window_to_reference

    def _boom_align(*args, **kwargs):
        raise RuntimeError("injected window stitch failure")

    monkeypatch.setattr(vggt_inf, "align_window_to_reference", _boom_align)
    try:
        with pytest.raises(RuntimeError, match="injected window stitch failure"):
            err_win_pipe.reconstruct(
                run_input,  # type: ignore[arg-type]
                image_resolution=48,
                mode="max_size",
                window_size=4,
                window_overlap=2,
            )
        assert err_win_pipe._aggregator is None
        assert err_win_pipe._camera_head is None
        assert err_win_pipe._dense_head is None
    finally:
        monkeypatch.setattr(vggt_inf, "align_window_to_reference", orig_align)

    # Calibration works seamlessly on video inputs as well
    if has_ffmpeg:
        cal_vid = calibrate_vggt_omega_quantization(
            run_input,  # type: ignore[arg-type]
            source=weights_dir,
            reference_precision="bf16",
            candidates=(("bf16", 64), ("int8-backbone", 64)),
            image_resolution=48,
            mode="max_size",
            max_frames=2,
            video_fps=8.0,
        )
        assert cal_vid.frame_count == 2
        assert len(cal_vid.entries) == 2


@pytest.mark.integration
def test_vggt_omega_multi_window_staged_unload_order_and_numerical_parity(
    tmp_path,
    monkeypatch,
) -> None:
    """Verify multi-window staged_unload drops patch_embed before loading heads and matches resident output."""

    import mlx_spatial.vggt_omega_inference as vggt_inf

    weights_dir = tmp_path / "weights"
    write_synthetic_vggt_omega_checkpoint(
        weights_dir / VGGT_OMEGA_CHECKPOINT_FILENAME,
        embed_dim=128,
        num_heads=4,
        patch_embed_depth=2,
        aggregator_depth=4,
        camera_trunk_depth=2,
        seed=91,
    )
    img_dir = tmp_path / "frames8"
    img_dir.mkdir()
    _write_test_images(img_dir, count=8)

    # 1. Resident baseline (staged_unload=False) with frame_batch_size=2 (matches window_step=2)
    with VggtOmegaInferencePipeline(weights_dir, precision="bf16", staged_unload=False) as res_pipe:
        baseline = res_pipe.reconstruct(
            img_dir,
            image_resolution=48,
            mode="max_size",
            window_size=4,
            window_overlap=2,
            frame_batch_size=2,
            output_dir=None,
        )
    assert baseline.ready and baseline.predictions is not None and baseline.trace is not None
    assert baseline.trace.staged_unload is False
    assert baseline.trace.staged_unload_events == ()
    assert "after_unload_patch_embed" not in baseline.trace.memory_snapshots

    # 2. Staged-unload run: spy on load order, patch_embed unloading, chunk release, and cache clears
    events: list[str] = []
    agg_holder: list[object] = []
    released_counts: list[int] = []
    clear_calls = 0

    orig_agg = vggt_inf.load_vggt_omega_aggregator
    orig_cam = vggt_inf.load_vggt_omega_camera_head
    orig_dense = vggt_inf.load_vggt_omega_dense_head
    orig_release = vggt_inf._release_consumed_patch_chunks
    orig_clear = vggt_inf.clear_mlx_cache

    def _spy_agg(*args, **kwargs):
        events.append("load_aggregator")
        agg = orig_agg(*args, **kwargs)
        agg_holder.append(agg)
        return agg

    def _spy_cam(*args, **kwargs):
        assert len(agg_holder) == 1
        agg = agg_holder[0]
        # patch_embed MUST already be unloaded before camera_head is loaded!
        assert agg.patch_blocks == ()  # type: ignore[attr-defined]
        assert agg.patch_proj_weight_ohwi is None  # type: ignore[attr-defined]
        events.append("load_camera_head")
        return orig_cam(*args, **kwargs)

    def _spy_dense(*args, **kwargs):
        events.append("load_dense_head")
        return orig_dense(*args, **kwargs)

    def _spy_release(chunks, next_start):
        count = orig_release(chunks, next_start)
        released_counts.append(count)
        return count

    def _spy_clear():
        nonlocal clear_calls
        clear_calls += 1
        orig_clear()

    monkeypatch.setattr(vggt_inf, "load_vggt_omega_aggregator", _spy_agg)
    monkeypatch.setattr(vggt_inf, "load_vggt_omega_camera_head", _spy_cam)
    monkeypatch.setattr(vggt_inf, "load_vggt_omega_dense_head", _spy_dense)
    monkeypatch.setattr(vggt_inf, "_release_consumed_patch_chunks", _spy_release)
    monkeypatch.setattr(vggt_inf, "clear_mlx_cache", _spy_clear)

    staged_pipe = VggtOmegaInferencePipeline(weights_dir, precision="bf16", staged_unload=True)
    staged = staged_pipe.reconstruct(
        img_dir,
        image_resolution=48,
        mode="max_size",
        window_size=4,
        window_overlap=2,
        frame_batch_size=2,
        output_dir=None,
    )
    assert staged.ready and staged.predictions is not None and staged.trace is not None
    assert events == ["load_aggregator", "load_camera_head", "load_dense_head"]
    assert sum(released_counts) == 4  # 4 chunks of 2 frames each released across 3 windows
    assert released_counts[0] >= 1  # chunk 0 freed immediately after window 0
    assert clear_calls >= 5  # patch_embed unload + per-window cache clears + final unload
    assert staged_pipe._aggregator is None
    assert staged_pipe._camera_head is None
    assert staged_pipe._dense_head is None
    assert "after_unload_patch_embed" in staged.trace.memory_snapshots
    assert staged.trace.staged_unload_events == (
        "patch_embed",
        "patch_tokens_chunks",
        "window_cached_tokens",
        "aggregator",
        "camera_head",
        "dense_head",
    )

    # Exact numerical equivalence between staged_unload=True and staged_unload=False
    np.testing.assert_allclose(staged.predictions.pose_enc, baseline.predictions.pose_enc, atol=1e-5)
    np.testing.assert_allclose(staged.predictions.extrinsics, baseline.predictions.extrinsics, atol=1e-5)
    np.testing.assert_allclose(staged.predictions.intrinsics, baseline.predictions.intrinsics, atol=1e-5)
    np.testing.assert_allclose(staged.predictions.depth, baseline.predictions.depth, atol=1e-5)
    np.testing.assert_allclose(staged.predictions.depth_conf, baseline.predictions.depth_conf, atol=1e-5)
    np.testing.assert_allclose(
        staged.predictions.world_points, baseline.predictions.world_points, atol=1e-5
    )


def test_vggt_omega_tail_shifted_window_patch_chunking() -> None:
    """Nominal sliding-window stride keeps patch encoding batched when the tail window shifts left."""

    import mlx.core as mx
    from mlx_spatial.vggt_omega_inference import (
        _release_consumed_patch_chunks,
        _resolve_patch_chunk_size,
        _slice_patch_chunks,
    )
    from mlx_spatial.vggt_omega_stitch import plan_sliding_windows

    # S=25, W=24, O=6 shifts window 1 left to (1, 25); nominal stride must stay 18, not collapse to 1.
    windows = plan_sliding_windows(25, 24, 6)
    assert windows == ((0, 24), (1, 25))
    assert _resolve_patch_chunk_size(24, 6, None) == 18
    assert _resolve_patch_chunk_size(24, 6, 16) == 16
    assert _resolve_patch_chunk_size(24, 6, 32) == 18

    for num_frames, expected_windows, frame_batch_size, expected_chunk_size in (
        (25, ((0, 24), (1, 25)), None, 18),
        (25, ((0, 24), (1, 25)), 16, 16),
        (43, ((0, 24), (18, 42), (19, 43)), None, 18),
        (43, ((0, 24), (18, 42), (19, 43)), 16, 16),
    ):
        planned = plan_sliding_windows(num_frames, 24, 6)
        assert planned == expected_windows
        chunk_size = _resolve_patch_chunk_size(24, 6, frame_batch_size)
        assert chunk_size == expected_chunk_size

        full_tokens = np.arange(num_frames, dtype=np.float32).reshape(1, num_frames, 1, 1)
        patch_chunks: list[tuple[int, int, mx.array] | None] = [
            (c_start, min(num_frames, c_start + chunk_size), mx.array(full_tokens[:, c_start : min(num_frames, c_start + chunk_size), :, :]))
            for c_start in range(0, num_frames, chunk_size)
        ]

        total_released = 0
        for win_idx, (w_start, w_end) in enumerate(planned):
            assembled = np.asarray(_slice_patch_chunks(patch_chunks, w_start, w_end))
            np.testing.assert_array_equal(assembled, full_tokens[:, w_start:w_end, :, :])
            next_w_start = planned[win_idx + 1][0] if (win_idx + 1) < len(planned) else num_frames
            released = _release_consumed_patch_chunks(patch_chunks, next_w_start)
            total_released += released
            # Every chunk still overlapping any upcoming window must remain intact.
            for entry in patch_chunks:
                if entry is not None:
                    assert entry[1] > next_w_start

        assert total_released == len(patch_chunks)
        assert all(entry is None for entry in patch_chunks)
