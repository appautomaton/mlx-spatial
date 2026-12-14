import json
import struct

import numpy as np
import pytest
from PIL import Image

import mlx_spatial
from mlx_spatial.vggt_omega import main as vggt_omega_main
from mlx_spatial.vggt_omega_assets import VGGT_OMEGA_CHECKPOINT_FILENAME
from mlx_spatial.vggt_omega_calibration import (
    calibrate_vggt_omega_quantization,
    compare_vggt_omega_predictions,
    compute_kl_divergence,
    compute_surface_normal_cosine_similarity,
)
from mlx_spatial.vggt_omega_export import export_vggt_omega_point_cloud_ply
from mlx_spatial.vggt_omega_inference import VggtOmegaInferencePipeline, VggtOmegaPredictions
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
        assert set(res_exp.artifacts) == {"cameras_json", "scene_npz", "points_ply", "trace_json"}
        assert res_exp.trace is not None and res_exp.trace.exported_point_count == 500
        cam_payload = json.loads(res_exp.artifacts["cameras_json"].read_text(encoding="utf-8"))
        assert cam_payload["frame_count"] == 2
        assert cam_payload["precision"] == "int8-backbone"
        assert "crop_box_xyxy" in cam_payload["frames"][0]
        assert "pad_top_left_hw" in cam_payload["frames"][0]
        assert "extrinsics_c2w_4x4" in cam_payload["frames"][0]
        trace_payload = json.loads(res_exp.artifacts["trace_json"].read_text(encoding="utf-8"))
        assert trace_payload["exported_point_count"] == 500

        with np.load(res_exp.artifacts["scene_npz"]) as bundle:
            assert bundle["depth"].shape == (2, 32, 48, 1)
            assert bundle["world_points"].shape == (2, 32, 48, 3)

        ply_bytes = res_exp.artifacts["points_ply"].read_bytes()
        header_end = ply_bytes.index(b"end_header\n") + len(b"end_header\n")
        assert ply_bytes.startswith(b"ply\nformat binary_little_endian 1.0\n")
        assert b"element vertex 500\n" in ply_bytes[:header_end]
        payload = ply_bytes[header_end:]
        assert len(payload) == 500 * 15  # 3*float32 + 3*uint8
        x0, y0, z0, r0, g0, b0 = struct.unpack_from("<fffBBB", payload, 0)
        assert all(np.isfinite([x0, y0, z0]))
        assert all(0 <= ch <= 255 for ch in (r0, g0, b0))

        # Second call reuses loaded weights and honors export_npz=False, export_ply=False
        out_cam_only = tmp_path / "out_cam"
        res_reuse = pipe.reconstruct(
            img_dir,
            image_resolution=48,
            mode="max_size",
            output_dir=out_cam_only,
            export_npz=False,
            export_ply=False,
        )
        assert res_reuse.ready
        assert set(res_reuse.artifacts) == {"cameras_json", "trace_json"}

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
                "--output-dir",
                str(tmp_path / "cli_out"),
                "--json",
            ]
        )
        == 0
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
