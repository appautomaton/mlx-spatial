import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

import mlx_spatial.mlx_memory as mlx_memory
import mlx_spatial.pixal3d_inference as pixal3d_inference
from mlx_spatial.pixal3d_camera import pixal3d_stage_plan
from mlx_spatial.spatialkit import DecodedOVoxelHandoff, DecodedOVoxelInputs
from mlx_spatial.pixal3d_inference import (
    PIXAL3D_DEFAULT_SHAPE_DECODER_TOKEN_LIMIT,
    PIXAL3D_DEFAULT_SHAPE_UPSAMPLE_TOKEN_LIMIT,
    PIXAL3D_DEFAULT_TEXTURE_DECODER_TOKEN_LIMIT,
    Pixal3DInferencePipeline,
)
from mlx_spatial.pixal3d_projection import PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS
from mlx_spatial.sam3d_assets import Sam3dAssetBlocker
from mlx_spatial.sam3d_moge import Sam3dMogePointmap, Sam3dMogeResult
from tests.pixal3d_fixtures import (
    write_fake_pixal3d_dinov3_root,
    write_fake_pixal3d_decode_root,
    write_fake_naf_root,
    write_fake_pixal3d_root,
    write_fake_pixal3d_shape_hr_root,
    write_fake_pixal3d_shape_slat_root,
    write_fake_pixal3d_sparse_decoder_root,
    write_fake_pixal3d_sparse_flow_root,
    write_fake_pixal3d_texture_slat_root,
)


def _write_pixal3d_test_rgba(path: Path, *, size: tuple[int, int] = (16, 12), color=(128, 64, 32)) -> None:
    width, height = size
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    x0 = max(1, width // 8)
    x1 = max(x0 + 1, width - x0)
    y0 = max(1, height // 8)
    y1 = max(y0 + 1, height - y0)
    rgba[y0:y1, x0:x1, :3] = color
    rgba[y0:y1, x0:x1, 3] = 255
    Image.fromarray(rgba, mode="RGBA").save(path)


def _pixal3d_hidden_states(*, patch_grid: int, channels: int) -> mx.array:
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    return mx.zeros((1, token_count, channels), dtype=mx.float32)


def test_pixal3d_stage_timer_records_independent_durations_and_total():
    values = iter((0.0, 10.0, 13.0, 20.0, 27.0, 30.0))
    timer = pixal3d_inference.StageTimer(lambda: next(values))

    first_started = timer.begin()
    timer.end("first", first_started)
    second_started = timer.begin()
    timer.end("second", second_started)

    assert timer.snapshot() == {"first": 3.0, "second": 7.0, "total": 30.0}


def test_pixal3d_pipeline_manual_fov_records_camera_and_stage_plan(tmp_path):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        manual_fov=0.2,
        pipeline_type="1536_cascade",
        dino_root=tmp_path / "missing-dinov3",
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "image-conditioning"
    assert result.trace.metadata["camera"].camera_angle_x == 0.2
    assert result.trace.metadata["stage_plan"].requested_hr_resolution == 1536
    assert "memory_before" in result.trace.metadata
    assert "memory_after" in result.trace.metadata


def test_pixal3d_pipeline_manual_fov_does_not_invoke_moge(tmp_path, monkeypatch):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + 32 * 32
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("manual FOV path must not invoke MoGe")

    monkeypatch.setattr(pixal3d_inference, "run_sam3d_moge_pointmap", fail_if_called)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        save_decoded=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "sparse-structure-flow"
    assert result.trace.metadata["camera_source"] == "manual_fov"


def test_pixal3d_pipeline_uses_moge_auto_camera_when_manual_fov_omitted(tmp_path, monkeypatch):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image, size=(16, 8))
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + 32 * 32
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    calls = {}

    def fake_moge(image_rgb, *, root, memory_profile):
        calls["shape"] = tuple(int(dim) for dim in image_rgb.shape)
        calls["root"] = str(root)
        calls["memory_profile"] = memory_profile
        return Sam3dMogeResult(
            pointmap=Sam3dMogePointmap(
                pointmap=np.zeros((8, 16, 3), dtype=np.float32),
                intrinsics=np.array([[2.5, 0.0, 0.5], [0.0, 2.5, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
                mask=np.ones((8, 16), dtype=bool),
                depth=np.ones((8, 16), dtype=np.float32),
                metadata={"fixture": True},
            )
        )

    monkeypatch.setattr(pixal3d_inference, "run_sam3d_moge_pointmap", fake_moge)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        projection_hidden_states=hidden_states,
        moge_root=tmp_path / "moge",
        moge_memory_profile="safe",
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "sparse-structure-flow"
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
    )
    preprocessed_size = result.trace.metadata["input_preprocessing"]["output_size"]
    assert calls == {
        "shape": (preprocessed_size[1], preprocessed_size[0], 3),
        "root": str(tmp_path / "moge"),
        "memory_profile": "safe",
    }
    assert result.trace.metadata["camera_source"] == "moge"
    assert result.trace.metadata["camera"].camera_angle_x > 0
    assert result.trace.metadata["moge_camera"]["root"] == str(tmp_path / "moge")
    assert result.trace.metadata["moge_camera"]["memory_profile"] == "safe"
    assert result.trace.metadata["moge_camera"]["exact_upstream_v2_parity"] is False


def test_pixal3d_pipeline_reports_moge_camera_blocker_when_manual_fov_omitted(tmp_path, monkeypatch):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image, size=(16, 8))

    def fake_blocked_moge(image_rgb, *, root, memory_profile):
        return Sam3dMogeResult(
            blocker=Sam3dAssetBlocker(
                stage="moge-pointmap",
                operation="validate converted MoGe safetensors checkpoint",
                reason="fixture missing MoGe checkpoint",
                metadata={"expected": str(Path(root) / "model.safetensors")},
            )
        )

    monkeypatch.setattr(pixal3d_inference, "run_sam3d_moge_pointmap", fake_blocked_moge)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        moge_root=tmp_path / "missing-moge",
        moge_memory_profile="balanced",
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "camera-setup"
    assert result.trace.blocker.operation == "validate converted MoGe safetensors checkpoint"
    assert result.trace.blocker.metadata["moge_root"] == str(tmp_path / "missing-moge")
    assert result.trace.blocker.metadata["memory_profile"] == "balanced"
    assert result.trace.blocker.metadata["expected"] == str(tmp_path / "missing-moge" / "model.safetensors")
    assert result.trace.completed_stages == ("input-image", "asset-validation", "pipeline-config", "input-preprocessing")


def test_pixal3d_pipeline_reports_missing_dinov3_assets_with_manual_fov(tmp_path):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        manual_fov=0.2,
        dino_root=tmp_path / "missing-dinov3",
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "image-conditioning"
    assert result.trace.blocker.operation == "local DINOv3 asset validation"
    assert result.trace.blocker.metadata["dino_root"] == str(tmp_path / "missing-dinov3")
    assert "hf download facebook/dinov3-vitl16-pretrain-lvd1689m" in result.trace.blocker.metadata["download_command"]
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
    )


def test_pixal3d_pipeline_validates_shape_upsample_token_limit(tmp_path):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        manual_fov=0.2,
        shape_upsample_token_limit=0,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "input-validation"
    assert result.trace.blocker.operation == "validate Pixal3D shape upsample token limit"
    assert result.trace.blocker.metadata["shape_upsample_token_limit"] == 0


def test_pixal3d_pipeline_validates_decoder_token_limits(tmp_path):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)

    shape_result = Pixal3DInferencePipeline(root).generate(
        image,
        manual_fov=0.2,
        shape_decoder_token_limit=0,
    )
    texture_result = Pixal3DInferencePipeline(root).generate(
        image,
        manual_fov=0.2,
        texture_decoder_token_limit=0,
    )

    assert shape_result.trace.blocker is not None
    assert shape_result.trace.blocker.stage == "input-validation"
    assert shape_result.trace.blocker.operation == "validate Pixal3D shape decoder token limit"
    assert shape_result.trace.blocker.metadata["shape_decoder_token_limit"] == 0
    assert texture_result.trace.blocker is not None
    assert texture_result.trace.blocker.stage == "input-validation"
    assert texture_result.trace.blocker.operation == "validate Pixal3D texture decoder token limit"
    assert texture_result.trace.blocker.metadata["texture_decoder_token_limit"] == 0


def test_pixal3d_pipeline_reaches_sparse_projection_boundary_with_fake_dinov3_root(tmp_path):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    dino_root = write_fake_pixal3d_dinov3_root(tmp_path / "dinov3")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image, size=(8, 8))

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        dino_root=dino_root,
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "sparse-structure-flow"
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "image-conditioning",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
    )
    assert result.trace.metadata["dino_conditioning"]["root"] == str(dino_root)
    assert result.trace.metadata["dino_conditioning"]["shape"] == (1, 1029, 1024)
    assert result.trace.metadata["dino_conditioning"]["patch_grid"] == (32, 32)
    assert result.trace.metadata["ss_projection"]["projected_shape"] == (1, 16**3, 1024)
    assert len(result.artifacts) == 1
    assert result.artifacts[0].name == "sparse_projection.npz"
    assert result.artifacts[0].is_file()


def test_pixal3d_pipeline_reaches_sparse_projection_boundary_with_hidden_states(tmp_path):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + 32 * 32
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "sparse-structure-flow"
    assert result.trace.completed_stages[-2:] == ("projection-conditioning:ss", "artifact:sparse_projection")
    assert len(result.artifacts) == 1
    assert result.artifacts[0].name == "sparse_projection.npz"
    assert result.artifacts[0].is_file()
    assert result.trace.metadata["ss_projection"]["projected_shape"] == (1, 16**3, 3)


def test_pixal3d_pipeline_runs_sparse_flow_with_valid_fake_checkpoint(tmp_path):
    root = write_fake_pixal3d_sparse_flow_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        naf_root=tmp_path / "missing-naf",
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
        "sparse-structure-flow",
    )
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "sparse-structure-decoding"
    assert result.trace.metadata["sparse_flow"]["sampled_latent_shape"] == (1, 2, 16, 16, 16)
    assert result.trace.metadata["sparse_flow"]["completed_blocks"] == 1
    assert result.trace.blocker.metadata["config_path"] == "ckpts/ss_dec_conv3d_16l8_fp16.json"


def test_pixal3d_pipeline_writes_sparse_structure_artifact_with_valid_fake_decoder(tmp_path):
    root = write_fake_pixal3d_sparse_decoder_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        naf_root=tmp_path / "missing-naf",
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
        "sparse-structure-flow",
        "sparse-structure-decoding",
        "artifact:sparse_structure",
    )
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "naf-assets"
    assert result.trace.blocker.operation == "load converted NAF safetensors"
    assert len(result.artifacts) == 2
    assert [path.name for path in result.artifacts] == ["sparse_projection.npz", "sparse_structure.npz"]
    payload = np.load(result.artifacts[1])
    assert payload["coordinates"].shape == (4096, 4)
    assert payload["decoded_shape"].tolist() == [1, 1, 16, 16, 16]
    assert int(payload["target_resolution"]) == 16
    metadata = json.loads(payload["metadata_json"].item())
    assert metadata["coordinate_order"] == "batch,z,y,x"
    assert metadata["pipeline_type"] == "1024_cascade"
    assert metadata["blocker_next_target"] == "shape-projection-conditioning"


def test_pixal3d_pipeline_writes_shape_slat_lr_artifact_with_fake_naf_and_shape_flow(tmp_path):
    root = write_fake_pixal3d_shape_slat_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1, shape_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        naf_root=tmp_path / "missing-naf",
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "shape-slat-cascade"
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
        "sparse-structure-flow",
        "sparse-structure-decoding",
        "artifact:sparse_structure",
        "projection-conditioning:shape_512",
        "shape-slat-sampling:512",
        "artifact:shape_slat_lr",
    )
    assert [path.name for path in result.artifacts] == [
        "sparse_projection.npz",
        "sparse_structure.npz",
        "shape_slat_lr.npz",
    ]
    payload = np.load(result.artifacts[2])
    assert payload["coordinates"].shape == (4096, 4)
    assert payload["features"].shape == (4096, 32)
    metadata = json.loads(payload["metadata_json"].item())
    assert metadata["stage"] == "shape_slat_lr"
    assert metadata["blocker_next_target"] == "shape-slat-cascade"
    assert result.trace.metadata["shape_lr_projection"]["selected_projected_shape"] == (4096, 6)
    assert result.trace.metadata["shape_slat_lr"]["sampled_feature_shape"] == (4096, 32)


def test_pixal3d_pipeline_uses_mlx_naf_when_shape_lr_map_is_not_supplied(tmp_path, monkeypatch):
    root = write_fake_pixal3d_shape_slat_root(tmp_path / "weights", proj_in_channels=4, sparse_steps=1, shape_steps=1)
    naf_root = write_fake_naf_root(tmp_path / "naf")
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image, size=(8, 8))
    hidden_states = _pixal3d_hidden_states(patch_grid=32, channels=4)
    naf_calls = {}

    def fake_project_naf_features_at_points(
        image_tensor,
        patch_features,
        projected_points,
        *,
        image_resolution,
        output_size,
        tensors,
        chunk_size,
    ):
        point_count = int(projected_points.shape[1])
        channels = int(patch_features.shape[1])
        naf_calls["image_shape"] = tuple(int(dim) for dim in image_tensor.shape)
        naf_calls["patch_shape"] = tuple(int(dim) for dim in patch_features.shape)
        naf_calls["image_resolution"] = image_resolution
        naf_calls["output_size"] = output_size
        return SimpleNamespace(
            features=mx.zeros((1, point_count, channels), dtype=mx.float32),
            target_size=(int(output_size), int(output_size)),
            point_count=point_count,
            chunk_size=chunk_size,
            kernel_size=3,
        )

    monkeypatch.setattr(pixal3d_inference, "project_naf_features_at_points", fake_project_naf_features_at_points)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        naf_root=naf_root,
        naf_coordinate_chunk_size=1024,
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "shape-slat-cascade"
    assert "projection-conditioning:shape_512" in result.trace.completed_stages
    assert "artifact:shape_slat_lr" in result.trace.completed_stages
    assert result.trace.metadata["shape_lr_projection"]["source"] == "mlx-naf"
    assert result.trace.metadata["shape_lr_projection"]["selected_projected_shape"] == (4096, 8)
    assert result.trace.metadata["shape_lr_projection"]["full_map_avoidance"] is True
    assert result.trace.metadata["shape_lr_projection"]["image_size"] == 512
    assert result.trace.metadata["shape_lr_projection"]["dino_reused_from_stage"] == "ss"
    assert naf_calls["patch_shape"] == (1, 4, 32, 32)
    assert naf_calls["image_resolution"] == 512
    assert naf_calls["output_size"] == 512


def test_pixal3d_pipeline_writes_hr_coordinates_with_fake_shape_decoder(tmp_path):
    root = write_fake_pixal3d_shape_hr_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1, shape_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        naf_root=tmp_path / "missing-naf",
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "naf-assets"
    assert result.trace.blocker.operation == "load converted NAF safetensors"
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
        "sparse-structure-flow",
        "sparse-structure-decoding",
        "artifact:sparse_structure",
        "projection-conditioning:shape_512",
        "shape-slat-sampling:512",
        "artifact:shape_slat_lr",
        "shape-slat-cascade:upsample",
        "artifact:shape_slat_hr_coordinates",
    )
    assert [path.name for path in result.artifacts] == [
        "sparse_projection.npz",
        "sparse_structure.npz",
        "shape_slat_lr.npz",
        "shape_slat_hr_coordinates.npz",
    ]
    payload = np.load(result.artifacts[3])
    assert payload["coordinates"].shape == (4096, 4)
    assert int(payload["actual_hr_resolution"]) == 1024
    assert int(payload["actual_hr_grid_resolution"]) == 64
    metadata = json.loads(payload["metadata_json"].item())
    assert metadata["stage"] == "shape_slat_hr_coordinates"
    assert metadata["raw_upsampled_shape"] == [4096, 4]
    assert metadata["blocker_next_target"] == "shape-hr-projection-conditioning"
    assert result.trace.metadata["shape_hr_cascade"]["completed_upsamples"] == 4
    assert result.trace.metadata["shape_hr_cascade"]["token_count"] == 4096
    assert result.trace.metadata["shape_hr_cascade"]["shape_upsample_token_limit"] == PIXAL3D_DEFAULT_SHAPE_UPSAMPLE_TOKEN_LIMIT


def test_pixal3d_pipeline_blocks_shape_hr_when_1024_conditioning_is_missing(tmp_path):
    root = write_fake_pixal3d_shape_hr_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1, shape_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    hidden_states = _pixal3d_hidden_states(patch_grid=32, channels=3)
    naf = mx.zeros((1, 32, 32, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        shape_lr_naf_feature_map=naf,
        dino_root=tmp_path / "missing-dinov3",
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "shape-hr-projection-conditioning"
    assert result.trace.blocker.metadata["stage_label"] == "shape_1024"
    assert result.trace.blocker.metadata["image_size"] == 1024
    assert "artifact:shape_slat_hr_coordinates" in result.trace.completed_stages
    assert "projection-conditioning:shape_1024" not in result.trace.completed_stages
    assert result.trace.metadata["shape_lr_projection"]["image_size"] == 512
    assert result.trace.metadata["shape_lr_projection"]["dino_reused_from_stage"] == "ss"


def test_pixal3d_pipeline_writes_shape_slat_hr_artifact_with_fake_hr_naf_and_shape_flow(tmp_path):
    root = write_fake_pixal3d_shape_hr_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1, shape_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        naf_root=tmp_path / "missing-naf",
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "naf-assets"
    assert result.trace.blocker.operation == "load converted NAF safetensors"
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
        "sparse-structure-flow",
        "sparse-structure-decoding",
        "artifact:sparse_structure",
        "projection-conditioning:shape_512",
        "shape-slat-sampling:512",
        "artifact:shape_slat_lr",
        "shape-slat-cascade:upsample",
        "artifact:shape_slat_hr_coordinates",
        "projection-conditioning:shape_1024",
        "shape-slat-sampling:1024",
        "artifact:shape_slat_hr",
    )
    assert [path.name for path in result.artifacts] == [
        "sparse_projection.npz",
        "sparse_structure.npz",
        "shape_slat_lr.npz",
        "shape_slat_hr_coordinates.npz",
        "shape_slat_hr.npz",
    ]
    payload = np.load(result.artifacts[4])
    assert payload["coordinates"].shape == (4096, 4)
    assert payload["features"].shape == (4096, 32)
    metadata = json.loads(payload["metadata_json"].item())
    assert metadata["stage"] == "shape_slat_hr"
    assert metadata["actual_hr_resolution"] == 1024
    assert metadata["actual_hr_grid_resolution"] == 64
    assert metadata["blocker_next_target"] == "texture-projection-conditioning"
    assert result.trace.metadata["shape_hr_projection"]["selected_projected_shape"] == (4096, 6)
    assert result.trace.metadata["shape_slat_hr"]["sampled_feature_shape"] == (4096, 32)


def test_pixal3d_pipeline_writes_texture_slat_and_shape_decoder_then_blocks_without_texture_decoder(tmp_path):
    root = write_fake_pixal3d_texture_slat_root(
        tmp_path / "weights",
        proj_in_channels=3,
        sparse_steps=1,
        shape_steps=1,
        texture_steps=1,
    )
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "texture-decoder"
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
        "sparse-structure-flow",
        "sparse-structure-decoding",
        "artifact:sparse_structure",
        "projection-conditioning:shape_512",
        "shape-slat-sampling:512",
        "artifact:shape_slat_lr",
        "shape-slat-cascade:upsample",
        "artifact:shape_slat_hr_coordinates",
        "projection-conditioning:shape_1024",
        "shape-slat-sampling:1024",
        "artifact:shape_slat_hr",
        "projection-conditioning:tex_1024",
        "texture-slat-sampling:1024",
        "artifact:texture_slat",
        "shape-decoder",
        "artifact:shape_decoder_fields",
    )
    assert [path.name for path in result.artifacts] == [
        "sparse_projection.npz",
        "sparse_structure.npz",
        "shape_slat_lr.npz",
        "shape_slat_hr_coordinates.npz",
        "shape_slat_hr.npz",
        "texture_slat.npz",
        "shape_decoder_fields.npz",
    ]
    assert result.artifacts[-1].parent == tmp_path / "out" / "decoded"
    payload = np.load(result.artifacts[5])
    assert payload["coordinates"].shape == (4096, 4)
    assert payload["features"].shape == (4096, 32)
    metadata = json.loads(payload["metadata_json"].item())
    assert metadata["stage"] == "texture_slat"
    assert metadata["actual_hr_resolution"] == 1024
    assert metadata["actual_hr_grid_resolution"] == 64
    assert metadata["blocker_next_target"] == "latent-decoding"
    shape_decoder_payload = np.load(result.artifacts[6])
    assert shape_decoder_payload["coordinates"].shape == (4096, 4)
    assert shape_decoder_payload["fields"].shape == (4096, 7)
    shape_decoder_metadata = json.loads(shape_decoder_payload["metadata_json"].item())
    assert shape_decoder_metadata["stage"] == "shape_decoder_fields"
    assert shape_decoder_metadata["blocker_next_target"] == "texture-decoder"
    assert result.trace.metadata["texture_projection"]["selected_projected_shape"] == (4096, 6)
    assert result.trace.metadata["texture_slat"]["normalized_shape_feature_shape"] == (4096, 32)
    assert result.trace.metadata["texture_slat"]["sampled_feature_shape"] == (4096, 32)
    assert result.trace.metadata["shape_decoder"]["decoder_output_shape"] == (4096, 7)
    assert result.trace.metadata["shape_decoder"]["decoder_token_limit"] == PIXAL3D_DEFAULT_SHAPE_DECODER_TOKEN_LIMIT


def test_pixal3d_pipeline_writes_texture_decoder_pbr_artifact_with_fake_decode_assets(tmp_path):
    root = write_fake_pixal3d_decode_root(
        tmp_path / "weights",
        proj_in_channels=3,
        sparse_steps=1,
        shape_steps=1,
        texture_steps=1,
    )
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output_dir=tmp_path / "out",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        save_decoded=True,
        save_intermediates=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "mesh-export"
    assert result.trace.completed_stages == (
        "input-image",
        "asset-validation",
        "pipeline-config",
        "input-preprocessing",
        "camera-setup",
        "projection-conditioning:ss",
        "artifact:sparse_projection",
        "sparse-structure-flow",
        "sparse-structure-decoding",
        "artifact:sparse_structure",
        "projection-conditioning:shape_512",
        "shape-slat-sampling:512",
        "artifact:shape_slat_lr",
        "shape-slat-cascade:upsample",
        "artifact:shape_slat_hr_coordinates",
        "projection-conditioning:shape_1024",
        "shape-slat-sampling:1024",
        "artifact:shape_slat_hr",
        "projection-conditioning:tex_1024",
        "texture-slat-sampling:1024",
        "artifact:texture_slat",
        "shape-decoder",
        "artifact:shape_decoder_fields",
        "texture-decoder",
        "artifact:texture_decoder_pbr",
    )
    assert [path.name for path in result.artifacts] == [
        "sparse_projection.npz",
        "sparse_structure.npz",
        "shape_slat_lr.npz",
        "shape_slat_hr_coordinates.npz",
        "shape_slat_hr.npz",
        "texture_slat.npz",
        "shape_decoder_fields.npz",
        "texture_decoder_pbr.npz",
    ]
    assert result.artifacts[-2].parent == tmp_path / "out" / "decoded"
    assert result.artifacts[-1].parent == tmp_path / "out" / "decoded"
    shape_payload = np.load(result.artifacts[6])
    assert shape_payload["coordinates"].shape == (4096, 4)
    assert shape_payload["fields"].shape == (4096, 7)
    texture_payload = np.load(result.artifacts[7])
    assert texture_payload["coordinates"].shape == (4096, 4)
    assert texture_payload["attributes"].shape == (4096, 6)
    assert texture_payload["spatial_shape"].tolist() == [481, 481, 481]
    assert int(texture_payload["decode_resolution"]) == 1024
    metadata = json.loads(texture_payload["metadata_json"].item())
    assert metadata["stage"] == "texture_decoder_pbr"
    assert metadata["blocker_next_target"] == "mesh-extraction"
    assert result.trace.metadata["texture_decoder"]["decoder_output_shape"] == (4096, 6)
    assert result.trace.metadata["texture_decoder"]["decoder_token_limit"] == PIXAL3D_DEFAULT_TEXTURE_DECODER_TOKEN_LIMIT
    assert result.trace.blocker.metadata["shape_decoder_fields_shape"] == (4096, 7)
    assert result.trace.blocker.metadata["texture_decoder_attributes_shape"] == (4096, 6)


@pytest.mark.integration
def test_pixal3d_pipeline_writes_textured_glb_with_fake_export_route(tmp_path, monkeypatch):
    root = write_fake_pixal3d_decode_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1, shape_steps=1, texture_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)
    calls = _patch_pixal3d_export_fixtures(monkeypatch)

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output=tmp_path / "out" / "pixal3d.glb",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        texture_size=16,
        glb_target_faces=123,
        save_decoded=True,
    )

    assert result.ready
    assert result.trace.blocker is None
    assert result.trace.completed_stages[-4:] == (
        "texture-decoder",
        "artifact:texture_decoder_pbr",
        "mesh-export",
        "artifact:textured_glb",
    )
    assert result.trace.output_path == tmp_path / "out" / "pixal3d.glb"
    assert [path.name for path in result.artifacts] == [
        "shape_decoder_fields.npz",
        "texture_decoder_pbr.npz",
        "pixal3d.glb",
        "diagnostics.json",
    ]
    assert result.trace.metadata["export_options"]["persist_decoded_artifacts"] is True
    assert result.trace.metadata["export_options"]["persist_intermediate_artifacts"] is False
    assert result.artifacts[-2] == tmp_path / "out" / "pixal3d.glb"
    assert result.artifacts[-2].read_bytes() == b"glb"
    assert result.trace.metadata["mesh_export"]["source_mesh_vertices"] == 4
    assert result.trace.metadata["mesh_export"]["source_mesh_faces"] == 2
    assert result.trace.metadata["mesh_export"]["texture_size"] == 16
    assert result.trace.metadata["mesh_export"]["bake_backend"] == "metal-face-atlas-nearest"
    assert result.trace.metadata["textured_glb_artifact"].bytes_written == 3
    assert calls["grid_size"] == 1024
    assert calls["target_faces"] == 123
    assert calls["texture_size"] == 16
    assert calls["quality_preset"] == "reference-target"
    checkpoints = result.trace.metadata["memory_checkpoints"]
    assert tuple(checkpoints) == (
        "after_sparse_structure",
        "after_shape_slat_lr",
        "after_shape_hr_coordinates",
        "after_shape_slat_hr",
        "after_texture_slat",
        "after_shape_decoder",
        "after_texture_decoder",
        "before_spatialkit_glb_export",
        "after_glb_export",
    )
    for checkpoint in checkpoints.values():
        assert set(checkpoint) == {"active_bytes", "peak_bytes"}


def test_pixal3d_pipeline_uses_required_spatialkit_export_backend(tmp_path, monkeypatch):
    root = write_fake_pixal3d_decode_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1, shape_steps=1, texture_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)
    calls = {}

    def fake_spatialkit_exporter(
        decoded_dir,
        output_path,
        **kwargs,
    ):
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"glb")
        diagnostics = Path(kwargs["diagnostics_path"])
        diagnostics.write_text("{}", encoding="utf-8")
        calls["decoded_dir"] = Path(decoded_dir)
        calls["output_path"] = output
        calls.update(kwargs)
        calls["diagnostics_path"] = diagnostics
        return SimpleNamespace(
            glb=SimpleNamespace(
                path=output,
                format="glb",
                bytes_written=3,
                metadata={"stage": "textured_glb", "mesh_name": "Pixal3D_TexturedMesh"},
            ),
            diagnostics_path=diagnostics,
            diagnostics={
                "stages": {
                    "extract_mesh": {"source_vertices": 4, "source_faces": 2},
                    "simplify_mesh": {"stats": {"final_faces": 2}},
                    "uv": {
                        "vertices_shape": (4, 3),
                        "faces_shape": (2, 3),
                        "uvs_shape": (4, 2),
                        "stats": {"backend": "face-atlas"},
                    },
                    "texture_bake": {
                        "stats": {
                            "backend": "metal-face-atlas-nearest",
                            "texture_size": kwargs["texture_size"],
                            "voxel_count": 4096,
                            "coverage_ratio": 0.5,
                            "raw_coverage_ratio": 0.5,
                            "sampled_texel_count": 128,
                            "missing_texel_count": 0,
                            "out_of_grid_texel_count": 0,
                        }
                    },
                }
            },
        )

    monkeypatch.setattr(pixal3d_inference, "load_spatialkit_exporter", lambda: (fake_spatialkit_exporter, None))

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output=tmp_path / "out" / "pixal3d.glb",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        texture_size=16,
        glb_target_faces=123,
        glb_diagnostics_path=tmp_path / "out" / "spatialkit-diagnostics.json",
        save_decoded=True,
    )

    assert result.ready
    assert result.trace.blocker is None
    assert result.trace.completed_stages[-2:] == ("mesh-export", "artifact:textured_glb")
    assert result.artifacts[-2:] == (tmp_path / "out" / "pixal3d.glb", tmp_path / "out" / "spatialkit-diagnostics.json")
    assert calls["decoded_dir"] == tmp_path / "out" / "decoded"
    assert calls["output_path"] == tmp_path / "out" / "pixal3d.glb"
    assert calls["diagnostics_path"] == tmp_path / "out" / "spatialkit-diagnostics.json"
    assert calls["texture_size"] == 16
    assert calls["target_faces"] == 123
    assert calls["grid_size"] == 1024
    assert result.trace.metadata["export_options"]["exporter"] == "spatialkit"
    assert result.trace.metadata["mesh_export"]["export_backend"] == "spatialkit"
    assert result.trace.metadata["mesh_export"]["spatialkit_diagnostics_path"] == str(calls["diagnostics_path"])
    assert result.trace.metadata["mesh_export"]["source_mesh_faces"] == 2
    assert result.trace.metadata["mesh_export"]["bake_backend"] == "metal-face-atlas-nearest"
    assert result.trace.metadata["mesh_export"]["uv_backend"] == "face-atlas"
    assert set(result.trace.metadata["timings_sec"]) >= {
        "shape-decoder",
        "shape-artifact-write",
        "texture-decoder",
        "texture-artifact-write",
        "mesh-export",
        "total",
    }
    assert result.trace.metadata["artifact_paths"][-1] == tmp_path / "out" / "spatialkit-diagnostics.json"


def test_pixal3d_pipeline_fails_before_inference_when_integrated_spatialkit_import_fails(tmp_path, monkeypatch):
    root = write_fake_pixal3d_decode_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1, shape_steps=1, texture_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    calls = _patch_pixal3d_export_fixtures(monkeypatch)
    monkeypatch.setattr(
        pixal3d_inference,
        "load_spatialkit_exporter",
        lambda: (None, "mlx_spatial.spatialkit import failed"),
    )

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output=tmp_path / "out" / "pixal3d.glb",
        manual_fov=0.2,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "export-backend-validation"
    assert result.trace.blocker.operation == "load integrated mlx_spatial.spatialkit exporter"
    assert result.trace.blocker.reason == "mlx_spatial.spatialkit import failed"
    assert result.trace.completed_stages == ("input-image",)
    assert result.artifacts == ()
    assert result.trace.metadata["export_options"]["exporter"] == "spatialkit"
    assert set(result.trace.metadata["timings_sec"]) == {"total"}
    assert calls == {}
    assert not (tmp_path / "out" / "pixal3d.glb").exists()


def test_pixal3d_pipeline_spatialkit_failure_preserves_decoded_artifacts(tmp_path, monkeypatch):
    root = write_fake_pixal3d_decode_root(tmp_path / "weights", proj_in_channels=3, sparse_steps=1, shape_steps=1, texture_steps=1)
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)
    _patch_pixal3d_export_fixtures(monkeypatch, export_failure=RuntimeError("fixture export failure"))

    result = Pixal3DInferencePipeline(root).generate(
        image,
        output=tmp_path / "out" / "pixal3d.glb",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        save_decoded=True,
    )

    assert not result.ready
    assert result.trace.blocker is not None
    assert result.trace.blocker.stage == "mesh-export"
    assert "fixture export failure" in result.trace.blocker.reason
    assert [path.name for path in result.artifacts][-2:] == ["shape_decoder_fields.npz", "texture_decoder_pbr.npz"]
    assert all(path.parent == tmp_path / "out" / "decoded" for path in result.artifacts[-2:])
    assert result.trace.completed_stages[-2:] == ("texture-decoder", "artifact:texture_decoder_pbr")


def test_pixal3d_stage_plan_uses_upstream_hr_token_guard():
    coords = mx.array([[0, index, index, index] for index in range(64)], dtype=mx.int32)

    plan = pixal3d_stage_plan("1536_cascade", max_num_tokens=4, hr_coordinates=coords)

    assert plan.actual_hr_resolution == 1024
    assert plan.actual_hr_grid_resolution == 64
    assert plan.hr_token_count is not None


@pytest.mark.integration
def test_pixal3d_pipeline_auto_uses_in_memory_above_64gb_with_zero_npz(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx_memory, "mlx_total_memory_bytes", lambda: 128 * 1024**3)
    root = write_fake_pixal3d_decode_root(
        tmp_path / "weights",
        proj_in_channels=3,
        sparse_steps=1,
        shape_steps=1,
        texture_steps=1,
    )
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)
    calls = _patch_pixal3d_export_fixtures(monkeypatch)

    output_dir = tmp_path / "out"
    result = Pixal3DInferencePipeline(root).generate(
        image,
        output=output_dir / "pixal3d.glb",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        texture_size=16,
        glb_target_faces=123,
    )

    assert result.ready
    assert result.trace.blocker is None
    assert isinstance(calls["decoded_source"], DecodedOVoxelHandoff)
    assert calls["decoded_source"].inputs is None
    assert calls["in_memory_shape_subdivision_shapes"] == ()
    assert "decoded_dir" not in calls
    assert list(output_dir.rglob("*.npz")) == []
    assert not (output_dir / "decoded").exists()
    assert result.artifacts == (output_dir / "pixal3d.glb", output_dir / "diagnostics.json")
    assert result.trace.metadata["export_options"]["decoded_storage_mode"] == "in_memory"
    assert result.trace.metadata["export_options"]["persist_decoded_artifacts"] is False
    assert "artifact:sparse_projection" not in result.trace.completed_stages
    assert "artifact:shape_decoder_fields" not in result.trace.completed_stages
    assert "artifact:texture_decoder_pbr" not in result.trace.completed_stages
    assert result.trace.completed_stages[-4:] == (
        "shape-decoder",
        "texture-decoder",
        "mesh-export",
        "artifact:textured_glb",
    )
    assert tuple(result.trace.metadata["memory_checkpoints"]) == (
        "after_sparse_structure",
        "after_shape_slat_lr",
        "after_shape_hr_coordinates",
        "after_shape_slat_hr",
        "after_texture_slat",
        "after_shape_decoder",
        "after_texture_decoder",
        "before_spatialkit_glb_export",
        "after_glb_export",
    )


@pytest.mark.integration
def test_pixal3d_pipeline_auto_stays_in_memory_at_or_below_64gb_with_zero_npz(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx_memory, "mlx_total_memory_bytes", lambda: 64 * 1024**3)
    root = write_fake_pixal3d_decode_root(
        tmp_path / "weights",
        proj_in_channels=3,
        sparse_steps=1,
        shape_steps=1,
        texture_steps=1,
    )
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)
    calls = _patch_pixal3d_export_fixtures(monkeypatch)

    output_dir = tmp_path / "out"
    result = Pixal3DInferencePipeline(root).generate(
        image,
        output=output_dir / "pixal3d.glb",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        texture_size=16,
        glb_target_faces=123,
    )

    assert result.ready
    assert isinstance(calls["decoded_source"], DecodedOVoxelHandoff)
    assert calls["decoded_source"].inputs is None
    assert calls["in_memory_shape_subdivision_shapes"] == ()
    assert "decoded_dir" not in calls
    assert list(output_dir.rglob("*.npz")) == []
    assert not (output_dir / "decoded").exists()
    assert result.trace.metadata["export_options"]["decoded_storage_mode"] == "in_memory"
    assert result.trace.metadata["export_options"]["persist_decoded_artifacts"] is False
    assert result.trace.metadata["export_options"]["persist_intermediate_artifacts"] is False


@pytest.mark.integration
def test_pixal3d_pipeline_in_memory_export_and_bundle_errors_return_structured_blockers(tmp_path, monkeypatch):
    root = write_fake_pixal3d_decode_root(
        tmp_path / "weights",
        proj_in_channels=3,
        sparse_steps=1,
        shape_steps=1,
        texture_steps=1,
    )
    image = tmp_path / "image.png"
    _write_pixal3d_test_rgba(image)
    patch_grid = 32
    token_count = 1 + PIXAL3D_DEFAULT_NUM_REGISTER_TOKENS + patch_grid * patch_grid
    hidden_states = mx.zeros((1, token_count, 3), dtype=mx.float32)
    naf = mx.zeros((1, patch_grid, patch_grid, 3), dtype=mx.float32)

    _patch_pixal3d_export_fixtures(monkeypatch, export_failure=TypeError("in-memory export type failure"))
    export_fail = Pixal3DInferencePipeline(root).generate(
        image,
        output=tmp_path / "out_export_fail" / "pixal3d.glb",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        save_decoded=False,
    )
    assert not export_fail.ready
    assert export_fail.trace.blocker is not None
    assert export_fail.trace.blocker.stage == "mesh-export"
    assert export_fail.trace.blocker.metadata["decoded_storage_mode"] == "in_memory"
    assert export_fail.trace.blocker.metadata["shape_decoder_artifact_path"] is None
    assert export_fail.artifacts == ()
    assert list((tmp_path / "out_export_fail").rglob("*.npz")) == []

    monkeypatch.setattr(
        pixal3d_inference,
        "build_in_memory_decoded_ovoxel",
        lambda **_kwargs: (_ for _ in ()).throw(TypeError("bundle type error")),
    )
    bundle_fail = Pixal3DInferencePipeline(root).generate(
        image,
        output=tmp_path / "out_bundle_fail" / "pixal3d.glb",
        manual_fov=0.2,
        projection_hidden_states=hidden_states,
        projection_hidden_states_1024=_pixal3d_hidden_states(patch_grid=64, channels=3),
        shape_lr_naf_feature_map=naf,
        shape_hr_naf_feature_map=naf,
        texture_naf_feature_map=naf,
        save_decoded=False,
    )
    assert not bundle_fail.ready
    assert bundle_fail.trace.blocker is not None
    assert bundle_fail.trace.blocker.stage == "mesh-export"
    assert "bundle type error" in bundle_fail.trace.blocker.reason
    assert "after_texture_decoder" in bundle_fail.trace.metadata["memory_checkpoints"]


def _patch_pixal3d_export_fixtures(monkeypatch, *, export_failure: Exception | None = None):
    calls = {}
    def fake_spatialkit_exporter(decoded_dir, output_path, **kwargs):
        if export_failure is not None:
            raise export_failure
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"glb")
        diagnostics_path = (
            Path(kwargs["diagnostics_path"])
            if kwargs.get("diagnostics_path") is not None
            else path.with_name("diagnostics.json")
        )
        diagnostics_path.write_text("{}", encoding="utf-8")
        calls["decoded_source"] = decoded_dir
        if isinstance(decoded_dir, DecodedOVoxelHandoff) and decoded_dir.inputs is not None:
            calls["in_memory_shape_subdivision_shapes"] = decoded_dir.inputs.shape_metadata.get("subdivision_shapes")
        if not isinstance(decoded_dir, (DecodedOVoxelInputs, DecodedOVoxelHandoff)):
            calls["decoded_dir"] = Path(decoded_dir)
        calls["output_path"] = path
        calls.update(kwargs)
        return SimpleNamespace(
            glb=SimpleNamespace(
                path=path,
                format="glb",
                bytes_written=3,
                metadata={"stage": "textured_glb", "mesh_name": "Pixal3D_TexturedMesh"},
            ),
            diagnostics_path=diagnostics_path,
            diagnostics={
                "stages": {
                    "extract_mesh": {"source_vertices": 4, "source_faces": 2},
                    "simplify_mesh": {"stats": {"final_faces": 2}},
                    "uv": {"stats": {"backend": "xatlas-equivalent-native"}},
                    "texture_bake": {
                        "stats": {
                            "backend": "metal-face-atlas-nearest",
                            "texture_size": kwargs["texture_size"],
                            "voxel_count": 4096,
                            "coverage_ratio": 0.5,
                            "raw_coverage_ratio": 0.5,
                            "sampled_texel_count": 128,
                            "missing_texel_count": 0,
                            "out_of_grid_texel_count": 0,
                        }
                    },
                }
            },
        )

    monkeypatch.setattr(pixal3d_inference, "load_spatialkit_exporter", lambda: (fake_spatialkit_exporter, None))
    return calls
