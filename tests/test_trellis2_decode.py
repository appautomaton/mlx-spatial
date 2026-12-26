import json

import mlx.core as mx
import numpy as np
import pytest
from tests.safetensors_test_utils import save_file

from mlx_spatial.trellis2_decode import (
    STRUCTURED_LATENT_DECODER_TENSOR_NAMES,
    FlexiDualGridVaeEncoder,
    StructuredLatentDecoderConfig,
    StructuredLatentEncoderConfig,
    probe_decode_latents_boundary,
    probe_structured_latent_decoder_boundary,
    read_structured_latent_encoder_config,
    read_structured_latent_decoder_config,
    run_flexi_dual_grid_vae_encoder,
    run_shape_decoder_to_fields,
    run_texture_decoder_to_representation,
    run_shape_decoder_upsample_coordinates,
)


def _small_decoder_config(*, name="SparseUnetVaeDecoder", out_channels=6, pred_subdiv=False):
    return StructuredLatentDecoderConfig(
        name=name,
        latent_channels=32,
        model_channels=(16, 8),
        num_blocks=(1, 0),
        block_type=("SparseConvNeXtBlock3d", "SparseConvNeXtBlock3d"),
        up_block_type=("SparseResBlockC2S3d",),
        use_fp16=False,
        out_channels=out_channels,
        resolution=256 if name == "FlexiDualGridVaeDecoder" else None,
        pred_subdiv=pred_subdiv,
    )


def _small_encoder_config(*, name="FlexiDualGridVaeEncoder"):
    return StructuredLatentEncoderConfig(
        name=name,
        in_channels=6,
        latent_channels=3,
        model_channels=(6,),
        num_blocks=(0,),
        block_type=("SparseConvNeXtBlock3d",),
        down_block_type=(),
        use_fp16=False,
    )


def _write_decoder_config(path, *, name="SparseUnetVaeDecoder", out_channels=6, pred_subdiv=False):
    args = {
        "model_channels": [16, 8],
        "latent_channels": 32,
        "num_blocks": [1, 0],
        "block_type": ["SparseConvNeXtBlock3d", "SparseConvNeXtBlock3d"],
        "up_block_type": ["SparseResBlockC2S3d"],
        "block_args": [{}, {}],
        "use_fp16": False,
    }
    if name == "FlexiDualGridVaeDecoder":
        args["resolution"] = 256
    else:
        args["out_channels"] = out_channels
        args["pred_subdiv"] = pred_subdiv
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "args": args}))


def _write_encoder_config(path, *, name="FlexiDualGridVaeEncoder"):
    args = {
        "model_channels": [6],
        "latent_channels": 3,
        "num_blocks": [0],
        "block_type": ["SparseConvNeXtBlock3d"],
        "down_block_type": [],
        "block_args": [{}],
        "use_fp16": False,
    }
    if name != "FlexiDualGridVaeEncoder":
        args["in_channels"] = 6
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "args": args}))


def _write_decoder_checkpoint(path, config=None, *, omit=(), bad_from_latent_shape=False):
    config = config or _small_decoder_config()
    tensors = {
        "from_latent.weight": mx.ones(
            (config.model_channels[0], config.latent_channels)
            if not bad_from_latent_shape
            else (config.model_channels[0] + 1, config.latent_channels),
            dtype=mx.float32,
        ),
        "from_latent.bias": mx.zeros((config.model_channels[0],), dtype=mx.float32),
        "output_layer.weight": mx.zeros((config.out_channels, config.model_channels[-1]), dtype=mx.float32),
        "output_layer.bias": mx.zeros((config.out_channels,), dtype=mx.float32),
        "blocks.0.0.conv.weight": mx.zeros((config.model_channels[0], 3, 3, 3, config.model_channels[0]), dtype=mx.float32),
        "blocks.0.0.conv.bias": mx.zeros((config.model_channels[0],), dtype=mx.float32),
        "blocks.0.0.norm.weight": mx.ones((config.model_channels[0],), dtype=mx.float32),
        "blocks.0.0.norm.bias": mx.zeros((config.model_channels[0],), dtype=mx.float32),
        "blocks.0.0.mlp.0.weight": mx.zeros((config.model_channels[0] * 4, config.model_channels[0]), dtype=mx.float32),
        "blocks.0.0.mlp.0.bias": mx.zeros((config.model_channels[0] * 4,), dtype=mx.float32),
        "blocks.0.0.mlp.2.weight": mx.zeros((config.model_channels[0], config.model_channels[0] * 4), dtype=mx.float32),
        "blocks.0.0.mlp.2.bias": mx.zeros((config.model_channels[0],), dtype=mx.float32),
        "blocks.0.1.norm1.weight": mx.ones((config.model_channels[0],), dtype=mx.float32),
        "blocks.0.1.norm1.bias": mx.zeros((config.model_channels[0],), dtype=mx.float32),
        "blocks.0.1.conv1.weight": mx.zeros(
            (config.model_channels[1] * 8, 3, 3, 3, config.model_channels[0]),
            dtype=mx.float32,
        ),
        "blocks.0.1.conv1.bias": mx.zeros((config.model_channels[1] * 8,), dtype=mx.float32),
        "blocks.0.1.conv2.weight": mx.zeros(
            (config.model_channels[1], 3, 3, 3, config.model_channels[1]),
            dtype=mx.float32,
        ),
        "blocks.0.1.conv2.bias": mx.zeros((config.model_channels[1],), dtype=mx.float32),
    }
    if config.pred_subdiv:
        tensors["blocks.0.1.to_subdiv.weight"] = mx.zeros((8, config.model_channels[0]), dtype=mx.float32)
        tensors["blocks.0.1.to_subdiv.bias"] = mx.ones((8,), dtype=mx.float32)
    for name in omit:
        tensors.pop(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path)


def _write_encoder_checkpoint(path, config=None):
    config = config or _small_encoder_config()
    to_latent_weight = np.zeros((2 * config.latent_channels, config.model_channels[-1]), dtype=np.float32)
    to_latent_weight[: config.latent_channels, : config.latent_channels] = np.eye(config.latent_channels, dtype=np.float32)
    tensors = {
        "input_layer.weight": mx.eye(config.model_channels[0], dtype=mx.float32),
        "input_layer.bias": mx.zeros((config.model_channels[0],), dtype=mx.float32),
        "to_latent.weight": mx.array(to_latent_weight),
        "to_latent.bias": mx.zeros((2 * config.latent_channels,), dtype=mx.float32),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path)


def test_read_structured_latent_decoder_config_maps_shape_decoder_fields(tmp_path):
    path = tmp_path / "shape.json"
    _write_decoder_config(path, name="FlexiDualGridVaeDecoder")

    config = read_structured_latent_decoder_config(tmp_path, "shape.json")

    assert config.name == "FlexiDualGridVaeDecoder"
    assert config.resolution == 256
    assert config.out_channels == 7
    assert config.latent_channels == 32
    assert config.model_channels == (16, 8)
    assert config.up_block_type == ("SparseResBlockC2S3d",)
    assert config.pred_subdiv is True


def test_read_structured_latent_decoder_config_maps_texture_decoder_fields(tmp_path):
    path = tmp_path / "tex.json"
    _write_decoder_config(path, name="SparseUnetVaeDecoder", out_channels=6, pred_subdiv=False)

    config = read_structured_latent_decoder_config(tmp_path, "tex.json")

    assert config.name == "SparseUnetVaeDecoder"
    assert config.out_channels == 6
    assert config.pred_subdiv is False
    assert config.resolution is None


def test_read_structured_latent_encoder_config_maps_flexidualgrid_fields(tmp_path):
    path = tmp_path / "shape-encoder.json"
    _write_encoder_config(path)

    config = read_structured_latent_encoder_config(tmp_path, "shape-encoder.json")

    assert config.name == "FlexiDualGridVaeEncoder"
    assert config.in_channels == 6
    assert config.latent_channels == 3
    assert config.model_channels == (6,)
    assert config.down_block_type == ()


def test_flexidualgrid_vae_encoder_projects_vertices_and_intersections(tmp_path):
    config = _small_encoder_config()
    checkpoint = tmp_path / "shape-encoder.safetensors"
    _write_encoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 1, 1]], dtype=mx.int32)
    vertices = mx.array([[0.5, 0.75, 0.25], [1.0, 0.5, 0.0]], dtype=mx.float32)
    intersected = mx.array([[True, False, True], [False, True, False]])

    result = run_flexi_dual_grid_vae_encoder(checkpoint, config, coords, vertices, intersected)

    input_features = np.concatenate(
        (
            np.array(vertices, dtype=np.float32) - 0.5,
            np.array(intersected, dtype=np.float32) - 0.5,
        ),
        axis=1,
    )
    normalized = _reference_layer_norm(input_features)
    assert tuple(result.coordinates.shape) == (2, 4)
    assert np.allclose(np.array(result.features), normalized[:, :3], atol=5e-4)
    assert np.allclose(np.array(result.logvar), 0.0)
    assert result.probe.input_feature_shape == (2, 6)
    assert result.probe.latent_feature_shape == (2, 3)

    wrapped = FlexiDualGridVaeEncoder(checkpoint, config)(coords, vertices, intersected)
    assert np.allclose(np.array(wrapped.features), np.array(result.features))


def test_structured_latent_decoder_probe_runs_from_latent_projection(tmp_path):
    config = _small_decoder_config()
    checkpoint = tmp_path / "decoder.safetensors"
    _write_decoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3]], dtype=mx.int32)
    feats = mx.zeros((2, 32), dtype=mx.float32)

    probe = probe_structured_latent_decoder_boundary(checkpoint, config, coords, feats, latent_name="shape_slat")

    assert probe.coordinate_shape == (2, 4)
    assert probe.feature_shape == (2, 32)
    assert probe.input_projection_shape == (2, 16)
    assert probe.convnext0_output_shape == (2, 16)
    assert probe.level0_completed_blocks == 1
    assert probe.level0_output_shape == (2, 16)
    assert probe.first_upblock_output_shape is None
    assert set(STRUCTURED_LATENT_DECODER_TENSOR_NAMES).issubset(set(probe.loaded_tensor_names))
    assert set(STRUCTURED_LATENT_DECODER_TENSOR_NAMES).issubset(set(probe.inspected_tensor_names))


def test_structured_latent_decoder_probe_runs_first_shape_c2s_upblock(tmp_path):
    config = _small_decoder_config(name="FlexiDualGridVaeDecoder", out_channels=7, pred_subdiv=True)
    checkpoint = tmp_path / "decoder.safetensors"
    _write_decoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3]], dtype=mx.int32)
    feats = mx.zeros((2, 32), dtype=mx.float32)

    probe = probe_structured_latent_decoder_boundary(checkpoint, config, coords, feats, latent_name="shape_slat")

    assert probe.input_projection_shape == (2, 16)
    assert probe.level0_output_shape == (2, 16)
    assert probe.first_upblock_coordinate_shape == (16, 4)
    assert probe.first_upblock_output_shape == (16, 8)
    assert probe.first_upblock_subdivision_shape == (2, 8)
    assert probe.completed_levels == 2
    assert probe.subdivision_shapes == ((2, 8),)
    assert probe.decoder_output_coordinate_shape == (16, 4)
    assert probe.decoder_output_shape == (16, 7)
    assert probe.reference_stop is None
    assert "blocks.0.1.to_subdiv.weight" in probe.loaded_tensor_names


def test_run_shape_decoder_to_fields_returns_full_7_channel_output(tmp_path):
    config = _small_decoder_config(name="FlexiDualGridVaeDecoder", out_channels=7, pred_subdiv=True)
    checkpoint = tmp_path / "decoder.safetensors"
    _write_decoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3]], dtype=mx.int32)
    feats = mx.zeros((2, 32), dtype=mx.float32)

    result = run_shape_decoder_to_fields(checkpoint, config, coords, feats)

    assert result.coordinates.shape == (16, 4)
    assert result.fields.shape == (16, 7)
    assert result.probe.completed_levels == 2
    assert result.probe.subdivision_shapes == ((2, 8),)


def test_run_texture_decoder_to_representation_requires_shape_guides(tmp_path):
    config = _small_decoder_config(name="SparseUnetVaeDecoder", out_channels=6, pred_subdiv=False)
    checkpoint = tmp_path / "tex.safetensors"
    _write_decoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3]], dtype=mx.int32)
    feats = mx.zeros((2, 32), dtype=mx.float32)

    with pytest.raises(ValueError, match="guide_subdivisions"):
        run_texture_decoder_to_representation(checkpoint, config, coords, feats, guide_subdivisions=())


def test_run_texture_decoder_to_representation_reports_mismatched_shape_guides(tmp_path):
    config = _small_decoder_config(name="SparseUnetVaeDecoder", out_channels=6, pred_subdiv=False)
    checkpoint = tmp_path / "tex.safetensors"
    _write_decoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 4]], dtype=mx.int32)
    feats = mx.zeros((3, 32), dtype=mx.float32)
    guides = (mx.ones((2, 8), dtype=mx.bool_),)

    with pytest.raises(ValueError, match=r"guide_subdivisions\[0\] must have shape \(3, 8\).*got \(2, 8\)"):
        run_texture_decoder_to_representation(checkpoint, config, coords, feats, guide_subdivisions=guides)


def test_run_texture_decoder_to_representation_uses_shape_guides(tmp_path):
    config = _small_decoder_config(name="SparseUnetVaeDecoder", out_channels=6, pred_subdiv=False)
    checkpoint = tmp_path / "tex.safetensors"
    _write_decoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3]], dtype=mx.int32)
    feats = mx.zeros((2, 32), dtype=mx.float32)
    guides = (mx.ones((2, 8), dtype=mx.bool_),)
    shape_decoder_coordinates = mx.array([[0, 0, 0, 0], [0, 1, 1, 1], [0, 2, 2, 2]], dtype=mx.int32)

    result = run_texture_decoder_to_representation(
        checkpoint,
        config,
        coords,
        feats,
        guide_subdivisions=guides,
        decode_resolution=512,
        shape_decoder_coordinates=shape_decoder_coordinates,
    )

    assert result.coordinates.shape == (16, 4)
    assert result.attributes.shape == (16, 6)
    assert mx.allclose(result.attributes, mx.full((16, 6), 0.5, dtype=mx.float32))
    assert result.probe.completed_levels == 2
    assert result.probe.decoder_output_coordinate_shape == (16, 4)
    assert result.probe.decoder_output_shape == (16, 6)
    assert result.probe.subdivision_shapes == ()
    assert result.guide_subdivision_shapes == ((2, 8),)
    assert result.spatial_shape == (4, 6, 8)
    assert result.batch_size == 1
    assert result.decode_resolution == 512
    assert result.voxel_size == 1 / 512
    assert result.shape_decoder_coordinate_shape == (3, 4)


def test_run_texture_decoder_to_representation_thresholds_shape_guide_logits(tmp_path):
    config = _small_decoder_config(name="SparseUnetVaeDecoder", out_channels=6, pred_subdiv=False)
    checkpoint = tmp_path / "tex.safetensors"
    _write_decoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0]], dtype=mx.int32)
    feats = mx.zeros((1, 32), dtype=mx.float32)
    guides = (mx.array([[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=mx.float32),)

    result = run_texture_decoder_to_representation(checkpoint, config, coords, feats, guide_subdivisions=guides)

    assert result.coordinates.tolist() == [[0, 0, 0, 0]]
    assert result.attributes.shape == (1, 6)
    assert result.guide_subdivision_shapes == ((1, 8),)


def test_run_shape_decoder_to_fields_allows_final_zero_block_above_conv_limit(tmp_path):
    config = StructuredLatentDecoderConfig(
        name="FlexiDualGridVaeDecoder",
        latent_channels=32,
        model_channels=(8,),
        num_blocks=(0,),
        block_type=("SparseConvNeXtBlock3d",),
        up_block_type=(),
        use_fp16=False,
        out_channels=7,
        resolution=256,
        pred_subdiv=True,
    )
    checkpoint = tmp_path / "decoder.safetensors"
    save_file(
        {
            "from_latent.weight": mx.ones((8, 32), dtype=mx.float32),
            "from_latent.bias": mx.zeros((8,), dtype=mx.float32),
            "output_layer.weight": mx.zeros((7, 8), dtype=mx.float32),
            "output_layer.bias": mx.zeros((7,), dtype=mx.float32),
        },
        checkpoint,
    )
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 4]], dtype=mx.int32)
    feats = mx.zeros((3, 32), dtype=mx.float32)

    result = run_shape_decoder_to_fields(checkpoint, config, coords, feats, decoder_token_limit=2)

    assert result.coordinates.shape == (3, 4)
    assert result.fields.shape == (3, 7)
    assert result.probe.completed_levels == 1


def test_run_shape_decoder_upsample_coordinates_returns_cascade_coords(tmp_path):
    config = _small_decoder_config(name="FlexiDualGridVaeDecoder", out_channels=7, pred_subdiv=True)
    checkpoint = tmp_path / "decoder.safetensors"
    _write_decoder_checkpoint(checkpoint, config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3]], dtype=mx.int32)
    feats = mx.zeros((2, 32), dtype=mx.float32)

    result = run_shape_decoder_upsample_coordinates(checkpoint, config, coords, feats, upsample_times=1, decoder_token_limit=2)

    assert result.input_coordinate_shape == (2, 4)
    assert result.output_coordinate_shape == (16, 4)
    assert result.completed_upsamples == 1
    assert result.subdivisions[0].shape == (2, 8)


def test_structured_latent_decoder_probe_reports_bad_latent_layout(tmp_path):
    config = _small_decoder_config()
    checkpoint = tmp_path / "decoder.safetensors"
    _write_decoder_checkpoint(checkpoint, config)

    with pytest.raises(ValueError, match="feature width mismatch"):
        probe_structured_latent_decoder_boundary(
            checkpoint,
            config,
            mx.array([[0, 0, 0, 0]], dtype=mx.int32),
            mx.zeros((1, 16), dtype=mx.float32),
            latent_name="shape_slat",
        )


def test_structured_latent_decoder_probe_reports_missing_tensor(tmp_path):
    config = _small_decoder_config()
    checkpoint = tmp_path / "decoder.safetensors"
    _write_decoder_checkpoint(checkpoint, config, omit=("output_layer.weight",))
    coords = mx.array([[0, 0, 0, 0]], dtype=mx.int32)
    feats = mx.zeros((1, 32), dtype=mx.float32)

    with pytest.raises(ValueError, match="output_layer.weight"):
        probe_structured_latent_decoder_boundary(checkpoint, config, coords, feats, latent_name="shape_slat")


def test_decode_latents_probe_validates_both_decoders_and_blocks_at_shape_stack(tmp_path):
    shape_config = _small_decoder_config(name="FlexiDualGridVaeDecoder", out_channels=7, pred_subdiv=True)
    texture_config = _small_decoder_config(name="SparseUnetVaeDecoder", out_channels=6, pred_subdiv=False)
    shape_checkpoint = tmp_path / "shape.safetensors"
    texture_checkpoint = tmp_path / "tex.safetensors"
    _write_decoder_checkpoint(shape_checkpoint, shape_config)
    _write_decoder_checkpoint(texture_checkpoint, texture_config)
    coords = mx.array([[0, 0, 0, 0], [0, 1, 2, 3]], dtype=mx.int32)
    feats = mx.zeros((2, 32), dtype=mx.float32)

    probe = probe_decode_latents_boundary(
        shape_checkpoint,
        shape_config,
        texture_checkpoint,
        texture_config,
        shape_slat_coordinates=coords,
        shape_slat_features=feats,
        texture_slat_coordinates=coords,
        texture_slat_features=feats,
        resolution=1024,
    )

    assert probe.resolution == 1024
    assert probe.shape_probe.input_projection_shape == (2, 16)
    assert probe.shape_probe.convnext0_output_shape == (2, 16)
    assert probe.shape_probe.first_upblock_output_shape == (16, 8)
    assert probe.texture_probe.input_projection_shape == (2, 16)
    assert probe.texture_probe.convnext0_output_shape == (2, 16)
    assert probe.texture_probe.first_upblock_output_shape == (16, 8)
    assert probe.texture_probe.subdivision_shapes == ()
    assert probe.texture_probe.decoder_output_shape == (16, 6)
    assert probe.blocker_operation == "MLX shape latent decoder SparseConvNeXt/FlexiDualGrid forward"
    assert "first C2S up-block produced" in probe.blocker_detail
    assert "large-token sparse ConvNeXt/up-block decoder execution" in probe.blocker_detail


def _reference_layer_norm(values, eps=1e-5):
    centered = values - values.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + eps)


def test_spatial_to_channel_and_channel_to_spatial_vectorized_parity():
    from mlx_spatial.trellis2_decode import _channel_to_spatial, _spatial_to_channel

    coords_list = [
        [1, 3, 2, 1],
        [0, 3, 2, 1],
        [0, 2, 2, 0],
        [0, 0, 1, 0],
        [0, 1, 1, 1],
        [1, 2, 3, 0],
    ]
    rng = np.random.default_rng(17)
    feats_np = rng.standard_normal((len(coords_list), 8)).astype(np.float32)
    coords = mx.array(coords_list, dtype=mx.int32)
    feats = mx.array(feats_np, dtype=mx.float32)

    down_coords, down_feats = _spatial_to_channel(coords, feats)

    # Exact reference matching legacy Python dict/set implementation
    parent_keys = sorted({(b, z // 2, y // 2, x // 2) for b, z, y, x in coords_list})
    parent_index = {key: idx for idx, key in enumerate(parent_keys)}
    expected_s2c = np.zeros((len(parent_keys), feats_np.shape[1] * 8), dtype=np.float32)
    for row_index, (b, z, y, x) in enumerate(coords_list):
        child = (z % 2) + 2 * (y % 2) + 4 * (x % 2)
        start = child * feats_np.shape[1]
        expected_s2c[parent_index[(b, z // 2, y // 2, x // 2)], start : start + feats_np.shape[1]] = feats_np[row_index]

    assert np.array_equal(np.asarray(down_coords), np.asarray(parent_keys, dtype=np.int32))
    np.testing.assert_allclose(np.asarray(down_feats), expected_s2c, atol=0.0, rtol=0.0)

    subdiv_np = np.array(
        [
            [True, False, True, False, False, False, False, True],
            [False, True, False, True, True, False, False, False],
            [False, False, False, False, False, True, True, False],
        ],
        dtype=np.bool_,
    )
    c2s_coords_in = np.array([[0, 0, 1, 2], [0, 3, 0, 1], [1, 1, 1, 0]], dtype=np.int32)
    c2s_feats_in = rng.standard_normal((3, 16)).astype(np.float32)
    up_coords, up_feats = _channel_to_spatial(
        mx.array(c2s_coords_in, dtype=mx.int32),
        mx.array(c2s_feats_in, dtype=mx.float32),
        mx.array(subdiv_np),
    )

    expected_coords = []
    expected_feats = []
    for src_idx in range(c2s_coords_in.shape[0]):
        b, z, y, x = (int(v) for v in c2s_coords_in[src_idx])
        for child_idx in range(8):
            if subdiv_np[src_idx, child_idx]:
                expected_coords.append(
                    [b, z * 2 + (child_idx % 2), y * 2 + ((child_idx // 2) % 2), x * 2 + ((child_idx // 4) % 2)]
                )
                expected_feats.append(c2s_feats_in[src_idx, child_idx * 2 : (child_idx + 1) * 2])

    assert np.array_equal(np.asarray(up_coords), np.asarray(expected_coords, dtype=np.int32))
    np.testing.assert_allclose(np.asarray(up_feats), np.asarray(expected_feats, dtype=np.float32), atol=0.0, rtol=0.0)


def test_decoder_reuses_cached_sparse_conv_map_within_each_level(tmp_path, monkeypatch):
    import mlx_spatial.trellis2_decode as decode_mod

    config = StructuredLatentDecoderConfig(
        name="FlexiDualGridVaeDecoder",
        latent_channels=4,
        model_channels=(8, 8),
        num_blocks=(2, 2),
        block_type=("SparseConvNeXtBlock3d", "SparseConvNeXtBlock3d"),
        up_block_type=("SparseResBlockC2S3d",),
        use_fp16=False,
        out_channels=7,
        resolution=64,
        pred_subdiv=True,
    )
    tensors = {
        "from_latent.weight": mx.ones((8, 4), dtype=mx.float32) * 0.25,
        "from_latent.bias": mx.zeros((8,), dtype=mx.float32),
        "output_layer.weight": mx.ones((7, 8), dtype=mx.float32) * 0.1,
        "output_layer.bias": mx.zeros((7,), dtype=mx.float32),
    }
    for level_index, block_count in enumerate(config.num_blocks):
        channels = config.model_channels[level_index]
        for block_index in range(block_count):
            prefix = f"blocks.{level_index}.{block_index}"
            tensors.update(
                {
                    f"{prefix}.conv.weight": mx.ones((channels, 3, 3, 3, channels), dtype=mx.float32) * 0.01,
                    f"{prefix}.conv.bias": mx.zeros((channels,), dtype=mx.float32),
                    f"{prefix}.norm.weight": mx.ones((channels,), dtype=mx.float32),
                    f"{prefix}.norm.bias": mx.zeros((channels,), dtype=mx.float32),
                    f"{prefix}.mlp.0.weight": mx.zeros((channels * 4, channels), dtype=mx.float32),
                    f"{prefix}.mlp.0.bias": mx.zeros((channels * 4,), dtype=mx.float32),
                    f"{prefix}.mlp.2.weight": mx.zeros((channels, channels * 4), dtype=mx.float32),
                    f"{prefix}.mlp.2.bias": mx.zeros((channels,), dtype=mx.float32),
                }
            )
    tensors.update(
        {
            "blocks.0.2.norm1.weight": mx.ones((8,), dtype=mx.float32),
            "blocks.0.2.norm1.bias": mx.zeros((8,), dtype=mx.float32),
            "blocks.0.2.conv1.weight": mx.ones((64, 3, 3, 3, 8), dtype=mx.float32) * 0.01,
            "blocks.0.2.conv1.bias": mx.zeros((64,), dtype=mx.float32),
            "blocks.0.2.conv2.weight": mx.ones((8, 3, 3, 3, 8), dtype=mx.float32) * 0.01,
            "blocks.0.2.conv2.bias": mx.zeros((8,), dtype=mx.float32),
            "blocks.0.2.to_subdiv.weight": mx.zeros((8, 8), dtype=mx.float32),
            "blocks.0.2.to_subdiv.bias": mx.array([1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=mx.float32),
        }
    )
    checkpoint = tmp_path / "cached_decoder.safetensors"
    save_file(tensors, checkpoint)

    calls = 0
    original = decode_mod.sparse_conv_map_vectorized

    def counting_map(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(decode_mod, "sparse_conv_map_vectorized", counting_map)

    coords = mx.array([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=mx.int32)
    feats = mx.ones((2, 4), dtype=mx.float32)
    result = run_shape_decoder_to_fields(checkpoint, config, coords, feats)

    assert result.coordinates.shape == (4, 4)
    assert result.fields.shape == (4, 7)
    # 6 sparse convs across 2 levels (level 0: 2 ConvNeXt + C2S conv1; level 1: C2S conv2 + 2 ConvNeXt)
    # must compute the neighbor map only once per level.
    assert calls == 2


def test_run_shape_decoder_to_fields_guards_runaway_final_zero_block_level(tmp_path):
    config = StructuredLatentDecoderConfig(
        name="FlexiDualGridVaeDecoder",
        latent_channels=32,
        model_channels=(8,),
        num_blocks=(0,),
        block_type=("SparseConvNeXtBlock3d",),
        up_block_type=(),
        use_fp16=False,
        out_channels=7,
        resolution=256,
        pred_subdiv=True,
    )
    checkpoint = tmp_path / "decoder.safetensors"
    save_file(
        {
            "from_latent.weight": mx.ones((8, 32), dtype=mx.float32),
            "from_latent.bias": mx.zeros((8,), dtype=mx.float32),
            "output_layer.weight": mx.zeros((7, 8), dtype=mx.float32),
            "output_layer.bias": mx.zeros((7,), dtype=mx.float32),
        },
        checkpoint,
    )
    coords = mx.array([[0, index, 0, 0] for index in range(17)], dtype=mx.int32)
    feats = mx.zeros((17, 32), dtype=mx.float32)

    with pytest.raises(ValueError, match="above limit 16"):
        run_shape_decoder_to_fields(checkpoint, config, coords, feats, decoder_token_limit=2)
