import json

import mlx.core as mx
import numpy as np
import pytest

from mlx_spatial.ovoxel_artifacts import (
    build_in_memory_decoded_ovoxel,
    write_decoded_ovoxel_shape_npz,
    write_decoded_ovoxel_texture_npz,
)


def test_write_decoded_ovoxel_shape_npz_records_contract_and_metadata(tmp_path):
    artifact = write_decoded_ovoxel_shape_npz(
        tmp_path / "shape_decoder_fields.npz",
        mx.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=mx.int32),
        mx.ones((2, 7), dtype=mx.float32),
        subdivisions=(mx.zeros((2, 8), dtype=mx.float32),),
        metadata={"model_family": "pixal3d"},
    )

    assert artifact.coordinates_shape == (2, 4)
    assert artifact.fields_shape == (2, 7)
    assert artifact.subdivision_shapes == ((2, 8),)
    with np.load(artifact.path) as payload:
        assert payload["coordinates"].tolist() == [[0, 0, 1, 1], [0, 1, 0, 1]]
        assert payload["fields"].shape == (2, 7)
        assert payload["subdivision_0"].shape == (2, 8)
        metadata = json.loads(payload["metadata_json"].item())
    assert metadata["stage"] == "shape_decoder_fields"
    assert metadata["coordinate_order"] == "batch,z,y,x"
    assert metadata["model_family"] == "pixal3d"


def test_write_decoded_ovoxel_shape_npz_requires_flexidualgrid_width(tmp_path):
    with pytest.raises(ValueError, match=r"shape \(n, 7\)"):
        write_decoded_ovoxel_shape_npz(
            tmp_path / "shape_decoder_fields.npz",
            mx.zeros((2, 4), dtype=mx.int32),
            mx.zeros((2, 6), dtype=mx.float32),
        )


def test_write_decoded_ovoxel_texture_npz_records_pbr_contract(tmp_path):
    artifact = write_decoded_ovoxel_texture_npz(
        tmp_path / "texture_decoder_pbr.npz",
        mx.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=mx.int32),
        mx.ones((2, 6), dtype=mx.float32),
        spatial_shape=(2, 2, 2),
        batch_size=1,
        decode_resolution=1024,
        voxel_size=1.0 / 1024.0,
        metadata={"model_family": "trellis2"},
    )

    assert artifact.coordinates_shape == (2, 4)
    assert artifact.attributes_shape == (2, 6)
    assert artifact.spatial_shape == (2, 2, 2)
    assert artifact.batch_size == 1
    assert artifact.decode_resolution == 1024
    with np.load(artifact.path) as payload:
        assert payload["attributes"].shape == (2, 6)
        assert payload["spatial_shape"].tolist() == [2, 2, 2]
        metadata = json.loads(payload["metadata_json"].item())
    assert metadata["stage"] == "texture_decoder_pbr"
    assert metadata["attribute_channels"] == [
        "base_color_r",
        "base_color_g",
        "base_color_b",
        "metallic",
        "roughness",
        "alpha",
    ]
    assert metadata["model_family"] == "trellis2"


def test_build_in_memory_decoded_ovoxel_matches_contract_without_disk_writes(tmp_path):
    decoded = build_in_memory_decoded_ovoxel(
        shape_coordinates=mx.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=mx.int32),
        shape_fields=mx.ones((2, 7), dtype=mx.float32),
        texture_coordinates=mx.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=mx.int32),
        texture_attributes=mx.full((2, 6), 0.5, dtype=mx.float32),
        texture_spatial_shape=(2, 2, 2),
        texture_batch_size=1,
        texture_decode_resolution=512,
        texture_voxel_size=1.0 / 512.0,
        shape_subdivisions=(mx.zeros((2, 8), dtype=mx.float32),),
        shape_metadata={"model_family": "trellis2", "source_coordinate_system": "trellis-z-up"},
        texture_metadata={"model_family": "trellis2", "source_coordinate_system": "trellis-z-up"},
    )

    assert list(tmp_path.iterdir()) == []
    assert decoded.shape_coordinates.shape == (2, 4)
    assert decoded.shape_coordinates.dtype == np.int32
    assert decoded.shape_fields.shape == (2, 7)
    assert decoded.shape_fields.dtype == np.float32
    assert decoded.texture_coordinates.shape == (2, 4)
    assert decoded.texture_attributes.shape == (2, 6)
    assert decoded.texture_spatial_shape == (2, 2, 2)
    assert decoded.texture_batch_size == 1
    assert decoded.texture_decode_resolution == 512
    assert decoded.texture_voxel_size == pytest.approx(1.0 / 512.0)
    assert decoded.shape_metadata["stage"] == "shape_decoder_fields"
    assert decoded.shape_metadata["subdivision_shapes"] == ((2, 8),)
    assert decoded.texture_metadata["stage"] == "texture_decoder_pbr"
    assert decoded.contracts["shape"]["token_count"] == 2
    assert decoded.contracts["texture"]["token_count"] == 2


def test_build_in_memory_decoded_ovoxel_accepts_bfloat16_and_rejects_bad_coords_or_scalars():
    decoded = build_in_memory_decoded_ovoxel(
        shape_coordinates=mx.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=mx.int32),
        shape_fields=mx.ones((2, 7), dtype=mx.bfloat16),
        texture_coordinates=mx.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=mx.int32),
        texture_attributes=mx.full((2, 6), 0.5, dtype=mx.bfloat16),
        texture_spatial_shape=(2, 2, 2),
        texture_batch_size=1,
        texture_decode_resolution=512,
        texture_voxel_size=1.0 / 512.0,
    )
    assert decoded.shape_fields.dtype == np.float32
    assert decoded.texture_attributes.dtype == np.float32
    assert decoded.shape_metadata["subdivision_shapes"] == ()

    with pytest.raises(ValueError, match="integer dtype"):
        build_in_memory_decoded_ovoxel(
            shape_coordinates=np.array([[0.9, 1.9, 2.9, 3.9]], dtype=np.float32),
            shape_fields=np.ones((1, 7), dtype=np.float32),
            texture_coordinates=np.array([[0, 0, 0, 0]], dtype=np.int32),
            texture_attributes=np.ones((1, 6), dtype=np.float32),
            texture_spatial_shape=(2, 2, 2),
            texture_batch_size=1,
            texture_decode_resolution=512,
            texture_voxel_size=1.0 / 512.0,
        )

    with pytest.raises(ValueError, match="exceed int32 range"):
        build_in_memory_decoded_ovoxel(
            shape_coordinates=np.array([[0, 2**32, 0, 0]], dtype=np.int64),
            shape_fields=np.ones((1, 7), dtype=np.float32),
            texture_coordinates=np.array([[0, 0, 0, 0]], dtype=np.int32),
            texture_attributes=np.ones((1, 6), dtype=np.float32),
            texture_spatial_shape=(2, 2, 2),
            texture_batch_size=1,
            texture_decode_resolution=512,
            texture_voxel_size=1.0 / 512.0,
        )

    with pytest.raises(ValueError, match="decode_resolution must be positive"):
        build_in_memory_decoded_ovoxel(
            shape_coordinates=np.array([[0, 0, 0, 0]], dtype=np.int32),
            shape_fields=np.ones((1, 7), dtype=np.float32),
            texture_coordinates=np.array([[0, 0, 0, 0]], dtype=np.int32),
            texture_attributes=np.ones((1, 6), dtype=np.float32),
            texture_spatial_shape=(2, 2, 2),
            texture_batch_size=1,
            texture_decode_resolution=0,
            texture_voxel_size=0.5,
        )

    with pytest.raises(ValueError, match="voxel_size must be positive and finite"):
        build_in_memory_decoded_ovoxel(
            shape_coordinates=np.array([[0, 0, 0, 0]], dtype=np.int32),
            shape_fields=np.ones((1, 7), dtype=np.float32),
            texture_coordinates=np.array([[0, 0, 0, 0]], dtype=np.int32),
            texture_attributes=np.ones((1, 6), dtype=np.float32),
            texture_spatial_shape=(2, 2, 2),
            texture_batch_size=1,
            texture_decode_resolution=2,
            texture_voxel_size=-0.5,
        )
