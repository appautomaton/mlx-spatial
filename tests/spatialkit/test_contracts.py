from __future__ import annotations

import json
import threading
import weakref

import numpy as np
import pytest

from mlx_spatial.coordinate_systems import (
    GLTF_Y_UP,
    OPENCV_Y_DOWN,
    TRELLIS_Z_UP,
    vertices_to_gltf_y_up,
)
from mlx_spatial.spatialkit import (
    DecodedOVoxelHandoff,
    build_decoded_ovoxel_inputs,
    export_decoded_ovoxel_glb,
    load_decoded_ovoxel_npz,
    load_pixal3d_decoded_npz,
    validate_decoded_ovoxel,
    validate_ovoxel_shape_fields,
    validate_ovoxel_texture_attributes,
    validate_pixal3d_decoded,
    validate_pixal3d_shape_fields,
    validate_pixal3d_texture_attributes,
)
from mlx_spatial.spatialkit.contracts import resolve_model_identity, resolve_source_coordinate_system


def _shape_coordinates() -> np.ndarray:
    return np.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=np.int32)


def _shape_fields() -> np.ndarray:
    return np.ones((2, 7), dtype=np.float32)


def _texture_attributes() -> np.ndarray:
    return np.ones((2, 6), dtype=np.float32)


def test_shape_contract_accepts_decoded_ovoxel_arrays() -> None:
    contract = validate_ovoxel_shape_fields(_shape_coordinates(), _shape_fields())

    assert contract["token_count"] == 2
    assert contract["coordinates_shape"] == (2, 4)
    assert contract["fields_shape"] == (2, 7)
    assert contract["coordinates_dtype"] == "int32"
    assert contract["fields_dtype"] == "float32"


def test_texture_contract_accepts_decoded_ovoxel_arrays() -> None:
    contract = validate_ovoxel_texture_attributes(_shape_coordinates(), _texture_attributes())

    assert contract["token_count"] == 2
    assert contract["coordinates_shape"] == (2, 4)
    assert contract["attributes_shape"] == (2, 6)
    assert contract["coordinates_dtype"] == "int32"
    assert contract["attributes_dtype"] == "float32"


def test_contract_rejects_wrong_coordinate_dtype() -> None:
    with pytest.raises(ValueError, match="shape coordinates must have dtype int32"):
        validate_ovoxel_shape_fields(_shape_coordinates().astype(np.int64), _shape_fields())


def test_contract_rejects_wrong_rank() -> None:
    with pytest.raises(ValueError, match="shape coordinates must have rank 2"):
        validate_ovoxel_shape_fields(np.zeros((1, 2, 4), dtype=np.int32), _shape_fields())


def test_contract_rejects_wrong_channel_count() -> None:
    with pytest.raises(ValueError, match=r"shape fields must have shape \(n, 7\)"):
        validate_ovoxel_shape_fields(_shape_coordinates(), np.ones((2, 6), dtype=np.float32))


def test_contract_rejects_empty_inputs() -> None:
    with pytest.raises(ValueError, match="shape coordinates must contain at least one token"):
        validate_ovoxel_shape_fields(np.zeros((0, 4), dtype=np.int32), np.zeros((0, 7), dtype=np.float32))


def test_contract_rejects_token_mismatch() -> None:
    with pytest.raises(ValueError, match="coordinates/fields token mismatch"):
        validate_ovoxel_shape_fields(_shape_coordinates(), np.ones((3, 7), dtype=np.float32))


def test_contract_rejects_unsupported_batch_index() -> None:
    coordinates = _shape_coordinates()
    coordinates[1, 0] = 1

    with pytest.raises(ValueError, match="batch index 0 only"):
        validate_ovoxel_shape_fields(coordinates, _shape_fields())


def test_texture_contract_rejects_wrong_attribute_width() -> None:
    with pytest.raises(ValueError, match=r"texture attributes must have shape \(n, 6\)"):
        validate_ovoxel_texture_attributes(_shape_coordinates(), np.ones((2, 5), dtype=np.float32))


def test_validate_decoded_ovoxel_returns_shape_and_texture_contracts() -> None:
    contracts = validate_decoded_ovoxel(
        _shape_coordinates(),
        _shape_fields(),
        _shape_coordinates(),
        _texture_attributes(),
    )

    assert contracts["shape"]["fields_shape"] == (2, 7)
    assert contracts["texture"]["attributes_shape"] == (2, 6)


def test_pixal3d_contract_names_are_compatibility_aliases() -> None:
    assert validate_pixal3d_shape_fields is validate_ovoxel_shape_fields
    assert validate_pixal3d_texture_attributes is validate_ovoxel_texture_attributes
    assert validate_pixal3d_decoded is validate_decoded_ovoxel
    assert load_pixal3d_decoded_npz is load_decoded_ovoxel_npz


def test_load_decoded_ovoxel_npz_loads_and_validates_arrays(tmp_path) -> None:
    shape_path = tmp_path / "shape_decoder_fields.npz"
    texture_path = tmp_path / "texture_decoder_pbr.npz"
    np.savez(shape_path, coordinates=_shape_coordinates(), fields=_shape_fields())
    np.savez(texture_path, coordinates=_shape_coordinates(), attributes=_texture_attributes())

    decoded = load_decoded_ovoxel_npz(shape_path, texture_path)

    assert decoded.shape_coordinates.shape == (2, 4)
    assert decoded.shape_fields.shape == (2, 7)
    assert decoded.texture_coordinates.shape == (2, 4)
    assert decoded.texture_attributes.shape == (2, 6)
    assert decoded.contracts["shape"]["token_count"] == 2


def test_load_decoded_ovoxel_npz_reports_missing_required_array(tmp_path) -> None:
    shape_path = tmp_path / "shape_decoder_fields.npz"
    texture_path = tmp_path / "texture_decoder_pbr.npz"
    np.savez(shape_path, coordinates=_shape_coordinates())
    np.savez(texture_path, coordinates=_shape_coordinates(), attributes=_texture_attributes())

    with pytest.raises(ValueError, match="missing required array 'fields'"):
        load_decoded_ovoxel_npz(shape_path, texture_path)


def test_vertices_to_gltf_y_up_applies_trellis_reference_rotation() -> None:
    vertices = np.array([[1.0, 2.0, 3.0], [-4.0, -5.0, -6.0]], dtype=np.float32)

    converted = vertices_to_gltf_y_up(vertices, source_coordinate_system=TRELLIS_Z_UP)

    np.testing.assert_array_equal(
        converted,
        np.array([[1.0, 3.0, -2.0], [-4.0, -6.0, 5.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        vertices_to_gltf_y_up(vertices, source_coordinate_system=GLTF_Y_UP),
        vertices,
    )
    np.testing.assert_array_equal(
        vertices_to_gltf_y_up(vertices, source_coordinate_system=OPENCV_Y_DOWN),
        np.array([[1.0, -2.0, -3.0], [-4.0, 5.0, 6.0]], dtype=np.float32),
    )


def test_source_coordinate_system_auto_detects_trellis_metadata() -> None:
    metadata = {"source_model": "trellis.2"}

    assert resolve_source_coordinate_system("auto", metadata, metadata) == TRELLIS_Z_UP
    assert resolve_source_coordinate_system("auto", {}, {}) == GLTF_Y_UP
    assert resolve_source_coordinate_system(GLTF_Y_UP, metadata, metadata) == GLTF_Y_UP


def test_model_identity_uses_model_neutral_default_and_known_labels() -> None:
    assert resolve_model_identity({}, {}) == {
        "family": "ovoxel",
        "label": "O-Voxel",
        "asset_prefix": "OVoxel",
    }
    assert resolve_model_identity({"model_family": "trellis.2"}, {"model_family": "trellis2"}) == {
        "family": "trellis2",
        "label": "TRELLIS.2",
        "asset_prefix": "TRELLIS2",
    }
    assert resolve_model_identity({"source_model": "Pixal3D"}, {}) == {
        "family": "pixal3d",
        "label": "Pixal3D",
        "asset_prefix": "Pixal3D",
    }


def test_model_identity_rejects_mismatched_decoded_artifacts() -> None:
    with pytest.raises(ValueError, match="disagree on model family"):
        resolve_model_identity(
            {"model_family": "pixal3d"},
            {"model_family": "trellis2"},
        )


def test_build_decoded_ovoxel_inputs_and_in_memory_export(tmp_path) -> None:
    coords = np.array(
        [[0, z, y, x] for z in (0, 1) for y in (0, 1) for x in (0, 1)],
        dtype=np.int32,
    )
    fields = np.array(
        [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0] for _ in range(8)],
        dtype=np.float32,
    )
    attrs = np.full((8, 6), 0.5, dtype=np.float32)
    decoded = build_decoded_ovoxel_inputs(
        coords,
        fields,
        coords,
        attrs,
        shape_metadata={"model_family": "trellis2", "source_coordinate_system": "trellis-z-up"},
        texture_metadata={"model_family": "trellis2", "source_coordinate_system": "trellis-z-up"},
        texture_spatial_shape=(2, 2, 2),
        texture_batch_size=1,
        texture_decode_resolution=2,
        texture_voxel_size=0.5,
    )

    out_glb = tmp_path / "run" / "model.glb"
    result = export_decoded_ovoxel_glb(
        decoded,
        out_glb,
        texture_size=16,
        target_faces=12,
        grid_size=2,
        min_component_faces=1,
    )

    assert result.glb.path == out_glb
    assert out_glb.is_file()
    assert out_glb.stat().st_size > 0
    assert list(tmp_path.rglob("*.npz")) == []
    assert not (out_glb.parent / "decoded").exists()
    assert result.diagnostics["source_mode"] == "in_memory"
    assert result.diagnostics["source_dir"] is None
    assert result.diagnostics["source"]["mode"] == "in_memory"
    assert result.diagnostics["source"]["shape_decoder"]["path"] is None
    assert result.diagnostics["source"]["texture_decoder"]["path"] is None
    assert "validate_inputs" in result.diagnostics["stages"]
    manifest = json.loads((out_glb.parent / "artifact-manifest.json").read_text(encoding="utf-8"))
    assert manifest["roles"]["A"]["storage"] == "in_memory"
    assert manifest["roles"]["A"]["decoded_dir"] is None
    assert manifest["roles"]["A"]["shape_decoder_fields"] is None
    assert manifest["roles"]["A"]["texture_decoder_pbr"] is None


def test_build_decoded_ovoxel_inputs_enforces_strict_dtypes_and_scalars() -> None:
    with pytest.raises(ValueError, match="shape coordinates must have dtype int32"):
        build_decoded_ovoxel_inputs(
            np.array([[0.9, 1.9, 2.9, 3.9]], dtype=np.float32),
            np.ones((1, 7), dtype=np.float32),
            np.array([[0, 0, 0, 0]], dtype=np.int32),
            np.ones((1, 6), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="shape coordinates must have dtype int32"):
        build_decoded_ovoxel_inputs(
            np.array([[0, 1, 2, 3]], dtype=np.int64),
            np.ones((1, 7), dtype=np.float32),
            np.array([[0, 0, 0, 0]], dtype=np.int32),
            np.ones((1, 6), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="texture_spatial_shape must contain three positive dims"):
        build_decoded_ovoxel_inputs(
            _shape_coordinates(),
            _shape_fields(),
            _shape_coordinates(),
            _texture_attributes(),
            texture_spatial_shape=(2, 0, 2),
        )
    with pytest.raises(ValueError, match="texture_batch_size must be positive"):
        build_decoded_ovoxel_inputs(
            _shape_coordinates(),
            _shape_fields(),
            _shape_coordinates(),
            _texture_attributes(),
            texture_batch_size=0,
        )
    with pytest.raises(ValueError, match="texture_decode_resolution must be positive"):
        build_decoded_ovoxel_inputs(
            _shape_coordinates(),
            _shape_fields(),
            _shape_coordinates(),
            _texture_attributes(),
            texture_decode_resolution=0,
        )
    with pytest.raises(ValueError, match="texture_voxel_size must be positive and finite"):
        build_decoded_ovoxel_inputs(
            _shape_coordinates(),
            _shape_fields(),
            _shape_coordinates(),
            _texture_attributes(),
            texture_voxel_size=-0.25,
        )


def test_in_memory_handoff_exports_pixal3d_and_releases_shape_buffers_mid_export(tmp_path, monkeypatch) -> None:
    import mlx_spatial.spatialkit.export as spatialkit_export

    coords = np.array(
        [[0, z, y, x] for z in (0, 1) for y in (0, 1) for x in (0, 1)],
        dtype=np.int32,
    )
    fields = np.array(
        [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0] for _ in range(8)],
        dtype=np.float32,
    )
    attrs = np.full((8, 6), 0.5, dtype=np.float32)
    decoded = build_decoded_ovoxel_inputs(
        coords,
        fields,
        coords,
        attrs,
        shape_metadata={"model_family": "pixal3d", "source_coordinate_system": "gltf-y-up"},
        texture_metadata={"model_family": "pixal3d", "source_coordinate_system": "gltf-y-up"},
        texture_spatial_shape=(2, 2, 2),
        texture_batch_size=1,
        texture_decode_resolution=2,
        texture_voxel_size=0.5,
    )
    decoded_ref = weakref.ref(decoded)
    handoff = DecodedOVoxelHandoff(decoded)
    del decoded, coords, fields, attrs

    alive_during_write_glb: list[bool] = []
    real_write_glb = spatialkit_export.write_textured_glb

    def spy_write_glb(*args, **kwargs):
        alive_during_write_glb.append(decoded_ref() is not None)
        return real_write_glb(*args, **kwargs)

    monkeypatch.setattr(spatialkit_export, "write_textured_glb", spy_write_glb)

    out_glb = tmp_path / "pixal3d_run" / "model.glb"
    result = export_decoded_ovoxel_glb(
        handoff,
        out_glb,
        texture_size=16,
        target_faces=12,
        grid_size=2,
        min_component_faces=1,
    )

    assert out_glb.is_file()
    assert result.diagnostics["model"]["family"] == "pixal3d"
    assert result.diagnostics["source_mode"] == "in_memory"
    assert alive_during_write_glb == [False]
    assert handoff.inputs is None
    with pytest.raises(ValueError, match="already consumed"):
        handoff.take()


def test_export_decoded_ovoxel_glb_stops_memory_monitor_on_error(tmp_path) -> None:
    coords = np.array([[0, 0, 0, 0]], dtype=np.int32)
    fields = np.ones((1, 7), dtype=np.float32)
    attrs = np.ones((1, 6), dtype=np.float32)
    decoded = build_decoded_ovoxel_inputs(
        coords,
        fields,
        coords,
        attrs,
        shape_metadata={"model_family": "trellis2"},
        texture_metadata={"model_family": "pixal3d"},
    )
    before = {thread.ident for thread in threading.enumerate() if thread.name == "mlx-spatial-memory-monitor"}

    with pytest.raises(ValueError, match="disagree on model family"):
        export_decoded_ovoxel_glb(decoded, tmp_path / "model.glb", texture_size=16, grid_size=2)

    after = {thread.ident for thread in threading.enumerate() if thread.name == "mlx-spatial-memory-monitor"}
    assert after == before
