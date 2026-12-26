from __future__ import annotations

import struct
import weakref
import zlib
from pathlib import Path

import numpy as np
import pytest

import mlx_spatial.spatialkit.export as spatialkit_export
import mlx_spatial.spatialkit.glb_compare as glb_compare
import mlx_spatial.spatialkit.texture as spatialkit_texture
from mlx_spatial.spatialkit import (
    build_decoded_ovoxel_inputs,
    compare_textured_glbs,
    export_decoded_ovoxel_glb,
    inspect_glb,
    make_face_atlas_uvs,
    metal_device_available,
    png_coverage,
    textured_glb_payload,
)
from mlx_spatial.spatialkit.glb_compare import inspect_glb_in_memory


def test_png_coverage_supports_standard_row_filters() -> None:
    rows = [
        bytes([0, 0, 0, 0, 10, 0, 0, 255]),
        bytes([0, 20, 0, 255, 0, 0, 0, 0]),
        bytes([0, 0, 30, 255, 0, 0, 0, 255]),
        bytes([0, 0, 0, 0, 40, 40, 0, 255]),
        bytes([50, 0, 50, 255, 0, 0, 0, 0]),
    ]
    png = _filtered_png(width=2, rows=rows, filters=[0, 1, 2, 3, 4])

    coverage = png_coverage(png)

    assert coverage.width == 2
    assert coverage.height == 5
    assert coverage.channels == 4
    assert coverage.pixel_count == 10
    assert coverage.alpha_nonzero_count == 6
    assert coverage.rgb_nonzero_count == 5
    assert coverage.visible_rgb_nonzero_count == 5
    assert coverage.alpha_coverage_ratio == pytest.approx(0.6)
    assert coverage.rgb_coverage_ratio == pytest.approx(0.5)
    assert coverage.visible_rgb_coverage_ratio == pytest.approx(0.5)


def test_png_coverage_separates_raw_and_visible_rgb() -> None:
    png = _filtered_png(width=2, rows=[bytes([99, 0, 0, 0, 0, 10, 0, 255])], filters=[0])

    coverage = png_coverage(png)

    assert coverage.alpha_nonzero_count == 1
    assert coverage.rgb_nonzero_count == 2
    assert coverage.visible_rgb_nonzero_count == 1
    assert coverage.rgb_coverage_ratio == pytest.approx(1.0)
    assert coverage.visible_rgb_coverage_ratio == pytest.approx(0.5)


def test_inspect_glb_reports_mesh_counts_and_embedded_texture_coverage(tmp_path: Path) -> None:
    path = _write_fixture_glb(tmp_path)

    summary = inspect_glb(path)

    assert summary["path"] == str(path)
    assert summary["mesh_count"] == 1
    assert summary["material_count"] == 1
    assert summary["image_count"] == 2
    assert summary["total_faces"] == 2
    assert summary["total_vertices"] == 6
    assert summary["primitives"][0]["attributes"] == ["NORMAL", "POSITION", "TEXCOORD_0"]
    assert summary["primitives"][0]["has_normals"] is True
    assert summary["primitives"][0]["normal_count"] == 6
    assert summary["primitives"][0]["indices_component_type"] == 5123
    assert summary["primitives"][0]["indices_max"] == [5]
    base_image = summary["images"][0]
    assert base_image["name"] == "baseColorTexture"
    assert base_image["coverage"]["width"] == 4
    assert base_image["coverage"]["height"] == 4
    assert base_image["coverage"]["alpha_coverage_ratio"] == pytest.approx(0.25)
    assert base_image["coverage"]["rgb_coverage_ratio"] == pytest.approx(0.25)
    assert base_image["coverage"]["visible_rgb_coverage_ratio"] == pytest.approx(0.25)


def test_compare_textured_glbs_writes_report_and_preview_artifacts(tmp_path: Path) -> None:
    candidate = _write_fixture_glb(tmp_path / "candidate")
    reference = _write_fixture_glb(tmp_path / "reference")
    output_dir = tmp_path / "visual_parity"

    report = compare_textured_glbs(candidate, reference, output_dir=output_dir)

    assert report["summary"]["all_passed"] is True
    assert report["summary"]["comparison_kind"] == "coarse_glb_structure_texture_heuristic"
    assert report["summary"]["spatial_proof_ready"] is False
    assert report["comparison_scope"] == {
        "kind": "coarse_glb_structure_texture_heuristic",
        "spatial_proof": False,
        "viewer_render_proof": False,
        "texture_registration_proof": False,
        "reason": (
            "Checks compare GLB structure and embedded texture statistics only; they are not "
            "spatially registered UV, rendered-view, or per-surface proof."
        ),
    }
    assert report["summary"]["face_count_ratio"] == pytest.approx(1.0)
    assert report["summary"]["base_color_alpha_coverage_ratio"] == pytest.approx(1.0)
    assert report["summary"]["base_color_rgb_coverage_ratio"] == pytest.approx(1.0)
    assert report["summary"]["base_color_raw_rgb_coverage_ratio"] == pytest.approx(1.0)
    assert report["summary"]["base_color_visible_dark_ratio"] == pytest.approx(0.0)
    assert report["summary"]["base_color_visible_grayish_ratio"] == pytest.approx(0.0)
    assert report["summary"]["texture_resolution_match"] is True
    assert report["deferred_parity_boundaries"] == [
        "not_xatlas_chart_parity",
        "not_1m_face_export_setting_parity",
        "not_spatial_rendered_visual_proof",
    ]
    assert Path(report["artifacts"]["report_json"]) == output_dir / "visual_parity.json"
    assert (output_dir / "visual_parity.json").exists()
    assert (output_dir / "index.html").exists()
    assert (output_dir / "candidate_base_color.png").read_bytes().startswith(b"\x89PNG")
    assert (output_dir / "reference_base_color.png").read_bytes().startswith(b"\x89PNG")


def test_compare_textured_glbs_fails_dim_gray_glossy_render_texture(tmp_path: Path) -> None:
    reference_base = np.full((4, 4, 4), [128, 96, 64, 255], dtype=np.uint8)
    reference_mr = np.full((4, 4, 3), [0, 255, 175], dtype=np.uint8)
    candidate_base = np.full((4, 4, 4), [32, 32, 32, 255], dtype=np.uint8)
    candidate_mr = np.full((4, 4, 3), [0, 32, 175], dtype=np.uint8)
    candidate = _write_fixture_glb(tmp_path / "candidate", candidate_base, candidate_mr)
    reference = _write_fixture_glb(tmp_path / "reference", reference_base, reference_mr)

    report = compare_textured_glbs(candidate, reference)

    assert report["summary"]["all_passed"] is False
    assert report["checks"]["base_color_visible_grayish_ratio"]["passed"] is False
    assert report["checks"]["roughness_mean_ratio"]["passed"] is False
    assert report["checks"]["roughness_low_ratio"]["passed"] is False
    assert report["summary"]["roughness_mean_ratio"] == pytest.approx(32 / 255)
    assert report["summary"]["base_color_visible_grayish_ratio"] == pytest.approx(1.0)


def test_png_coverage_rejects_malformed_png_payloads() -> None:
    with pytest.raises(ValueError, match="PNG signature is invalid"):
        png_coverage(b"not-a-png")

    with pytest.raises(ValueError, match="PNG chunk header is truncated"):
        png_coverage(b"\x89PNG\r\n\x1a\n\x00\x00")

    with pytest.raises(ValueError, match="PNG chunk crc is truncated"):
        png_coverage(b"\x89PNG\r\n\x1a\n" + struct.pack(">I4s", 13, b"IHDR") + b"\x00" * 13)

    grayscale_png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00\x00\x00"))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="only non-interlaced 8-bit RGB/RGBA PNGs are supported"):
        png_coverage(grayscale_png)

    with pytest.raises(ValueError, match="PNG IHDR is missing"):
        png_coverage(b"\x89PNG\r\n\x1a\n" + _chunk(b"IEND", b""))

    no_idat = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="PNG IDAT is missing"):
        png_coverage(no_idat)

    corrupt_idat = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", b"not-valid-zlib")
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="failed to decode PNG payload"):
        png_coverage(corrupt_idat)


def test_inspect_glb_decodes_each_embedded_png_once(tmp_path: Path, monkeypatch) -> None:
    path = _write_fixture_glb(tmp_path)
    decode_calls = 0
    real_decode = glb_compare._decode_png

    def counting_decode(png: bytes | bytearray | memoryview) -> np.ndarray:
        nonlocal decode_calls
        decode_calls += 1
        return real_decode(png)

    monkeypatch.setattr(glb_compare, "_decode_png", counting_decode)

    summary = inspect_glb(path)

    assert summary["image_count"] == 2
    assert decode_calls == 2


def test_compare_textured_glbs_reuses_parsed_pngs_without_rereading_glbs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    candidate = _write_fixture_glb(tmp_path / "candidate")
    reference = _write_fixture_glb(tmp_path / "reference")
    expected_candidate_png = glb_compare.glb_named_image_payload(candidate, "baseColorTexture")
    expected_reference_png = glb_compare.glb_named_image_payload(reference, "baseColorTexture")

    def fail_named_reread(*args, **kwargs):
        raise AssertionError("compare_textured_glbs must not re-read GLBs to write preview PNGs")

    monkeypatch.setattr(glb_compare, "glb_named_image_payload", fail_named_reread)
    output_dir = tmp_path / "visual_parity"

    report = compare_textured_glbs(candidate, reference, output_dir=output_dir)

    assert report["summary"]["all_passed"] is True
    assert (output_dir / "candidate_base_color.png").read_bytes() == expected_candidate_png
    assert (output_dir / "reference_base_color.png").read_bytes() == expected_reference_png


def test_inspect_glb_in_memory_matches_inspect_glb_without_bin_readback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    base_color = np.zeros((32, 32, 4), dtype=np.uint8)
    base_color[:8, :8] = [4, 4, 4, 255]  # visible dark & grayish
    base_color[8:16, :16] = [100, 105, 110, 255]  # visible grayish
    base_color[16:24, :24] = [220, 40, 10, 255]  # visible colorful
    base_color[24:, :8] = [90, 80, 70, 0]  # non-zero RGB with alpha=0
    metallic_roughness = np.zeros((32, 32, 3), dtype=np.uint8)
    metallic_roughness[:16, :, 1] = 30
    metallic_roughness[16:, :, 1] = 200
    metallic_roughness[:, :, 2] = 128

    path = _write_fixture_glb(tmp_path, base_color, metallic_roughness)
    expected = inspect_glb(path)
    raw = path.read_bytes()
    header_plus_json_bytes = 20 + struct.unpack_from("<I", raw, 12)[0] + 8
    assert header_plus_json_bytes < len(raw)

    bytes_read = 0
    real_open = Path.open

    class _CountingReader:
        def __init__(self, handle) -> None:
            self._handle = handle

        def read(self, size: int = -1) -> bytes:
            nonlocal bytes_read
            data = self._handle.read(size)
            bytes_read += len(data)
            return data

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._handle.seek(offset, whence)

        def tell(self) -> int:
            return self._handle.tell()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._handle.__exit__(exc_type, exc, tb)

    def tracking_open(self: Path, mode: str = "r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        if self == path and "r" in mode and "b" in mode:
            return _CountingReader(handle)
        return handle

    def fail_decode(*args, **kwargs):
        raise AssertionError("inspect_glb_in_memory must not decode PNGs")

    monkeypatch.setattr(glb_compare, "_decode_png", fail_decode)
    monkeypatch.setattr(Path, "open", tracking_open)

    actual = inspect_glb_in_memory(
        path,
        base_color_rgba=base_color,
        metallic_roughness=metallic_roughness,
        glb_bytes=len(raw),
    )

    assert actual == expected
    assert bytes_read == header_plus_json_bytes


def test_validate_png_header_rejects_zero_dimensions_and_missing_iend() -> None:
    zero_dim_png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 0, 4, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(b"\x00"))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="dimensions are invalid"):
        png_coverage(zero_dim_png)

    no_iend_png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(b"\x00\x01\x02\x03\x04"))
    )
    with pytest.raises(ValueError, match="IEND is missing"):
        png_coverage(no_iend_png)


def test_export_decoded_ovoxel_glb_inspects_in_memory_without_bin_readback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    if not metal_device_available():
        pytest.skip("Metal device unavailable")
    decoded = _tiny_decoded_ovoxel()
    out_glb = tmp_path / "run" / "model.glb"

    bytes_read_from_glb = 0
    real_open = Path.open

    class _CountingReader:
        def __init__(self, handle) -> None:
            self._handle = handle

        def read(self, size: int = -1) -> bytes:
            nonlocal bytes_read_from_glb
            data = self._handle.read(size)
            bytes_read_from_glb += len(data)
            return data

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._handle.seek(offset, whence)

        def tell(self) -> int:
            return self._handle.tell()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._handle.__exit__(exc_type, exc, tb)

    def tracking_open(self: Path, mode: str = "r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        if self == out_glb and "r" in mode and "b" in mode:
            return _CountingReader(handle)
        return handle

    real_decode = glb_compare._decode_png

    def fail_decode(*args, **kwargs):
        raise AssertionError("export_decoded_ovoxel_glb must not decode written PNGs during inspection")

    monkeypatch.setattr(glb_compare, "_decode_png", fail_decode)
    monkeypatch.setattr(Path, "open", tracking_open)

    result = export_decoded_ovoxel_glb(
        decoded,
        out_glb,
        texture_size=16,
        target_faces=12,
        grid_size=2,
        min_component_faces=1,
    )

    monkeypatch.setattr(glb_compare, "_decode_png", real_decode)
    monkeypatch.setattr(Path, "open", real_open)

    raw = out_glb.read_bytes()
    header_plus_json_bytes = 20 + struct.unpack_from("<I", raw, 12)[0] + 8
    assert bytes_read_from_glb == header_plus_json_bytes
    assert bytes_read_from_glb < len(raw)
    assert result.diagnostics["stages"]["write_glb"]["inspection"] == inspect_glb(out_glb)
    assert result.diagnostics["quality"]["glb_viewer_compatibility"]["all_passed"] is True


def test_export_decoded_ovoxel_glb_releases_baked_arrays_before_visual_compare(
    tmp_path: Path,
    monkeypatch,
) -> None:
    if not metal_device_available():
        pytest.skip("Metal device unavailable")
    decoded = _tiny_decoded_ovoxel()
    reference_glb = _write_fixture_glb(
        tmp_path / "ref",
        base_color=np.full((16, 16, 4), [128, 128, 128, 255], dtype=np.uint8),
        metallic_roughness=np.full((16, 16, 3), [0, 128, 128], dtype=np.uint8),
    )

    baked_refs: list[weakref.ReferenceType] = []
    real_bake = spatialkit_texture.bake_pbr_texture

    def spy_bake(*args, **kwargs):
        baked = real_bake(*args, **kwargs)
        baked_refs.append(weakref.ref(baked))
        return baked

    real_resolve = spatialkit_export._resolve_ovoxel_export_settings

    def fake_resolve(*args, **kwargs):
        settings = real_resolve(*args, **kwargs)
        settings["reference"] = {
            "trace_path": str(reference_glb.with_name("trace.json")),
            "model_glb_path": str(reference_glb),
            "final_faces": 12,
            "texture_size": 16,
        }
        return settings

    baked_alive_in_compare: list[bool] = []
    real_compare = spatialkit_export.compare_textured_glbs

    def spy_compare(*args, **kwargs):
        assert len(baked_refs) == 1
        baked_alive_in_compare.append(baked_refs[0]() is not None)
        return real_compare(*args, **kwargs)

    monkeypatch.setattr(spatialkit_texture, "bake_pbr_texture", spy_bake)
    monkeypatch.setattr(spatialkit_export, "_resolve_ovoxel_export_settings", fake_resolve)
    monkeypatch.setattr(spatialkit_export, "compare_textured_glbs", spy_compare)

    result = export_decoded_ovoxel_glb(
        decoded,
        tmp_path / "run" / "model.glb",
        texture_size=16,
        target_faces=12,
        grid_size=2,
        min_component_faces=1,
    )

    assert baked_alive_in_compare == [False]
    assert "visual_comparison" in result.diagnostics
    assert "surface_unfilled_texels" in result.diagnostics["visual_comparison"]["rendered_visual_checks"]


def _tiny_decoded_ovoxel():
    coords = np.array(
        [[0, z, y, x] for z in (0, 1) for y in (0, 1) for x in (0, 1)],
        dtype=np.int32,
    )
    fields = np.array(
        [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0] for _ in range(8)],
        dtype=np.float32,
    )
    attrs = np.full((8, 6), 0.5, dtype=np.float32)
    return build_decoded_ovoxel_inputs(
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


def _write_fixture_glb(
    tmp_path: Path,
    base_color: np.ndarray | None = None,
    metallic_roughness: np.ndarray | None = None,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    mesh = make_face_atlas_uvs(vertices, faces, tile_padding=0.0)
    if base_color is None:
        base_color = np.zeros((4, 4, 4), dtype=np.uint8)
        base_color[:2, :2] = np.array([255, 0, 0, 255], dtype=np.uint8)
    if metallic_roughness is None:
        metallic_roughness = np.zeros((4, 4, 3), dtype=np.uint8)
    payload = textured_glb_payload(
        mesh,
        base_color_rgba=base_color,
        metallic_roughness=metallic_roughness,
        mesh_name="FixtureMesh",
        material_name="FixtureMaterial",
    )
    path = tmp_path / "fixture.glb"
    path.write_bytes(payload)
    return path


def _filtered_png(*, width: int, rows: list[bytes], filters: list[int]) -> bytes:
    if len(rows) != len(filters):
        raise ValueError("rows and filters length mismatch")
    channels = 4
    height = len(rows)
    row_bytes = width * channels
    encoded = bytearray()
    prior = bytes(row_bytes)
    for row, filter_type in zip(rows, filters, strict=True):
        if len(row) != row_bytes:
            raise ValueError("row width mismatch")
        encoded.append(filter_type)
        encoded.extend(_filter_row(row, prior, channels, filter_type))
        prior = row
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes(encoded)))
        + _chunk(b"IEND", b"")
    )


def _filter_row(row: bytes, prior: bytes, bpp: int, filter_type: int) -> bytes:
    filtered = bytearray()
    for idx, value in enumerate(row):
        left = row[idx - bpp] if idx >= bpp else 0
        up = prior[idx]
        up_left = prior[idx - bpp] if idx >= bpp else 0
        if filter_type == 0:
            predictor = 0
        elif filter_type == 1:
            predictor = left
        elif filter_type == 2:
            predictor = up
        elif filter_type == 3:
            predictor = (left + up) >> 1
        elif filter_type == 4:
            predictor = _paeth(left, up, up_left)
        else:
            raise ValueError(f"bad filter type {filter_type}")
        filtered.append((value - predictor) & 0xFF)
    return bytes(filtered)


def _paeth(left: int, up: int, up_left: int) -> int:
    estimate = left + up - up_left
    left_distance = abs(estimate - left)
    up_distance = abs(estimate - up)
    up_left_distance = abs(estimate - up_left)
    if left_distance <= up_distance and left_distance <= up_left_distance:
        return left
    if up_distance <= up_left_distance:
        return up
    return up_left


def _chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(payload, crc)
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc & 0xFFFFFFFF)
