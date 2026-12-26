"""GLB inspection and visual-comparison helpers."""

from __future__ import annotations

import io
import json
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class GlbPayload:
    document: dict[str, Any]
    bin_blob: bytes


@dataclass(frozen=True)
class _GlbHeader:
    file_size: int
    document: dict[str, Any]
    bin_start: int
    bin_length: int


@dataclass(frozen=True)
class PngCoverage:
    width: int
    height: int
    channels: int
    pixel_count: int
    alpha_nonzero_count: int
    rgb_nonzero_count: int
    visible_rgb_nonzero_count: int

    @property
    def alpha_coverage_ratio(self) -> float:
        return self.alpha_nonzero_count / float(self.pixel_count)

    @property
    def rgb_coverage_ratio(self) -> float:
        return self.rgb_nonzero_count / float(self.pixel_count)

    @property
    def visible_rgb_coverage_ratio(self) -> float:
        return self.visible_rgb_nonzero_count / float(self.pixel_count)

    def as_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "pixel_count": self.pixel_count,
            "alpha_nonzero_count": self.alpha_nonzero_count,
            "rgb_nonzero_count": self.rgb_nonzero_count,
            "visible_rgb_nonzero_count": self.visible_rgb_nonzero_count,
            "alpha_coverage_ratio": self.alpha_coverage_ratio,
            "rgb_coverage_ratio": self.rgb_coverage_ratio,
            "visible_rgb_coverage_ratio": self.visible_rgb_coverage_ratio,
        }


def inspect_glb(path: str | Path) -> dict[str, Any]:
    """Inspect GLB mesh/material/image structure and embedded PNG coverage."""

    summary, _ = _inspect_glb_file(Path(path))
    return summary


def inspect_glb_in_memory(
    path: str | Path,
    *,
    base_color_rgba: np.ndarray | None = None,
    metallic_roughness: np.ndarray | None = None,
    images_by_name: Mapping[str, np.ndarray] | None = None,
    glb_bytes: int | None = None,
    document: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect an exported GLB using its JSON header and in-memory texture arrays.

    Produces the exact same dictionary schema as ``inspect_glb(path)`` without
    reading back the BIN/PNG payload from disk or decoding embedded PNGs.
    """

    glb_path = Path(path)
    in_memory_images: dict[str, np.ndarray] = {}
    if images_by_name is not None:
        in_memory_images.update(images_by_name)
    if base_color_rgba is not None:
        in_memory_images["baseColorTexture"] = base_color_rgba
    if metallic_roughness is not None:
        in_memory_images["metallicRoughnessTexture"] = metallic_roughness

    if document is None:
        with glb_path.open("rb") as handle:
            header = _read_glb_header(handle)
        doc = header.document
        file_size = header.file_size
        if glb_bytes is not None and int(glb_bytes) != file_size:
            raise ValueError("GLB file size does not match expected byte count")
        bin_length = header.bin_length
    else:
        doc = document
        if glb_bytes is not None:
            file_size = int(glb_bytes)
            if glb_path.is_file() and int(glb_path.stat().st_size) != file_size:
                raise ValueError("GLB file size does not match expected byte count")
        else:
            file_size = int(glb_path.stat().st_size)
        buffers = doc.get("buffers", [])
        if buffers and not isinstance(buffers[0], dict):
            raise ValueError("GLB buffers[0] must be a JSON object")
        bin_length = int(buffers[0].get("byteLength", 0)) if buffers else 0

    images: list[dict[str, Any]] = []
    for index, image in enumerate(doc.get("images", [])):
        summary: dict[str, Any] = {
            "index": index,
            "name": image.get("name"),
            "mime_type": image.get("mimeType"),
            "buffer_view": image.get("bufferView"),
        }
        if image.get("mimeType") == "image/png" and isinstance(image.get("bufferView"), int):
            _image_buffer_view_range(doc, bin_length, index)
            image_name = image.get("name")
            if not isinstance(image_name, str) or image_name not in in_memory_images:
                raise ValueError(f"missing in-memory image array for GLB image: {image_name!r}")
            coverage, stats = _array_coverage_and_stats(in_memory_images[image_name])
            summary["coverage"] = coverage.as_dict()
            summary["stats"] = stats
        images.append(summary)

    return _build_glb_inspection(
        glb_path,
        file_size=file_size,
        document=doc,
        images=images,
    )


def compare_textured_glbs(
    candidate_path: str | Path,
    reference_path: str | Path,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare GLB structure and embedded textures without claiming render proof."""

    capture_names = {"baseColorTexture"} if output_dir is not None else None
    candidate, candidate_pngs = _inspect_glb_file(Path(candidate_path), capture_image_names=capture_names)
    reference, reference_pngs = _inspect_glb_file(Path(reference_path), capture_image_names=capture_names)
    candidate_base = _image_by_name(candidate, "baseColorTexture")
    reference_base = _image_by_name(reference, "baseColorTexture")
    candidate_mr = _image_by_name(candidate, "metallicRoughnessTexture")
    reference_mr = _image_by_name(reference, "metallicRoughnessTexture")
    face_ratio = _ratio(candidate["total_faces"], reference["total_faces"])
    vertex_ratio = _ratio(candidate["total_vertices"], reference["total_vertices"])
    alpha_ratio = _coverage_ratio(candidate_base, reference_base, "alpha_coverage_ratio")
    rgb_ratio = _coverage_ratio(candidate_base, reference_base, "visible_rgb_coverage_ratio")
    raw_rgb_ratio = _coverage_ratio(candidate_base, reference_base, "rgb_coverage_ratio")
    candidate_base_stats = candidate_base.get("stats", {})
    reference_base_stats = reference_base.get("stats", {})
    candidate_mr_stats = candidate_mr.get("stats", {})
    reference_mr_stats = reference_mr.get("stats", {})
    candidate_dark_ratio = candidate_base_stats.get("visible_dark_rgb_ratio")
    reference_dark_ratio = reference_base_stats.get("visible_dark_rgb_ratio")
    candidate_gray_ratio = candidate_base_stats.get("visible_grayish_rgb_ratio")
    reference_gray_ratio = reference_base_stats.get("visible_grayish_rgb_ratio")
    roughness_mean_ratio = _ratio(
        candidate_mr_stats.get("channel_1_mean"),
        reference_mr_stats.get("channel_1_mean"),
    )
    candidate_roughness_low_ratio = candidate_mr_stats.get("channel_1_low_51_ratio")
    reference_roughness_low_ratio = reference_mr_stats.get("channel_1_low_51_ratio")
    candidate_width = candidate_base.get("coverage", {}).get("width")
    candidate_height = candidate_base.get("coverage", {}).get("height")
    reference_width = reference_base.get("coverage", {}).get("width")
    reference_height = reference_base.get("coverage", {}).get("height")
    texture_resolution_match = (
        candidate_width is not None
        and candidate_height is not None
        and candidate_width == reference_width
        and candidate_height == reference_height
    )
    dark_ratio_max = _relative_ratio_ceiling(reference_dark_ratio, absolute=0.15, delta=0.15)
    gray_ratio_max = _relative_ratio_ceiling(reference_gray_ratio, absolute=0.35, delta=0.25)
    roughness_low_max = _relative_ratio_ceiling(reference_roughness_low_ratio, absolute=0.05, delta=0.20)
    roughness_reference_mean = reference_mr_stats.get("channel_1_mean")
    checks = {
        "glb_parseable": {"passed": True, "required": True, "actual": True},
        "textured_mesh": {
            "passed": candidate["primitive_count"] > 0 and reference["primitive_count"] > 0,
            "candidate_primitives": candidate["primitive_count"],
            "reference_primitives": reference["primitive_count"],
            "required": "both_have_mesh_primitives",
        },
        "face_count_ratio": {
            "passed": face_ratio is not None and 0.80 <= face_ratio <= 1.25,
            "actual": face_ratio,
            "required_min": 0.80,
            "required_max": 1.25,
        },
        "texture_resolution_match": {
            "passed": texture_resolution_match,
            "candidate": _image_size(candidate_base),
            "reference": _image_size(reference_base),
            "required": "same_base_color_dimensions",
        },
        "base_color_alpha_coverage_ratio": {
            "passed": alpha_ratio is not None and alpha_ratio >= 0.95,
            "actual": alpha_ratio,
            "required_min": 0.95,
        },
        "base_color_rgb_coverage_ratio": {
            "passed": rgb_ratio is not None and rgb_ratio >= 0.95,
            "actual": rgb_ratio,
            "metric": "visible_rgb_coverage_ratio",
            "required_min": 0.95,
        },
        "base_color_visible_dark_ratio": {
            "passed": candidate_dark_ratio is not None
            and dark_ratio_max is not None
            and candidate_dark_ratio <= dark_ratio_max,
            "actual": candidate_dark_ratio,
            "reference": reference_dark_ratio,
            "required_max": dark_ratio_max,
        },
        "base_color_visible_grayish_ratio": {
            "passed": candidate_gray_ratio is not None
            and gray_ratio_max is not None
            and candidate_gray_ratio <= gray_ratio_max,
            "actual": candidate_gray_ratio,
            "reference": reference_gray_ratio,
            "required_max": gray_ratio_max,
        },
        "roughness_mean_ratio": {
            "passed": _passes_ratio_when_reference_present(roughness_mean_ratio, roughness_reference_mean, 0.75),
            "actual": roughness_mean_ratio,
            "candidate_mean": candidate_mr_stats.get("channel_1_mean"),
            "reference_mean": roughness_reference_mean,
            "required_min": 0.75,
            "channel": "metallicRoughnessTexture.G",
        },
        "roughness_low_ratio": {
            "passed": (
                _reference_absent(roughness_reference_mean)
                or (
                    candidate_roughness_low_ratio is not None
                    and roughness_low_max is not None
                    and candidate_roughness_low_ratio <= roughness_low_max
                )
            ),
            "actual": candidate_roughness_low_ratio,
            "reference": reference_roughness_low_ratio,
            "required_max": roughness_low_max,
            "channel": "metallicRoughnessTexture.G",
        },
    }
    report: dict[str, Any] = {
        "candidate": candidate,
        "reference": reference,
        "summary": {
            "all_passed": all(bool(check["passed"]) for check in checks.values()),
            "comparison_kind": "coarse_glb_structure_texture_heuristic",
            "spatial_proof_ready": False,
            "face_count_ratio": face_ratio,
            "vertex_count_ratio": vertex_ratio,
            "base_color_alpha_coverage_ratio": alpha_ratio,
            "base_color_rgb_coverage_ratio": rgb_ratio,
            "base_color_raw_rgb_coverage_ratio": raw_rgb_ratio,
            "base_color_visible_dark_ratio": candidate_dark_ratio,
            "base_color_reference_visible_dark_ratio": reference_dark_ratio,
            "base_color_visible_grayish_ratio": candidate_gray_ratio,
            "base_color_reference_visible_grayish_ratio": reference_gray_ratio,
            "roughness_mean_ratio": roughness_mean_ratio,
            "roughness_candidate_mean": candidate_mr_stats.get("channel_1_mean"),
            "roughness_reference_mean": roughness_reference_mean,
            "roughness_low_ratio": candidate_roughness_low_ratio,
            "roughness_reference_low_ratio": reference_roughness_low_ratio,
            "texture_resolution_match": texture_resolution_match,
        },
        "checks": checks,
        "comparison_scope": {
            "kind": "coarse_glb_structure_texture_heuristic",
            "spatial_proof": False,
            "viewer_render_proof": False,
            "texture_registration_proof": False,
            "reason": (
                "Checks compare GLB structure and embedded texture statistics only; they are not "
                "spatially registered UV, rendered-view, or per-surface proof."
            ),
        },
        "deferred_parity_boundaries": [
            "not_xatlas_chart_parity",
            "not_1m_face_export_setting_parity",
            "not_spatial_rendered_visual_proof",
        ],
    }
    if output_dir is not None:
        _write_visual_report_artifacts(
            report,
            candidate_path=Path(candidate_path),
            reference_path=Path(reference_path),
            output_dir=Path(output_dir),
            candidate_base_color_png=candidate_pngs.get("baseColorTexture"),
            reference_base_color_png=reference_pngs.get("baseColorTexture"),
        )
    return report


def parse_glb(payload: bytes | bytearray | memoryview) -> GlbPayload:
    """Parse a GLB 2.0 payload into JSON and BIN chunks."""

    view = memoryview(payload)
    total_size = len(view)
    if total_size < 20:
        raise ValueError("GLB payload is too small")
    magic, version, total_length = struct.unpack_from("<III", view, 0)
    if magic != 0x46546C67:
        raise ValueError("GLB magic is invalid")
    if version != 2:
        raise ValueError("only GLB version 2 is supported")
    if total_length != total_size:
        raise ValueError("GLB total length does not match payload size")
    json_length, json_type = struct.unpack_from("<I4s", view, 12)
    if json_type != b"JSON":
        raise ValueError("GLB first chunk must be JSON")
    json_start = 20
    json_end = json_start + json_length
    if json_end > total_size:
        raise ValueError("GLB JSON chunk extends past payload")
    document = json.loads(bytes(view[json_start:json_end]).rstrip(b" ").decode("utf-8"))
    if json_end == total_size:
        return GlbPayload(document=document, bin_blob=b"")
    if json_end + 8 > total_size:
        raise ValueError("GLB BIN chunk header is truncated")
    bin_length, bin_type = struct.unpack_from("<I4s", view, json_end)
    if bin_type != b"BIN\x00":
        raise ValueError("GLB second chunk must be BIN")
    bin_start = json_end + 8
    if bin_start + bin_length != total_size:
        raise ValueError("GLB BIN chunk length does not match payload size")
    bin_blob = payload[bin_start:] if isinstance(payload, bytes) else bytes(view[bin_start:])
    return GlbPayload(document=document, bin_blob=bin_blob)


def glb_image_payload(payload: GlbPayload, image_index: int) -> bytes:
    """Return an embedded GLB image payload by image index."""

    bin_view = memoryview(payload.bin_blob)
    start, length = _image_buffer_view_range(payload.document, len(bin_view), image_index)
    return bytes(bin_view[start : start + length])


def glb_named_image_payload(path: str | Path, image_name: str) -> bytes:
    """Return an embedded GLB PNG payload by image name."""

    with Path(path).open("rb") as handle:
        header = _read_glb_header(handle)
        for index, image in enumerate(header.document.get("images", [])):
            if image.get("name") == image_name:
                start, length = _image_buffer_view_range(header.document, header.bin_length, index)
                handle.seek(header.bin_start + start)
                image_payload = handle.read(length)
                if len(image_payload) != length:
                    raise ValueError("GLB image bufferView extends past BIN chunk")
                return image_payload
    raise ValueError(f"GLB image not found: {image_name}")


def png_coverage(png: bytes | bytearray | memoryview) -> PngCoverage:
    """Measure nonzero alpha/RGB coverage for 8-bit RGB or RGBA PNGs."""

    pixels = _decode_png(png)
    return _array_coverage(pixels)


def _read_glb_header(handle: BinaryIO) -> _GlbHeader:
    handle.seek(0, os.SEEK_END)
    file_size = int(handle.tell())
    handle.seek(0)
    if file_size < 20:
        raise ValueError("GLB payload is too small")
    header = handle.read(20)
    if len(header) < 20:
        raise ValueError("GLB payload is too small")
    magic, version, total_length = struct.unpack_from("<III", header, 0)
    if magic != 0x46546C67:
        raise ValueError("GLB magic is invalid")
    if version != 2:
        raise ValueError("only GLB version 2 is supported")
    if total_length != file_size:
        raise ValueError("GLB total length does not match payload size")
    json_length, json_type = struct.unpack_from("<I4s", header, 12)
    if json_type != b"JSON":
        raise ValueError("GLB first chunk must be JSON")
    json_start = 20
    json_end = json_start + json_length
    if json_end > file_size:
        raise ValueError("GLB JSON chunk extends past payload")
    json_bytes = handle.read(json_length)
    if len(json_bytes) != json_length:
        raise ValueError("GLB JSON chunk extends past payload")
    document = json.loads(json_bytes.rstrip(b" ").decode("utf-8"))
    if json_end == file_size:
        return _GlbHeader(file_size=file_size, document=document, bin_start=json_end, bin_length=0)
    if json_end + 8 > file_size:
        raise ValueError("GLB BIN chunk header is truncated")
    bin_header = handle.read(8)
    if len(bin_header) < 8:
        raise ValueError("GLB BIN chunk header is truncated")
    bin_length, bin_type = struct.unpack_from("<I4s", bin_header, 0)
    if bin_type != b"BIN\x00":
        raise ValueError("GLB second chunk must be BIN")
    bin_start = json_end + 8
    if bin_start + bin_length != file_size:
        raise ValueError("GLB BIN chunk length does not match payload size")
    return _GlbHeader(
        file_size=file_size,
        document=document,
        bin_start=bin_start,
        bin_length=bin_length,
    )


def _image_buffer_view_range(
    document: dict[str, Any],
    bin_length: int,
    image_index: int,
) -> tuple[int, int]:
    images = document.get("images", [])
    if image_index < 0 or image_index >= len(images):
        raise ValueError(f"GLB image index out of range: {image_index}")
    image = images[image_index]
    if image.get("mimeType") != "image/png":
        raise ValueError("only embedded PNG images are supported")
    view_index = image.get("bufferView")
    views = document.get("bufferViews", [])
    if isinstance(view_index, bool) or not isinstance(view_index, int) or view_index < 0 or view_index >= len(views):
        raise ValueError("GLB image bufferView is invalid")
    view = views[view_index]
    start = int(view.get("byteOffset", 0))
    length = int(view["byteLength"])
    end = start + length
    if start < 0 or length < 0 or end > bin_length:
        raise ValueError("GLB image bufferView extends past BIN chunk")
    return start, length


def _build_glb_inspection(
    glb_path: Path,
    *,
    file_size: int,
    document: dict[str, Any],
    images: list[dict[str, Any]],
) -> dict[str, Any]:
    primitive_summaries = []
    total_faces = 0
    total_indices = 0
    total_vertices = 0
    for mesh_index, mesh in enumerate(document.get("meshes", [])):
        for primitive_index, primitive in enumerate(mesh.get("primitives", [])):
            attributes = primitive.get("attributes", {})
            position_accessor = _accessor(document, attributes.get("POSITION"))
            normal_accessor = _accessor(document, attributes.get("NORMAL"))
            texcoord_accessor = _accessor(document, attributes.get("TEXCOORD_0"))
            indices_accessor = _accessor(document, primitive.get("indices"))
            vertex_count = int(position_accessor.get("count", 0)) if position_accessor is not None else 0
            normal_count = int(normal_accessor.get("count", 0)) if normal_accessor is not None else 0
            texcoord_count = int(texcoord_accessor.get("count", 0)) if texcoord_accessor is not None else 0
            index_count = int(indices_accessor.get("count", 0)) if indices_accessor is not None else 0
            face_count = index_count // 3
            total_vertices += vertex_count
            total_indices += index_count
            total_faces += face_count
            primitive_summaries.append(
                {
                    "mesh_index": mesh_index,
                    "primitive_index": primitive_index,
                    "material": primitive.get("material"),
                    "vertex_count": vertex_count,
                    "normal_count": normal_count,
                    "texcoord_count": texcoord_count,
                    "index_count": index_count,
                    "face_count": face_count,
                    "indices_component_type": indices_accessor.get("componentType")
                    if indices_accessor is not None
                    else None,
                    "indices_min": indices_accessor.get("min") if indices_accessor is not None else None,
                    "indices_max": indices_accessor.get("max") if indices_accessor is not None else None,
                    "has_normals": normal_accessor is not None,
                    "attributes": sorted(str(name) for name in attributes),
                }
            )

    textures = document.get("textures", [])
    return {
        "path": str(glb_path),
        "bytes": int(file_size),
        "mesh_count": len(document.get("meshes", [])),
        "material_count": len(document.get("materials", [])),
        "texture_count": len(textures),
        "image_count": len(document.get("images", [])),
        "primitive_count": len(primitive_summaries),
        "total_vertices": total_vertices,
        "total_indices": total_indices,
        "total_faces": total_faces,
        "primitives": primitive_summaries,
        "images": images,
    }


def _inspect_glb_file(
    glb_path: Path,
    *,
    capture_image_names: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    captured: dict[str, bytes] = {}
    with glb_path.open("rb") as handle:
        header = _read_glb_header(handle)
        document = header.document
        images: list[dict[str, Any]] = []
        for index, image in enumerate(document.get("images", [])):
            summary: dict[str, Any] = {
                "index": index,
                "name": image.get("name"),
                "mime_type": image.get("mimeType"),
                "buffer_view": image.get("bufferView"),
            }
            if image.get("mimeType") == "image/png" and isinstance(image.get("bufferView"), int):
                start, length = _image_buffer_view_range(document, header.bin_length, index)
                handle.seek(header.bin_start + start)
                image_payload = handle.read(length)
                if len(image_payload) != length:
                    raise ValueError("GLB image bufferView extends past BIN chunk")
                pixels = _decode_png(image_payload)
                coverage, stats = _array_coverage_and_stats(pixels)
                del pixels
                summary["coverage"] = coverage.as_dict()
                summary["stats"] = stats
                image_name = image.get("name")
                if (
                    capture_image_names
                    and isinstance(image_name, str)
                    and image_name in capture_image_names
                    and image_name not in captured
                ):
                    captured[image_name] = image_payload
                del image_payload
            images.append(summary)
    return (
        _build_glb_inspection(
            glb_path,
            file_size=header.file_size,
            document=document,
            images=images,
        ),
        captured,
    )


def _validate_png_header(png: bytes | bytearray | memoryview) -> tuple[int, int, int]:
    view = memoryview(png)
    total_len = len(view)
    if total_len < 8 or bytes(view[:8]) != b"\x89PNG\r\n\x1a\n":
        raise ValueError("PNG signature is invalid")
    pos = 8
    width = 0
    height = 0
    color_type = -1
    chunk_index = 0
    saw_ihdr = False
    has_idat = False
    saw_iend = False
    while pos < total_len:
        if pos + 8 > total_len:
            raise ValueError("PNG chunk header is truncated")
        length = struct.unpack_from(">I", view, pos)[0]
        pos += 4
        chunk_type = bytes(view[pos : pos + 4])
        pos += 4
        if pos + length + 4 > total_len:
            raise ValueError("PNG chunk crc is truncated")
        if chunk_type == b"IHDR":
            if chunk_index != 0 or saw_ihdr:
                raise ValueError("PNG IHDR must be the first and only IHDR chunk")
            if length != 13:
                raise ValueError("PNG IHDR chunk length is invalid")
            width, height, bit_depth, color_type, compression, filter_method, interlace = (
                struct.unpack_from(">IIBBBBB", view, pos)
            )
            if width <= 0 or height <= 0:
                raise ValueError("PNG IHDR dimensions are invalid")
            if (
                bit_depth != 8
                or color_type not in (2, 6)
                or compression != 0
                or filter_method != 0
                or interlace != 0
            ):
                raise ValueError("only non-interlaced 8-bit RGB/RGBA PNGs are supported")
            saw_ihdr = True
        elif chunk_type == b"IDAT":
            if length > 0:
                has_idat = True
        pos += length + 4
        chunk_index += 1
        if chunk_type == b"IEND":
            saw_iend = True
            break
    if not saw_ihdr:
        raise ValueError("PNG IHDR is missing")
    if not has_idat:
        raise ValueError("PNG IDAT is missing")
    if not saw_iend:
        raise ValueError("PNG IEND is missing")
    channels = 4 if color_type == 6 else 3
    return width, height, channels


def _decode_png(png: bytes | bytearray | memoryview) -> np.ndarray:
    width, height, channels = _validate_png_header(png)
    expected_mode = "RGBA" if channels == 4 else "RGB"
    try:
        with io.BytesIO(png) as stream, Image.open(stream) as image:
            image.load()
            if image.mode != expected_mode:
                with image.convert(expected_mode) as converted:
                    pixels = np.asarray(converted, dtype=np.uint8)
            else:
                pixels = np.asarray(image, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"failed to decode PNG payload: {exc}") from exc
    if pixels.shape != (height, width, channels):
        raise ValueError(
            f"decoded PNG shape {pixels.shape} does not match IHDR ({height}, {width}, {channels})"
        )
    return pixels


def _array_coverage(pixels: np.ndarray) -> PngCoverage:
    arr = np.asarray(pixels)
    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 image array, got {arr.dtype}")
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError("expected non-empty 8-bit RGB or RGBA image array")
    height, width, channels = arr.shape
    pixel_count = int(height * width)
    has_alpha = channels == 4
    alpha_nonzero = 0 if has_alpha else pixel_count
    rgb_nonzero = 0
    visible_rgb_nonzero = 0

    for row_start in range(0, height, 256):
        chunk = arr[row_start : row_start + 256]
        any_rgb = np.bitwise_or(chunk[:, :, 0], chunk[:, :, 1])
        np.bitwise_or(any_rgb, chunk[:, :, 2], out=any_rgb)
        chunk_rgb_nonzero = int(np.count_nonzero(any_rgb))
        rgb_nonzero += chunk_rgb_nonzero
        if has_alpha:
            alpha = chunk[:, :, 3]
            alpha_nonzero += int(np.count_nonzero(alpha))
            np.minimum(any_rgb, alpha, out=any_rgb)
            visible_rgb_nonzero += int(np.count_nonzero(any_rgb))
        else:
            visible_rgb_nonzero += chunk_rgb_nonzero

    return PngCoverage(
        width=int(width),
        height=int(height),
        channels=int(channels),
        pixel_count=pixel_count,
        alpha_nonzero_count=alpha_nonzero,
        rgb_nonzero_count=rgb_nonzero,
        visible_rgb_nonzero_count=visible_rgb_nonzero,
    )


def _array_coverage_and_stats(pixels: np.ndarray) -> tuple[PngCoverage, dict[str, Any]]:
    arr = np.asarray(pixels)
    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 image array, got {arr.dtype}")
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError("expected non-empty 8-bit RGB or RGBA image array")
    height, width, channels = arr.shape
    pixel_count = int(height * width)
    has_alpha = channels == 4

    alpha_nonzero = 0 if has_alpha else pixel_count
    rgb_nonzero = 0
    visible_rgb_nonzero = 0
    sums = [0] * channels
    low_51 = [0] * channels
    visible_rgb_sum = [0, 0, 0]
    visible_dark = 0
    visible_grayish = 0

    for row_start in range(0, height, 256):
        chunk = arr[row_start : row_start + 256]
        chunk_pixels = int(chunk.shape[0] * width)
        r = chunk[:, :, 0]
        g = chunk[:, :, 1]
        b = chunk[:, :, 2]

        chunk_sums = [0] * channels
        for channel in range(channels):
            ch = chunk[:, :, channel]
            ch_sum = int(np.sum(ch, dtype=np.uint64))
            chunk_sums[channel] = ch_sum
            sums[channel] += ch_sum
            low_51[channel] += int(np.count_nonzero(ch < 51))

        any_rgb = np.bitwise_or(r, g)
        np.bitwise_or(any_rgb, b, out=any_rgb)
        chunk_rgb_nonzero = int(np.count_nonzero(any_rgb))
        rgb_nonzero += chunk_rgb_nonzero

        if has_alpha:
            alpha = chunk[:, :, 3]
            alpha_mask = alpha != 0
            chunk_visible = int(np.count_nonzero(alpha_mask))
            alpha_nonzero += chunk_visible
            if chunk_visible == 0:
                continue
        else:
            alpha = None
            alpha_mask = None
            chunk_visible = chunk_pixels

        rgb_sum = r.astype(np.uint16)
        rgb_sum += g
        rgb_sum += b
        dark_mask = rgb_sum < 48

        rgb_max = np.maximum(r, g)
        np.maximum(rgb_max, b, out=rgb_max)
        rgb_min = np.minimum(r, g)
        np.minimum(rgb_min, b, out=rgb_min)
        rgb_max -= rgb_min
        grayish_mask = rgb_max <= 16

        if has_alpha and chunk_visible < chunk_pixels:
            assert alpha is not None and alpha_mask is not None
            np.minimum(any_rgb, alpha, out=any_rgb)
            visible_rgb_nonzero += int(np.count_nonzero(any_rgb))
            visible_rgb_sum[0] += int(np.sum(r, dtype=np.uint64, where=alpha_mask, initial=0))
            visible_rgb_sum[1] += int(np.sum(g, dtype=np.uint64, where=alpha_mask, initial=0))
            visible_rgb_sum[2] += int(np.sum(b, dtype=np.uint64, where=alpha_mask, initial=0))
            dark_mask &= alpha_mask
            visible_dark += int(np.count_nonzero(dark_mask))
            grayish_mask &= alpha_mask
            visible_grayish += int(np.count_nonzero(grayish_mask))
        else:
            visible_rgb_nonzero += chunk_rgb_nonzero
            if has_alpha:
                visible_rgb_sum[0] += chunk_sums[0]
                visible_rgb_sum[1] += chunk_sums[1]
                visible_rgb_sum[2] += chunk_sums[2]
            visible_dark += int(np.count_nonzero(dark_mask))
            visible_grayish += int(np.count_nonzero(grayish_mask))

    if not has_alpha:
        visible_rgb_sum = [sums[0], sums[1], sums[2]]

    visible_count = alpha_nonzero
    coverage = PngCoverage(
        width=int(width),
        height=int(height),
        channels=int(channels),
        pixel_count=pixel_count,
        alpha_nonzero_count=alpha_nonzero,
        rgb_nonzero_count=rgb_nonzero,
        visible_rgb_nonzero_count=visible_rgb_nonzero,
    )
    stats: dict[str, Any] = {
        "visible_texel_count": visible_count,
        "visible_dark_rgb_ratio": _ratio(visible_dark, visible_count) if visible_count else None,
        "visible_grayish_rgb_ratio": _ratio(visible_grayish, visible_count) if visible_count else None,
        "visible_rgb_mean": (
            [float(value) / float(visible_count) for value in visible_rgb_sum]
            if visible_count
            else None
        ),
    }
    for channel, total in enumerate(sums):
        stats[f"channel_{channel}_mean"] = float(total) / float(pixel_count)
        stats[f"channel_{channel}_low_51_ratio"] = float(low_51[channel]) / float(pixel_count)
    return coverage, stats


def _accessor(document: dict[str, Any], accessor_index: Any) -> dict[str, Any] | None:
    if isinstance(accessor_index, bool) or not isinstance(accessor_index, int):
        return None
    accessors = document.get("accessors", [])
    if accessor_index < 0 or accessor_index >= len(accessors):
        raise ValueError(f"GLB accessor index out of range: {accessor_index}")
    return accessors[accessor_index]


def _write_visual_report_artifacts(
    report: dict[str, Any],
    *,
    candidate_path: Path,
    reference_path: Path,
    output_dir: Path,
    candidate_base_color_png: bytes | None = None,
    reference_base_color_png: bytes | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_png = output_dir / "candidate_base_color.png"
    reference_png = output_dir / "reference_base_color.png"
    candidate_png.write_bytes(
        candidate_base_color_png
        if candidate_base_color_png is not None
        else glb_named_image_payload(candidate_path, "baseColorTexture")
    )
    reference_png.write_bytes(
        reference_base_color_png
        if reference_base_color_png is not None
        else glb_named_image_payload(reference_path, "baseColorTexture")
    )
    report_path = output_dir / "visual_parity.json"
    html_path = output_dir / "index.html"
    report["artifacts"] = {
        "report_json": str(report_path),
        "preview_html": str(html_path),
        "candidate_base_color_png": str(candidate_png),
        "reference_base_color_png": str(reference_png),
    }
    _write_json_atomic(report_path, report)
    html_path.write_text(_visual_report_html(report), encoding="utf-8")


def _visual_report_html(report: dict[str, Any]) -> str:
    summary = report["summary"]
    artifacts = report["artifacts"]
    status = "PASS" if summary["all_passed"] else "FAIL"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>mlx-spatial SpatialKit visual parity report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; color: #151515; }}
    main {{ max-width: 1080px; margin: 0 auto; }}
    .textures {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
    img {{ width: 100%; image-rendering: auto; border: 1px solid #bbb; background: #eee; }}
    code {{ background: #f1f1f1; padding: 2px 4px; border-radius: 3px; }}
  </style>
</head>
<body>
<main>
  <h1>mlx-spatial SpatialKit Visual Parity: {status}</h1>
  <p>Face ratio: <code>{summary["face_count_ratio"]:.6f}</code></p>
  <p>Base-color alpha coverage ratio: <code>{summary["base_color_alpha_coverage_ratio"]:.6f}</code></p>
  <p>Base-color visible RGB coverage ratio: <code>{summary["base_color_rgb_coverage_ratio"]:.6f}</code></p>
  <p>Base-color raw RGB footprint ratio: <code>{summary["base_color_raw_rgb_coverage_ratio"]:.6f}</code></p>
  <section class="textures">
    <figure>
      <img src="{escape(Path(artifacts["candidate_base_color_png"]).name)}" alt="candidate base color texture">
      <figcaption>candidate base color</figcaption>
    </figure>
    <figure>
      <img src="{escape(Path(artifacts["reference_base_color_png"]).name)}" alt="reference base color texture">
      <figcaption>reference base color</figcaption>
    </figure>
  </section>
  <p>Detailed machine-readable report: <a href="{escape(Path(artifacts["report_json"]).name)}">visual_parity.json</a></p>
</main>
</body>
</html>
"""


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _image_by_name(summary: dict[str, Any], name: str) -> dict[str, Any]:
    for image in summary.get("images", []):
        if image.get("name") == name:
            return image
    raise ValueError(f"GLB image summary not found: {name}")


def _ratio(numerator: Any, denominator: Any) -> float | None:
    if denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def _coverage_ratio(candidate_image: dict[str, Any], reference_image: dict[str, Any], key: str) -> float | None:
    candidate = candidate_image.get("coverage", {}).get(key)
    reference = reference_image.get("coverage", {}).get(key)
    return _ratio(candidate, reference)


def _reference_absent(reference_value: Any) -> bool:
    return reference_value in (None, 0, 0.0)


def _passes_ratio_when_reference_present(
    actual_ratio: float | None,
    reference_value: Any,
    required_min: float,
) -> bool:
    if _reference_absent(reference_value):
        return True
    return actual_ratio is not None and actual_ratio >= required_min


def _relative_ratio_ceiling(reference_ratio: Any, *, absolute: float, delta: float) -> float | None:
    if reference_ratio is None:
        return None
    return max(absolute, float(reference_ratio) + delta)


def _image_size(image: dict[str, Any]) -> dict[str, int | None]:
    coverage = image.get("coverage", {})
    return {
        "width": coverage.get("width"),
        "height": coverage.get("height"),
    }
