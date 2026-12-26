from __future__ import annotations

import json
import struct
from dataclasses import dataclass

from mlx_spatial.spatialkit.glb_compare import png_coverage as _spatialkit_png_coverage


@dataclass(frozen=True)
class PngCoverage:
    width: int
    height: int
    channels: int
    pixel_count: int
    alpha_nonzero_count: int
    rgb_nonzero_count: int

    @property
    def alpha_coverage_ratio(self) -> float:
        return self.alpha_nonzero_count / float(self.pixel_count)

    @property
    def rgb_coverage_ratio(self) -> float:
        return self.rgb_nonzero_count / float(self.pixel_count)


def glb_document_and_bin(payload: bytes) -> tuple[dict, bytes]:
    magic, version, total_length = struct.unpack_from("<III", payload, 0)
    assert magic == 0x46546C67
    assert version == 2
    assert total_length == len(payload)
    json_length, json_type = struct.unpack_from("<I4s", payload, 12)
    assert json_type == b"JSON"
    json_start = 20
    json_end = json_start + json_length
    document = json.loads(payload[json_start:json_end].rstrip(b" ").decode("utf-8"))
    bin_length, bin_type = struct.unpack_from("<I4s", payload, json_end)
    assert bin_type == b"BIN\x00"
    bin_start = json_end + 8
    assert bin_start + bin_length == len(payload)
    return document, payload[bin_start:]


def glb_image_payload(payload: bytes, image_name: str) -> bytes:
    document, bin_blob = glb_document_and_bin(payload)
    for image in document["images"]:
        if image.get("name") != image_name:
            continue
        view = document["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        return bin_blob[start:end]
    raise AssertionError(f"GLB image not found: {image_name}")


def png_coverage(png: bytes) -> PngCoverage:
    coverage = _spatialkit_png_coverage(png)
    return PngCoverage(
        width=coverage.width,
        height=coverage.height,
        channels=coverage.channels,
        pixel_count=coverage.pixel_count,
        alpha_nonzero_count=coverage.alpha_nonzero_count,
        rgb_nonzero_count=coverage.rgb_nonzero_count,
    )
