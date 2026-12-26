"""Model-neutral decoded O-Voxel artifact writers and in-memory builders."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np

if TYPE_CHECKING:
    from .spatialkit.contracts import DecodedOVoxelInputs


@dataclass(frozen=True)
class DecodedOVoxelShapeArtifact:
    """Written decoded FlexiDualGrid field bundle."""

    path: Path
    coordinates_shape: tuple[int, int]
    fields_shape: tuple[int, int]
    subdivision_shapes: tuple[tuple[int, int], ...]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class DecodedOVoxelTextureArtifact:
    """Written decoded PBR voxel bundle."""

    path: Path
    coordinates_shape: tuple[int, int]
    attributes_shape: tuple[int, int]
    spatial_shape: tuple[int, int, int]
    batch_size: int
    decode_resolution: int | None
    voxel_size: float | None
    metadata: dict[str, Any]


def write_decoded_ovoxel_shape_npz(
    path: str | Path,
    coordinates: mx.array | np.ndarray,
    fields: mx.array | np.ndarray,
    *,
    subdivisions: tuple[mx.array | np.ndarray, ...] = (),
    metadata: dict[str, Any] | None = None,
) -> DecodedOVoxelShapeArtifact:
    """Write decoded FlexiDualGrid coordinates and fields to an NPZ bundle."""

    coordinates_array, fields_array, subdivision_shapes, payload_metadata = _prepare_decoded_ovoxel_shape(
        coordinates,
        fields,
        subdivisions=subdivisions,
        metadata=metadata,
    )
    subdivision_arrays = tuple(_float32_array(subdivision) for subdivision in subdivisions)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "coordinates": coordinates_array,
        "fields": fields_array,
        "metadata_json": json.dumps(payload_metadata, sort_keys=True, default=str),
    }
    payload.update(
        {
            f"subdivision_{index}": subdivision
            for index, subdivision in enumerate(subdivision_arrays)
        }
    )
    _write_npz_atomic(output, payload)
    return DecodedOVoxelShapeArtifact(
        path=output,
        coordinates_shape=tuple(int(dim) for dim in coordinates_array.shape),
        fields_shape=tuple(int(dim) for dim in fields_array.shape),
        subdivision_shapes=subdivision_shapes,
        metadata=payload_metadata,
    )


def write_decoded_ovoxel_texture_npz(
    path: str | Path,
    coordinates: mx.array | np.ndarray,
    attributes: mx.array | np.ndarray,
    *,
    spatial_shape: tuple[int, int, int],
    batch_size: int,
    decode_resolution: int | None,
    voxel_size: float | None,
    metadata: dict[str, Any] | None = None,
) -> DecodedOVoxelTextureArtifact:
    """Write decoded PBR voxel coordinates and attributes to an NPZ bundle."""

    (
        coordinates_array,
        attributes_array,
        normalized_spatial_shape,
        normalized_batch_size,
        normalized_decode_resolution,
        normalized_voxel_size,
        payload_metadata,
    ) = _prepare_decoded_ovoxel_texture(
        coordinates,
        attributes,
        spatial_shape=spatial_shape,
        batch_size=batch_size,
        decode_resolution=decode_resolution,
        voxel_size=voxel_size,
        metadata=metadata,
    )

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_npz_atomic(
        output,
        {
            "coordinates": coordinates_array,
            "attributes": attributes_array,
            "spatial_shape": np.array(normalized_spatial_shape, dtype=np.int32),
            "batch_size": np.array(normalized_batch_size, dtype=np.int32),
            "decode_resolution": np.array(
                -1 if normalized_decode_resolution is None else normalized_decode_resolution,
                dtype=np.int32,
            ),
            "voxel_size": np.array(
                np.nan if normalized_voxel_size is None else normalized_voxel_size,
                dtype=np.float32,
            ),
            "metadata_json": json.dumps(payload_metadata, sort_keys=True, default=str),
        },
    )
    return DecodedOVoxelTextureArtifact(
        path=output,
        coordinates_shape=tuple(int(dim) for dim in coordinates_array.shape),
        attributes_shape=tuple(int(dim) for dim in attributes_array.shape),
        spatial_shape=normalized_spatial_shape,
        batch_size=normalized_batch_size,
        decode_resolution=normalized_decode_resolution,
        voxel_size=normalized_voxel_size,
        metadata=payload_metadata,
    )


def build_in_memory_decoded_ovoxel(
    *,
    shape_coordinates: mx.array | np.ndarray,
    shape_fields: mx.array | np.ndarray,
    texture_coordinates: mx.array | np.ndarray,
    texture_attributes: mx.array | np.ndarray,
    texture_spatial_shape: tuple[int, int, int],
    texture_batch_size: int,
    texture_decode_resolution: int | None,
    texture_voxel_size: float | None,
    shape_subdivisions: tuple[mx.array | np.ndarray, ...] = (),
    shape_metadata: dict[str, Any] | None = None,
    texture_metadata: dict[str, Any] | None = None,
) -> "DecodedOVoxelInputs":
    """Build a validated in-memory SpatialKit O-Voxel input bundle without disk I/O.

    ``shape_subdivisions`` is optional metadata only and is omitted by default
    because SpatialKit does not consume shape subdivisions in memory.
    """

    shape_coords_np, shape_fields_np, _, normalized_shape_metadata = _prepare_decoded_ovoxel_shape(
        shape_coordinates,
        shape_fields,
        subdivisions=shape_subdivisions,
        metadata=shape_metadata,
    )
    (
        tex_coords_np,
        tex_attrs_np,
        normalized_spatial_shape,
        normalized_batch_size,
        normalized_decode_resolution,
        normalized_voxel_size,
        normalized_texture_metadata,
    ) = _prepare_decoded_ovoxel_texture(
        texture_coordinates,
        texture_attributes,
        spatial_shape=texture_spatial_shape,
        batch_size=texture_batch_size,
        decode_resolution=texture_decode_resolution,
        voxel_size=texture_voxel_size,
        metadata=texture_metadata,
    )
    from .spatialkit.contracts import build_decoded_ovoxel_inputs

    return build_decoded_ovoxel_inputs(
        shape_coords_np,
        shape_fields_np,
        tex_coords_np,
        tex_attrs_np,
        shape_metadata=normalized_shape_metadata,
        texture_metadata=normalized_texture_metadata,
        texture_spatial_shape=normalized_spatial_shape,
        texture_batch_size=normalized_batch_size,
        texture_decode_resolution=normalized_decode_resolution,
        texture_voxel_size=normalized_voxel_size,
    )


def _prepare_decoded_ovoxel_shape(
    coordinates: mx.array | np.ndarray,
    fields: mx.array | np.ndarray,
    *,
    subdivisions: tuple[mx.array | np.ndarray, ...] = (),
    metadata: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[int, ...], ...], dict[str, Any]]:
    coordinates_array = _int32_coordinates(coordinates, label="shape decoder")
    fields_array = _float32_array(fields)
    if coordinates_array.ndim != 2 or coordinates_array.shape[1] != 4:
        raise ValueError(f"shape decoder coordinates must have shape (n, 4), got {coordinates_array.shape}")
    if fields_array.ndim != 2 or fields_array.shape[1] != 7:
        raise ValueError(f"shape decoder fields must have shape (n, 7), got {fields_array.shape}")
    if fields_array.shape[0] != coordinates_array.shape[0]:
        raise ValueError(
            "shape decoder coordinate/field token mismatch: "
            f"coordinates={coordinates_array.shape[0]} fields={fields_array.shape[0]}"
        )
    subdivision_shapes = tuple(
        tuple(int(dim) for dim in (subdivision.shape if hasattr(subdivision, "shape") else _array(subdivision).shape))
        for subdivision in subdivisions
    )
    payload_metadata = {
        "stage": "shape_decoder_fields",
        "coordinate_order": "batch,z,y,x",
        "coordinates_shape": tuple(int(dim) for dim in coordinates_array.shape),
        "fields_shape": tuple(int(dim) for dim in fields_array.shape),
        "field_channels": "FlexiDualGrid decoder output, 7 channels",
        "subdivision_shapes": subdivision_shapes,
        **(metadata or {}),
    }
    return (
        coordinates_array,
        fields_array,
        subdivision_shapes,
        payload_metadata,
    )


def _prepare_decoded_ovoxel_texture(
    coordinates: mx.array | np.ndarray,
    attributes: mx.array | np.ndarray,
    *,
    spatial_shape: tuple[int, int, int],
    batch_size: int,
    decode_resolution: int | None,
    voxel_size: float | None,
    metadata: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], int, int | None, float | None, dict[str, Any]]:
    coordinates_array = _int32_coordinates(coordinates, label="texture decoder")
    attributes_array = _float32_array(attributes)
    if coordinates_array.ndim != 2 or coordinates_array.shape[1] != 4:
        raise ValueError(f"texture decoder coordinates must have shape (n, 4), got {coordinates_array.shape}")
    if attributes_array.ndim != 2 or attributes_array.shape[1] != 6:
        raise ValueError(f"texture decoder attributes must have shape (n, 6), got {attributes_array.shape}")
    if attributes_array.shape[0] != coordinates_array.shape[0]:
        raise ValueError(
            "texture decoder coordinate/attribute token mismatch: "
            f"coordinates={coordinates_array.shape[0]} attributes={attributes_array.shape[0]}"
        )
    normalized_spatial_shape = tuple(int(dim) for dim in spatial_shape)
    if len(normalized_spatial_shape) != 3 or any(dim <= 0 for dim in normalized_spatial_shape):
        raise ValueError(f"texture decoder spatial_shape must contain three positive dims, got {spatial_shape}")
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("texture decoder batch_size must be positive")
    normalized_batch_size = int(batch_size)
    normalized_decode_resolution: int | None = None
    if decode_resolution is not None:
        if isinstance(decode_resolution, bool) or int(decode_resolution) <= 0:
            raise ValueError(f"texture decoder decode_resolution must be positive, got {decode_resolution}")
        normalized_decode_resolution = int(decode_resolution)
    normalized_voxel_size: float | None = None
    if voxel_size is not None:
        if isinstance(voxel_size, bool):
            raise ValueError(f"texture decoder voxel_size must be positive and finite, got {voxel_size}")
        voxel_size_value = float(voxel_size)
        if not math.isfinite(voxel_size_value) or voxel_size_value <= 0.0:
            raise ValueError(f"texture decoder voxel_size must be positive and finite, got {voxel_size}")
        normalized_voxel_size = voxel_size_value
    payload_metadata = {
        "stage": "texture_decoder_pbr",
        "coordinate_order": "batch,z,y,x",
        "coordinates_shape": tuple(int(dim) for dim in coordinates_array.shape),
        "attributes_shape": tuple(int(dim) for dim in attributes_array.shape),
        "attribute_channels": ("base_color_r", "base_color_g", "base_color_b", "metallic", "roughness", "alpha"),
        "spatial_shape": normalized_spatial_shape,
        "batch_size": normalized_batch_size,
        "decode_resolution": normalized_decode_resolution,
        "voxel_size": normalized_voxel_size,
        **(metadata or {}),
    }
    return (
        coordinates_array,
        attributes_array,
        normalized_spatial_shape,
        normalized_batch_size,
        normalized_decode_resolution,
        normalized_voxel_size,
        payload_metadata,
    )


def _array(value: mx.array | np.ndarray) -> np.ndarray:
    if isinstance(value, mx.array) and value.dtype == mx.bfloat16:
        value = value.astype(mx.float32)
    return np.asarray(value)


def _float32_array(value: mx.array | np.ndarray) -> np.ndarray:
    return _array(value).astype(np.float32, copy=False)


def _int32_coordinates(value: mx.array | np.ndarray, *, label: str) -> np.ndarray:
    array = _array(value)
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{label} coordinates must have integer dtype, got {array.dtype}")
    if array.dtype == np.int32:
        return array
    if array.size > 0:
        limits = np.iinfo(np.int32)
        if int(array.min()) < limits.min or int(array.max()) > limits.max:
            raise ValueError(f"{label} coordinates exceed int32 range")
    return array.astype(np.int32, copy=False)


def _write_npz_atomic(output: Path, payload: dict[str, Any]) -> None:
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()


__all__ = [
    "DecodedOVoxelShapeArtifact",
    "DecodedOVoxelTextureArtifact",
    "build_in_memory_decoded_ovoxel",
    "write_decoded_ovoxel_shape_npz",
    "write_decoded_ovoxel_texture_npz",
]
