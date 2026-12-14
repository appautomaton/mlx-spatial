"""Coordinate-system conversions shared by model export adapters."""

from __future__ import annotations

import numpy as np


GLTF_Y_UP = "gltf-y-up"
TRELLIS_Z_UP = "trellis-z-up"
OPENCV_Y_DOWN = "opencv-y-down"
SUPPORTED_SOURCE_COORDINATE_SYSTEMS = (GLTF_Y_UP, TRELLIS_Z_UP, OPENCV_Y_DOWN)


def vertices_to_gltf_y_up(
    vertices: np.ndarray,
    *,
    source_coordinate_system: str,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Return vertices expressed in glTF's right-handed Y-up convention.

    TRELLIS uses a right-handed Z-up model space. Its reference exporter maps
    ``(x, y, z)`` to ``(x, z, -y)`` before serializing a GLB. The transform is
    a proper rotation, so face winding and UV coordinates remain unchanged.
    """

    values = np.asarray(vertices, dtype=dtype)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"vertices must have shape (num_vertices, 3), got {values.shape}")
    if source_coordinate_system not in SUPPORTED_SOURCE_COORDINATE_SYSTEMS:
        raise ValueError(
            "source_coordinate_system must be one of "
            f"{SUPPORTED_SOURCE_COORDINATE_SYSTEMS}, got {source_coordinate_system!r}"
        )
    if source_coordinate_system == GLTF_Y_UP:
        return np.ascontiguousarray(values)
    if source_coordinate_system == OPENCV_Y_DOWN:
        converted = np.empty_like(values)
        converted[:, 0] = values[:, 0]
        converted[:, 1] = -values[:, 1]
        converted[:, 2] = -values[:, 2]
        return np.ascontiguousarray(converted)

    converted = np.empty_like(values)
    converted[:, 0] = values[:, 0]
    converted[:, 1] = values[:, 2]
    converted[:, 2] = -values[:, 1]
    return np.ascontiguousarray(converted)
