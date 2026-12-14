"""Zero-dependency glTF 2.0 binary Scene `.glb` exporter (point cloud + camera frustums)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from .coordinate_systems import OPENCV_Y_DOWN, vertices_to_gltf_y_up
from .export_utils import pad_glb_buffer
from .vggt_omega_export import select_vggt_omega_point_cloud
from .vggt_omega_geometry import closed_form_inverse_se3

_GLTF_MAGIC = 0x46546C67
_GLTF_VERSION = 2
_TARGET_ARRAY_BUFFER = 34962
_TARGET_ELEMENT_ARRAY_BUFFER = 34963
_COMPONENT_UNSIGNED_BYTE = 5121
_COMPONENT_UNSIGNED_SHORT = 5123
_COMPONENT_UNSIGNED_INT = 5125
_COMPONENT_FLOAT = 5126
_MODE_POINTS = 0
_MODE_TRIANGLES = 4
_MAX_U16_VERTICES = 65535  # glTF 2.0 §3.7.2.1 forbids 0xFFFF primitive restart in u16 indices.
_FLOAT32_MAX = float(np.finfo(np.float32).max)

# 16-stop Turbo sRGB LUT sampled monotonically across [0.08, 0.92] for per-camera frustums.
_TURBO_SRGB_LUT = np.array(
    [
        [0.18995, 0.07176, 0.23217],
        [0.25107, 0.25237, 0.63374],
        [0.27597, 0.45199, 0.92259],
        [0.18065, 0.64260, 0.96129],
        [0.10652, 0.78859, 0.80541],
        [0.19325, 0.89203, 0.59200],
        [0.41250, 0.96474, 0.37117],
        [0.64362, 0.98999, 0.23356],
        [0.82241, 0.94620, 0.20392],
        [0.95224, 0.84072, 0.22337],
        [0.99638, 0.69022, 0.20944],
        [0.98409, 0.50705, 0.13551],
        [0.92990, 0.32645, 0.05966],
        [0.83180, 0.18725, 0.02850],
        [0.69012, 0.09567, 0.01552],
        [0.47960, 0.01583, 0.01055],
    ],
    dtype=np.float64,
)

_FRUSTUM_WALL_TRIS = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [0, 4, 3],
        [0, 1, 4],
    ],
    dtype=np.int64,
)

_FRUSTUM_EDGE_PAIRS = (
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 1),
)


@dataclass(frozen=True)
class VggtOmegaSceneGlbStats:
    """Summary counters produced when serializing a VGGT-Omega scene `.glb`."""

    path: Path | None
    point_count: int
    camera_count: int
    frustum_depth: float
    byte_length: int
    align_to_frame0: bool


def _srgb_to_linear_u8_rgba(srgb_float: np.ndarray, *, alpha_u8: int = 255) -> np.ndarray:
    """Convert `[0, 1]` sRGB `(N, 3)` to 4-byte-aligned glTF linear `VEC4 UNSIGNED_BYTE`."""

    c = np.nan_to_num(np.asarray(srgb_float, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    c = np.clip(c, 0.0, 1.0)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    rgba = np.empty((c.shape[0], 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.rint(linear * 255.0), 0.0, 255.0).astype(np.uint8)
    rgba[:, 3] = np.uint8(alpha_u8)
    return rgba


def _turbo_camera_srgb(camera_count: int) -> np.ndarray:
    """Sample `camera_count` distinct sRGB colors monotonically across Turbo `[0.08, 0.92]`."""

    if camera_count <= 0:
        return np.empty((0, 3), dtype=np.float64)
    if camera_count == 1:
        t = np.array([0.08], dtype=np.float64)
    else:
        t = np.linspace(0.08, 0.92, num=camera_count, dtype=np.float64)
    scaled = t * (len(_TURBO_SRGB_LUT) - 1)
    lo = np.floor(scaled).astype(np.int64)
    hi = np.minimum(lo + 1, len(_TURBO_SRGB_LUT) - 1)
    frac = (scaled - lo)[:, None]
    return _TURBO_SRGB_LUT[lo] * (1.0 - frac) + _TURBO_SRGB_LUT[hi] * frac


def _compute_frustum_depth(
    points_xyz: np.ndarray,
    cam_centers: np.ndarray,
    *,
    frustum_scale: float,
) -> float:
    n_pts = int(points_xyz.shape[0])
    n_cams = int(cam_centers.shape[0])
    if n_pts >= 16:
        p95 = np.percentile(points_xyz, 95.0, axis=0)
        p05 = np.percentile(points_xyz, 5.0, axis=0)
        point_extent = float(np.linalg.norm(p95 - p05))
    elif n_pts > 0:
        point_extent = float(np.linalg.norm(points_xyz.max(axis=0) - points_xyz.min(axis=0)))
    else:
        point_extent = 0.0

    cam_extent = (
        float(np.linalg.norm(cam_centers.max(axis=0) - cam_centers.min(axis=0)))
        if n_cams >= 2
        else 0.0
    )

    if point_extent > 1e-4:
        scene_extent = max(point_extent, cam_extent)
    elif cam_extent > 1e-4:
        scene_extent = cam_extent
    elif n_pts > 0 and n_cams > 0:
        med_dist = float(np.median(np.linalg.norm(points_xyz - cam_centers[0:1], axis=-1)))
        scene_extent = med_dist if med_dist > 1e-4 else 1.0
    else:
        scene_extent = 1.0

    return float(np.clip(float(frustum_scale) * scene_extent, 1e-3, 1e3))


def _build_camera_frustum_meshes(
    *,
    cam_to_world: np.ndarray,
    intrinsics: np.ndarray,
    processed_size_hw: tuple[int, int],
    resized_sizes_hw: Sequence[tuple[int, int]],
    pad_top_left_hw: Sequence[tuple[int, int]],
    frustum_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build translucent wall faces and solid 3D prism border struts + up-fin in glTF Y-up."""

    num_cams = int(cam_to_world.shape[0])
    proc_h, proc_w = int(processed_size_hw[0]), int(processed_size_hw[1])
    cam_srgb = _turbo_camera_srgb(num_cams)
    cam_rgba = _srgb_to_linear_u8_rgba(cam_srgb, alpha_u8=255)

    face_pos_parts: list[np.ndarray] = []
    face_col_parts: list[np.ndarray] = []
    face_idx_parts: list[np.ndarray] = []

    strut_pos_parts: list[np.ndarray] = []
    strut_col_parts: list[np.ndarray] = []
    strut_idx_parts: list[np.ndarray] = []
    strut_vert_offset = 0

    strut_radius = max(0.025 * frustum_depth, 1e-5)
    ring_angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=np.float64)
    ring_cos = np.cos(ring_angles)
    ring_sin = np.sin(ring_angles)

    for cam_idx in range(num_cams):
        fx = max(float(intrinsics[cam_idx, 0, 0]), 1e-6)
        fy = max(float(intrinsics[cam_idx, 1, 1]), 1e-6)
        cx = float(intrinsics[cam_idx, 0, 2])
        cy = float(intrinsics[cam_idx, 1, 2])

        if cam_idx < len(resized_sizes_hw):
            res_h, res_w = int(resized_sizes_hw[cam_idx][0]), int(resized_sizes_hw[cam_idx][1])
            if cam_idx < len(pad_top_left_hw):
                pad_top, pad_left = int(pad_top_left_hw[cam_idx][0]), int(pad_top_left_hw[cam_idx][1])
            else:
                pad_top = (proc_h - res_h) // 2
                pad_left = (proc_w - res_w) // 2
            u_min = float(pad_left)
            u_max = float(pad_left + res_w)
            v_min = float(pad_top)
            v_max = float(pad_top + res_h)
        else:
            u_min, u_max = 0.0, float(proc_w)
            v_min, v_max = 0.0, float(proc_h)

        # Clamp extreme slopes (~84.3 deg half-FoV) so pathological synthetic cameras stay bounded.
        x_min = float(np.clip((u_min - cx) / fx, -10.0, 10.0)) * frustum_depth
        x_max = float(np.clip((u_max - cx) / fx, -10.0, 10.0)) * frustum_depth
        y_min = float(np.clip((v_min - cy) / fy, -10.0, 10.0)) * frustum_depth
        y_max = float(np.clip((v_max - cy) / fy, -10.0, 10.0)) * frustum_depth

        local_verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [x_min, y_min, frustum_depth],
                [x_max, y_min, frustum_depth],
                [x_max, y_max, frustum_depth],
                [x_min, y_max, frustum_depth],
            ],
            dtype=np.float64,
        )
        rot = cam_to_world[cam_idx, :3, :3].astype(np.float64)
        trans = cam_to_world[cam_idx, :3, 3].astype(np.float64)
        world_cv = local_verts @ rot.T + trans[None, :]
        world_gltf = vertices_to_gltf_y_up(
            world_cv,
            source_coordinate_system=OPENCV_Y_DOWN,
            dtype=np.float64,
        )

        color_row = cam_rgba[cam_idx]
        face_pos_parts.append(world_gltf.astype(np.float32))
        face_col_parts.append(np.broadcast_to(color_row[None, :], (5, 4)).copy())
        face_idx_parts.append(_FRUSTUM_WALL_TRIS + (cam_idx * 5))

        # 8 solid 3-sided prism struts along pyramid edges
        for a_idx, b_idx in _FRUSTUM_EDGE_PAIRS:
            pa = world_gltf[a_idx]
            pb = world_gltf[b_idx]
            edge_vec = pb - pa
            edge_len = float(np.linalg.norm(edge_vec))
            if edge_len < 1e-9:
                continue
            d_hat = edge_vec / edge_len
            ref = np.array([0.0, 1.0, 0.0]) if abs(d_hat[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            u_hat = np.cross(ref, d_hat)
            u_hat /= max(float(np.linalg.norm(u_hat)), 1e-12)
            v_hat = np.cross(d_hat, u_hat)

            ring = (ring_cos[:, None] * u_hat[None, :] + ring_sin[:, None] * v_hat[None, :]) * strut_radius
            verts_6 = np.concatenate((pa[None, :] + ring, pb[None, :] + ring), axis=0).astype(np.float32)
            tris_6 = np.array(
                [
                    [0, 1, 4],
                    [0, 4, 3],
                    [1, 2, 5],
                    [1, 5, 4],
                    [2, 0, 3],
                    [2, 3, 5],
                ],
                dtype=np.int64,
            )
            strut_pos_parts.append(verts_6)
            strut_col_parts.append(np.broadcast_to(color_row[None, :], (6, 4)).copy())
            strut_idx_parts.append(tris_6 + strut_vert_offset)
            strut_vert_offset += 6

        # Top-edge "up" orientation fin triangle so camera roll is readable at a glance
        v1, v2, v4 = world_gltf[1], world_gltf[2], world_gltf[4]
        top_span = v2 - v1
        up_span = v1 - v4  # in glTF Y-up, v1 (top-left) - v4 (bottom-left) points UP
        f0 = v1 + 0.35 * top_span
        f1 = v1 + 0.65 * top_span
        f2 = v1 + 0.50 * top_span + 0.16 * up_span
        fin_verts = np.stack((f0, f2, f1), axis=0).astype(np.float32)
        strut_pos_parts.append(fin_verts)
        strut_col_parts.append(np.broadcast_to(color_row[None, :], (3, 4)).copy())
        strut_idx_parts.append(np.array([[0, 1, 2]], dtype=np.int64) + strut_vert_offset)
        strut_vert_offset += 3

    face_pos = np.concatenate(face_pos_parts, axis=0)
    face_col = np.concatenate(face_col_parts, axis=0)
    face_idx = np.concatenate(face_idx_parts, axis=0).reshape(-1)

    strut_pos = np.concatenate(strut_pos_parts, axis=0)
    strut_col = np.concatenate(strut_col_parts, axis=0)
    strut_idx = np.concatenate(strut_idx_parts, axis=0).reshape(-1)
    return face_pos, face_col, face_idx, strut_pos, strut_col, strut_idx


def build_vggt_omega_scene_glb_payload(
    *,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    processed_size_hw: tuple[int, int],
    world_points: np.ndarray | None = None,
    colors_rgb_float: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    max_points: int | None = 500_000,
    selected_points_xyz: np.ndarray | None = None,
    selected_colors_rgb_float: np.ndarray | None = None,
    resized_sizes_hw: Sequence[tuple[int, int]] = (),
    pad_top_left_hw: Sequence[tuple[int, int]] = (),
    frustum_scale: float = 0.05,
    align_to_frame0: bool = False,
) -> tuple[bytes, VggtOmegaSceneGlbStats]:
    """Serialize a VGGT-Omega point cloud and colored camera frustums to a glTF 2.0 `.glb` payload."""

    if not math.isfinite(frustum_scale) or frustum_scale <= 0.0:
        raise ValueError(f"frustum_scale must be finite and positive, got {frustum_scale}")
    proc_h, proc_w = int(processed_size_hw[0]), int(processed_size_hw[1])
    if proc_h <= 0 or proc_w <= 0:
        raise ValueError(f"processed_size_hw must be positive, got {processed_size_hw}")

    ext = np.asarray(extrinsics, dtype=np.float64)
    intr = np.asarray(intrinsics, dtype=np.float64)
    if ext.ndim != 3 or ext.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"extrinsics must have shape (S, 3, 4) or (S, 4, 4), got {ext.shape}")
    if intr.ndim != 3 or intr.shape != (ext.shape[0], 3, 3):
        raise ValueError(f"intrinsics shape {intr.shape} does not match extrinsics {ext.shape}")
    num_cams = int(ext.shape[0])
    if not np.all(np.isfinite(ext)) or not np.all(np.isfinite(intr)):
        raise ValueError("extrinsics and intrinsics must be finite for Scene GLB export")
    if num_cams > 0:
        if float(np.max(np.abs(ext))) > _FLOAT32_MAX or float(np.max(np.abs(intr))) > _FLOAT32_MAX:
            raise ValueError("extrinsics and intrinsics exceed float32 range for Scene GLB export")
        if np.any(intr[:, 0, 0] <= 0.0) or np.any(intr[:, 1, 1] <= 0.0):
            raise ValueError("intrinsics focal lengths fx and fy must be positive for Scene GLB export")
    if len(resized_sizes_hw) > 0:
        if len(resized_sizes_hw) != num_cams:
            raise ValueError(
                f"resized_sizes_hw length ({len(resized_sizes_hw)}) must match camera count ({num_cams})"
            )
        for cam_i, hw in enumerate(resized_sizes_hw):
            if int(hw[0]) <= 0 or int(hw[1]) <= 0:
                raise ValueError(f"resized_sizes_hw[{cam_i}] must be positive, got {hw}")
    if len(pad_top_left_hw) > 0 and len(pad_top_left_hw) != num_cams:
        raise ValueError(
            f"pad_top_left_hw length ({len(pad_top_left_hw)}) must match camera count ({num_cams})"
        )

    if (selected_points_xyz is None) != (selected_colors_rgb_float is None):
        raise ValueError(
            "selected_points_xyz and selected_colors_rgb_float must be provided together"
        )
    if selected_points_xyz is not None and selected_colors_rgb_float is not None:
        pts_xyz = np.asarray(selected_points_xyz, dtype=np.float32)
        rgb_f = np.asarray(selected_colors_rgb_float, dtype=np.float32)
        if pts_xyz.ndim != 2 or pts_xyz.shape[1] != 3:
            raise ValueError(f"selected_points_xyz must have shape (N, 3), got {pts_xyz.shape}")
        if rgb_f.shape != pts_xyz.shape:
            raise ValueError(
                f"selected_colors_rgb_float shape {rgb_f.shape} does not match {pts_xyz.shape}"
            )
        finite_sel = np.all(np.isfinite(pts_xyz), axis=-1)
        if not np.all(finite_sel):
            pts_xyz = pts_xyz[finite_sel]
            rgb_f = rgb_f[finite_sel]
    elif any(arg is not None for arg in (world_points, colors_rgb_float, mask)):
        if world_points is None or colors_rgb_float is None or mask is None:
            raise ValueError(
                "world_points, colors_rgb_float, and mask must all be provided together"
            )
        pts_xyz, rgb_f = select_vggt_omega_point_cloud(
            world_points,
            colors_rgb_float,
            mask,
            max_points=max_points,
        )
    else:
        pts_xyz = np.empty((0, 3), dtype=np.float32)
        rgb_f = np.empty((0, 3), dtype=np.float32)

    point_count = int(pts_xyz.shape[0])
    if point_count == 0 and num_cams == 0:
        raise ValueError("cannot build Scene GLB with both 0 points and 0 cameras")

    if num_cams > 0:
        cam_to_world = _invert_extrinsics_f64(ext)
    else:
        cam_to_world = np.empty((0, 4, 4), dtype=np.float64)

    if align_to_frame0 and num_cams > 0:
        t_w2c_0 = np.eye(4, dtype=np.float64)
        t_w2c_0[:3, :4] = ext[0, :3, :4]
        cam_to_world = np.einsum("ij,sjk->sik", t_w2c_0, cam_to_world)
        if point_count > 0:
            rot0 = ext[0, :3, :3]
            trans0 = ext[0, :3, 3]
            pts_aligned_f64 = pts_xyz.astype(np.float64) @ rot0.T + trans0[None, :]
            if not np.all(np.isfinite(pts_aligned_f64)) or float(np.max(np.abs(pts_aligned_f64))) > _FLOAT32_MAX:
                raise ValueError("align_to_frame0 transformed points overflow float32 range")
            pts_xyz = pts_aligned_f64.astype(np.float32)

    if num_cams > 0 and (
        not np.all(np.isfinite(cam_to_world)) or float(np.max(np.abs(cam_to_world))) > _FLOAT32_MAX
    ):
        raise ValueError("camera-to-world transforms overflow float32 range for Scene GLB export")

    cam_centers = (
        cam_to_world[:, :3, 3].astype(np.float64) if num_cams > 0 else np.empty((0, 3), dtype=np.float64)
    )
    frustum_depth = _compute_frustum_depth(pts_xyz, cam_centers, frustum_scale=frustum_scale)

    bin_blob = bytearray()
    buffer_views: list[dict[str, object]] = []
    accessors: list[dict[str, object]] = []
    materials: list[dict[str, object]] = []
    meshes: list[dict[str, object]] = []
    nodes: list[dict[str, object]] = []
    root_children: list[int] = []

    def append_buffer_view(data_bytes: bytes, *, target: int) -> int:
        pad_glb_buffer(bin_blob, pad_byte=0)
        offset = len(bin_blob)
        bin_blob.extend(data_bytes)
        idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(data_bytes),
                "target": target,
            }
        )
        return idx

    def append_vec3_accessor(arr_f32: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr_f32, dtype="<f4")
        bv = append_buffer_view(arr.tobytes(), target=_TARGET_ARRAY_BUFFER)
        idx = len(accessors)
        accessors.append(
            {
                "bufferView": bv,
                "byteOffset": 0,
                "componentType": _COMPONENT_FLOAT,
                "count": int(arr.shape[0]),
                "type": "VEC3",
                "min": [float(v) for v in arr.min(axis=0)],
                "max": [float(v) for v in arr.max(axis=0)],
            }
        )
        return idx

    def append_color4_accessor(rgba_u8: np.ndarray) -> int:
        arr = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
        bv = append_buffer_view(arr.tobytes(), target=_TARGET_ARRAY_BUFFER)
        idx = len(accessors)
        accessors.append(
            {
                "bufferView": bv,
                "byteOffset": 0,
                "componentType": _COMPONENT_UNSIGNED_BYTE,
                "normalized": True,
                "count": int(arr.shape[0]),
                "type": "VEC4",
            }
        )
        return idx

    def append_index_accessor(indices_i64: np.ndarray, *, num_vertices: int) -> int:
        if num_vertices < _MAX_U16_VERTICES:
            arr = np.ascontiguousarray(indices_i64, dtype="<u2")
            comp = _COMPONENT_UNSIGNED_SHORT
        else:
            arr = np.ascontiguousarray(indices_i64, dtype="<u4")
            comp = _COMPONENT_UNSIGNED_INT
        bv = append_buffer_view(arr.tobytes(), target=_TARGET_ELEMENT_ARRAY_BUFFER)
        idx = len(accessors)
        accessors.append(
            {
                "bufferView": bv,
                "byteOffset": 0,
                "componentType": comp,
                "count": int(arr.shape[0]),
                "type": "SCALAR",
                "min": [int(arr.min())],
                "max": [int(arr.max())],
            }
        )
        return idx

    # Reserve node 0 as scene root
    nodes.append({"name": "VGGT_Omega_Scene", "children": root_children})

    # 1. Point cloud primitive (omitted cleanly when point_count == 0)
    if point_count > 0:
        pts_gltf = vertices_to_gltf_y_up(pts_xyz, source_coordinate_system=OPENCV_Y_DOWN)
        pts_rgba = _srgb_to_linear_u8_rgba(rgb_f, alpha_u8=255)
        pos_acc = append_vec3_accessor(pts_gltf)
        col_acc = append_color4_accessor(pts_rgba)

        pt_mat_idx = len(materials)
        materials.append(
            {
                "name": "PointCloudMaterial",
                "doubleSided": True,
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "extensions": {"KHR_materials_unlit": {}},
            }
        )
        pt_mesh_idx = len(meshes)
        meshes.append(
            {
                "name": "PointCloud",
                "primitives": [
                    {
                        "attributes": {"POSITION": pos_acc, "COLOR_0": col_acc},
                        "mode": _MODE_POINTS,
                        "material": pt_mat_idx,
                    }
                ],
            }
        )
        pt_node_idx = len(nodes)
        nodes.append({"name": "PointCloud", "mesh": pt_mesh_idx})
        root_children.append(pt_node_idx)

    # 2. Camera frustums (translucent side walls + solid 3D struts and up-orientation fin)
    if num_cams > 0:
        face_pos, face_col, face_idx, strut_pos, strut_col, strut_idx = _build_camera_frustum_meshes(
            cam_to_world=cam_to_world,
            intrinsics=intr,
            processed_size_hw=(proc_h, proc_w),
            resized_sizes_hw=resized_sizes_hw,
            pad_top_left_hw=pad_top_left_hw,
            frustum_depth=frustum_depth,
        )
        if not np.all(np.isfinite(face_pos)) or not np.all(np.isfinite(strut_pos)):
            raise ValueError("frustum vertex coordinates overflow float32 range for Scene GLB export")
        face_pos_acc = append_vec3_accessor(face_pos)
        face_col_acc = append_color4_accessor(face_col)
        face_idx_acc = append_index_accessor(face_idx, num_vertices=int(face_pos.shape[0]))

        strut_pos_acc = append_vec3_accessor(strut_pos)
        strut_col_acc = append_color4_accessor(strut_col)
        strut_idx_acc = append_index_accessor(strut_idx, num_vertices=int(strut_pos.shape[0]))

        face_mat_idx = len(materials)
        materials.append(
            {
                "name": "CameraFrustumFaceMaterial",
                "doubleSided": True,
                "alphaMode": "BLEND",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 0.22],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "extensions": {"KHR_materials_unlit": {}},
            }
        )
        strut_mat_idx = len(materials)
        materials.append(
            {
                "name": "CameraFrustumEdgeMaterial",
                "doubleSided": True,
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "extensions": {"KHR_materials_unlit": {}},
            }
        )
        cam_mesh_idx = len(meshes)
        meshes.append(
            {
                "name": "CameraFrustums",
                "primitives": [
                    {
                        "attributes": {"POSITION": face_pos_acc, "COLOR_0": face_col_acc},
                        "indices": face_idx_acc,
                        "mode": _MODE_TRIANGLES,
                        "material": face_mat_idx,
                    },
                    {
                        "attributes": {"POSITION": strut_pos_acc, "COLOR_0": strut_col_acc},
                        "indices": strut_idx_acc,
                        "mode": _MODE_TRIANGLES,
                        "material": strut_mat_idx,
                    },
                ],
            }
        )
        cam_node_idx = len(nodes)
        nodes.append({"name": "CameraFrustums", "mesh": cam_mesh_idx})
        root_children.append(cam_node_idx)

    pad_glb_buffer(bin_blob, pad_byte=0)

    document: dict[str, object] = {
        "asset": {
            "version": "2.0",
            "generator": "mlx-spatial VGGT-Omega",
        },
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"name": "VGGT_Omega_Scene", "nodes": [0]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = bytearray(
        json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    )
    pad_glb_buffer(json_bytes, pad_byte=0x20)

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", _GLTF_MAGIC, _GLTF_VERSION, total_length)
    json_chunk = struct.pack("<I4s", len(json_bytes), b"JSON") + bytes(json_bytes)
    bin_chunk = struct.pack("<I4s", len(bin_blob), b"BIN\x00") + bytes(bin_blob)
    payload = header + json_chunk + bin_chunk

    stats = VggtOmegaSceneGlbStats(
        path=None,
        point_count=point_count,
        camera_count=num_cams,
        frustum_depth=frustum_depth,
        byte_length=len(payload),
        align_to_frame0=bool(align_to_frame0),
    )
    return payload, stats


def export_vggt_omega_scene_glb(
    path: str | Path,
    *,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    processed_size_hw: tuple[int, int],
    world_points: np.ndarray | None = None,
    colors_rgb_float: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    max_points: int | None = 500_000,
    selected_points_xyz: np.ndarray | None = None,
    selected_colors_rgb_float: np.ndarray | None = None,
    resized_sizes_hw: Sequence[tuple[int, int]] = (),
    pad_top_left_hw: Sequence[tuple[int, int]] = (),
    frustum_scale: float = 0.05,
    align_to_frame0: bool = False,
) -> VggtOmegaSceneGlbStats:
    """Write a glTF 2.0 Scene `.glb` atomically to disk."""

    payload, stats = build_vggt_omega_scene_glb_payload(
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        processed_size_hw=processed_size_hw,
        world_points=world_points,
        colors_rgb_float=colors_rgb_float,
        mask=mask,
        max_points=max_points,
        selected_points_xyz=selected_points_xyz,
        selected_colors_rgb_float=selected_colors_rgb_float,
        resized_sizes_hw=resized_sizes_hw,
        pad_top_left_hw=pad_top_left_hw,
        frustum_scale=frustum_scale,
        align_to_frame0=align_to_frame0,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        os.replace(tmp_path, out_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    return VggtOmegaSceneGlbStats(
        path=out_path,
        point_count=stats.point_count,
        camera_count=stats.camera_count,
        frustum_depth=stats.frustum_depth,
        byte_length=stats.byte_length,
        align_to_frame0=stats.align_to_frame0,
    )


def _invert_extrinsics_f64(ext: np.ndarray) -> np.ndarray:
    """Invert `(S, 3, 4)` / `(S, 4, 4)` camera-from-world transforms in float64.

    Uses closed-form rigid SE(3) inversion for orthonormal rotations and falls back to
    exact 4x4 matrix inversion when non-orthogonal extrinsics are supplied.
    """

    rot = ext[:, :3, :3]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), rot.shape)
    ortho_err = float(np.max(np.abs(np.einsum("sji,sjk->sik", rot, rot) - eye)))
    if ortho_err <= 1e-4:
        return closed_form_inverse_se3(ext, dtype=np.float64)

    mats = np.broadcast_to(np.eye(4, dtype=np.float64), (ext.shape[0], 4, 4)).copy()
    mats[:, :3, :4] = ext[:, :3, :4]
    try:
        inv = np.linalg.inv(mats)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"extrinsics contain a singular transform: {error}") from error
    if not np.all(np.isfinite(inv)):
        raise ValueError("extrinsics inversion produced non-finite values")
    return inv


__all__ = [
    "VggtOmegaSceneGlbStats",
    "build_vggt_omega_scene_glb_payload",
    "export_vggt_omega_scene_glb",
]
