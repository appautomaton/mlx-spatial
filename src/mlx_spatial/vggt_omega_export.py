"""Lightweight scene bundle (`.npz`), camera JSON, and binary `.ply` exporters for VGGT-Omega."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def export_vggt_omega_cameras_json(
    path: str | Path,
    *,
    image_paths: Sequence[Path],
    original_sizes: Sequence[tuple[int, int]],
    resized_sizes: Sequence[tuple[int, int]],
    processed_size: tuple[int, int],
    pose_enc: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    precision: str,
    pixel_center_offset: float = 0.5,
) -> Path:
    """Write predicted OpenCV camera extrinsics, intrinsics, and 9D pose encodings to JSON."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for idx, img_path in enumerate(image_paths):
        frames.append(
            {
                "frame_index": idx,
                "image_path": str(img_path),
                "original_size_hw": list(original_sizes[idx]),
                "resized_size_hw": list(resized_sizes[idx]),
                "pose_enc": [float(v) for v in pose_enc[idx]],
                "extrinsics_w2c_3x4": [[float(v) for v in row] for row in extrinsics[idx]],
                "intrinsics_3x3": [[float(v) for v in row] for row in intrinsics[idx]],
            }
        )
    payload = {
        "model": "VGGT-Omega",
        "coordinate_convention": "opencv_camera_from_world",
        "pixel_center_offset": float(pixel_center_offset),
        "precision": precision,
        "processed_size_hw": [int(processed_size[0]), int(processed_size[1])],
        "frame_count": len(frames),
        "frames": frames,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def export_vggt_omega_scene_npz(
    path: str | Path,
    *,
    images_nhwc: np.ndarray,
    valid_masks: np.ndarray,
    pose_enc: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    depth: np.ndarray,
    depth_conf: np.ndarray,
    world_points: np.ndarray,
    image_paths: Sequence[Path],
) -> Path:
    """Write reconstructed multi-view geometry tensors to an uncompressed `.npz` bundle."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        images=np.asarray(images_nhwc, dtype=np.float32),
        valid_masks=np.asarray(valid_masks, dtype=np.bool_),
        pose_enc=np.asarray(pose_enc, dtype=np.float32),
        extrinsics=np.asarray(extrinsics, dtype=np.float32),
        intrinsics=np.asarray(intrinsics, dtype=np.float32),
        depth=np.asarray(depth, dtype=np.float32),
        depth_conf=np.asarray(depth_conf, dtype=np.float32),
        world_points=np.asarray(world_points, dtype=np.float32),
        image_paths=np.array([str(p) for p in image_paths]),
    )
    return out_path


def export_vggt_omega_point_cloud_ply(
    path: str | Path,
    *,
    world_points: np.ndarray,
    colors_rgb_float: np.ndarray,
    mask: np.ndarray,
    max_points: int | None = 500_000,
) -> tuple[Path, int]:
    """Write a binary little-endian colored `.ply` point cloud without third-party mesh deps."""

    pts = np.asarray(world_points, dtype=np.float32)
    rgb = np.asarray(colors_rgb_float, dtype=np.float32)
    keep = np.asarray(mask, dtype=np.bool_)

    if pts.ndim != 4 or pts.shape[-1] != 3:
        raise ValueError(f"world_points must have shape (S, H, W, 3), got {pts.shape}")
    if rgb.shape != pts.shape:
        raise ValueError(f"colors_rgb_float shape {rgb.shape} must match world_points {pts.shape}")
    if keep.shape != pts.shape[:3]:
        raise ValueError(f"mask shape {keep.shape} must match world_points spatial shape {pts.shape[:3]}")
    if max_points is not None and max_points <= 0:
        raise ValueError(f"max_points must be positive when set, got {max_points}")

    finite_xyz = np.all(np.isfinite(pts), axis=-1)
    selected_mask = keep & finite_xyz
    selected_pts = pts[selected_mask]
    safe_rgb = np.nan_to_num(rgb[selected_mask], nan=0.0, posinf=1.0, neginf=0.0)
    selected_rgb = np.clip(np.rint(safe_rgb * 255.0), 0.0, 255.0).astype(np.uint8)

    count = int(selected_pts.shape[0])
    if max_points is not None and count > max_points:
        indices = np.linspace(0, count - 1, num=max_points, dtype=np.int64)
        selected_pts = selected_pts[indices]
        selected_rgb = selected_rgb[indices]
        count = int(selected_pts.shape[0])

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    vertices = np.empty(count, dtype=vertex_dtype)
    if count > 0:
        vertices["x"] = selected_pts[:, 0]
        vertices["y"] = selected_pts[:, 1]
        vertices["z"] = selected_pts[:, 2]
        vertices["red"] = selected_rgb[:, 0]
        vertices["green"] = selected_rgb[:, 1]
        vertices["blue"] = selected_rgb[:, 2]

    with out_path.open("wb") as handle:
        handle.write(header)
        if count > 0:
            handle.write(vertices.tobytes())

    return out_path, count


__all__ = [
    "export_vggt_omega_cameras_json",
    "export_vggt_omega_point_cloud_ply",
    "export_vggt_omega_scene_npz",
]
