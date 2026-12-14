"""Lightweight scene bundle (`.npz`), camera/trace JSON, and binary `.ply` exporters for VGGT-Omega."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np

from .vggt_omega_geometry import closed_form_inverse_se3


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
    crop_boxes_xyxy: Sequence[tuple[int, int, int, int]] = (),
    pad_top_left_hw: Sequence[tuple[int, int]] = (),
) -> Path:
    """Write predicted OpenCV extrinsics (w2c + c2w), intrinsics, and crop/pad metadata to JSON."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cam_to_world = closed_form_inverse_se3(extrinsics)
    frames = []
    for idx, img_path in enumerate(image_paths):
        orig_h, orig_w = original_sizes[idx]
        crop_box = (
            list(crop_boxes_xyxy[idx])
            if idx < len(crop_boxes_xyxy)
            else [0, 0, int(orig_w), int(orig_h)]
        )
        res_h, res_w = int(resized_sizes[idx][0]), int(resized_sizes[idx][1])
        pad_tl = (
            list(pad_top_left_hw[idx])
            if idx < len(pad_top_left_hw)
            else [(int(processed_size[0]) - res_h) // 2, (int(processed_size[1]) - res_w) // 2]
        )
        frames.append(
            {
                "frame_index": idx,
                "image_path": str(img_path),
                "original_size_hw": [int(orig_h), int(orig_w)],
                "crop_box_xyxy": [int(v) for v in crop_box],
                "resized_size_hw": [int(resized_sizes[idx][0]), int(resized_sizes[idx][1])],
                "pad_top_left_hw": [int(pad_tl[0]), int(pad_tl[1])],
                "pose_enc": [float(v) for v in pose_enc[idx]],
                "extrinsics_w2c_3x4": [[float(v) for v in row] for row in extrinsics[idx]],
                "extrinsics_c2w_4x4": [[float(v) for v in row] for row in cam_to_world[idx]],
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


def export_vggt_omega_trace_json(
    path: str | Path,
    trace_payload: Mapping[str, object],
) -> Path:
    """Write VGGT-Omega run trace metadata to JSON."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dict(trace_payload), indent=2) + "\n", encoding="utf-8")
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
    """Write a binary little-endian colored `.ply` point cloud via index-first subsampling.

    Subsamples flat indices *before* gathering coordinates and quantizing RGB so large
    multi-view clouds avoid materializing millions of discarded points. Uses deterministic
    stratified bin sampling to eliminate raster scanline Moire aliasing.
    """

    pts = np.asarray(world_points, dtype=np.float32)
    rgb = np.asarray(colors_rgb_float, dtype=np.float32)
    keep = np.asarray(mask, dtype=np.bool_)

    if pts.ndim != 4 or pts.shape[-1] != 3:
        raise ValueError(f"world_points must have shape (S, H, W, 3), got {pts.shape}")
    if rgb.shape != pts.shape:
        raise ValueError(f"colors_rgb_float shape {rgb.shape} must match world_points {pts.shape}")
    if keep.shape != pts.shape[:3]:
        raise ValueError(
            f"mask shape {keep.shape} must match world_points spatial shape {pts.shape[:3]}"
        )
    if max_points is not None and max_points <= 0:
        raise ValueError(f"max_points must be positive when set, got {max_points}")

    finite_xyz = np.all(np.isfinite(pts), axis=-1)
    flat_idx = np.flatnonzero((keep & finite_xyz).reshape(-1))
    count = int(flat_idx.size)

    if max_points is not None and count > max_points:
        edges = (np.arange(max_points + 1, dtype=np.int64) * count) // max_points
        lo = edges[:-1]
        hi = edges[1:]
        offsets = np.random.default_rng(0).integers(0, hi - lo)
        flat_idx = flat_idx[lo + offsets]
        count = int(flat_idx.size)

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
        selected_pts = pts.reshape(-1, 3)[flat_idx]
        selected_rgb_f = rgb.reshape(-1, 3)[flat_idx]
        safe_rgb = np.nan_to_num(selected_rgb_f, nan=0.0, posinf=1.0, neginf=0.0)
        selected_rgb = np.clip(np.rint(safe_rgb * 255.0), 0.0, 255.0).astype(np.uint8)
        vertices["x"] = selected_pts[:, 0]
        vertices["y"] = selected_pts[:, 1]
        vertices["z"] = selected_pts[:, 2]
        vertices["red"] = selected_rgb[:, 0]
        vertices["green"] = selected_rgb[:, 1]
        vertices["blue"] = selected_rgb[:, 2]

    with out_path.open("wb") as handle:
        handle.write(header)
        if count > 0:
            handle.write(memoryview(vertices))

    return out_path, count


__all__ = [
    "export_vggt_omega_cameras_json",
    "export_vggt_omega_point_cloud_ply",
    "export_vggt_omega_scene_npz",
    "export_vggt_omega_trace_json",
]
