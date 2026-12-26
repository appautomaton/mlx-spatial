"""Lightweight scene bundle (`.npz`), camera/trace JSON, and binary `.ply` exporters for VGGT-Omega."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import secrets
import tempfile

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
    source_type: str = "images",
    source_video_path: Path | None = None,
    frame_timestamps_s: Sequence[float] = (),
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
        frame_entry: dict[str, object] = {
            "frame_index": idx,
            "image_path": str(img_path),
            "original_size_hw": [int(orig_h), int(orig_w)],
            "crop_box_xyxy": [int(v) for v in crop_box],
            "resized_size_hw": [res_h, res_w],
            "pad_top_left_hw": [int(pad_tl[0]), int(pad_tl[1])],
            "pose_enc": [float(v) for v in pose_enc[idx]],
            "extrinsics_w2c_3x4": [[float(v) for v in row] for row in extrinsics[idx]],
            "extrinsics_c2w_4x4": [[float(v) for v in row] for row in cam_to_world[idx]],
            "intrinsics_3x3": [[float(v) for v in row] for row in intrinsics[idx]],
        }
        if idx < len(frame_timestamps_s):
            frame_entry["timestamp_s"] = float(frame_timestamps_s[idx])
        frames.append(frame_entry)
    payload: dict[str, object] = {
        "model": "VGGT-Omega",
        "source_type": source_type,
        "coordinate_convention": "opencv_camera_from_world",
        "pixel_center_offset": float(pixel_center_offset),
        "precision": precision,
        "processed_size_hw": [int(processed_size[0]), int(processed_size[1])],
        "frame_count": len(frames),
        "frames": frames,
    }
    if source_video_path is not None:
        payload["source_video_path"] = str(source_video_path)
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


def _images_to_uint8(images_nhwc: np.ndarray) -> np.ndarray:
    """Convert `[0, 1]` float images to `uint8` frame-by-frame to avoid peak float32 copies."""

    images_arr = np.asarray(images_nhwc)
    if images_arr.dtype == np.uint8:
        return images_arr
    if np.issubdtype(images_arr.dtype, np.floating):
        if images_arr.ndim >= 2 and images_arr.shape[0] > 0:
            out = np.empty(images_arr.shape, dtype=np.uint8)
            scale = np.float32(255.0)
            for idx in range(images_arr.shape[0]):
                frame = np.nan_to_num(
                    np.asarray(images_arr[idx], dtype=np.float32),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                )
                frame *= scale
                np.rint(frame, out=frame)
                np.clip(frame, 0.0, 255.0, out=frame)
                out[idx] = frame.astype(np.uint8)
            return out
        clean = np.nan_to_num(
            np.asarray(images_arr, dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        return np.clip(np.rint(clean * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    return np.clip(images_arr, 0, 255).astype(np.uint8)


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
    world_points: np.ndarray | None = None,
    pixel_center_offset: float = 0.5,
    image_paths: Sequence[Path],
) -> Path:
    """Write reconstructed multi-view geometry tensors to an atomic compressed `.npz` bundle.

    Stores `images` compactly as `uint8` (`0..255`) and omits recomputable `world_points`
    (accepted optionally for backward compatibility). Use `unproject_depth_to_world_points`
    with the saved `depth`, `extrinsics`, `intrinsics`, and `pixel_center_offset` to
    reconstruct `world_points` deterministically.
    """

    _ = world_points
    if isinstance(pixel_center_offset, bool) or not math.isfinite(pixel_center_offset):
        raise ValueError(f"pixel_center_offset must be finite, got {pixel_center_offset}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images_u8 = _images_to_uint8(images_nhwc)

    tmp_path: Path | None = None
    replaced = False
    try:
        # Open via os.O_CREAT | os.O_EXCL with mode 0o666 so the OS applies the
        # process umask thread-safely (matching sibling cameras.json / points.ply).
        for _ in range(16):
            candidate = out_path.parent / f".{out_path.name}.{secrets.token_hex(8)}.npz"
            try:
                fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
                tmp_path = candidate
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f"could not create unique temporary file for {out_path}")

        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(
                handle,
                images=images_u8,
                valid_masks=np.asarray(valid_masks, dtype=np.bool_),
                pose_enc=np.asarray(pose_enc, dtype=np.float32),
                extrinsics=np.asarray(extrinsics, dtype=np.float32),
                intrinsics=np.asarray(intrinsics, dtype=np.float32),
                depth=np.asarray(depth, dtype=np.float32),
                depth_conf=np.asarray(depth_conf, dtype=np.float32),
                pixel_center_offset=np.asarray(pixel_center_offset, dtype=np.float32),
                image_paths=np.array([str(p) for p in image_paths]),
            )
        tmp_path.replace(out_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)
    return out_path


def select_vggt_omega_point_cloud(
    world_points: np.ndarray,
    colors_rgb_float: np.ndarray,
    mask: np.ndarray,
    *,
    max_points: int | None = 500_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Select finite masked `(N, 3)` XYZ and sanitized `[0, 1]` sRGB arrays in one pass.

    Subsamples flat indices *before* gathering coordinates and RGB so large multi-view
    clouds avoid materializing millions of discarded points. Uses deterministic stratified
    bin sampling to eliminate raster scanline Moire aliasing.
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
    if count == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
        )

    if max_points is not None and count > max_points:
        edges = (np.arange(max_points + 1, dtype=np.int64) * count) // max_points
        lo = edges[:-1]
        hi = edges[1:]
        offsets = np.random.default_rng(0).integers(0, hi - lo)
        flat_idx = flat_idx[lo + offsets]

    selected_pts = np.ascontiguousarray(pts.reshape(-1, 3)[flat_idx], dtype=np.float32)
    selected_rgb = np.nan_to_num(
        rgb.reshape(-1, 3)[flat_idx], nan=0.0, posinf=1.0, neginf=0.0
    )
    selected_rgb = np.clip(selected_rgb, 0.0, 1.0).astype(np.float32, copy=False)
    return selected_pts, np.ascontiguousarray(selected_rgb)


def write_vggt_omega_binary_ply(
    path: str | Path,
    points_xyz: np.ndarray,
    colors_rgb_u8: np.ndarray,
    *,
    include_normals: bool = False,
) -> tuple[Path, int]:
    """Write a binary little-endian `.ply` atomically from pre-selected `(N, 3)` arrays."""

    pts = np.asarray(points_xyz, dtype=np.float32)
    rgb = np.asarray(colors_rgb_u8, dtype=np.uint8)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points_xyz must have shape (N, 3), got {pts.shape}")
    if rgb.shape != pts.shape:
        raise ValueError(f"colors_rgb_u8 shape {rgb.shape} must match points_xyz {pts.shape}")

    count = int(pts.shape[0])
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    normal_lines = "property float nx\nproperty float ny\nproperty float nz\n" if include_normals else ""
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"{normal_lines}"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    fields: list[tuple[str, str]] = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if include_normals:
        fields.extend([("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])
    fields.extend([("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex_dtype = np.dtype(fields)

    vertices = np.empty(count, dtype=vertex_dtype)
    if count > 0:
        vertices["x"] = pts[:, 0]
        vertices["y"] = pts[:, 1]
        vertices["z"] = pts[:, 2]
        if include_normals:
            vertices["nx"] = 0.0
            vertices["ny"] = 0.0
            vertices["nz"] = 0.0
        vertices["red"] = rgb[:, 0]
        vertices["green"] = rgb[:, 1]
        vertices["blue"] = rgb[:, 2]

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
            handle.write(header)
            if count > 0:
                handle.write(memoryview(vertices))
        os.replace(tmp_path, out_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    return out_path, count


def export_vggt_omega_point_cloud_ply(
    path: str | Path,
    *,
    world_points: np.ndarray | None = None,
    colors_rgb_float: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    max_points: int | None = 500_000,
    selected_points_xyz: np.ndarray | None = None,
    selected_colors_rgb_float: np.ndarray | None = None,
    include_normals: bool = False,
) -> tuple[Path, int]:
    """Write a binary little-endian colored `.ply` point cloud without third-party mesh deps."""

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
                f"selected_colors_rgb_float shape {rgb_f.shape} must match {pts_xyz.shape}"
            )
        finite_sel = np.all(np.isfinite(pts_xyz), axis=-1)
        if not np.all(finite_sel):
            pts_xyz = pts_xyz[finite_sel]
            rgb_f = rgb_f[finite_sel]
        rgb_f = np.clip(
            np.nan_to_num(rgb_f, nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
    else:
        if world_points is None or colors_rgb_float is None or mask is None:
            raise ValueError(
                "pass either (world_points, colors_rgb_float, mask) or "
                "(selected_points_xyz, selected_colors_rgb_float)"
            )
        pts_xyz, rgb_f = select_vggt_omega_point_cloud(
            world_points,
            colors_rgb_float,
            mask,
            max_points=max_points,
        )

    rgb_u8 = np.clip(np.rint(rgb_f * 255.0), 0.0, 255.0).astype(np.uint8)
    return write_vggt_omega_binary_ply(
        path,
        pts_xyz,
        rgb_u8,
        include_normals=include_normals,
    )


__all__ = [
    "export_vggt_omega_cameras_json",
    "export_vggt_omega_point_cloud_ply",
    "export_vggt_omega_scene_npz",
    "export_vggt_omega_trace_json",
    "select_vggt_omega_point_cloud",
    "write_vggt_omega_binary_ply",
]
