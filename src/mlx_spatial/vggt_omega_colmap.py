"""COLMAP sparse reconstruction exporter (`colmap/sparse/0/`) for VGGT-Omega."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import tempfile

import numpy as np

from .vggt_omega_export import select_vggt_omega_point_cloud, write_vggt_omega_binary_ply
from .vggt_omega_geometry import mat_to_quat, remap_vggt_omega_intrinsics_for_colmap

VGGT_OMEGA_COLMAP_SPACES = ("original", "processed")
_POINTS3D_TXT_CHUNK_ROWS = 20_000


@dataclass(frozen=True)
class VggtOmegaColmapExportStats:
    """File paths and counters for one COLMAP sparse export."""

    sparse_dir: Path
    cameras_txt: Path
    images_txt: Path
    points3d_txt: Path
    points3d_ply: Path
    camera_count: int
    image_count: int
    point_count: int
    space: str
    image_names: tuple[str, ...]


def resolve_colmap_image_names(image_paths: Sequence[str | Path]) -> tuple[str, ...]:
    """Produce collision-free POSIX relative image names for COLMAP `images.txt`.

    Uses basenames when all basenames are unique (case-insensitively for macOS APFS safety);
    otherwise computes common-parent POSIX relative paths and falls back to index-prefixed
    names if identical paths repeat.
    """

    if not image_paths:
        return ()

    normalized: list[Path] = []
    synthetic_flags: list[bool] = []
    for idx, raw in enumerate(image_paths):
        # Strip ASCII control characters (including \r, \n, \t) that corrupt COLMAP images.txt.
        text = "".join(ch for ch in str(raw) if ord(ch) >= 32).strip()
        candidate_path = Path(text) if text else Path("")
        if (
            not text
            or (text.startswith("<") and text.endswith(">"))
            or candidate_path.name in ("", ".", "..")
        ):
            normalized.append(Path(f"frame_{idx:06d}.png"))
            synthetic_flags.append(True)
        else:
            normalized.append(candidate_path)
            synthetic_flags.append(False)

    basenames = [p.name for p in normalized]
    if len({name.lower() for name in basenames}) == len(basenames):
        return tuple(basenames)

    real_parents = [
        str(p.parent.resolve()) if not is_syn else ""
        for p, is_syn in zip(normalized, synthetic_flags, strict=True)
    ]
    non_empty_parents = [parent for parent in real_parents if parent]
    common_root = ""
    if non_empty_parents:
        try:
            common_root = os.path.commonpath(non_empty_parents)
        except ValueError:
            common_root = ""

    rel_names: list[str] = []
    for p, is_syn in zip(normalized, synthetic_flags, strict=True):
        if is_syn:
            rel_names.append(p.name)
            continue
        if common_root:
            try:
                rel = os.path.relpath(str(p.resolve()), common_root)
                rel_posix = PurePosixPath(*Path(rel).parts).as_posix()
                rel_names.append(rel_posix)
                continue
            except ValueError:
                pass
        rel_names.append(PurePosixPath(*p.parts).as_posix().lstrip("/"))

    if len({name.lower() for name in rel_names}) == len(rel_names):
        return tuple(rel_names)

    # Identical path repeated across frames: disambiguate deterministically without collisions.
    seen_lower: set[str] = set()
    unique_names: list[str] = []
    for idx, rel_name in enumerate(rel_names):
        candidate = rel_name
        suffix = 0
        while candidate.lower() in seen_lower:
            if suffix == 0:
                candidate = f"{idx:06d}_{rel_name}"
            else:
                candidate = f"{idx:06d}_{suffix}_{rel_name}"
            suffix += 1
        seen_lower.add(candidate.lower())
        unique_names.append(candidate)
    return tuple(unique_names)


def export_vggt_omega_colmap(
    colmap_root: str | Path,
    *,
    image_paths: Sequence[str | Path],
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    processed_size_hw: tuple[int, int],
    original_sizes_hw: Sequence[tuple[int, int]],
    resized_sizes_hw: Sequence[tuple[int, int]],
    crop_boxes_xyxy: Sequence[tuple[int, int, int, int]] = (),
    pad_top_left_hw: Sequence[tuple[int, int]] = (),
    pixel_center_offset: float = 0.5,
    space: str = "original",
    exif_transposed: bool = True,
    world_points: np.ndarray | None = None,
    colors_rgb_float: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    max_points: int | None = 500_000,
    selected_points_xyz: np.ndarray | None = None,
    selected_colors_rgb_float: np.ndarray | None = None,
) -> VggtOmegaColmapExportStats:
    """Write a standard COLMAP sparse model under `<colmap_root>/sparse/0/`.

    Outputs:
    - `cameras.txt`: 1-indexed `PINHOLE` cameras remapped to `original` or `processed` space.
    - `images.txt`: 1-indexed OpenCV camera-from-world poses with scalar-first `QW QX QY QZ`.
    - `points3D.txt`: 1-indexed colored 3D points (`ERROR=0.0`, empty tracks).
    - `points3D.ply`: 3DGS-compatible binary PLY including `nx, ny, nz` zero normals (27 B/pt).
    """

    if space not in VGGT_OMEGA_COLMAP_SPACES:
        raise ValueError(f"space must be one of {VGGT_OMEGA_COLMAP_SPACES}, got {space!r}")

    ext = np.asarray(extrinsics, dtype=np.float64)
    if ext.ndim != 3 or ext.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"extrinsics must have shape (S, 3, 4) or (S, 4, 4), got {ext.shape}")
    num_frames = int(ext.shape[0])
    if num_frames <= 0:
        raise ValueError("COLMAP export requires at least one frame")
    if len(image_paths) != num_frames:
        raise ValueError(
            f"image_paths length ({len(image_paths)}) does not match frame count ({num_frames})"
        )
    if not np.all(np.isfinite(ext)):
        raise ValueError("extrinsics must be finite for COLMAP export")

    remapped_intr, target_sizes_hw = remap_vggt_omega_intrinsics_for_colmap(
        intrinsics,
        processed_size_hw=processed_size_hw,
        original_sizes_hw=original_sizes_hw,
        resized_sizes_hw=resized_sizes_hw,
        crop_boxes_xyxy=crop_boxes_xyxy,
        pad_top_left_hw=pad_top_left_hw,
        pixel_center_offset=pixel_center_offset,
        space=space,
    )
    image_names = resolve_colmap_image_names(image_paths)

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
        rgb_f = np.clip(np.nan_to_num(rgb_f, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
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

    rgb_u8 = np.clip(np.rint(rgb_f * 255.0), 0.0, 255.0).astype(np.uint8)
    point_count = int(pts_xyz.shape[0])

    sparse_dir = Path(colmap_root) / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    cameras_txt = sparse_dir / "cameras.txt"
    images_txt = sparse_dir / "images.txt"
    points3d_txt = sparse_dir / "points3D.txt"
    points3d_ply = sparse_dir / "points3D.ply"

    # 1. cameras.txt
    space_label = (
        f"original ({'post-EXIF' if exif_transposed else 'raw'})"
        if space == "original"
        else "processed"
    )
    cam_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {num_frames}, space: {space_label}",
    ]
    for idx in range(num_frames):
        height, width = target_sizes_hw[idx]
        fx = float(remapped_intr[idx, 0, 0])
        fy = float(remapped_intr[idx, 1, 1])
        cx = float(remapped_intr[idx, 0, 2])
        cy = float(remapped_intr[idx, 1, 2])
        cam_lines.append(
            f"{idx + 1} PINHOLE {width} {height} {fx:.8f} {fy:.8f} {cx:.8f} {cy:.8f}"
        )
    _write_text_atomic(cameras_txt, "\n".join(cam_lines) + "\n")

    # 2. images.txt (OpenCV camera-from-world, scalar-first QW QX QY QZ + blank 2D points line)
    quats_xyzw = mat_to_quat(ext[:, :3, :3], dtype=np.float64)
    img_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {num_frames}, mean observations per image: 0",
    ]
    for idx in range(num_frames):
        q = quats_xyzw[idx]
        norm = float(np.linalg.norm(q))
        if norm > 0.0:
            q = q / norm
        else:
            q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        if q[3] < 0.0:
            q = -q
        qx = 0.0 if q[0] == 0.0 else float(q[0])
        qy = 0.0 if q[1] == 0.0 else float(q[1])
        qz = 0.0 if q[2] == 0.0 else float(q[2])
        qw = 0.0 if q[3] == 0.0 else float(q[3])
        tx, ty, tz = float(ext[idx, 0, 3]), float(ext[idx, 1, 3]), float(ext[idx, 2, 3])
        img_id = idx + 1
        img_lines.append(
            f"{img_id} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} "
            f"{tx:.10f} {ty:.10f} {tz:.10f} {img_id} {image_names[idx]}"
        )
        img_lines.append("")  # Mandatory blank POINTS2D[] line
    _write_text_atomic(images_txt, "\n".join(img_lines) + "\n")

    # 3. points3D.txt (buffered chunked writes for speed on 500K+ clouds)
    tmp_pts: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=points3d_txt.parent,
            prefix=f".{points3d_txt.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_pts = Path(handle.name)
            handle.write("# 3D point list with one line of data per point:\n")
            handle.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
            handle.write(f"# Number of points: {point_count}, mean track length: 0\n")
            for start in range(0, point_count, _POINTS3D_TXT_CHUNK_ROWS):
                end = min(point_count, start + _POINTS3D_TXT_CHUNK_ROWS)
                xyz_chunk = pts_xyz[start:end].tolist()
                rgb_chunk = rgb_u8[start:end].tolist()
                lines = [
                    f"{start + offset + 1} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} "
                    f"{col[0]} {col[1]} {col[2]} 0.0\n"
                    for offset, (xyz, col) in enumerate(zip(xyz_chunk, rgb_chunk, strict=True))
                ]
                handle.writelines(lines)
        os.replace(tmp_pts, points3d_txt)
        replaced = True
    finally:
        if tmp_pts is not None and not replaced:
            tmp_pts.unlink(missing_ok=True)

    # 4. points3D.ply (27 B/pt with zero nx, ny, nz normals for 3DGS fetchPly compatibility)
    write_vggt_omega_binary_ply(points3d_ply, pts_xyz, rgb_u8, include_normals=True)

    return VggtOmegaColmapExportStats(
        sparse_dir=sparse_dir,
        cameras_txt=cameras_txt,
        images_txt=images_txt,
        points3d_txt=points3d_txt,
        points3d_ply=points3d_ply,
        camera_count=num_frames,
        image_count=num_frames,
        point_count=point_count,
        space=space,
        image_names=image_names,
    )


def _write_text_atomic(path: Path, content: str) -> None:
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
        os.replace(tmp_path, path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)


__all__ = [
    "VGGT_OMEGA_COLMAP_SPACES",
    "VggtOmegaColmapExportStats",
    "export_vggt_omega_colmap",
    "resolve_colmap_image_names",
]
