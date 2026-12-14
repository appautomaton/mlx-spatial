"""Pure-NumPy VGGT-Omega camera pose decoding and 3D depth unprojection utilities."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np


def quat_to_mat(quaternions: np.ndarray) -> np.ndarray:
    """Convert scalar-last `(x, y, z, w)` quaternions to `(..., 3, 3)` rotation matrices."""

    q = np.asarray(quaternions, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"quaternions last dimension must be 4, got {q.shape}")

    i = q[..., 0]
    j = q[..., 1]
    k = q[..., 2]
    r = q[..., 3]
    norm_sq = np.sum(q * q, axis=-1)
    two_s = np.where(norm_sq > 0.0, 2.0 / np.maximum(norm_sq, 1e-12), 0.0)

    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - two_s * (j * j + k * k)
    out[..., 0, 1] = two_s * (i * j - k * r)
    out[..., 0, 2] = two_s * (i * k + j * r)
    out[..., 1, 0] = two_s * (i * j + k * r)
    out[..., 1, 1] = 1.0 - two_s * (i * i + k * k)
    out[..., 1, 2] = two_s * (j * k - i * r)
    out[..., 2, 0] = two_s * (i * k - j * r)
    out[..., 2, 1] = two_s * (j * k + i * r)
    out[..., 2, 2] = 1.0 - two_s * (i * i + j * j)
    return out.astype(np.float32)


def mat_to_quat(
    matrices: np.ndarray,
    *,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Convert `(..., 3, 3)` rotation matrices to unit scalar-last `(x, y, z, w)` quaternions."""

    m = np.asarray(matrices, dtype=np.float64)
    if m.shape[-2:] != (3, 3):
        raise ValueError(f"matrices must end with (3, 3), got {m.shape}")

    batch_shape = m.shape[:-2]
    flat = m.reshape(-1, 3, 3)
    quats = np.empty((flat.shape[0], 4), dtype=np.float64)

    for idx in range(flat.shape[0]):
        r = flat[idx]
        trace = r[0, 0] + r[1, 1] + r[2, 2]
        if trace > 0.0:
            s = np.sqrt(trace + 1.0) * 2.0
            w = 0.25 * s
            x = (r[2, 1] - r[1, 2]) / s
            y = (r[0, 2] - r[2, 0]) / s
            z = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
            s = np.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-12)) * 2.0
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] >= r[2, 2]:
            s = np.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-12)) * 2.0
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-12)) * 2.0
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        norm = np.linalg.norm(q)
        if norm > 0.0:
            q /= norm
        if q[3] < 0.0:
            q = -q
        quats[idx] = q

    return quats.reshape(batch_shape + (4,)).astype(dtype, copy=False)


def encoding_to_camera(
    pose_encoding: np.ndarray,
    image_size_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Decode VGGT-Omega 9D pose encodings into OpenCV `(extrinsics, intrinsics)`.

    Encoding order: `[tx, ty, tz, qx, qy, qz, qw, fov_h, fov_w]`.
    Extrinsics are camera-from-world `(..., 3, 4)` matrices in OpenCV coordinates.
    """

    enc = np.asarray(pose_encoding, dtype=np.float64)
    if enc.shape[-1] != 9:
        raise ValueError(f"pose_encoding last dimension must be 9, got {enc.shape}")
    height, width = int(image_size_hw[0]), int(image_size_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"image_size_hw must be positive, got {image_size_hw}")

    translation = enc[..., :3]
    quat = enc[..., 3:7]
    fov_h = np.clip(enc[..., 7], 1e-4, np.pi - 1e-4)
    fov_w = np.clip(enc[..., 8], 1e-4, np.pi - 1e-4)

    rotation = quat_to_mat(quat).astype(np.float64)
    extrinsics = np.concatenate([rotation, translation[..., None]], axis=-1)

    fy = (height / 2.0) / np.tan(fov_h / 2.0)
    fx = (width / 2.0) / np.tan(fov_w / 2.0)

    intrinsics = np.zeros(enc.shape[:-1] + (3, 3), dtype=np.float64)
    intrinsics[..., 0, 0] = fx
    intrinsics[..., 1, 1] = fy
    intrinsics[..., 0, 2] = width / 2.0
    intrinsics[..., 1, 2] = height / 2.0
    intrinsics[..., 2, 2] = 1.0

    return extrinsics.astype(np.float32), intrinsics.astype(np.float32)


def camera_to_encoding(
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    image_size_hw: tuple[int, int],
) -> np.ndarray:
    """Encode OpenCV camera-from-world `(extrinsics, intrinsics)` into VGGT-Omega 9D form."""

    ext = np.asarray(extrinsics, dtype=np.float64)
    intr = np.asarray(intrinsics, dtype=np.float64)
    if ext.shape[-2:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"extrinsics must end with (3, 4) or (4, 4), got {ext.shape}")
    if intr.shape[-2:] != (3, 3):
        raise ValueError(f"intrinsics must end with (3, 3), got {intr.shape}")
    if ext.shape[:-2] != intr.shape[:-2]:
        raise ValueError(
            f"extrinsics batch shape {ext.shape[:-2]} does not match intrinsics batch shape {intr.shape[:-2]}"
        )
    height, width = int(image_size_hw[0]), int(image_size_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"image_size_hw must be positive, got {image_size_hw}")

    rotation = ext[..., :3, :3]
    translation = ext[..., :3, 3]
    quat = mat_to_quat(rotation).astype(np.float64)
    fov_h = 2.0 * np.arctan((height / 2.0) / np.maximum(intr[..., 1, 1], 1e-8))
    fov_w = 2.0 * np.arctan((width / 2.0) / np.maximum(intr[..., 0, 0], 1e-8))
    return np.concatenate([translation, quat, fov_h[..., None], fov_w[..., None]], axis=-1).astype(np.float32)


def closed_form_inverse_se3(
    se3: np.ndarray,
    *,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Invert `(..., 3, 4)` or `(..., 4, 4)` rigid SE(3) transforms into `(..., 4, 4)`."""

    mat = np.asarray(se3, dtype=np.float64)
    if mat.shape[-2:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"se3 must end with (3, 4) or (4, 4), got {mat.shape}")

    rotation = mat[..., :3, :3]
    translation = mat[..., :3, 3:4]
    rot_t = np.swapaxes(rotation, -1, -2)
    inv_t = -(rot_t @ translation)

    out = np.zeros(mat.shape[:-2] + (4, 4), dtype=np.float64)
    out[..., :3, :3] = rot_t
    out[..., :3, 3:4] = inv_t
    out[..., 3, 3] = 1.0
    return out.astype(dtype, copy=False)


def unproject_depth_to_cam_points(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    *,
    pixel_center_offset: float = 0.5,
) -> np.ndarray:
    """Unproject depth maps `(S, H, W)` or `(S, H, W, 1)` to camera XYZ.

    Defaults to `pixel_center_offset=0.5`, matching VGGT-Omega's COLMAP training loss
    (`training/losses/unprojection.py`) and centered principal point `(W/2, H/2)`.
    Pass `pixel_center_offset=0.0` for verbatim `demo_gradio.py` integer pixel indices.
    """

    z = np.asarray(depth, dtype=np.float32)
    if z.ndim == 4 and z.shape[-1] == 1:
        z = z[..., 0]
    if z.ndim != 3:
        raise ValueError(f"depth must have shape (S, H, W) or (S, H, W, 1), got {depth.shape}")

    intr = np.asarray(intrinsics, dtype=np.float32)
    if intr.shape != (z.shape[0], 3, 3):
        raise ValueError(f"intrinsics shape {intr.shape} does not match frame count {z.shape[0]}")

    num_frames, height, width = z.shape
    offset = np.float32(pixel_center_offset)
    u = np.arange(width, dtype=np.float32).reshape(1, 1, width) + offset
    v = np.arange(height, dtype=np.float32).reshape(1, height, 1) + offset

    eps = float(np.finfo(np.float32).eps)
    fx = np.maximum(intr[:, 0, 0], eps).reshape(num_frames, 1, 1)
    fy = np.maximum(intr[:, 1, 1], eps).reshape(num_frames, 1, 1)
    cx = intr[:, 0, 2].reshape(num_frames, 1, 1)
    cy = intr[:, 1, 2].reshape(num_frames, 1, 1)

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack((x, y, z), axis=-1)


def unproject_depth_to_world_points(
    depth: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    *,
    pixel_center_offset: float = 0.5,
) -> np.ndarray:
    """Unproject `(S, H, W)` depth maps into world XYZ `(S, H, W, 3)`."""

    cam_points = unproject_depth_to_cam_points(
        depth,
        intrinsics,
        pixel_center_offset=pixel_center_offset,
    )
    ext = np.asarray(extrinsics, dtype=np.float32)
    if ext.ndim != 3 or ext.shape[0] != cam_points.shape[0] or ext.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(
            f"extrinsics must have shape ({cam_points.shape[0]}, 3, 4) or (S, 4, 4), got {ext.shape}"
        )

    cam_to_world = closed_form_inverse_se3(ext)
    rot = cam_to_world[:, :3, :3]
    trans = cam_to_world[:, :3, 3]
    num_frames, height, width, _ = cam_points.shape
    world_points = (
        cam_points.reshape(num_frames, height * width, 3) @ np.swapaxes(rot, -1, -2)
    ).reshape(num_frames, height, width, 3)
    world_points += trans[:, None, None, :]
    return world_points.astype(np.float32, copy=False)


def rotation_geodesic_error_deg(
    pred_rotations: np.ndarray,
    ref_rotations: np.ndarray,
) -> np.ndarray:
    """Return per-frame SO(3) geodesic rotation error in degrees."""

    pred = np.asarray(pred_rotations, dtype=np.float64)
    ref = np.asarray(ref_rotations, dtype=np.float64)
    if pred.shape != ref.shape or pred.shape[-2:] != (3, 3):
        raise ValueError(f"rotations must share shape (..., 3, 3), got {pred.shape} and {ref.shape}")

    rel = pred @ np.swapaxes(ref, -1, -2)
    cos_angle = (rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1.0) * 0.5
    sin_x = rel[..., 2, 1] - rel[..., 1, 2]
    sin_y = rel[..., 0, 2] - rel[..., 2, 0]
    sin_z = rel[..., 1, 0] - rel[..., 0, 1]
    sin_angle = 0.5 * np.sqrt(sin_x * sin_x + sin_y * sin_y + sin_z * sin_z)
    return np.degrees(np.arctan2(sin_angle, cos_angle))


def compute_depth_edge_mask(
    depth: np.ndarray,
    *,
    rtol: float = 0.03,
) -> np.ndarray:
    """Flag 3x3 relative depth discontinuities ("flying pixels") matching upstream `visual_util.py`."""

    z = np.asarray(depth, dtype=np.float32)
    if z.ndim == 4 and z.shape[-1] == 1:
        z = z[..., 0]
    if z.ndim != 3:
        raise ValueError(f"depth must have shape (S, H, W) or (S, H, W, 1), got {depth.shape}")
    if not math.isfinite(rtol) or rtol <= 0.0:
        raise ValueError(f"rtol must be finite and positive, got {rtol}")

    _, height, width = z.shape
    if height == 0 or width == 0:
        return np.zeros(z.shape, dtype=np.bool_)
    if height == 1 and width == 1:
        return ~np.isfinite(z)

    finite_z = np.isfinite(z)
    z_clean = np.where(finite_z, z, np.nan).astype(np.float32, copy=False)
    padded = np.pad(z_clean, ((0, 0), (1, 1), (1, 1)), mode="edge")
    max_nbr = z_clean.copy()
    min_nbr = z_clean.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nbr = padded[:, 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
            # fmax/fmin ignore NaN neighbors so a single NaN hole never masks adjacent real edges.
            np.fmax(max_nbr, nbr, out=max_nbr)
            np.fmin(min_nbr, nbr, out=min_nbr)

    with np.errstate(invalid="ignore", over="ignore"):
        max_nbr -= z_clean
        np.subtract(z_clean, min_nbr, out=min_nbr)
        np.fmax(max_nbr, min_nbr, out=max_nbr)
        denom = np.maximum(np.abs(z_clean), np.float32(1e-6))
        max_nbr /= denom
        return (~finite_z) | (~np.isfinite(max_nbr)) | (max_nbr > np.float32(rtol))


def build_point_confidence_mask(
    depth: np.ndarray,
    depth_conf: np.ndarray,
    *,
    valid_masks: np.ndarray | None = None,
    conf_percentile: float = 20.0,
    min_conf: float | None = None,
    max_depth: float | None = None,
    edge_rtol: float | None = 0.03,
) -> np.ndarray:
    """Build a boolean `(S, H, W)` mask filtering padded, edge, non-finite, or low-confidence pixels."""

    z = np.asarray(depth, dtype=np.float32)
    if z.ndim == 4 and z.shape[-1] == 1:
        z = z[..., 0]
    conf = np.asarray(depth_conf, dtype=np.float32)
    if conf.ndim == 4 and conf.shape[-1] == 1:
        conf = conf[..., 0]
    if z.shape != conf.shape or z.ndim != 3:
        raise ValueError(f"depth {z.shape} and depth_conf {conf.shape} must match with shape (S, H, W)")
    if not (0.0 <= conf_percentile < 100.0):
        raise ValueError(f"conf_percentile must be in [0, 100), got {conf_percentile}")

    mask = np.isfinite(z) & np.isfinite(conf) & (z > 0.0)
    if valid_masks is not None:
        valid = np.asarray(valid_masks, dtype=np.bool_)
        if valid.shape != z.shape:
            raise ValueError(f"valid_masks shape {valid.shape} does not match depth shape {z.shape}")
        mask &= valid
    if edge_rtol is not None:
        mask &= ~compute_depth_edge_mask(z, rtol=edge_rtol)
    if max_depth is not None:
        mask &= z <= float(max_depth)
    if min_conf is not None:
        mask &= conf >= float(min_conf)
    if conf_percentile > 0.0 and np.any(mask):
        threshold = float(np.percentile(conf[mask], conf_percentile))
        mask &= conf >= threshold
    return mask


def remap_vggt_omega_intrinsics_for_colmap(
    intrinsics: np.ndarray,
    *,
    processed_size_hw: tuple[int, int],
    original_sizes_hw: Sequence[tuple[int, int]],
    resized_sizes_hw: Sequence[tuple[int, int]],
    crop_boxes_xyxy: Sequence[tuple[int, int, int, int]] = (),
    pad_top_left_hw: Sequence[tuple[int, int]] = (),
    pixel_center_offset: float = 0.5,
    space: str = "original",
) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    """Remap processed-space VGGT-Omega intrinsics into exact COLMAP PINHOLE coordinates.

    COLMAP places pixel `(0, 0)` center at `(0.5, 0.5)`. For `space="original"`, this
    inverts center-padding, bicubic patch-16 resizing, and aspect cropping back to each
    frame's post-EXIF original `(H0, W0)` dimensions with zero half-pixel bias for both
    `pixel_center_offset=0.5` and `pixel_center_offset=0.0`.
    """

    if space not in ("original", "processed"):
        raise ValueError(f"space must be 'original' or 'processed', got {space!r}")
    if not math.isfinite(pixel_center_offset):
        raise ValueError(f"pixel_center_offset must be finite, got {pixel_center_offset}")

    intr = np.asarray(intrinsics, dtype=np.float64)
    if intr.ndim != 3 or intr.shape[1:] != (3, 3):
        raise ValueError(f"intrinsics must have shape (S, 3, 3), got {intr.shape}")
    num_frames = int(intr.shape[0])
    proc_h, proc_w = int(processed_size_hw[0]), int(processed_size_hw[1])
    if proc_h <= 0 or proc_w <= 0:
        raise ValueError(f"processed_size_hw must be positive, got {processed_size_hw}")
    if len(original_sizes_hw) != num_frames or len(resized_sizes_hw) != num_frames:
        raise ValueError(
            f"original_sizes_hw ({len(original_sizes_hw)}) and resized_sizes_hw "
            f"({len(resized_sizes_hw)}) must match frame count ({num_frames})"
        )
    if len(crop_boxes_xyxy) > 0 and len(crop_boxes_xyxy) != num_frames:
        raise ValueError(
            f"crop_boxes_xyxy length ({len(crop_boxes_xyxy)}) must match frame count ({num_frames})"
        )
    if len(pad_top_left_hw) > 0 and len(pad_top_left_hw) != num_frames:
        raise ValueError(
            f"pad_top_left_hw length ({len(pad_top_left_hw)}) must match frame count ({num_frames})"
        )

    delta_shift = 0.5 - float(pixel_center_offset)
    remapped = np.zeros((num_frames, 3, 3), dtype=np.float64)
    target_sizes_hw: list[tuple[int, int]] = []

    for idx in range(num_frames):
        fx_p = float(intr[idx, 0, 0])
        fy_p = float(intr[idx, 1, 1])
        cx_p = float(intr[idx, 0, 2])
        cy_p = float(intr[idx, 1, 2])
        if not (math.isfinite(fx_p) and math.isfinite(fy_p) and fx_p > 0.0 and fy_p > 0.0):
            raise ValueError(f"frame {idx} has non-positive or non-finite focal lengths: {(fx_p, fy_p)}")
        if not (math.isfinite(cx_p) and math.isfinite(cy_p)):
            raise ValueError(f"frame {idx} has non-finite principal point: {(cx_p, cy_p)}")

        if space == "processed":
            fx_out = fx_p
            fy_out = fy_p
            cx_out = cx_p + delta_shift
            cy_out = cy_p + delta_shift
            target_sizes_hw.append((proc_h, proc_w))
        else:
            orig_h, orig_w = int(original_sizes_hw[idx][0]), int(original_sizes_hw[idx][1])
            res_h, res_w = int(resized_sizes_hw[idx][0]), int(resized_sizes_hw[idx][1])
            if orig_h <= 0 or orig_w <= 0 or res_h <= 0 or res_w <= 0:
                raise ValueError(
                    f"frame {idx} dimensions must be positive: orig={(orig_h, orig_w)}, resized={(res_h, res_w)}"
                )
            if len(crop_boxes_xyxy) > 0:
                left, top, right, bottom = (int(v) for v in crop_boxes_xyxy[idx])
            else:
                left, top, right, bottom = 0, 0, orig_w, orig_h
            crop_w = right - left
            crop_h = bottom - top
            if crop_w <= 0 or crop_h <= 0:
                raise ValueError(f"frame {idx} has invalid crop box: {(left, top, right, bottom)}")

            if len(pad_top_left_hw) > 0:
                pad_top, pad_left = int(pad_top_left_hw[idx][0]), int(pad_top_left_hw[idx][1])
            else:
                pad_top = (proc_h - res_h) // 2
                pad_left = (proc_w - res_w) // 2

            sx = float(crop_w) / float(res_w)
            sy = float(crop_h) / float(res_h)
            fx_out = sx * fx_p
            fy_out = sy * fy_p
            cx_out = sx * (cx_p + delta_shift - float(pad_left)) + float(left)
            cy_out = sy * (cy_p + delta_shift - float(pad_top)) + float(top)
            target_sizes_hw.append((orig_h, orig_w))

        remapped[idx, 0, 0] = fx_out
        remapped[idx, 1, 1] = fy_out
        remapped[idx, 0, 2] = cx_out
        remapped[idx, 1, 2] = cy_out
        remapped[idx, 2, 2] = 1.0

    return remapped, tuple(target_sizes_hw)


__all__ = [
    "build_point_confidence_mask",
    "camera_to_encoding",
    "closed_form_inverse_se3",
    "compute_depth_edge_mask",
    "encoding_to_camera",
    "mat_to_quat",
    "quat_to_mat",
    "remap_vggt_omega_intrinsics_for_colmap",
    "rotation_geodesic_error_deg",
    "unproject_depth_to_cam_points",
    "unproject_depth_to_world_points",
]
