"""Overlapping sliding-window planning and robust Sim(3) stitching for long VGGT-Omega sequences."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .vggt_omega_geometry import (
    camera_to_encoding,
    closed_form_inverse_se3,
    compute_depth_edge_mask,
    unproject_depth_to_world_points,
)

VGGT_OMEGA_RECOMMENDED_WINDOW_SIZE = 24
VGGT_OMEGA_RECOMMENDED_WINDOW_OVERLAP = 6


@dataclass(frozen=True)
class VggtOmegaSim3Transform:
    """Rigid similarity transform `X_dst = scale * (X_src @ rotation.T) + translation` in `float64`."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray


@dataclass(frozen=True)
class VggtOmegaWindowAlignment:
    """Per-window Sim(3) stitching diagnostics recorded into `VggtOmegaTrace`."""

    window_index: int
    frame_start: int
    frame_end: int
    overlap_start: int
    overlap_end: int
    handoff_frame: int
    scale: float
    rotation_deg: float
    translation_norm: float
    correspondence_count: int
    inlier_count: int
    inlier_ratio: float
    rms_error: float
    median_error: float
    relative_rms_error: float
    fallback_used: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "window_index": self.window_index,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "overlap_start": self.overlap_start,
            "overlap_end": self.overlap_end,
            "handoff_frame": self.handoff_frame,
            "scale": self.scale,
            "rotation_deg": self.rotation_deg,
            "translation_norm": self.translation_norm,
            "correspondence_count": self.correspondence_count,
            "inlier_count": self.inlier_count,
            "inlier_ratio": self.inlier_ratio,
            "rms_error": self.rms_error,
            "median_error": self.median_error,
            "relative_rms_error": self.relative_rms_error,
            "fallback_used": self.fallback_used,
        }


def resolve_window_overlap(window_size: int, window_overlap: int | None = None) -> int:
    """Validate `window_size` and resolve `window_overlap` (`clamp(W // 4, 2, W - 1)` by default)."""

    if window_size < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size}")
    if window_overlap is None:
        return min(max(2, window_size // 4), window_size - 1)
    if window_overlap < 1 or window_overlap >= window_size:
        raise ValueError(
            f"window_overlap must satisfy 1 <= window_overlap < window_size ({window_size}), "
            f"got {window_overlap}"
        )
    return int(window_overlap)


def plan_sliding_windows(
    num_frames: int,
    window_size: int,
    window_overlap: int,
) -> tuple[tuple[int, int], ...]:
    """Partition `num_frames` into full-size overlapping `(start, end)` windows.

    Guarantees for all `S > W >= 2` and `1 <= O < W`:
    - Every window has exact length `W` (tail shifts left instead of degenerating to 1-2 frames).
    - Consecutive overlaps satisfy `O <= e_{k-1} - s_k <= W - 1`.
    - Midpoint handoffs `m_k = (s_k + e_{k-1}) // 2` are strictly increasing so every window
      owns a non-empty interior frame slice.
    """

    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    resolved_overlap = resolve_window_overlap(window_size, window_overlap)
    if num_frames <= window_size:
        return ((0, num_frames),)

    step = window_size - resolved_overlap
    windows: list[tuple[int, int]] = []
    start = 0
    while True:
        end = start + window_size
        if end >= num_frames:
            tail_start = max(0, num_frames - window_size)
            if not windows or tail_start > windows[-1][0]:
                windows.append((tail_start, num_frames))
            break
        windows.append((start, end))
        start += step
    return tuple(windows)


def _project_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    det_sign = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    s_diag = np.diag([1.0, 1.0, det_sign])
    return u @ s_diag @ vt


def _rotation_angle_deg(rotation: np.ndarray) -> float:
    trace_val = float(rotation[0, 0] + rotation[1, 1] + rotation[2, 2])
    cos_theta = max(-1.0, min(1.0, (trace_val - 1.0) * 0.5))
    return float(math.degrees(math.acos(cos_theta)))


def _spatial_median_f64(pts: np.ndarray, *, max_iters: int = 20, tol: float = 1e-9) -> np.ndarray:
    """Deterministic SO(3)- and scale-equivariant L1 geometric (spatial) median in `float64`.

    Initializes from a rotation-invariant medoid over a deterministic <=64-point subsample
    (immune to extreme outliers), then refines with Vardi-Zhang modified Weiszfeld steps so
    iterates never stall when landing directly on a sample point.
    """

    pts = np.asarray(pts, dtype=np.float64)
    n_pts = int(pts.shape[0])
    if n_pts == 1:
        return pts[0].copy()
    if n_pts == 2:
        return 0.5 * (pts[0] + pts[1])

    cand_idx = np.linspace(0, n_pts - 1, num=min(n_pts, 64), dtype=np.int64)
    eval_idx = np.linspace(0, n_pts - 1, num=min(n_pts, 1024), dtype=np.int64)
    cand = pts[cand_idx]
    eval_pts = pts[eval_idx]
    pair_dists = np.linalg.norm(eval_pts[None, :, :] - cand[:, None, :], axis=-1)
    med_dists = np.median(pair_dists, axis=1)
    best_j = int(np.argmin(med_dists))
    med = cand[best_j].copy()
    scale_est = float(med_dists[best_j])
    if not math.isfinite(scale_est) or scale_est <= 1e-12:
        return med

    wf_pts = pts if n_pts <= 4096 else pts[np.linspace(0, n_pts - 1, num=4096, dtype=np.int64)]
    eps = max(1e-9 * scale_est, 1e-12)
    step_tol = tol * scale_est
    n_wf = int(wf_pts.shape[0])

    for _ in range(max_iters):
        diff = wf_pts - med[None, :]
        dist = np.linalg.norm(diff, axis=-1)
        nonzero = dist > eps
        n_nz = int(np.count_nonzero(nonzero))
        if n_nz == 0:
            break
        inv_d = 1.0 / dist[nonzero]
        w_sum = float(np.sum(inv_d))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            break
        t_vec = np.sum(wf_pts[nonzero] * inv_d[:, None], axis=0) / w_sum
        n_zero = n_wf - n_nz
        if n_zero > 0:
            r_vec = np.sum(diff[nonzero] * inv_d[:, None], axis=0)
            r_norm = float(np.linalg.norm(r_vec))
            gamma = min(1.0, float(n_zero) / max(r_norm, 1e-12))
            nxt = (1.0 - gamma) * t_vec + gamma * med
        else:
            nxt = t_vec
        if not np.all(np.isfinite(nxt)):
            break
        shift = float(np.linalg.norm(nxt - med))
        med = nxt
        if shift <= step_tol:
            break
    return med


def weighted_umeyama_sim3(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    weights: np.ndarray | None = None,
) -> VggtOmegaSim3Transform:
    """Closed-form weighted Umeyama `Sim(3)` solver in `float64` with strict `det(R) == +1`."""

    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or dst.shape != src.shape:
        raise ValueError(
            f"src_points and dst_points must share shape (N, 3), got {src.shape} and {dst.shape}"
        )
    count = int(src.shape[0])
    if count < 3:
        raise ValueError(f"weighted_umeyama_sim3 requires at least 3 points, got {count}")
    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(dst)):
        raise ValueError("src_points and dst_points must be finite")

    if weights is None:
        w = np.full((count,), 1.0 / float(count), dtype=np.float64)
    else:
        w_raw = np.asarray(weights, dtype=np.float64)
        if w_raw.shape != (count,):
            raise ValueError(f"weights shape {w_raw.shape} does not match point count {count}")
        if not np.all(np.isfinite(w_raw)) or np.any(w_raw < 0.0):
            raise ValueError("weights must be finite and non-negative")
        w_sum = float(np.sum(w_raw))
        if w_sum <= 0.0:
            raise ValueError("weights must sum to a positive value")
        w = w_raw / w_sum

    mu_src = np.sum(w[:, None] * src, axis=0)
    mu_dst = np.sum(w[:, None] * dst, axis=0)
    src_c = src - mu_src[None, :]
    dst_c = dst - mu_dst[None, :]

    var_src = float(np.sum(w * np.sum(src_c * src_c, axis=-1)))
    if not math.isfinite(var_src) or var_src <= 1e-12:
        raise ValueError("degenerate source point cloud variance in Umeyama Sim(3)")

    cov = (dst_c * w[:, None]).T @ src_c
    u, singular_vals, vt = np.linalg.svd(cov)
    if singular_vals[1] <= 1e-10 * max(float(singular_vals[0]), 1e-12):
        raise ValueError("collinear correspondence configuration in Umeyama Sim(3)")

    det_sign = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    s_diag = np.array([1.0, 1.0, det_sign], dtype=np.float64)
    rotation = u @ np.diag(s_diag) @ vt
    scale = float(np.sum(singular_vals * s_diag) / var_src)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"non-positive or non-finite Umeyama scale: {scale}")

    translation = mu_dst - scale * (rotation @ mu_src)
    if not np.all(np.isfinite(translation)):
        raise ValueError("non-finite translation in Umeyama Sim(3)")

    return VggtOmegaSim3Transform(
        scale=scale,
        rotation=rotation,
        translation=translation,
    )


def estimate_sim3_umeyama_irls(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    huber_iters: int = 5,
    tukey_iters: int = 5,
    min_inliers: int = 64,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
) -> tuple[VggtOmegaSim3Transform, dict[str, float | int]]:
    """Robust weighted Umeyama `Sim(3)` with MAD pre-trimming and Huber + Tukey IRLS in `float64`."""

    if min_inliers < 3:
        raise ValueError(f"min_inliers must be >= 3, got {min_inliers}")
    if not (math.isfinite(min_scale) and math.isfinite(max_scale) and 0.0 < min_scale <= max_scale):
        raise ValueError(
            f"min_scale and max_scale must be finite with 0 < min_scale <= max_scale, "
            f"got ({min_scale}, {max_scale})"
        )
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or dst.shape != src.shape:
        raise ValueError(
            f"src_points and dst_points must share shape (N, 3), got {src.shape} and {dst.shape}"
        )
    count = int(src.shape[0])
    if count < min_inliers:
        raise ValueError(
            f"insufficient correspondences for robust Sim(3) ({count} < {min_inliers})"
        )

    if weights is None:
        w0 = np.ones((count,), dtype=np.float64)
    else:
        w0 = np.asarray(weights, dtype=np.float64)
        if w0.shape != (count,):
            raise ValueError(f"weights shape {w0.shape} does not match point count {count}")

    finite_mask = (
        np.all(np.isfinite(src), axis=-1)
        & np.all(np.isfinite(dst), axis=-1)
        & np.isfinite(w0)
        & (w0 > 0.0)
    )
    src_all = src[finite_mask]
    dst_all = dst[finite_mask]
    w0 = w0[finite_mask]
    n_input = int(src_all.shape[0])
    if n_input < min_inliers:
        raise ValueError(
            f"insufficient finite positive-weight correspondences ({n_input} < {min_inliers})"
        )
    src = src_all
    dst = dst_all

    # Rotation-invariant 3D radial MAD pre-trimming around the true L1 spatial median:
    # avoids axis-aligned plane collapse (Z ≈ const wall) and preserves exact SO(3) equivariance.
    def _mad_keep(pts: np.ndarray) -> np.ndarray:
        med = _spatial_median_f64(pts)
        rad = np.linalg.norm(pts - med[None, :], axis=-1)
        r_med = max(float(np.median(rad)), 1e-6)
        return rad <= 10.0 * r_med

    trim_mask = _mad_keep(src) & _mad_keep(dst)
    if int(np.count_nonzero(trim_mask)) >= min_inliers:
        src = src[trim_mask]
        dst = dst[trim_mask]
        w0 = w0[trim_mask]

    ref_med = _spatial_median_f64(dst)
    ref_scale = max(float(np.median(np.linalg.norm(dst - ref_med[None, :], axis=-1))), 1e-6)

    def _valid_transform(tf: VggtOmegaSim3Transform) -> bool:
        return math.isfinite(tf.scale) and (min_scale <= tf.scale <= max_scale)

    def _residuals(tf: VggtOmegaSim3Transform, pts_src: np.ndarray = src, pts_dst: np.ndarray = dst) -> np.ndarray:
        pred = tf.scale * (pts_src @ tf.rotation.T) + tf.translation[None, :]
        return np.linalg.norm(pts_dst - pred, axis=-1)

    # Deterministic 3-point LMedS/RANSAC initializer (~1.5 ms) gives a >50% breakdown point
    # even when high-confidence leverage outliers would skew iteration-0 weighted Umeyama.
    n_pts = int(src.shape[0])
    if n_pts > 2048:
        eval_idx = np.linspace(0, n_pts - 1, num=2048, dtype=np.int64)
        eval_src = src[eval_idx]
        eval_dst = dst[eval_idx]
    else:
        eval_src = src
        eval_dst = dst

    best_tf: VggtOmegaSim3Transform | None = None
    best_med_res = float("inf")

    for init_weights in (w0, None):
        try:
            cand = weighted_umeyama_sim3(src, dst, init_weights)
        except ValueError:
            continue
        if not _valid_transform(cand):
            continue
        med_r = float(np.median(_residuals(cand, eval_src, eval_dst)))
        if med_r < best_med_res:
            best_med_res = med_r
            best_tf = cand

    if n_pts >= 3 and best_med_res > 1e-4 * ref_scale:
        rng = np.random.default_rng(0)
        for _ in range(64):
            tri = rng.choice(n_pts, size=3, replace=False)
            try:
                cand = weighted_umeyama_sim3(src[tri], dst[tri])
            except ValueError:
                continue
            if not _valid_transform(cand):
                continue
            med_r = float(np.median(_residuals(cand, eval_src, eval_dst)))
            if med_r < best_med_res:
                best_med_res = med_r
                best_tf = cand

    if best_tf is None:
        raise ValueError(
            f"failed to find a valid initial Sim(3) transform with scale in [{min_scale}, {max_scale}]"
        )
    current = best_tf

    def _converged(prev: VggtOmegaSim3Transform, nxt: VggtOmegaSim3Transform) -> bool:
        ds = abs(nxt.scale - prev.scale) / max(prev.scale, 1e-12)
        dr = float(np.linalg.norm(nxt.rotation - prev.rotation, ord="fro"))
        dt = float(np.linalg.norm(nxt.translation - prev.translation)) / ref_scale
        return ds < 1e-6 and dr < 1e-6 and dt < 1e-6

    # Phase 1: Huber IRLS
    for _ in range(max(0, huber_iters)):
        res = _residuals(current)
        sigma = max(1.4826 * float(np.median(res)), 1e-4 * ref_scale)
        delta_h = 1.345 * sigma
        psi = np.minimum(1.0, delta_h / np.maximum(res, 1e-12))
        w_iter = w0 * psi
        try:
            nxt = weighted_umeyama_sim3(src, dst, w_iter)
        except ValueError:
            break
        if not _valid_transform(nxt):
            break
        done = _converged(current, nxt)
        current = nxt
        if done:
            break

    # Phase 2: Tukey biweight IRLS (hard zero weight for gross outliers)
    for _ in range(max(0, tukey_iters)):
        res = _residuals(current)
        sigma = max(1.4826 * float(np.median(res)), 1e-4 * ref_scale)
        c_t = 4.685 * sigma
        inside = res < c_t
        if int(np.count_nonzero(inside)) < min_inliers:
            break
        u = res / c_t
        psi = np.where(inside, (1.0 - u * u) ** 2, 0.0)
        w_iter = w0 * psi
        if float(np.sum(w_iter)) <= 0.0:
            break
        try:
            nxt = weighted_umeyama_sim3(src, dst, w_iter)
        except ValueError:
            break
        if not _valid_transform(nxt):
            break
        done = _converged(current, nxt)
        current = nxt
        if done:
            break

    # Compute final diagnostics against the full pre-MAD finite correspondence set so
    # median_error and inlier_ratio reflect true overlap quality honestly.
    all_res = _residuals(current, src_all, dst_all)
    trimmed_res = _residuals(current, src, dst)
    final_sigma = max(1.4826 * float(np.median(trimmed_res)), 1e-4 * ref_scale)
    c_final = 4.685 * final_sigma
    inlier_mask = all_res < c_final
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_res = all_res if inlier_count == 0 else all_res[inlier_mask]
    rms_error = float(math.sqrt(float(np.mean(inlier_res * inlier_res))))
    median_error = float(np.median(all_res))
    diagnostics: dict[str, float | int] = {
        "correspondence_count": n_input,
        "inlier_count": inlier_count,
        "inlier_ratio": float(inlier_count) / float(max(n_input, 1)),
        "rms_error": rms_error,
        "median_error": median_error,
        "relative_rms_error": rms_error / ref_scale,
    }
    return current, diagnostics


def estimate_camera_fallback_sim3(
    src_extrinsics: np.ndarray,
    dst_extrinsics: np.ndarray,
    *,
    src_depth: np.ndarray | None = None,
    dst_depth: np.ndarray | None = None,
    valid_masks: np.ndarray | None = None,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
) -> tuple[VggtOmegaSim3Transform, str]:
    """2-tier camera fallback when 3D point overlap fails (`camera_sim3` -> `camera_se3_scale`)."""

    if not (math.isfinite(min_scale) and math.isfinite(max_scale) and 0.0 < min_scale <= max_scale):
        raise ValueError(
            f"min_scale and max_scale must be finite with 0 < min_scale <= max_scale, "
            f"got ({min_scale}, {max_scale})"
        )
    src_ext = np.asarray(src_extrinsics, dtype=np.float64)
    dst_ext = np.asarray(dst_extrinsics, dtype=np.float64)
    if src_ext.ndim != 3 or dst_ext.shape != src_ext.shape or src_ext.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(
            f"src_extrinsics and dst_extrinsics must match with shape (O, 3, 4)/(O, 4, 4), "
            f"got {src_ext.shape} and {dst_ext.shape}"
        )
    num_overlap = int(src_ext.shape[0])
    if num_overlap <= 0:
        raise ValueError("camera fallback requires at least one overlap frame")

    src_c2w = closed_form_inverse_se3(src_ext, dtype=np.float64)
    dst_c2w = closed_form_inverse_se3(dst_ext, dtype=np.float64)
    c_src = src_c2w[:, :3, 3]
    c_dst = dst_c2w[:, :3, 3]

    # Tier 1: Unweighted Umeyama Sim(3) on camera centers when >= 3 non-collinear overlap cameras exist.
    if num_overlap >= 3:
        c_src_c = c_src - np.mean(c_src, axis=0, keepdims=True)
        var_c = float(np.mean(np.sum(c_src_c * c_src_c, axis=-1)))
        if var_c > 1e-10:
            _, svals, _ = np.linalg.svd(c_src_c, full_matrices=False)
            if svals.shape[0] >= 2 and svals[1] > 1e-6 * max(float(svals[0]), 1e-12):
                try:
                    tf = weighted_umeyama_sim3(c_src, c_dst)
                    if min_scale <= tf.scale <= max_scale:
                        return tf, "camera_sim3"
                except ValueError:
                    pass

    # Tier 2: SO(3) chordal mean rotation + median positive overlap depth ratio (or baseline projection / 1.0).
    rot_sum = np.zeros((3, 3), dtype=np.float64)
    for idx in range(num_overlap):
        # X_dst = R X_src -> R_dst X_dst ~ R_src X_src => R = R_dst^T R_src
        rot_sum += dst_ext[idx, :3, :3].T @ src_ext[idx, :3, :3]
    rotation = _project_so3(rot_sum)

    scale = 1.0
    scale_found = False
    if src_depth is not None and dst_depth is not None:
        sd = np.asarray(src_depth, dtype=np.float64)
        dd = np.asarray(dst_depth, dtype=np.float64)
        if sd.ndim == 4 and sd.shape[-1] == 1:
            sd = sd[..., 0]
        if dd.ndim == 4 and dd.shape[-1] == 1:
            dd = dd[..., 0]
        if sd.shape == dd.shape:
            ok = np.isfinite(sd) & np.isfinite(dd) & (sd > 1e-6) & (dd > 1e-6)
            if valid_masks is not None and valid_masks.shape == sd.shape:
                ok &= np.asarray(valid_masks, dtype=np.bool_)
            if np.any(ok):
                med_ratio = float(np.median(dd[ok] / sd[ok]))
                if math.isfinite(med_ratio) and (min_scale <= med_ratio <= max_scale):
                    scale = med_ratio
                    scale_found = True

    if not scale_found and num_overlap >= 2:
        c_src_c = c_src - np.mean(c_src, axis=0, keepdims=True)
        c_dst_c = c_dst - np.mean(c_dst, axis=0, keepdims=True)
        denom = float(np.sum(c_src_c * c_src_c))
        if denom > 1e-10:
            rot_c_src = c_src_c @ rotation.T
            numer = float(np.sum(c_dst_c * rot_c_src))
            cand_s = numer / denom
            if math.isfinite(cand_s) and (min_scale <= cand_s <= max_scale):
                scale = cand_s

    mean_src = np.mean(c_src, axis=0)
    mean_dst = np.mean(c_dst, axis=0)
    translation = mean_dst - scale * (rotation @ mean_src)
    return VggtOmegaSim3Transform(scale=scale, rotation=rotation, translation=translation), "camera_se3_scale"


def apply_sim3_to_window_predictions(
    *,
    transform: VggtOmegaSim3Transform,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    depth: np.ndarray,
    image_size_hw: tuple[int, int],
    pixel_center_offset: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply `Sim(3)` `(s, R, t)` to window `(extrinsics, depth)` preserving exact pinhole projection.

    Returns `(pose_enc_aligned, extrinsics_aligned, depth_aligned, world_points_aligned)` in `float32`.
    Intrinsics `K` remain identically unchanged.
    """

    ext = np.asarray(extrinsics, dtype=np.float64)
    intr = np.asarray(intrinsics, dtype=np.float64)
    d = np.asarray(depth, dtype=np.float64)
    if ext.ndim != 3 or ext.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"extrinsics must have shape (M, 3, 4) or (M, 4, 4), got {ext.shape}")
    if intr.shape != (ext.shape[0], 3, 3):
        raise ValueError(f"intrinsics shape {intr.shape} does not match extrinsics {ext.shape}")

    scale = float(transform.scale)
    rot_t = np.asarray(transform.rotation, dtype=np.float64).T
    trans = np.asarray(transform.translation, dtype=np.float64)

    num_frames = int(ext.shape[0])
    ext_aligned = np.zeros((num_frames, 3, 4), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for idx in range(num_frames):
        r_new = ext[idx, :3, :3] @ rot_t
        if float(np.max(np.abs(r_new.T @ r_new - eye3))) > 1e-12:
            r_new = _project_so3(r_new)
        t_new = scale * ext[idx, :3, 3] - (r_new @ trans)
        ext_aligned[idx, :3, :3] = r_new
        ext_aligned[idx, :3, 3] = t_new

    ext_f32 = ext_aligned.astype(np.float32)
    depth_f32 = (d * scale).astype(np.float32)
    intr_f32 = intr.astype(np.float32)
    pose_enc_f32 = camera_to_encoding(ext_aligned, intr, image_size_hw)
    world_points_f32 = unproject_depth_to_world_points(
        depth_f32,
        ext_f32,
        intr_f32,
        pixel_center_offset=pixel_center_offset,
    )
    return pose_enc_f32, ext_f32, depth_f32, world_points_f32


def align_window_to_reference(
    *,
    window_index: int,
    window_range: tuple[int, int],
    overlap_range: tuple[int, int],
    handoff_frame: int,
    ref_world_points: np.ndarray,
    ref_depth: np.ndarray,
    ref_depth_conf: np.ndarray,
    ref_extrinsics: np.ndarray,
    src_world_points: np.ndarray,
    src_depth: np.ndarray,
    src_depth_conf: np.ndarray,
    src_extrinsics: np.ndarray,
    overlap_valid_masks: np.ndarray,
    max_correspondences: int = 32_768,
    conf_percentile: float = 50.0,
    edge_rtol: float = 0.03,
    min_inliers: int = 64,
) -> tuple[VggtOmegaSim3Transform, VggtOmegaWindowAlignment]:
    """Estimate robust `Sim(3)` aligning window `window_index` onto the committed overlap canvas."""

    if max_correspondences <= 0:
        raise ValueError(f"max_correspondences must be positive, got {max_correspondences}")
    if not math.isfinite(conf_percentile) or not (0.0 <= conf_percentile < 100.0):
        raise ValueError(
            f"conf_percentile must be finite and in [0, 100), got {conf_percentile}"
        )
    if not math.isfinite(edge_rtol) or edge_rtol < 0.0:
        raise ValueError(f"edge_rtol must be finite and non-negative, got {edge_rtol}")
    if min_inliers < 3:
        raise ValueError(f"min_inliers must be >= 3, got {min_inliers}")

    d_ref = np.asarray(ref_depth, dtype=np.float32)
    if d_ref.ndim == 4 and d_ref.shape[-1] == 1:
        d_ref = d_ref[..., 0]
    d_src = np.asarray(src_depth, dtype=np.float32)
    if d_src.ndim == 4 and d_src.shape[-1] == 1:
        d_src = d_src[..., 0]
    c_ref = np.asarray(ref_depth_conf, dtype=np.float32)
    c_src = np.asarray(src_depth_conf, dtype=np.float32)
    p_ref = np.asarray(ref_world_points, dtype=np.float32)
    p_src = np.asarray(src_world_points, dtype=np.float32)
    valid = np.asarray(overlap_valid_masks, dtype=np.bool_)
    ref_ext = np.asarray(ref_extrinsics, dtype=np.float64)
    src_ext = np.asarray(src_extrinsics, dtype=np.float64)

    if d_ref.ndim != 3:
        raise ValueError(f"ref_depth must have shape (O, H, W) or (O, H, W, 1), got {ref_depth.shape}")
    expected_hw = d_ref.shape
    if (
        d_src.shape != expected_hw
        or c_ref.shape != expected_hw
        or c_src.shape != expected_hw
        or valid.shape != expected_hw
    ):
        raise ValueError(
            f"overlap depth/conf/valid arrays must all share shape {expected_hw}, got "
            f"src_depth={d_src.shape}, ref_conf={c_ref.shape}, src_conf={c_src.shape}, valid={valid.shape}"
        )
    if p_ref.shape != expected_hw + (3,) or p_src.shape != expected_hw + (3,):
        raise ValueError(
            f"overlap world points must share shape {expected_hw + (3,)}, "
            f"got ref={p_ref.shape} and src={p_src.shape}"
        )
    if (
        ref_ext.ndim != 3
        or src_ext.shape != ref_ext.shape
        or ref_ext.shape[0] != expected_hw[0]
        or ref_ext.shape[1:] not in {(3, 4), (4, 4)}
    ):
        raise ValueError(
            f"overlap extrinsics must match shape ({expected_hw[0]}, 3, 4) or (O, 4, 4), "
            f"got ref={ref_ext.shape} and src={src_ext.shape}"
        )

    num_overlap = int(d_ref.shape[0])
    joint_mask = (
        valid
        & np.isfinite(d_ref)
        & (d_ref > 0.0)
        & np.isfinite(d_src)
        & (d_src > 0.0)
        & np.all(np.isfinite(p_ref), axis=-1)
        & np.all(np.isfinite(p_src), axis=-1)
        & np.isfinite(c_ref)
        & np.isfinite(c_src)
    )
    if edge_rtol > 0.0:
        joint_mask &= ~compute_depth_edge_mask(d_ref, rtol=edge_rtol)
        joint_mask &= ~compute_depth_edge_mask(d_src, rtol=edge_rtol)

    if np.any(joint_mask) and conf_percentile > 0.0:
        min_conf = np.minimum(c_ref, c_src)
        thresh = float(np.percentile(min_conf[joint_mask], conf_percentile))
        joint_mask &= min_conf >= thresh

    # Balanced deterministic per-frame sampling capped at max_correspondences.
    per_frame_quota = max(1, int(max_correspondences) // max(num_overlap, 1))
    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    for f_idx in range(num_overlap):
        flat_idx = np.flatnonzero(joint_mask[f_idx].reshape(-1))
        if flat_idx.size == 0:
            continue
        if flat_idx.size > per_frame_quota:
            sample_pos = np.linspace(0, flat_idx.size - 1, num=per_frame_quota, dtype=np.int64)
            flat_idx = flat_idx[sample_pos]
        src_parts.append(p_src[f_idx].reshape(-1, 3)[flat_idx])
        dst_parts.append(p_ref[f_idx].reshape(-1, 3)[flat_idx])
        ca = np.maximum(c_ref[f_idx].reshape(-1)[flat_idx].astype(np.float64), 0.0)
        cb = np.maximum(c_src[f_idx].reshape(-1)[flat_idx].astype(np.float64), 0.0)
        # Log-compress 1 + exp(conf) weights so high-confidence flat walls never dominate geometry.
        weight_parts.append(np.log1p(np.sqrt(ca * cb)))

    fallback_used: str | None = None
    diagnostics: dict[str, float | int] = {
        "correspondence_count": 0,
        "inlier_count": 0,
        "inlier_ratio": 0.0,
        "rms_error": 0.0,
        "median_error": 0.0,
        "relative_rms_error": 0.0,
    }
    transform: VggtOmegaSim3Transform | None = None

    if src_parts:
        src_arr = np.concatenate(src_parts, axis=0)
        dst_arr = np.concatenate(dst_parts, axis=0)
        w_arr = np.concatenate(weight_parts, axis=0)
        if int(src_arr.shape[0]) >= min_inliers:
            try:
                transform, diagnostics = estimate_sim3_umeyama_irls(
                    src_arr,
                    dst_arr,
                    w_arr,
                    min_inliers=min_inliers,
                )
            except ValueError:
                transform = None

    if transform is None:
        transform, fallback_used = estimate_camera_fallback_sim3(
            src_extrinsics,
            ref_extrinsics,
            src_depth=d_src,
            dst_depth=d_ref,
            valid_masks=valid,
        )

    alignment = VggtOmegaWindowAlignment(
        window_index=int(window_index),
        frame_start=int(window_range[0]),
        frame_end=int(window_range[1]),
        overlap_start=int(overlap_range[0]),
        overlap_end=int(overlap_range[1]),
        handoff_frame=int(handoff_frame),
        scale=float(transform.scale),
        rotation_deg=_rotation_angle_deg(transform.rotation),
        translation_norm=float(np.linalg.norm(transform.translation)),
        correspondence_count=int(diagnostics["correspondence_count"]),
        inlier_count=int(diagnostics["inlier_count"]),
        inlier_ratio=float(diagnostics["inlier_ratio"]),
        rms_error=float(diagnostics["rms_error"]),
        median_error=float(diagnostics["median_error"]),
        relative_rms_error=float(diagnostics["relative_rms_error"]),
        fallback_used=fallback_used,
    )
    return transform, alignment


__all__ = [
    "VGGT_OMEGA_RECOMMENDED_WINDOW_OVERLAP",
    "VGGT_OMEGA_RECOMMENDED_WINDOW_SIZE",
    "VggtOmegaSim3Transform",
    "VggtOmegaWindowAlignment",
    "align_window_to_reference",
    "apply_sim3_to_window_predictions",
    "estimate_camera_fallback_sim3",
    "estimate_sim3_umeyama_irls",
    "plan_sliding_windows",
    "resolve_window_overlap",
    "weighted_umeyama_sim3",
]
