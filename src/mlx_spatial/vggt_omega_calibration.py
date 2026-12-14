"""Zero-SSD in-RAM KLD and 3D geometry calibration for VGGT-Omega mixed-precision / INT8."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mlx_memory import clear_mlx_cache
from .vggt_omega_assets import VGGT_OMEGA_DEFAULT_ROOT
from .vggt_omega_geometry import rotation_geodesic_error_deg
from .vggt_omega_inference import VggtOmegaInferencePipeline, VggtOmegaPredictions, VggtOmegaTrace
from .vggt_omega_preprocess import (
    VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    VggtOmegaPreprocessedInput,
    load_and_preprocess_vggt_omega_images,
)
from .vggt_omega_quant import resolve_vggt_omega_precision
from .vggt_omega_video import (
    load_and_preprocess_vggt_omega_video,
    resolve_vggt_omega_input_source,
)

VGGT_OMEGA_DEFAULT_PROBE_LAYERS = (
    "patch.0",
    "patch.1",
    "patch.23",
    "frame.0",
    "frame.11",
    "frame.23",
    "inter.0",
    "inter.2",
    "inter.11",
    "inter.23",
    "camera.0",
    "camera.3",
)


@dataclass(frozen=True)
class VggtOmegaCalibrationEntry:
    """KLD, 3D geometry parity, latency, and unified-memory report for one precision candidate."""

    precision: str
    group_size: int
    quantized_tensor_count: int
    attn_kld_mean: float
    attn_kld_max: float
    attn_kld_by_layer: dict[str, float]
    token_cosine_sim: float
    prefix_token_cosine_sim: float
    patch_token_cosine_sim: float
    conf_spatial_kld: float
    conf_mask_iou: float
    rot_error_deg_mean: float
    rot_error_deg_max: float
    trans_l2_error_mean: float
    trans_l2_error_max: float
    fov_error_deg_mean: float
    fov_error_deg_max: float
    depth_abs_rel: float
    depth_rmse: float
    depth_delta_1_05: float
    depth_delta_1_25: float
    world_point_rmse: float
    world_point_nrmse: float
    normal_cosine_sim: float
    load_s: float
    aggregator_s: float
    heads_s: float
    total_s: float
    peak_mlx_bytes: int | None
    peak_mlx_cache_bytes: int | None = None
    exempt_prefixes: tuple[str, ...] = ()
    fp32_prefixes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "precision": self.precision,
            "group_size": self.group_size,
            "quantized_tensor_count": self.quantized_tensor_count,
            "exempt_prefixes": list(self.exempt_prefixes),
            "fp32_prefixes": list(self.fp32_prefixes),
            "attn_kld_mean": self.attn_kld_mean,
            "attn_kld_max": self.attn_kld_max,
            "attn_kld_by_layer": dict(self.attn_kld_by_layer),
            "token_cosine_sim": self.token_cosine_sim,
            "prefix_token_cosine_sim": self.prefix_token_cosine_sim,
            "patch_token_cosine_sim": self.patch_token_cosine_sim,
            "conf_spatial_kld": self.conf_spatial_kld,
            "conf_mask_iou": self.conf_mask_iou,
            "rot_error_deg_mean": self.rot_error_deg_mean,
            "rot_error_deg_max": self.rot_error_deg_max,
            "trans_l2_error_mean": self.trans_l2_error_mean,
            "trans_l2_error_max": self.trans_l2_error_max,
            "fov_error_deg_mean": self.fov_error_deg_mean,
            "fov_error_deg_max": self.fov_error_deg_max,
            "depth_abs_rel": self.depth_abs_rel,
            "depth_rmse": self.depth_rmse,
            "depth_delta_1_05": self.depth_delta_1_05,
            "depth_delta_1_25": self.depth_delta_1_25,
            "world_point_rmse": self.world_point_rmse,
            "world_point_nrmse": self.world_point_nrmse,
            "normal_cosine_sim": self.normal_cosine_sim,
            "load_s": self.load_s,
            "aggregator_s": self.aggregator_s,
            "heads_s": self.heads_s,
            "total_s": self.total_s,
            "peak_mlx_bytes": self.peak_mlx_bytes,
            "peak_mlx_cache_bytes": self.peak_mlx_cache_bytes,
        }


@dataclass(frozen=True)
class VggtOmegaCalibrationReport:
    """Sequential in-RAM quantization calibration report across precision candidates."""

    reference_precision: str
    frame_count: int
    processed_size_hw: tuple[int, int]
    reference_timings_s: dict[str, float]
    reference_peak_mlx_bytes: int | None
    entries: tuple[VggtOmegaCalibrationEntry, ...]
    staged_unload: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "reference_precision": self.reference_precision,
            "staged_unload": self.staged_unload,
            "frame_count": self.frame_count,
            "processed_size_hw": list(self.processed_size_hw),
            "reference_timings_s": dict(self.reference_timings_s),
            "reference_peak_mlx_bytes": self.reference_peak_mlx_bytes,
            "entries": [entry.as_dict() for entry in self.entries],
        }


def compute_kl_divergence(
    p_ref: np.ndarray,
    p_cand: np.ndarray,
    *,
    eps: float = 1e-12,
) -> float:
    """Compute mean discrete KL(P_ref || P_cand) along the last axis in `float64`."""

    ref = np.maximum(np.asarray(p_ref, dtype=np.float64), 0.0)
    cand = np.maximum(np.asarray(p_cand, dtype=np.float64), 0.0)
    ref_sum = np.sum(ref, axis=-1, keepdims=True)
    cand_sum = np.sum(cand, axis=-1, keepdims=True)
    ref = np.clip(ref / np.maximum(ref_sum, eps), eps, 1.0)
    cand = np.clip(cand / np.maximum(cand_sum, eps), eps, 1.0)
    ref = ref / np.sum(ref, axis=-1, keepdims=True)
    cand = cand / np.sum(cand, axis=-1, keepdims=True)
    kld = np.sum(ref * (np.log(ref) - np.log(cand)), axis=-1)
    return float(np.mean(np.maximum(kld, 0.0)))


def compute_surface_normal_cosine_similarity(
    world_points_ref: np.ndarray,
    world_points_cand: np.ndarray,
    valid_masks: np.ndarray,
) -> float:
    """Compare finite-difference 3D surface normals across valid interior pixels."""

    ref = np.asarray(world_points_ref, dtype=np.float64)
    cand = np.asarray(world_points_cand, dtype=np.float64)
    valid = np.asarray(valid_masks, dtype=np.bool_)
    if ref.shape[1] < 3 or ref.shape[2] < 3:
        return 1.0

    def normals(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx = pts[:, 1:-1, 2:, :] - pts[:, 1:-1, :-2, :]
        dy = pts[:, 2:, 1:-1, :] - pts[:, :-2, 1:-1, :]
        cross = np.cross(dx, dy)
        finite = np.all(np.isfinite(cross), axis=-1)
        safe_cross = np.where(finite[..., None], cross, 0.0)
        norm = np.linalg.norm(safe_cross, axis=-1, keepdims=True)
        ok = finite & np.squeeze(norm > 1e-8, axis=-1)
        unit = safe_cross / np.maximum(norm, 1e-8)
        return unit, ok

    n_ref, ok_ref = normals(ref)
    n_cand, ok_cand = normals(cand)
    valid_stencil = (
        valid[:, 1:-1, 1:-1]
        & valid[:, 1:-1, 2:]
        & valid[:, 1:-1, :-2]
        & valid[:, 2:, 1:-1]
        & valid[:, :-2, 1:-1]
    )
    interior_ref = valid_stencil & ok_ref
    if not np.any(interior_ref):
        return 1.0
    dots = np.sum(n_ref[interior_ref] * n_cand[interior_ref], axis=-1)
    dots = np.where(ok_cand[interior_ref], np.clip(dots, -1.0, 1.0), 0.0)
    return float(np.mean(dots))


def _mean_per_token_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).reshape(-1, a.shape[-1])
    b_f = b.astype(np.float64).reshape(-1, b.shape[-1])
    if a_f.size == 0:
        return 1.0
    num = np.sum(a_f * b_f, axis=-1)
    denom = np.linalg.norm(a_f, axis=-1) * np.linalg.norm(b_f, axis=-1)
    valid = np.isfinite(num) & np.isfinite(denom) & (denom > 0.0)
    if not np.any(valid):
        return 0.0
    return float(np.mean(np.where(valid, np.clip(num / np.maximum(denom, 1e-12), -1.0, 1.0), 0.0)))


def compare_vggt_omega_predictions(
    ref: VggtOmegaPredictions,
    cand: VggtOmegaPredictions,
    *,
    cand_trace: VggtOmegaTrace,
    group_size_override: int | None = None,
    exempt_prefixes_override: tuple[str, ...] | None = None,
    fp32_prefixes_override: tuple[str, ...] | None = None,
) -> VggtOmegaCalibrationEntry:
    """Compute KLD and 3D geometry parity metrics between a reference and candidate run."""

    attn_kld_by_layer: dict[str, float] = {}
    if ref.probe_attention_probs and cand.probe_attention_probs:
        for key, ref_probs in sorted(ref.probe_attention_probs.items()):
            if key in cand.probe_attention_probs:
                attn_kld_by_layer[key] = compute_kl_divergence(
                    ref_probs, cand.probe_attention_probs[key]
                )
    attn_kld_mean = (
        float(np.mean(list(attn_kld_by_layer.values()))) if attn_kld_by_layer else 0.0
    )
    attn_kld_max = (
        float(np.max(list(attn_kld_by_layer.values()))) if attn_kld_by_layer else 0.0
    )

    token_cos = 1.0
    prefix_token_cos = 1.0
    patch_token_cos = 1.0
    patch_token_start = int(cand_trace.model_config.get("patch_token_start", 17))
    if ref.final_cached_tokens is not None and cand.final_cached_tokens is not None:
        a = ref.final_cached_tokens.astype(np.float64).reshape(-1)
        b = cand.final_cached_tokens.astype(np.float64).reshape(-1)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        token_cos = float(np.dot(a, b) / denom) if denom > 0.0 else 0.0
        n_tok = ref.final_cached_tokens.shape[2]
        split = min(patch_token_start, n_tok)
        prefix_token_cos = _mean_per_token_cosine(
            ref.final_cached_tokens[:, :, :split, :],
            cand.final_cached_tokens[:, :, :split, :],
        )
        if split < n_tok:
            patch_token_cos = _mean_per_token_cosine(
                ref.final_cached_tokens[:, :, split:, :],
                cand.final_cached_tokens[:, :, split:, :],
            )
    elif ref.camera_and_register_tokens is not None and cand.camera_and_register_tokens is not None:
        prefix_token_cos = _mean_per_token_cosine(
            ref.camera_and_register_tokens, cand.camera_and_register_tokens
        )

    valid = ref.valid_masks & np.isfinite(ref.depth[..., 0]) & (ref.depth[..., 0] > 0.0)

    # Spatial KLD + top-80% confidence-mask IoU over valid pixels
    conf_klds: list[float] = []
    for frame_idx in range(ref.depth_conf.shape[0]):
        fmask = valid[frame_idx]
        if np.any(fmask):
            p_r = ref.depth_conf[frame_idx][fmask].astype(np.float64)
            p_c = cand.depth_conf[frame_idx][fmask].astype(np.float64)
            if not np.all(np.isfinite(p_c)):
                conf_klds.append(float("nan"))
            else:
                conf_klds.append(
                    compute_kl_divergence(np.maximum(p_r, 1e-8), np.maximum(p_c, 1e-8))
                )
    conf_spatial_kld = float(np.mean(conf_klds)) if conf_klds else 0.0

    conf_mask_iou = 1.0
    if np.any(valid):
        c_ref_v = ref.depth_conf[valid].astype(np.float64)
        c_cand_v = cand.depth_conf[valid].astype(np.float64)
        if not np.all(np.isfinite(c_cand_v)):
            conf_mask_iou = 0.0
        else:
            ref_top = c_ref_v >= float(np.percentile(c_ref_v, 20.0))
            cand_top = c_cand_v >= float(np.percentile(c_cand_v, 20.0))
            union = int(np.sum(ref_top | cand_top))
            conf_mask_iou = float(np.sum(ref_top & cand_top) / union) if union > 0 else 1.0

    rot_errs = rotation_geodesic_error_deg(cand.extrinsics[:, :3, :3], ref.extrinsics[:, :3, :3])
    trans_errs = np.linalg.norm(
        cand.extrinsics[:, :3, 3].astype(np.float64) - ref.extrinsics[:, :3, 3].astype(np.float64),
        axis=-1,
    )
    fov_errs_deg = np.degrees(
        np.abs(cand.pose_enc[:, 7:9].astype(np.float64) - ref.pose_enc[:, 7:9].astype(np.float64))
    )

    if np.any(valid):
        d_ref = ref.depth[..., 0][valid].astype(np.float64)
        d_cand = cand.depth[..., 0][valid].astype(np.float64)
        cand_ok = np.isfinite(d_cand) & (d_cand > 0.0)
        depth_abs_rel = float(np.mean(np.abs(d_cand - d_ref) / np.maximum(d_ref, 1e-6)))
        depth_rmse = float(np.sqrt(np.mean((d_cand - d_ref) ** 2)))
        safe_cand = np.where(cand_ok, d_cand, np.nan)
        ratio = np.maximum(
            safe_cand / np.maximum(d_ref, 1e-6),
            d_ref / np.maximum(safe_cand, 1e-6),
        )
        depth_delta_1_05 = float(np.mean(cand_ok & (ratio < 1.05)))
        depth_delta_1_25 = float(np.mean(cand_ok & (ratio < 1.25)))

        wp_diff = cand.world_points[valid].astype(np.float64) - ref.world_points[valid].astype(np.float64)
        world_point_rmse = float(np.sqrt(np.mean(np.sum(wp_diff * wp_diff, axis=-1))))
        median_depth = max(float(np.median(d_ref)), 1e-6)
        world_point_nrmse = world_point_rmse / median_depth
    else:
        depth_abs_rel = 0.0
        depth_rmse = 0.0
        depth_delta_1_05 = 1.0
        depth_delta_1_25 = 1.0
        world_point_rmse = 0.0
        world_point_nrmse = 0.0

    normal_cos = compute_surface_normal_cosine_similarity(
        ref.world_points, cand.world_points, valid
    )

    timings = cand_trace.stage_timings_s
    load_s = float(timings.get("load_aggregator", 0.0) + timings.get("load_heads", 0.0))
    aggregator_s = float(timings.get("aggregator", 0.0))
    heads_s = float(timings.get("camera_head", 0.0) + timings.get("dense_head", 0.0))
    total_s = float(timings.get("total", 0.0))
    peak_bytes = _peak_mlx_counter(cand_trace.memory_snapshots, "peak_bytes")
    peak_cache_bytes = _peak_mlx_counter(cand_trace.memory_snapshots, "cache_bytes")

    return VggtOmegaCalibrationEntry(
        precision=cand_trace.precision,
        group_size=cand_trace.group_size if group_size_override is None else int(group_size_override),
        quantized_tensor_count=cand_trace.quantized_tensor_count,
        attn_kld_mean=attn_kld_mean,
        attn_kld_max=attn_kld_max,
        attn_kld_by_layer=attn_kld_by_layer,
        token_cosine_sim=token_cos,
        prefix_token_cosine_sim=prefix_token_cos,
        patch_token_cosine_sim=patch_token_cos,
        conf_spatial_kld=conf_spatial_kld,
        conf_mask_iou=conf_mask_iou,
        rot_error_deg_mean=float(np.mean(rot_errs)),
        rot_error_deg_max=float(np.max(rot_errs)),
        trans_l2_error_mean=float(np.mean(trans_errs)),
        trans_l2_error_max=float(np.max(trans_errs)),
        fov_error_deg_mean=float(np.mean(fov_errs_deg)),
        fov_error_deg_max=float(np.max(fov_errs_deg)),
        depth_abs_rel=depth_abs_rel,
        depth_rmse=depth_rmse,
        depth_delta_1_05=depth_delta_1_05,
        depth_delta_1_25=depth_delta_1_25,
        world_point_rmse=world_point_rmse,
        world_point_nrmse=world_point_nrmse,
        normal_cosine_sim=normal_cos,
        load_s=load_s,
        aggregator_s=aggregator_s,
        heads_s=heads_s,
        total_s=total_s,
        peak_mlx_bytes=peak_bytes,
        peak_mlx_cache_bytes=peak_cache_bytes,
        exempt_prefixes=(
            cand_trace.exempt_prefixes
            if exempt_prefixes_override is None
            else exempt_prefixes_override
        ),
        fp32_prefixes=(
            cand_trace.fp32_prefixes
            if fp32_prefixes_override is None
            else fp32_prefixes_override
        ),
    )


def calibrate_vggt_omega_quantization(
    inputs: str | Path | Sequence[str | Path] | VggtOmegaPreprocessedInput,
    *,
    source: str | Path = VGGT_OMEGA_DEFAULT_ROOT,
    reference_precision: str = "bf16",
    reference_group_size: int = 64,
    candidates: Sequence[tuple[str, int]] = (
        ("bf16", 64),
        ("int8-backbone", 64),
        ("int8-backbone", 128),
        ("int8-trunk", 64),
    ),
    exempt_prefixes: Sequence[str] = (),
    fp32_prefixes: Sequence[str] = (),
    staged_unload: bool = True,
    image_resolution: int = VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    mode: str = "balanced",
    stride: int = 1,
    max_frames: int | None = 4,
    video_fps: float | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    exif_transpose: bool = True,
    frame_batch_size: int | None = 16,
    frames_chunk_size: int = 2,
    pixel_center_offset: float = 0.5,
    probe_layers: Sequence[str] | None = None,
    probe_max_queries: int = 32,
) -> VggtOmegaCalibrationReport:
    """Run sequential zero-SSD in-RAM calibration comparing reference vs candidate precisions."""

    if not candidates:
        raise ValueError("at least one calibration candidate is required")
    ref_spec = resolve_vggt_omega_precision(reference_precision, group_size=reference_group_size)
    validated_candidates = [
        (
            precision_name,
            int(group_size),
            resolve_vggt_omega_precision(
                precision_name,
                group_size=int(group_size),
                exempt_prefixes=exempt_prefixes,
                fp32_prefixes=fp32_prefixes,
            ),
        )
        for precision_name, group_size in candidates
    ]

    with VggtOmegaInferencePipeline(
        source,
        precision=ref_spec.name,
        group_size=ref_spec.group_size,
        staged_unload=staged_unload,
    ) as ref_pipe:
        insp = ref_pipe.inspect()
        if not insp.ready or insp.config is None:
            reason = insp.blocker.reason if insp.blocker else "VGGT-Omega checkpoint is not ready"
            raise RuntimeError(reason)
        config = insp.config

        if isinstance(inputs, VggtOmegaPreprocessedInput):
            if any(arg is not None for arg in (video_fps, start_sec, end_sec)):
                raise ValueError("video_fps, start_sec, and end_sec are only valid for video file inputs")
            preprocessed = inputs
        else:
            input_kind, video_path = resolve_vggt_omega_input_source(inputs)
            if input_kind == "video":
                assert video_path is not None
                preprocessed = load_and_preprocess_vggt_omega_video(
                    video_path,
                    image_resolution=image_resolution,
                    mode=mode,
                    patch_size=config.patch_size,
                    video_fps=video_fps,
                    stride=stride,
                    max_frames=max_frames,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    exif_transpose=exif_transpose,
                )
            else:
                if any(arg is not None for arg in (video_fps, start_sec, end_sec)):
                    raise ValueError(
                        "video_fps, start_sec, and end_sec are only valid for video file inputs"
                    )
                preprocessed = load_and_preprocess_vggt_omega_images(
                    inputs,
                    image_resolution=image_resolution,
                    mode=mode,
                    patch_size=config.patch_size,
                    stride=stride,
                    max_frames=max_frames,
                    exif_transpose=exif_transpose,
                )

        resolved_probes = (
            tuple(probe_layers)
            if probe_layers is not None
            else _default_probe_layers_for_config(
                config.patch_embed_depth,
                config.aggregator_depth,
                config.camera_trunk_depth,
            )
        )

        ref_res = ref_pipe.reconstruct(
            preprocessed,
            frame_batch_size=frame_batch_size,
            frames_chunk_size=frames_chunk_size,
            pixel_center_offset=pixel_center_offset,
            output_dir=None,
            probe_layers=resolved_probes,
            probe_max_queries=probe_max_queries,
            return_final_tokens=True,
        )
        if not ref_res.ready or ref_res.predictions is None or ref_res.trace is None:
            reason = ref_res.blocker.reason if ref_res.blocker else "reference calibration run failed"
            raise RuntimeError(reason)
        ref_preds = ref_res.predictions
        ref_trace = ref_res.trace

    clear_mlx_cache()

    entries: list[VggtOmegaCalibrationEntry] = []
    for precision_name, group_size, cand_spec in validated_candidates:
        same_effective_config = (
            precision_name == ref_spec.name
            and (precision_name == "fp32" or cand_spec.fp32_prefixes == ref_spec.fp32_prefixes)
            and (
                not ref_spec.uses_int8
                or (
                    cand_spec.group_size == ref_spec.group_size
                    and cand_spec.exempt_prefixes == ref_spec.exempt_prefixes
                )
            )
        )
        if same_effective_config:
            entries.append(
                compare_vggt_omega_predictions(
                    ref_preds,
                    ref_preds,
                    cand_trace=ref_trace,
                    group_size_override=group_size,
                    exempt_prefixes_override=cand_spec.exempt_prefixes,
                    fp32_prefixes_override=cand_spec.fp32_prefixes,
                )
            )
            continue
        with VggtOmegaInferencePipeline(
            source,
            precision=precision_name,
            group_size=group_size,
            exempt_prefixes=exempt_prefixes,
            fp32_prefixes=fp32_prefixes,
            staged_unload=staged_unload,
        ) as cand_pipe:
            cand_res = cand_pipe.reconstruct(
                preprocessed,
                frame_batch_size=frame_batch_size,
                frames_chunk_size=frames_chunk_size,
                pixel_center_offset=pixel_center_offset,
                output_dir=None,
                probe_layers=resolved_probes,
                probe_max_queries=probe_max_queries,
                return_final_tokens=True,
            )
            if not cand_res.ready or cand_res.predictions is None or cand_res.trace is None:
                reason = (
                    cand_res.blocker.reason
                    if cand_res.blocker
                    else f"candidate calibration run failed for {precision_name}"
                )
                raise RuntimeError(reason)
            entries.append(
                compare_vggt_omega_predictions(
                    ref_preds, cand_res.predictions, cand_trace=cand_res.trace
                )
            )
            del cand_res
        clear_mlx_cache()

    return VggtOmegaCalibrationReport(
        reference_precision=reference_precision,
        frame_count=preprocessed.frame_count,
        processed_size_hw=preprocessed.processed_size,
        reference_timings_s=dict(ref_trace.stage_timings_s),
        reference_peak_mlx_bytes=_peak_mlx_counter(ref_trace.memory_snapshots, "peak_bytes"),
        entries=tuple(entries),
        staged_unload=staged_unload,
    )


def _default_probe_layers_for_config(
    patch_depth: int,
    agg_depth: int,
    camera_depth: int = 4,
) -> tuple[str, ...]:
    if patch_depth >= 24 and agg_depth >= 24 and camera_depth >= 4:
        return VGGT_OMEGA_DEFAULT_PROBE_LAYERS
    mid = max(0, agg_depth // 2 - 1)
    last_patch = max(0, patch_depth - 1)
    last_agg = max(0, agg_depth - 1)
    candidates = [
        "patch.0",
        f"patch.{min(1, last_patch)}",
        f"patch.{last_patch}",
        "frame.0",
        f"frame.{mid}",
        f"frame.{last_agg}",
        "inter.0",
        f"inter.{min(2, last_agg)}",
        f"inter.{mid}",
        f"inter.{last_agg}",
    ]
    if camera_depth > 0:
        candidates.append("camera.0")
        candidates.append(f"camera.{camera_depth - 1}")
    return tuple(dict.fromkeys(candidates))


def _peak_mlx_counter(
    snapshots: Mapping[str, Mapping[str, int | None]],
    key: str,
) -> int | None:
    vals = [
        int(val)
        for snap in snapshots.values()
        if (val := snap.get(key)) is not None
    ]
    return max(vals) if vals else None


__all__ = [
    "VGGT_OMEGA_DEFAULT_PROBE_LAYERS",
    "VggtOmegaCalibrationEntry",
    "VggtOmegaCalibrationReport",
    "calibrate_vggt_omega_quantization",
    "compare_vggt_omega_predictions",
    "compute_kl_divergence",
    "compute_surface_normal_cosine_similarity",
]
