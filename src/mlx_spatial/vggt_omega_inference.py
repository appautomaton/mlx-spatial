"""Staged, Torch-free, zero-SSD-amplification MLX inference pipeline for VGGT-Omega."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from .mlx_memory import clear_mlx_cache, mlx_memory_snapshot, reset_mlx_peak_memory
from .torch_checkpoint import TorchZipCheckpoint, open_torch_zip_checkpoint
from .vggt_omega_aggregator import (
    VggtOmegaAggregator,
    load_vggt_omega_aggregator,
)
from .vggt_omega_assets import (
    VGGT_OMEGA_DEFAULT_ROOT,
    VggtOmegaCheckpointInspection,
    VggtOmegaModelConfig,
    inspect_vggt_omega_checkpoint,
    validate_vggt_omega_assets,
)
from .vggt_omega_colmap import (
    VGGT_OMEGA_COLMAP_SPACES,
    export_vggt_omega_colmap,
)
from .vggt_omega_export import (
    export_vggt_omega_cameras_json,
    export_vggt_omega_point_cloud_ply,
    export_vggt_omega_scene_npz,
    export_vggt_omega_trace_json,
    select_vggt_omega_point_cloud,
)
from .vggt_omega_scene_glb import export_vggt_omega_scene_glb
from .vggt_omega_geometry import (
    build_point_confidence_mask,
    encoding_to_camera,
    unproject_depth_to_world_points,
)
from .vggt_omega_heads import (
    VggtOmegaCameraHead,
    VggtOmegaDenseHead,
    load_vggt_omega_camera_head,
    load_vggt_omega_dense_head,
)
from .vggt_omega_preprocess import (
    VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    VggtOmegaPreprocessedInput,
    load_and_preprocess_vggt_omega_images,
)
from .vggt_omega_quant import (
    VggtOmegaPrecisionSpec,
    resolve_vggt_omega_precision,
)
from .vggt_omega_stitch import (
    VggtOmegaWindowAlignment,
    align_window_to_reference,
    apply_sim3_to_window_predictions,
    plan_sliding_windows,
    resolve_window_overlap,
)
from .vggt_omega_video import (
    VggtOmegaVideoDependencyError,
    load_and_preprocess_vggt_omega_video,
    resolve_ffmpeg_binaries,
    resolve_vggt_omega_input_source,
    resolve_video_max_frames,
)


@dataclass(frozen=True)
class VggtOmegaBlocker:
    """Structured setup or execution blocker for VGGT-Omega inference."""

    stage: str
    operation: str
    reason: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class VggtOmegaPredictions:
    """Detached NumPy geometry predictions for one multi-view VGGT-Omega run."""

    image_paths: tuple[Path, ...]
    images_nhwc: np.ndarray
    valid_masks: np.ndarray
    pose_enc: np.ndarray
    extrinsics: np.ndarray
    intrinsics: np.ndarray
    depth: np.ndarray
    depth_conf: np.ndarray
    world_points: np.ndarray
    image_size_hw: tuple[int, int]
    patch_grid: tuple[int, int]
    pixel_center_offset: float
    camera_and_register_tokens: np.ndarray | None = None
    probe_attention_probs: dict[str, np.ndarray] | None = None
    final_cached_tokens: np.ndarray | None = None


@dataclass(frozen=True)
class VggtOmegaTrace:
    """Timing, mixed-precision, and unified-memory trace for one inference run."""

    precision: str
    group_size: int
    staged_unload: bool
    quantized_tensor_count: int
    frame_count: int
    processed_size_hw: tuple[int, int]
    patch_grid: tuple[int, int]
    stage_timings_s: dict[str, float]
    memory_snapshots: dict[str, dict[str, int | None]]
    model_config: dict[str, object]
    exempt_prefixes: tuple[str, ...] = ()
    fp32_prefixes: tuple[str, ...] = ()
    exported_point_count: int | None = None
    glb_frustum_depth: float | None = None
    glb_bytes: int | None = None
    glb_align_to_frame0: bool | None = None
    colmap_space: str | None = None
    source_type: str = "images"
    window_size: int | None = None
    window_overlap: int | None = None
    window_count: int = 1
    window_alignments: tuple[VggtOmegaWindowAlignment, ...] = ()
    staged_unload_events: tuple[str, ...] = ()
    video_max_frames: int | None = None
    video_max_frames_policy: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "precision": self.precision,
            "group_size": self.group_size,
            "staged_unload": self.staged_unload,
            "staged_unload_events": list(self.staged_unload_events),
            "quantized_tensor_count": self.quantized_tensor_count,
            "exempt_prefixes": list(self.exempt_prefixes),
            "fp32_prefixes": list(self.fp32_prefixes),
            "source_type": self.source_type,
            "video_max_frames": self.video_max_frames,
            "video_max_frames_policy": self.video_max_frames_policy,
            "frame_count": self.frame_count,
            "processed_size_hw": list(self.processed_size_hw),
            "patch_grid": list(self.patch_grid),
            "window_size": self.window_size,
            "window_overlap": self.window_overlap,
            "window_count": self.window_count,
            "window_alignments": [entry.as_dict() for entry in self.window_alignments],
            "exported_point_count": self.exported_point_count,
            "glb_frustum_depth": self.glb_frustum_depth,
            "glb_bytes": self.glb_bytes,
            "glb_align_to_frame0": self.glb_align_to_frame0,
            "colmap_space": self.colmap_space,
            "stage_timings_s": dict(self.stage_timings_s),
            "memory_snapshots": dict(self.memory_snapshots),
            "model_config": dict(self.model_config),
        }


@dataclass(frozen=True)
class VggtOmegaResult:
    """Result object returned by `VggtOmegaInferencePipeline.reconstruct`."""

    ready: bool
    blocker: VggtOmegaBlocker | None
    predictions: VggtOmegaPredictions | None
    trace: VggtOmegaTrace | None
    artifacts: dict[str, Path]


class VggtOmegaInferencePipeline:
    """Reusable or staged-unload MLX inference pipeline for VGGT-Omega.

    Streams tensors straight from the official `.pt` checkpoint in RAM without writing
    quantized shadow weights to SSD. Opens the ZIP archive once per cold load across
    inspection, aggregator, camera head, and dense head.
    """

    def __init__(
        self,
        source: str | Path = VGGT_OMEGA_DEFAULT_ROOT,
        *,
        precision: str = "bf16",
        group_size: int = 64,
        exempt_prefixes: Sequence[str] = (),
        fp32_prefixes: Sequence[str] = (),
        staged_unload: bool = False,
        max_archive_bytes: int | None = 16 * 1024**3,
        max_tensor_bytes: int | None = 16 * 1024**3,
    ) -> None:
        self.source = Path(source)
        self.precision_spec: VggtOmegaPrecisionSpec = resolve_vggt_omega_precision(
            precision,
            group_size=group_size,
            exempt_prefixes=exempt_prefixes,
            fp32_prefixes=fp32_prefixes,
        )
        self.staged_unload = bool(staged_unload)
        self.max_archive_bytes = max_archive_bytes
        self.max_tensor_bytes = max_tensor_bytes

        self._inspection: VggtOmegaCheckpointInspection | None = None
        self._aggregator: VggtOmegaAggregator | None = None
        self._camera_head: VggtOmegaCameraHead | None = None
        self._dense_head: VggtOmegaDenseHead | None = None

    def __enter__(self) -> VggtOmegaInferencePipeline:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.unload()

    def inspect(
        self,
        *,
        open_handle: TorchZipCheckpoint | None = None,
    ) -> VggtOmegaCheckpointInspection:
        if self._inspection is None:
            self._inspection = inspect_vggt_omega_checkpoint(
                open_handle if open_handle is not None else self.source,
                max_archive_bytes=self.max_archive_bytes,
                max_tensor_bytes=self.max_tensor_bytes,
            )
        return self._inspection

    def unload(self) -> None:
        """Release all loaded MLX module weights and reclaim Metal cache memory."""

        self._aggregator = None
        self._camera_head = None
        self._dense_head = None
        clear_mlx_cache()

    def reconstruct(
        self,
        inputs: str | Path | Sequence[str | Path] | VggtOmegaPreprocessedInput,
        *,
        image_resolution: int = VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
        mode: str = "balanced",
        stride: int = 1,
        max_frames: int | None = None,
        video_fps: float | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        exif_transpose: bool = True,
        window_size: int | None = None,
        window_overlap: int | None = None,
        frame_batch_size: int | None = 16,
        frames_chunk_size: int = 2,
        pixel_center_offset: float = 0.5,
        output_dir: str | Path | None = None,
        export_npz: bool = False,
        export_ply: bool = True,
        export_glb: bool = True,
        frustum_scale: float = 0.05,
        align_to_frame0: bool = False,
        export_colmap: bool = False,
        colmap_space: str = "original",
        conf_percentile: float = 20.0,
        min_conf: float | None = None,
        max_depth: float | None = None,
        edge_rtol: float | None = 0.03,
        max_points: int | None = 500_000,
        probe_layers: Collection[str] | None = None,
        probe_max_queries: int = 32,
        return_final_tokens: bool = False,
        eval_interval: int = 2,
    ) -> VggtOmegaResult:
        """Run end-to-end camera, depth, and world-point reconstruction."""

        if frames_chunk_size <= 0:
            raise ValueError(f"frames_chunk_size must be positive, got {frames_chunk_size}")
        if frame_batch_size is not None and frame_batch_size <= 0:
            raise ValueError(f"frame_batch_size must be positive when set, got {frame_batch_size}")
        if not math.isfinite(pixel_center_offset):
            raise ValueError(f"pixel_center_offset must be finite, got {pixel_center_offset}")
        if not math.isfinite(conf_percentile) or not (0.0 <= conf_percentile < 100.0):
            raise ValueError(f"conf_percentile must be finite and in [0, 100), got {conf_percentile}")
        if max_points is not None and max_points <= 0:
            raise ValueError(f"max_points must be positive when set, got {max_points}")
        if edge_rtol is not None and (not math.isfinite(edge_rtol) or edge_rtol <= 0.0):
            raise ValueError(f"edge_rtol must be finite and positive when set, got {edge_rtol}")
        if max_depth is not None and (not math.isfinite(max_depth) or max_depth <= 0.0):
            raise ValueError(f"max_depth must be finite and positive when set, got {max_depth}")
        if min_conf is not None and not math.isfinite(min_conf):
            raise ValueError(f"min_conf must be finite when set, got {min_conf}")
        if not math.isfinite(frustum_scale) or frustum_scale <= 0.0:
            raise ValueError(f"frustum_scale must be finite and positive, got {frustum_scale}")
        if colmap_space not in VGGT_OMEGA_COLMAP_SPACES:
            raise ValueError(
                f"colmap_space must be one of {VGGT_OMEGA_COLMAP_SPACES}, got {colmap_space!r}"
            )
        if video_fps is not None and (not math.isfinite(video_fps) or video_fps <= 0.0):
            raise ValueError(f"video_fps must be finite and positive when set, got {video_fps}")
        if max_frames is not None and (
            isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 0
        ):
            raise ValueError(
                f"max_frames must be a non-negative integer when set (pass 0 for unlimited), got {max_frames!r}"
            )
        if start_sec is not None and (not math.isfinite(start_sec) or start_sec < 0.0):
            raise ValueError(f"start_sec must be finite and non-negative when set, got {start_sec}")
        if end_sec is not None and (not math.isfinite(end_sec) or end_sec <= 0.0):
            raise ValueError(f"end_sec must be finite and positive when set, got {end_sec}")
        if start_sec is not None and end_sec is not None and end_sec <= start_sec:
            raise ValueError(f"end_sec ({end_sec}) must be greater than start_sec ({start_sec})")

        resolved_window_overlap: int | None = None
        if window_size is None:
            if window_overlap is not None:
                raise ValueError("window_overlap requires window_size to be set")
        else:
            resolved_window_overlap = resolve_window_overlap(window_size, window_overlap)

        has_video_only_args = any(arg is not None for arg in (video_fps, start_sec, end_sec))
        input_kind = "images"
        video_path: Path | None = None
        if isinstance(inputs, VggtOmegaPreprocessedInput):
            if has_video_only_args:
                raise ValueError("video_fps, start_sec, and end_sec are only valid for video file inputs")
            _validate_preprocessed_input(inputs)
            if window_size is not None and inputs.frame_count > window_size:
                if probe_layers or return_final_tokens:
                    raise ValueError(
                        "probe_layers and return_final_tokens are not supported in multi-window "
                        "sliding-window mode"
                    )
        else:
            input_kind, video_path = resolve_vggt_omega_input_source(inputs)
            if input_kind != "video" and has_video_only_args:
                raise ValueError("video_fps, start_sec, and end_sec are only valid for video file inputs")
            if input_kind == "video":
                assert video_path is not None
                if not video_path.exists():
                    raise FileNotFoundError(f"VGGT-Omega video file not found: {video_path}")
                try:
                    resolve_ffmpeg_binaries()
                except VggtOmegaVideoDependencyError as error:
                    return VggtOmegaResult(
                        ready=False,
                        blocker=VggtOmegaBlocker(
                            stage="video",
                            operation="resolve_ffmpeg_binaries",
                            reason=str(error),
                            metadata={
                                "video_path": str(video_path),
                                "missing_binaries": list(error.missing_binaries),
                                "install_hint": error.install_hint,
                            },
                        ),
                        predictions=None,
                        trace=None,
                        artifacts={},
                    )

        needs_checkpoint_io = (
            self._inspection is None
            or self._aggregator is None
            or self._camera_head is None
            or self._dense_head is None
        )
        validation = validate_vggt_omega_assets(self.source)
        if not validation.ready:
            inspection = self.inspect()
            blk = inspection.blocker
            return VggtOmegaResult(
                ready=False,
                blocker=VggtOmegaBlocker(
                    stage=blk.stage if blk else "assets",
                    operation=blk.operation if blk else "inspect_vggt_omega_checkpoint",
                    reason=blk.reason if blk else "VGGT-Omega checkpoint is not ready.",
                    metadata=dict(blk.metadata) if blk else {},
                ),
                predictions=None,
                trace=None,
                artifacts={},
            )

        # Open the PyTorch ZIP checkpoint once per run when any module or header still needs I/O.
        ckpt_ctx: AbstractContextManager[TorchZipCheckpoint | None] = nullcontext(None)
        if needs_checkpoint_io:
            try:
                ckpt_ctx = open_torch_zip_checkpoint(
                    validation.checkpoint_path,
                    max_archive_bytes=self.max_archive_bytes,
                    max_tensor_bytes=self.max_tensor_bytes,
                )
            except Exception as error:
                return VggtOmegaResult(
                    ready=False,
                    blocker=VggtOmegaBlocker(
                        stage="checkpoint",
                        operation="open_torch_zip_checkpoint",
                        reason=f"Failed to open VGGT-Omega checkpoint: {error}",
                        metadata={"checkpoint_path": str(validation.checkpoint_path)},
                    ),
                    predictions=None,
                    trace=None,
                    artifacts={},
                )

        with ckpt_ctx as open_handle:
            inspection = self.inspect(open_handle=open_handle)
            if not inspection.ready or inspection.config is None:
                blk = inspection.blocker
                return VggtOmegaResult(
                    ready=False,
                    blocker=VggtOmegaBlocker(
                        stage=blk.stage if blk else "checkpoint",
                        operation=blk.operation if blk else "inspect_vggt_omega_checkpoint",
                        reason=blk.reason if blk else "VGGT-Omega checkpoint is not ready.",
                        metadata=dict(blk.metadata) if blk else {},
                    ),
                    predictions=None,
                    trace=None,
                    artifacts={},
                )

            config = inspection.config
            stream_source: Path | TorchZipCheckpoint = (
                open_handle if open_handle is not None else inspection.validation.checkpoint_path
            )
            stage_timings_s: dict[str, float] = {}
            memory_snapshots: dict[str, dict[str, int | None]] = {}

            reset_mlx_peak_memory()
            t_total_start = perf_counter()

            # Stage 1: Image or zero-SSD video discovery & streaming preprocessing (CPU / NumPy)
            t0 = perf_counter()
            video_max_frames: int | None = None
            video_max_frames_policy: str | None = None
            if isinstance(inputs, VggtOmegaPreprocessedInput):
                preprocessed = inputs
            elif input_kind == "video":
                assert video_path is not None
                video_max_frames, video_max_frames_policy = resolve_video_max_frames(max_frames)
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
                image_max_frames = None if max_frames == 0 else max_frames
                preprocessed = load_and_preprocess_vggt_omega_images(
                    inputs,
                    image_resolution=image_resolution,
                    mode=mode,
                    patch_size=config.patch_size,
                    stride=stride,
                    max_frames=image_max_frames,
                    exif_transpose=exif_transpose,
                )
            stage_timings_s["preprocess"] = perf_counter() - t0

            if window_size is not None and preprocessed.frame_count > window_size:
                assert resolved_window_overlap is not None
                if probe_layers or return_final_tokens:
                    raise ValueError(
                        "probe_layers and return_final_tokens are not supported in multi-window "
                        "sliding-window mode"
                    )
                windows = plan_sliding_windows(
                    preprocessed.frame_count,
                    window_size,
                    resolved_window_overlap,
                )
            else:
                windows = ((0, preprocessed.frame_count),)

            # Stage 2, Stage 3 & Stage 4: Single-window or sliding-window Sim(3) reconstruction.
            quantized_count = 0
            probe_probs_np: dict[str, np.ndarray] = {}
            cam_reg_tokens_np: np.ndarray | None = None
            final_tokens_np: np.ndarray | None = None
            window_alignments: list[VggtOmegaWindowAlignment] = []
            staged_unload_events: list[str] = []
            aggregator: VggtOmegaAggregator | None = None
            camera_head: VggtOmegaCameraHead | None = None
            dense_head: VggtOmegaDenseHead | None = None
            try:
                if len(windows) == 1:
                    t0 = perf_counter()
                    aggregator = self._ensure_aggregator(stream_source, config)
                    stage_timings_s["load_aggregator"] = perf_counter() - t0
                    quantized_count += aggregator.quantized_tensor_count
                    memory_snapshots["after_load_aggregator"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    t0 = perf_counter()
                    agg_out = aggregator.forward(
                        preprocessed.images_nhwc,
                        probe_layers=probe_layers,
                        probe_max_queries=probe_max_queries,
                        eval_interval=eval_interval,
                        frame_batch_size=frame_batch_size,
                    )
                    cached_tokens = agg_out.cached_tokens
                    if agg_out.probe_attention_probs:
                        for key, val in agg_out.probe_attention_probs.items():
                            probe_probs_np[key] = np.array(val.astype(mx.float32), copy=True)
                    last_idx = config.cached_layers[-1]
                    cam_reg_tokens_np = np.array(
                        cached_tokens[last_idx][:, :, : config.patch_token_start, :].astype(
                            mx.float32
                        ),
                        copy=True,
                    )[0]
                    if return_final_tokens:
                        final_tokens_np = np.array(
                            cached_tokens[last_idx].astype(mx.float32), copy=True
                        )
                    stage_timings_s["aggregator"] = perf_counter() - t0
                    memory_snapshots["after_aggregator"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    if self.staged_unload:
                        self._aggregator = None
                        aggregator = None
                        staged_unload_events.append("aggregator")
                    del agg_out
                    clear_mlx_cache()

                    # Stage 3a: Load & run CameraHead (release before DenseHead if staged_unload=True)
                    t0 = perf_counter()
                    camera_head = self._ensure_camera_head(stream_source, config)
                    load_cam_s = perf_counter() - t0
                    quantized_count += camera_head.quantized_tensor_count
                    memory_snapshots["after_load_camera_head"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    t0 = perf_counter()
                    cam_probe_sink: dict[str, mx.array] | None = {} if probe_layers else None
                    pose_enc_mx = camera_head.forward(
                        cached_tokens,
                        patch_token_start=config.patch_token_start,
                        probe_layers=probe_layers,
                        probe_max_queries=probe_max_queries,
                        probe_sink=cam_probe_sink,
                    )
                    mx.eval(pose_enc_mx)
                    pose_enc_np = np.array(pose_enc_mx.astype(mx.float32), copy=True)[0]
                    if cam_probe_sink:
                        for key, val in cam_probe_sink.items():
                            probe_probs_np[key] = np.array(val.astype(mx.float32), copy=True)
                    del pose_enc_mx, cam_probe_sink
                    stage_timings_s["camera_head"] = perf_counter() - t0

                    if self.staged_unload:
                        self._camera_head = None
                        camera_head = None
                        clear_mlx_cache()
                        staged_unload_events.append("camera_head")

                    # Stage 3b: Load & run DenseHead in float32, streaming chunks straight to NumPy
                    t0 = perf_counter()
                    dense_head = self._ensure_dense_head(stream_source, config)
                    load_dense_s = perf_counter() - t0
                    stage_timings_s["load_heads"] = load_cam_s + load_dense_s
                    memory_snapshots["after_load_heads"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    t0 = perf_counter()
                    depth_batch, conf_batch = dense_head.forward_numpy(
                        cached_tokens,
                        image_size_hw=preprocessed.processed_size,
                        patch_token_start=config.patch_token_start,
                        frames_chunk_size=frames_chunk_size,
                    )
                    depth_np = depth_batch[0]
                    depth_conf_np = conf_batch[0]
                    del depth_batch, conf_batch, cached_tokens
                    stage_timings_s["dense_head"] = perf_counter() - t0
                    memory_snapshots["after_heads"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    if self.staged_unload:
                        self._dense_head = None
                        dense_head = None
                        staged_unload_events.append("dense_head")
                    clear_mlx_cache()
                    memory_snapshots["after_cleanup"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    # Stage 4: Camera decoding & BLAS 3D world-point unprojection (CPU / NumPy)
                    t0 = perf_counter()
                    extrinsics, intrinsics = encoding_to_camera(
                        pose_enc_np, preprocessed.processed_size
                    )
                    world_points = unproject_depth_to_world_points(
                        depth_np,
                        extrinsics,
                        intrinsics,
                        pixel_center_offset=pixel_center_offset,
                    )
                    stage_timings_s["unproject"] = perf_counter() - t0
                else:
                    # Multi-window Sim(3) mode:
                    # 1) Load aggregator first and encode DINOv3 patches once in disjoint chunks.
                    # 2) Under staged_unload=True, immediately drop patch_embed before loading heads.
                    # 3) Free consumed patch_tokens chunks and per-window cached_tokens between windows.
                    t0 = perf_counter()
                    aggregator = self._ensure_aggregator(stream_source, config)
                    stage_timings_s["load_aggregator"] = perf_counter() - t0
                    quantized_count += aggregator.quantized_tensor_count
                    memory_snapshots["after_load_aggregator"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    assert window_size is not None and resolved_window_overlap is not None
                    num_frames = preprocessed.frame_count
                    patch_chunk_size = _resolve_patch_chunk_size(
                        window_size,
                        resolved_window_overlap,
                        frame_batch_size,
                    )

                    t0 = perf_counter()
                    patch_chunks: list[tuple[int, int, mx.array] | None] = []
                    patch_grid = preprocessed.patch_grid
                    image_size_hw = preprocessed.processed_size
                    for c_start in range(0, num_frames, patch_chunk_size):
                        c_end = min(num_frames, c_start + patch_chunk_size)
                        chunk_tokens, patch_grid, image_size_hw, _ = aggregator.encode_patches(
                            preprocessed.images_nhwc[c_start:c_end],
                            eval_interval=eval_interval,
                            frame_batch_size=frame_batch_size,
                        )
                        patch_chunks.append((c_start, c_end, chunk_tokens))
                    stage_timings_s["patch_embed"] = perf_counter() - t0
                    memory_snapshots["after_patch_embed"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    if self.staged_unload:
                        # Release DINOv3 patch_embed weights before loading camera_head / dense_head.
                        self._aggregator = None
                        _unload_aggregator_patch_embed(aggregator)
                        clear_mlx_cache()
                        staged_unload_events.append("patch_embed")
                        memory_snapshots["after_unload_patch_embed"] = mlx_memory_snapshot().as_dict(
                            include_cache=True
                        )

                    t0 = perf_counter()
                    camera_head = self._ensure_camera_head(stream_source, config)
                    load_cam_s = perf_counter() - t0
                    quantized_count += camera_head.quantized_tensor_count
                    memory_snapshots["after_load_camera_head"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    t0 = perf_counter()
                    dense_head = self._ensure_dense_head(stream_source, config)
                    load_dense_s = perf_counter() - t0
                    stage_timings_s["load_heads"] = load_cam_s + load_dense_s
                    memory_snapshots["after_load_heads"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )

                    proc_h, proc_w = preprocessed.processed_size
                    pose_enc_np = np.empty((num_frames, 9), dtype=np.float32)
                    extrinsics = np.empty((num_frames, 3, 4), dtype=np.float32)
                    intrinsics = np.empty((num_frames, 3, 3), dtype=np.float32)
                    depth_np = np.empty((num_frames, proc_h, proc_w, 1), dtype=np.float32)
                    depth_conf_np = np.empty((num_frames, proc_h, proc_w), dtype=np.float32)
                    world_points = np.empty((num_frames, proc_h, proc_w, 3), dtype=np.float32)

                    agg_s = 0.0
                    cam_s = 0.0
                    dense_s = 0.0
                    unproj_s = 0.0
                    stitch_s = 0.0
                    align_edge_rtol = 0.03 if edge_rtol is None else float(edge_rtol)
                    prev_end = 0
                    freed_patch_chunks = False

                    for win_idx, (w_start, w_end) in enumerate(windows):
                        next_w_start = (
                            windows[win_idx + 1][0]
                            if (win_idx + 1) < len(windows)
                            else num_frames
                        )
                        t0 = perf_counter()
                        window_patch_tokens = _slice_patch_chunks(patch_chunks, w_start, w_end)
                        agg_out = aggregator.forward_from_patches(
                            window_patch_tokens,
                            patch_grid=patch_grid,
                            image_size_hw=image_size_hw,
                            eval_interval=eval_interval,
                            frame_batch_size=frame_batch_size,
                        )
                        window_cached_tokens = agg_out.cached_tokens
                        del agg_out, window_patch_tokens
                        released_now = _release_consumed_patch_chunks(patch_chunks, next_w_start)
                        if released_now > 0:
                            freed_patch_chunks = True
                            if self.staged_unload:
                                clear_mlx_cache()
                        agg_s += perf_counter() - t0

                        t0 = perf_counter()
                        pose_enc_mx = camera_head.forward(
                            window_cached_tokens,
                            patch_token_start=config.patch_token_start,
                        )
                        mx.eval(pose_enc_mx)
                        pose_enc_w = np.array(pose_enc_mx.astype(mx.float32), copy=True)[0]
                        del pose_enc_mx
                        cam_s += perf_counter() - t0

                        t0 = perf_counter()
                        depth_batch, conf_batch = dense_head.forward_numpy(
                            window_cached_tokens,
                            image_size_hw=preprocessed.processed_size,
                            patch_token_start=config.patch_token_start,
                            frames_chunk_size=frames_chunk_size,
                        )
                        depth_w = depth_batch[0]
                        conf_w = conf_batch[0]
                        del depth_batch, conf_batch, window_cached_tokens
                        dense_s += perf_counter() - t0
                        clear_mlx_cache()

                        t0 = perf_counter()
                        ext_w, intr_w = encoding_to_camera(pose_enc_w, preprocessed.processed_size)
                        if win_idx == 0:
                            wp_w = unproject_depth_to_world_points(
                                depth_w,
                                ext_w,
                                intr_w,
                                pixel_center_offset=pixel_center_offset,
                            )
                            unproj_s += perf_counter() - t0
                            pose_enc_np[w_start:w_end] = pose_enc_w
                            extrinsics[w_start:w_end] = ext_w
                            intrinsics[w_start:w_end] = intr_w
                            depth_np[w_start:w_end] = depth_w
                            depth_conf_np[w_start:w_end] = conf_w
                            world_points[w_start:w_end] = wp_w
                            del wp_w
                        else:
                            overlap_end = prev_end
                            overlap_len = overlap_end - w_start
                            handoff = (w_start + overlap_end) // 2
                            wp_src_overlap = unproject_depth_to_world_points(
                                depth_w[:overlap_len],
                                ext_w[:overlap_len],
                                intr_w[:overlap_len],
                                pixel_center_offset=pixel_center_offset,
                            )
                            unproj_s += perf_counter() - t0

                            t_st = perf_counter()
                            transform, alignment = align_window_to_reference(
                                window_index=win_idx,
                                window_range=(w_start, w_end),
                                overlap_range=(w_start, overlap_end),
                                handoff_frame=handoff,
                                ref_world_points=world_points[w_start:overlap_end],
                                ref_depth=depth_np[w_start:overlap_end],
                                ref_depth_conf=depth_conf_np[w_start:overlap_end],
                                ref_extrinsics=extrinsics[w_start:overlap_end],
                                src_world_points=wp_src_overlap,
                                src_depth=depth_w[:overlap_len],
                                src_depth_conf=conf_w[:overlap_len],
                                src_extrinsics=ext_w[:overlap_len],
                                overlap_valid_masks=preprocessed.valid_masks[w_start:overlap_end],
                                edge_rtol=align_edge_rtol,
                            )
                            del wp_src_overlap

                            owned_rel = handoff - w_start
                            pose_owned, ext_owned, depth_owned, wp_owned = (
                                apply_sim3_to_window_predictions(
                                    transform=transform,
                                    extrinsics=ext_w[owned_rel:],
                                    intrinsics=intr_w[owned_rel:],
                                    depth=depth_w[owned_rel:],
                                    image_size_hw=preprocessed.processed_size,
                                    pixel_center_offset=pixel_center_offset,
                                )
                            )
                            pose_enc_np[handoff:w_end] = pose_owned
                            extrinsics[handoff:w_end] = ext_owned
                            intrinsics[handoff:w_end] = intr_w[owned_rel:]
                            depth_np[handoff:w_end] = depth_owned
                            depth_conf_np[handoff:w_end] = conf_w[owned_rel:]
                            world_points[handoff:w_end] = wp_owned
                            window_alignments.append(alignment)
                            stitch_s += perf_counter() - t_st
                            del pose_owned, ext_owned, depth_owned, wp_owned

                        prev_end = w_end
                        del pose_enc_w, ext_w, intr_w, depth_w, conf_w

                    del patch_chunks
                    stage_timings_s["aggregator"] = agg_s
                    stage_timings_s["camera_head"] = cam_s
                    stage_timings_s["dense_head"] = dense_s
                    stage_timings_s["unproject"] = unproj_s
                    stage_timings_s["stitch"] = stitch_s
                    memory_snapshots["after_windows"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )
                    if self.staged_unload:
                        if freed_patch_chunks:
                            staged_unload_events.append("patch_tokens_chunks")
                        staged_unload_events.append("window_cached_tokens")
                        aggregator = None
                        camera_head = None
                        dense_head = None
                        self.unload()
                        staged_unload_events.extend(("aggregator", "camera_head", "dense_head"))
                    else:
                        clear_mlx_cache()
                    memory_snapshots["after_cleanup"] = mlx_memory_snapshot().as_dict(
                        include_cache=True
                    )
            except Exception:
                if self.staged_unload:
                    aggregator = None
                    camera_head = None
                    dense_head = None
                    self.unload()
                else:
                    clear_mlx_cache()
                raise

        predictions = VggtOmegaPredictions(
            image_paths=preprocessed.image_paths,
            images_nhwc=preprocessed.images_nhwc,
            valid_masks=preprocessed.valid_masks,
            pose_enc=pose_enc_np,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            depth=depth_np,
            depth_conf=depth_conf_np,
            world_points=world_points,
            image_size_hw=preprocessed.processed_size,
            patch_grid=preprocessed.patch_grid,
            pixel_center_offset=float(pixel_center_offset),
            camera_and_register_tokens=cam_reg_tokens_np,
            probe_attention_probs=probe_probs_np if probe_probs_np else None,
            final_cached_tokens=final_tokens_np,
        )

        # Stage 5: Optional disk export (strictly zero disk writes when output_dir is None)
        artifacts: dict[str, Path] = {}
        exported_point_count: int | None = None
        glb_frustum_depth: float | None = None
        glb_bytes: int | None = None
        glb_align_to_frame0: bool | None = None
        exported_colmap_space: str | None = None
        if output_dir is not None:
            t0 = perf_counter()
            out_root = Path(output_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            artifacts["cameras_json"] = export_vggt_omega_cameras_json(
                out_root / "cameras.json",
                image_paths=preprocessed.image_paths,
                original_sizes=preprocessed.original_sizes,
                resized_sizes=preprocessed.resized_sizes,
                processed_size=preprocessed.processed_size,
                pose_enc=pose_enc_np,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                precision=self.precision_spec.name,
                pixel_center_offset=pixel_center_offset,
                crop_boxes_xyxy=preprocessed.crop_boxes_xyxy,
                pad_top_left_hw=preprocessed.pad_top_left_hw,
                source_type=preprocessed.source_type,
                source_video_path=preprocessed.source_video_path,
                frame_timestamps_s=preprocessed.frame_timestamps_s,
            )
            if export_npz:
                artifacts["scene_npz"] = export_vggt_omega_scene_npz(
                    out_root / "scene.npz",
                    images_nhwc=preprocessed.images_nhwc,
                    valid_masks=preprocessed.valid_masks,
                    pose_enc=pose_enc_np,
                    extrinsics=extrinsics,
                    intrinsics=intrinsics,
                    depth=depth_np,
                    depth_conf=depth_conf_np,
                    pixel_center_offset=pixel_center_offset,
                    image_paths=preprocessed.image_paths,
                )

            selected_xyz: np.ndarray | None = None
            selected_rgb_f: np.ndarray | None = None
            if export_ply or export_glb or export_colmap:
                mask = build_point_confidence_mask(
                    depth_np,
                    depth_conf_np,
                    valid_masks=preprocessed.valid_masks,
                    conf_percentile=conf_percentile,
                    min_conf=min_conf,
                    max_depth=max_depth,
                    edge_rtol=edge_rtol,
                )
                selected_xyz, selected_rgb_f = select_vggt_omega_point_cloud(
                    world_points,
                    preprocessed.images_nhwc,
                    mask,
                    max_points=max_points,
                )
                exported_point_count = int(selected_xyz.shape[0])

            if export_ply and selected_xyz is not None and selected_rgb_f is not None:
                ply_path, _ = export_vggt_omega_point_cloud_ply(
                    out_root / "points.ply",
                    selected_points_xyz=selected_xyz,
                    selected_colors_rgb_float=selected_rgb_f,
                )
                artifacts["points_ply"] = ply_path

            if export_glb and selected_xyz is not None and selected_rgb_f is not None:
                t_glb = perf_counter()
                glb_stats = export_vggt_omega_scene_glb(
                    out_root / "scene.glb",
                    extrinsics=extrinsics,
                    intrinsics=intrinsics,
                    processed_size_hw=preprocessed.processed_size,
                    selected_points_xyz=selected_xyz,
                    selected_colors_rgb_float=selected_rgb_f,
                    resized_sizes_hw=preprocessed.resized_sizes,
                    pad_top_left_hw=preprocessed.pad_top_left_hw,
                    frustum_scale=frustum_scale,
                    align_to_frame0=align_to_frame0,
                )
                stage_timings_s["export_glb"] = perf_counter() - t_glb
                assert glb_stats.path is not None
                artifacts["scene_glb"] = glb_stats.path
                glb_frustum_depth = glb_stats.frustum_depth
                glb_bytes = glb_stats.byte_length
                glb_align_to_frame0 = glb_stats.align_to_frame0

            if export_colmap and selected_xyz is not None and selected_rgb_f is not None:
                t_colmap = perf_counter()
                colmap_stats = export_vggt_omega_colmap(
                    out_root / "colmap",
                    image_paths=preprocessed.image_paths,
                    extrinsics=extrinsics,
                    intrinsics=intrinsics,
                    processed_size_hw=preprocessed.processed_size,
                    original_sizes_hw=preprocessed.original_sizes,
                    resized_sizes_hw=preprocessed.resized_sizes,
                    crop_boxes_xyxy=preprocessed.crop_boxes_xyxy,
                    pad_top_left_hw=preprocessed.pad_top_left_hw,
                    pixel_center_offset=pixel_center_offset,
                    space=colmap_space,
                    exif_transposed=preprocessed.exif_transposed,
                    selected_points_xyz=selected_xyz,
                    selected_colors_rgb_float=selected_rgb_f,
                )
                stage_timings_s["export_colmap"] = perf_counter() - t_colmap
                artifacts["colmap_sparse_dir"] = colmap_stats.sparse_dir
                artifacts["colmap_cameras_txt"] = colmap_stats.cameras_txt
                artifacts["colmap_images_txt"] = colmap_stats.images_txt
                artifacts["colmap_points3d_txt"] = colmap_stats.points3d_txt
                artifacts["colmap_points3d_ply"] = colmap_stats.points3d_ply
                exported_colmap_space = colmap_stats.space

            stage_timings_s["export"] = perf_counter() - t0

        stage_timings_s["total"] = perf_counter() - t_total_start
        trace = VggtOmegaTrace(
            precision=self.precision_spec.name,
            group_size=self.precision_spec.group_size,
            staged_unload=self.staged_unload,
            quantized_tensor_count=quantized_count,
            frame_count=preprocessed.frame_count,
            processed_size_hw=preprocessed.processed_size,
            patch_grid=preprocessed.patch_grid,
            stage_timings_s=stage_timings_s,
            memory_snapshots=memory_snapshots,
            model_config=config.as_dict(),
            exempt_prefixes=self.precision_spec.exempt_prefixes,
            fp32_prefixes=self.precision_spec.fp32_prefixes,
            exported_point_count=exported_point_count,
            glb_frustum_depth=glb_frustum_depth,
            glb_bytes=glb_bytes,
            glb_align_to_frame0=glb_align_to_frame0,
            colmap_space=exported_colmap_space,
            source_type=preprocessed.source_type,
            window_size=int(window_size) if window_size is not None else None,
            window_overlap=resolved_window_overlap,
            window_count=len(windows),
            window_alignments=tuple(window_alignments),
            staged_unload_events=tuple(staged_unload_events),
            video_max_frames=video_max_frames,
            video_max_frames_policy=video_max_frames_policy,
        )
        if output_dir is not None:
            artifacts["trace_json"] = export_vggt_omega_trace_json(
                Path(output_dir) / "trace.json", trace.as_dict()
            )

        return VggtOmegaResult(
            ready=True,
            blocker=None,
            predictions=predictions,
            trace=trace,
            artifacts=artifacts,
        )

    def _ensure_aggregator(
        self,
        stream_source: Path | TorchZipCheckpoint,
        config: VggtOmegaModelConfig,
    ) -> VggtOmegaAggregator:
        if self._aggregator is None:
            self._aggregator = load_vggt_omega_aggregator(
                stream_source,
                config=config,
                precision=self.precision_spec,
                max_archive_bytes=self.max_archive_bytes,
                max_tensor_bytes=self.max_tensor_bytes,
            )
        return self._aggregator

    def _ensure_camera_head(
        self,
        stream_source: Path | TorchZipCheckpoint,
        config: VggtOmegaModelConfig,
    ) -> VggtOmegaCameraHead:
        if self._camera_head is None:
            self._camera_head = load_vggt_omega_camera_head(
                stream_source,
                config=config,
                precision=self.precision_spec,
                max_archive_bytes=self.max_archive_bytes,
                max_tensor_bytes=self.max_tensor_bytes,
            )
        return self._camera_head

    def _ensure_dense_head(
        self,
        stream_source: Path | TorchZipCheckpoint,
        config: VggtOmegaModelConfig,
    ) -> VggtOmegaDenseHead:
        if self._dense_head is None:
            self._dense_head = load_vggt_omega_dense_head(
                stream_source,
                config=config,
                max_archive_bytes=self.max_archive_bytes,
                max_tensor_bytes=self.max_tensor_bytes,
            )
        return self._dense_head


def _unload_aggregator_patch_embed(aggregator: VggtOmegaAggregator) -> None:
    """Drop DINOv3 `patch_embed` weights after global patch encoding in staged-unload mode."""

    aggregator.patch_proj_weight_ohwi = None  # type: ignore[assignment]
    aggregator.patch_proj_bias = None  # type: ignore[assignment]
    aggregator.patch_cls_token = None  # type: ignore[assignment]
    aggregator.patch_storage_tokens = None  # type: ignore[assignment]
    aggregator.patch_rope_periods = None  # type: ignore[assignment]
    aggregator.patch_blocks = ()
    aggregator.patch_final_norm_weight = None  # type: ignore[assignment]
    aggregator.patch_final_norm_bias = None  # type: ignore[assignment]


def _resolve_patch_chunk_size(
    window_size: int,
    window_overlap: int,
    frame_batch_size: int | None,
) -> int:
    """Resolve disjoint patch-encoding chunk size from the nominal sliding-window stride."""

    window_step = max(1, int(window_size) - int(window_overlap))
    return (
        min(frame_batch_size, window_step)
        if frame_batch_size is not None
        else window_step
    )


def _slice_patch_chunks(
    patch_chunks: Sequence[tuple[int, int, mx.array] | None],
    w_start: int,
    w_end: int,
) -> mx.array:
    """Assemble `(B, w_end - w_start, N_patch, C)` from disjoint encoded patch chunks."""

    parts: list[mx.array] = []
    for entry in patch_chunks:
        if entry is None:
            continue
        c_start, c_end, arr = entry
        if c_end <= w_start or c_start >= w_end:
            continue
        lo = max(w_start, c_start) - c_start
        hi = min(w_end, c_end) - c_start
        parts.append(arr if (lo == 0 and hi == (c_end - c_start)) else arr[:, lo:hi, :, :])
    if not parts:
        raise RuntimeError(f"no patch_tokens chunks available for window ({w_start}, {w_end})")
    window_tokens = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    if int(window_tokens.shape[1]) != (w_end - w_start):
        raise RuntimeError(
            f"assembled patch_tokens frame count {int(window_tokens.shape[1])} "
            f"does not match window length {w_end - w_start}"
        )
    return window_tokens


def _release_consumed_patch_chunks(
    patch_chunks: list[tuple[int, int, mx.array] | None],
    next_window_start: int,
) -> int:
    """Release encoded patch chunks ending at or before `next_window_start`."""

    released = 0
    for idx, entry in enumerate(patch_chunks):
        if entry is not None and entry[1] <= next_window_start:
            patch_chunks[idx] = None
            released += 1
    return released


def _validate_preprocessed_input(inputs: VggtOmegaPreprocessedInput) -> None:
    if inputs.images_nhwc.ndim != 4 or inputs.images_nhwc.shape[-1] != 3:
        raise ValueError(
            f"preprocessed images_nhwc must have shape (S, H, W, 3), got {inputs.images_nhwc.shape}"
        )
    num_frames, height, width = inputs.images_nhwc.shape[:3]
    if num_frames <= 0 or height <= 0 or width <= 0:
        raise ValueError(
            f"preprocessed images_nhwc dimensions must be positive, got {(num_frames, height, width)}"
        )
    if inputs.valid_masks.shape != (num_frames, height, width):
        raise ValueError(
            f"preprocessed valid_masks shape {inputs.valid_masks.shape} does not match "
            f"images spatial shape {(num_frames, height, width)}"
        )
    if tuple(inputs.processed_size) != (height, width):
        raise ValueError(
            f"preprocessed processed_size {inputs.processed_size} does not match "
            f"images spatial size {(height, width)}"
        )
    if len(inputs.image_paths) != num_frames:
        raise ValueError(
            f"preprocessed image_paths length ({len(inputs.image_paths)}) != frame count ({num_frames})"
        )
    if len(inputs.original_sizes) != num_frames or len(inputs.resized_sizes) != num_frames:
        raise ValueError(
            f"preprocessed original_sizes ({len(inputs.original_sizes)}) and resized_sizes "
            f"({len(inputs.resized_sizes)}) must match frame count ({num_frames})"
        )
    for idx, (orig_hw, res_hw) in enumerate(
        zip(inputs.original_sizes, inputs.resized_sizes, strict=True)
    ):
        if int(orig_hw[0]) <= 0 or int(orig_hw[1]) <= 0:
            raise ValueError(
                f"preprocessed original_sizes[{idx}] must be positive, got {orig_hw}"
            )
        if int(res_hw[0]) <= 0 or int(res_hw[1]) <= 0:
            raise ValueError(
                f"preprocessed resized_sizes[{idx}] must be positive, got {res_hw}"
            )
    if len(inputs.crop_boxes_xyxy) > 0:
        if len(inputs.crop_boxes_xyxy) != num_frames:
            raise ValueError(
                f"preprocessed crop_boxes_xyxy length ({len(inputs.crop_boxes_xyxy)}) != frame count ({num_frames})"
            )
        for idx, box in enumerate(inputs.crop_boxes_xyxy):
            left, top, right, bottom = (int(v) for v in box)
            if right <= left or bottom <= top:
                raise ValueError(
                    f"preprocessed crop_boxes_xyxy[{idx}] must have right > left and bottom > top, got {box}"
                )
    if len(inputs.pad_top_left_hw) > 0 and len(inputs.pad_top_left_hw) != num_frames:
        raise ValueError(
            f"preprocessed pad_top_left_hw length ({len(inputs.pad_top_left_hw)}) != frame count ({num_frames})"
        )


__all__ = [
    "VggtOmegaBlocker",
    "VggtOmegaInferencePipeline",
    "VggtOmegaPredictions",
    "VggtOmegaResult",
    "VggtOmegaTrace",
]
