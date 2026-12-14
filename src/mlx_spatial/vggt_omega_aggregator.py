"""Streaming MLX implementation of the VGGT-Omega DINOv3 stem and alternating aggregator."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .mlx_memory import clear_mlx_cache
from .torch_checkpoint import (
    TorchZipCheckpoint,
    _UNSET,
    inspect_torch_zip_checkpoint,
    iter_torch_zip_tensors,
)
from .vggt_omega_assets import (
    VggtOmegaModelConfig,
    infer_vggt_omega_config,
    resolve_vggt_omega_checkpoint,
)
from .vggt_omega_layers import (
    VggtOmegaAttentionBlockWeights,
    build_2d_rope_sin_cos,
    fast_layer_norm,
    fold_qkv_bias,
    run_attention_block,
)
from .vggt_omega_quant import (
    VggtOmegaPrecisionSpec,
    quantize_linear_weight,
    resolve_vggt_omega_precision,
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_EVAL_BATCH_TENSORS = 16


@dataclass(frozen=True)
class VggtOmegaAggregatorOutput:
    """Cached multi-layer 2048-dim aggregator tokens and optional calibration probes."""

    cached_tokens: dict[int, mx.array]
    patch_token_start: int
    patch_grid: tuple[int, int]
    image_size_hw: tuple[int, int]
    probe_attention_probs: dict[str, mx.array]


class VggtOmegaAggregator:
    """Torch-free MLX VGGT-Omega aggregator (DINOv3 stem + 24x alternating frame/inter-frame)."""

    def __init__(
        self,
        *,
        config: VggtOmegaModelConfig,
        precision: VggtOmegaPrecisionSpec,
        patch_proj_weight_ohwi: mx.array,
        patch_proj_bias: mx.array,
        patch_cls_token: mx.array,
        patch_storage_tokens: mx.array,
        patch_rope_periods: mx.array,
        patch_blocks: tuple[VggtOmegaAttentionBlockWeights, ...],
        patch_final_norm_weight: mx.array,
        patch_final_norm_bias: mx.array,
        camera_token: mx.array,
        register_token: mx.array,
        aggregator_rope_periods: mx.array,
        frame_blocks: tuple[VggtOmegaAttentionBlockWeights, ...],
        inter_frame_blocks: tuple[VggtOmegaAttentionBlockWeights, ...],
        quantized_tensor_count: int = 0,
    ) -> None:
        self.config = config
        self.precision = precision
        self.patch_proj_weight_ohwi = patch_proj_weight_ohwi
        self.patch_proj_bias = patch_proj_bias
        self.patch_cls_token = patch_cls_token
        self.patch_storage_tokens = patch_storage_tokens
        self.patch_rope_periods = patch_rope_periods
        self.patch_blocks = patch_blocks
        self.patch_final_norm_weight = patch_final_norm_weight
        self.patch_final_norm_bias = patch_final_norm_bias
        self.camera_token = camera_token
        self.register_token = register_token
        self.aggregator_rope_periods = aggregator_rope_periods
        self.frame_blocks = frame_blocks
        self.inter_frame_blocks = inter_frame_blocks
        self.quantized_tensor_count = quantized_tensor_count

    def encode_patches(
        self,
        images_nhwc: mx.array | np.ndarray,
        *,
        probe_layers: Collection[str] | None = None,
        probe_max_queries: int = 32,
        eval_interval: int = 2,
        frame_batch_size: int | None = 16,
    ) -> tuple[mx.array, tuple[int, int], tuple[int, int], dict[str, mx.array]]:
        """Run the frame-independent DINOv3 patch encoder once across all `S` frames.

        Returns `(patch_tokens (B, S, N_patch, embed_dim), patch_grid, image_size_hw, patch_probes)`.
        Sliding-window inference calls this once globally and slices `patch_tokens` per window.
        """

        if frame_batch_size is not None and frame_batch_size <= 0:
            raise ValueError(f"frame_batch_size must be positive when set, got {frame_batch_size}")

        if isinstance(images_nhwc, np.ndarray):
            raw_images_np: np.ndarray | None = images_nhwc
            if raw_images_np.ndim == 4:
                raw_images_np = raw_images_np[None, :, :, :, :]
            if raw_images_np.ndim != 5 or int(raw_images_np.shape[-1]) != 3:
                raise ValueError(
                    f"images_nhwc must have shape (S, H, W, 3) or (B, S, H, W, 3), got {images_nhwc.shape}"
                )
            batch_size, num_frames, height, width, _ = (int(dim) for dim in raw_images_np.shape)
            raw_images_mx: mx.array | None = None
        else:
            raw_images_np = None
            raw_images_mx = images_nhwc
            if raw_images_mx.ndim == 4:
                raw_images_mx = raw_images_mx[None, :, :, :, :]
            if raw_images_mx.ndim != 5 or int(raw_images_mx.shape[-1]) != 3:
                raise ValueError(
                    f"images_nhwc must have shape (S, H, W, 3) or (B, S, H, W, 3), got {images_nhwc.shape}"
                )
            batch_size, num_frames, height, width, _ = (int(dim) for dim in raw_images_mx.shape)

        if batch_size <= 0 or num_frames <= 0:
            raise ValueError(
                f"batch_size and num_frames must be positive, got {(batch_size, num_frames)}"
            )
        patch_size = self.config.patch_size
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError(
                f"image size {(height, width)} must be divisible by patch_size={patch_size}"
            )
        height_patches = height // patch_size
        width_patches = width // patch_size
        num_patches = height_patches * width_patches

        compute_dtype = self.precision.compute_dtype
        residual_dtype = self.precision.residual_dtype
        proj_dtype = self.patch_proj_weight_ohwi.dtype
        probe_set = set(probe_layers) if probe_layers else set()
        probe_sink: dict[str, mx.array] = {}

        mean = mx.array(_IMAGENET_MEAN, dtype=mx.float32).reshape(1, 1, 1, 3)
        std = mx.array(_IMAGENET_STD, dtype=mx.float32).reshape(1, 1, 1, 3)
        total_frames = batch_size * num_frames
        flat_images_np = (
            raw_images_np.reshape(total_frames, height, width, 3)
            if raw_images_np is not None
            else None
        )
        flat_images_mx = (
            raw_images_mx.reshape(total_frames, height, width, 3)
            if raw_images_mx is not None
            else None
        )

        pe_rope = build_2d_rope_sin_cos(height_patches, width_patches, self.patch_rope_periods)
        pe_prefix = self.config.patch_embed_prefix_tokens
        pe_seq_len = pe_prefix + num_patches

        # Frame-independent DINOv3 stem: normalize & run per tile so raw images stay O(tile_size) on GPU.
        tile_size = (
            total_frames
            if frame_batch_size is None or total_frames <= frame_batch_size
            else frame_batch_size
        )
        pe_chunks: list[mx.array] = []
        pe_probe_chunks: dict[str, list[mx.array]] = {}

        for start in range(0, total_frames, tile_size):
            end = min(total_frames, start + tile_size)
            n_tile = end - start
            tile_raw = (
                mx.array(flat_images_np[start:end])
                if flat_images_np is not None
                else flat_images_mx[start:end]  # type: ignore[index]
            )
            tile_normed = ((tile_raw.astype(mx.float32) - mean) / std).astype(proj_dtype)
            del tile_raw
            patch_feat = mx.conv2d(
                tile_normed,
                self.patch_proj_weight_ohwi,
                stride=patch_size,
                padding=0,
            )
            del tile_normed
            patch_feat = patch_feat + self.patch_proj_bias.astype(patch_feat.dtype).reshape(1, 1, 1, -1)
            patch_tokens = patch_feat.reshape(n_tile, num_patches, self.config.embed_dim).astype(
                residual_dtype
            )
            del patch_feat
            cls_tok = mx.broadcast_to(
                self.patch_cls_token.astype(residual_dtype),
                (n_tile, 1, self.config.embed_dim),
            )
            storage_tok = mx.broadcast_to(
                self.patch_storage_tokens.astype(residual_dtype),
                (n_tile, self.config.patch_embed_storage_tokens, self.config.embed_dim),
            )
            x_pe = mx.concatenate((cls_tok, storage_tok, patch_tokens), axis=1)
            del cls_tok, storage_tok, patch_tokens

            for idx, block in enumerate(self.patch_blocks):
                probe_key = f"patch.{idx}"
                use_probe = probe_key in probe_set
                q_idx = (
                    _probe_indices(pe_seq_len, probe_max_queries, prefix_count=pe_prefix)
                    if use_probe
                    else None
                )
                local_probe: dict[str, mx.array] | None = {} if use_probe else None
                x_pe = run_attention_block(
                    x_pe,
                    block,
                    num_heads=self.config.patch_embed_num_heads,
                    compute_dtype=compute_dtype,
                    rope_sin_cos=pe_rope,
                    probe_query_indices=q_idx,
                    probe_sink=local_probe,
                    probe_name=probe_key if use_probe else None,
                )
                if use_probe and local_probe is not None:
                    mx.eval(local_probe[probe_key])
                    pe_probe_chunks.setdefault(probe_key, []).append(local_probe[probe_key])
                if eval_interval > 0 and ((idx + 1) % eval_interval == 0):
                    mx.eval(x_pe)

            x_pe = fast_layer_norm(x_pe, self.patch_final_norm_weight, self.patch_final_norm_bias)
            x_pe = x_pe[:, pe_prefix:, :]
            mx.eval(x_pe)
            pe_chunks.append(x_pe)
            del x_pe

        del raw_images_np, raw_images_mx, flat_images_np, flat_images_mx, pe_rope

        for probe_key, chunks in pe_probe_chunks.items():
            probe_sink[probe_key] = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
            mx.eval(probe_sink[probe_key])
        del pe_probe_chunks

        x_pe_all = pe_chunks[0] if len(pe_chunks) == 1 else mx.concatenate(pe_chunks, axis=0)
        x_pe_all = x_pe_all.reshape(batch_size, num_frames, num_patches, self.config.embed_dim)
        mx.eval(x_pe_all)
        del pe_chunks
        return x_pe_all, (height_patches, width_patches), (height, width), probe_sink

    def forward_from_patches(
        self,
        patch_tokens: mx.array,
        *,
        patch_grid: tuple[int, int],
        image_size_hw: tuple[int, int],
        probe_layers: Collection[str] | None = None,
        probe_max_queries: int = 32,
        eval_interval: int = 2,
        frame_batch_size: int | None = 16,
        initial_probes: dict[str, mx.array] | None = None,
    ) -> VggtOmegaAggregatorOutput:
        """Run alternating `frame_blocks` + `inter_frame_blocks` on pre-encoded `(B, S, N_patch, C)`."""

        if frame_batch_size is not None and frame_batch_size <= 0:
            raise ValueError(f"frame_batch_size must be positive when set, got {frame_batch_size}")
        if patch_tokens.ndim != 4 or int(patch_tokens.shape[-1]) != self.config.embed_dim:
            raise ValueError(
                f"patch_tokens must have shape (B, S, N_patch, {self.config.embed_dim}), "
                f"got {patch_tokens.shape}"
            )
        batch_size, num_frames, num_patches, _ = (int(dim) for dim in patch_tokens.shape)
        height_patches, width_patches = int(patch_grid[0]), int(patch_grid[1])
        height, width = int(image_size_hw[0]), int(image_size_hw[1])
        if batch_size <= 0 or num_frames <= 0:
            raise ValueError(
                f"batch_size and num_frames must be positive, got {(batch_size, num_frames)}"
            )
        if height_patches * width_patches != num_patches:
            raise ValueError(
                f"patch_grid {patch_grid} does not match patch_tokens count {num_patches}"
            )

        compute_dtype = self.precision.compute_dtype
        residual_dtype = self.precision.residual_dtype
        cache_dtype = self.precision.cache_dtype
        probe_set = set(probe_layers) if probe_layers else set()
        probe_sink: dict[str, mx.array] = dict(initial_probes) if initial_probes else {}

        total_frames = batch_size * num_frames
        tile_size = (
            total_frames
            if frame_batch_size is None or total_frames <= frame_batch_size
            else frame_batch_size
        )

        # Prepend frame-0 and non-frame-0 camera + register tokens (patch_token_start = 17).
        cam_tokens = _slice_and_expand_frame_tokens(
            self.camera_token.astype(residual_dtype), batch_size, num_frames
        )
        reg_tokens = _slice_and_expand_frame_tokens(
            self.register_token.astype(residual_dtype), batch_size, num_frames
        )
        pe_in = (
            patch_tokens.astype(residual_dtype)
            if patch_tokens.dtype != residual_dtype
            else patch_tokens
        )
        tokens = mx.concatenate((cam_tokens, reg_tokens, pe_in), axis=2)
        mx.eval(tokens)
        del cam_tokens, reg_tokens, pe_in

        patch_token_start = self.config.patch_token_start
        tokens_per_frame = patch_token_start + num_patches
        agg_rope = build_2d_rope_sin_cos(height_patches, width_patches, self.aggregator_rope_periods)
        register_only_set = set(self.config.register_only_layers)
        cached_set = set(self.config.cached_layers)
        cached_tokens: dict[int, mx.array] = {}

        for idx in range(self.config.aggregator_depth):
            # 1. Per-frame attention WITH aggregator 2D RoPE (prefix = patch_token_start).
            frame_in = tokens.reshape(total_frames, tokens_per_frame, self.config.embed_dim)
            frame_probe_key = f"frame.{idx}"
            use_frame_probe = frame_probe_key in probe_set
            frame_q_idx = (
                _probe_indices(
                    tokens_per_frame,
                    probe_max_queries,
                    prefix_count=patch_token_start,
                )
                if use_frame_probe
                else None
            )
            if tile_size < total_frames:
                frame_out_chunks: list[mx.array] = []
                frame_probe_parts: list[mx.array] = []
                for start in range(0, total_frames, tile_size):
                    end = min(total_frames, start + tile_size)
                    local_fp: dict[str, mx.array] | None = {} if use_frame_probe else None
                    chunk_out = run_attention_block(
                        frame_in[start:end],
                        self.frame_blocks[idx],
                        num_heads=self.config.num_heads,
                        compute_dtype=compute_dtype,
                        rope_sin_cos=agg_rope,
                        probe_query_indices=frame_q_idx,
                        probe_sink=local_fp,
                        probe_name=frame_probe_key if use_frame_probe else None,
                    )
                    mx.eval(chunk_out)
                    frame_out_chunks.append(chunk_out)
                    if use_frame_probe and local_fp is not None:
                        mx.eval(local_fp[frame_probe_key])
                        frame_probe_parts.append(local_fp[frame_probe_key])
                frame_out = mx.concatenate(frame_out_chunks, axis=0).reshape(
                    batch_size, num_frames, tokens_per_frame, self.config.embed_dim
                )
                mx.eval(frame_out)
                del frame_out_chunks, chunk_out, frame_in, tokens
                if use_frame_probe:
                    probe_sink[frame_probe_key] = mx.concatenate(frame_probe_parts, axis=0)
                    mx.eval(probe_sink[frame_probe_key])
                del frame_probe_parts
            else:
                frame_out = run_attention_block(
                    frame_in,
                    self.frame_blocks[idx],
                    num_heads=self.config.num_heads,
                    compute_dtype=compute_dtype,
                    rope_sin_cos=agg_rope,
                    probe_query_indices=frame_q_idx,
                    probe_sink=probe_sink if use_frame_probe else None,
                    probe_name=frame_probe_key if use_frame_probe else None,
                ).reshape(batch_size, num_frames, tokens_per_frame, self.config.embed_dim)
                del frame_in, tokens

            # 2. Inter-frame attention (NO RoPE for both register-only and global layers).
            inter_probe_key = f"inter.{idx}"
            use_inter_probe = inter_probe_key in probe_set
            if idx in register_only_set:
                reg_in = frame_out[:, :, :patch_token_start, :].reshape(
                    batch_size, num_frames * patch_token_start, self.config.embed_dim
                )
                reg_q_idx = (
                    _probe_indices(
                        num_frames * patch_token_start,
                        probe_max_queries,
                        frame_stride=patch_token_start,
                        num_frames=num_frames,
                    )
                    if use_inter_probe
                    else None
                )
                reg_out = run_attention_block(
                    reg_in,
                    self.inter_frame_blocks[idx],
                    num_heads=self.config.num_heads,
                    compute_dtype=compute_dtype,
                    rope_sin_cos=None,
                    probe_query_indices=reg_q_idx,
                    probe_sink=probe_sink if use_inter_probe else None,
                    probe_name=inter_probe_key if use_inter_probe else None,
                ).reshape(batch_size, num_frames, patch_token_start, self.config.embed_dim)
                inter_out = mx.concatenate((reg_out, frame_out[:, :, patch_token_start:, :]), axis=2)
            else:
                global_in = frame_out.reshape(
                    batch_size, num_frames * tokens_per_frame, self.config.embed_dim
                )
                global_q_idx = (
                    _probe_indices(
                        num_frames * tokens_per_frame,
                        probe_max_queries,
                        frame_stride=tokens_per_frame,
                        num_frames=num_frames,
                    )
                    if use_inter_probe
                    else None
                )
                inter_out = run_attention_block(
                    global_in,
                    self.inter_frame_blocks[idx],
                    num_heads=self.config.num_heads,
                    compute_dtype=compute_dtype,
                    rope_sin_cos=None,
                    probe_query_indices=global_q_idx,
                    probe_sink=probe_sink if use_inter_probe else None,
                    probe_name=inter_probe_key if use_inter_probe else None,
                ).reshape(batch_size, num_frames, tokens_per_frame, self.config.embed_dim)

            if idx in cached_set:
                # Cast before concat so cache_dtype=bfloat16 avoids a transient 2048-dim fp32 buffer.
                f_cache = frame_out.astype(cache_dtype) if frame_out.dtype != cache_dtype else frame_out
                i_cache = inter_out.astype(cache_dtype) if inter_out.dtype != cache_dtype else inter_out
                cached_tokens[idx] = mx.concatenate((f_cache, i_cache), axis=-1)

            tokens = inter_out
            del frame_out, inter_out
            eval_targets: list[mx.array] = []
            if use_frame_probe:
                eval_targets.append(probe_sink[frame_probe_key])
            if use_inter_probe:
                eval_targets.append(probe_sink[inter_probe_key])
            should_eval_state = (
                eval_interval > 0
                and (
                    ((idx + 1) % eval_interval == 0)
                    or (idx == self.config.aggregator_depth - 1)
                )
            ) or (idx in cached_set)
            if should_eval_state:
                eval_targets.append(tokens)
                if idx in cached_set:
                    eval_targets.append(cached_tokens[idx])
            if eval_targets:
                mx.eval(*eval_targets)

        return VggtOmegaAggregatorOutput(
            cached_tokens=cached_tokens,
            patch_token_start=patch_token_start,
            patch_grid=(height_patches, width_patches),
            image_size_hw=(height, width),
            probe_attention_probs=probe_sink,
        )

    def forward(
        self,
        images_nhwc: mx.array | np.ndarray,
        *,
        probe_layers: Collection[str] | None = None,
        probe_max_queries: int = 32,
        eval_interval: int = 2,
        frame_batch_size: int | None = 16,
    ) -> VggtOmegaAggregatorOutput:
        """Run DINOv3 patch encoder and alternating frame / inter-frame attention.

        Args:
            images_nhwc: `[0, 1]` RGB images of shape `(S, H, W, 3)` or `(B, S, H, W, 3)`.
            probe_layers: Optional layer keys such as `"patch.0"`, `"patch.1"`, `"frame.23"`,
                `"inter.2"`, `"inter.23"` for attention-distribution KLD calibration.
            probe_max_queries: Maximum query tokens sampled per probed layer.
            eval_interval: Evaluate intermediate token state every N blocks to cap lazy graph RAM.
            frame_batch_size: Optional batch ceiling for frame-independent `patch_embed` and
                `frame_blocks` (bounds stem activation RAM to O(1) for long video sequences).
        """

        patch_tokens, patch_grid, image_size_hw, patch_probes = self.encode_patches(
            images_nhwc,
            probe_layers=probe_layers,
            probe_max_queries=probe_max_queries,
            eval_interval=eval_interval,
            frame_batch_size=frame_batch_size,
        )
        return self.forward_from_patches(
            patch_tokens,
            patch_grid=patch_grid,
            image_size_hw=image_size_hw,
            probe_layers=probe_layers,
            probe_max_queries=probe_max_queries,
            eval_interval=eval_interval,
            frame_batch_size=frame_batch_size,
            initial_probes=patch_probes,
        )


def load_vggt_omega_aggregator(
    source: str | Path | TorchZipCheckpoint,
    *,
    config: VggtOmegaModelConfig | None = None,
    precision: str | VggtOmegaPrecisionSpec = "bf16",
    group_size: int = 64,
    exempt_prefixes: Sequence[str] = (),
    fp32_prefixes: Sequence[str] = (),
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None | object = _UNSET,
) -> VggtOmegaAggregator:
    """Stream `aggregator.*` weights from `.pt` into RAM with optional in-RAM INT8 quantization."""

    stream_source: str | Path | TorchZipCheckpoint
    if isinstance(source, TorchZipCheckpoint):
        stream_source = source
    else:
        _, stream_source = resolve_vggt_omega_checkpoint(source)

    if config is None:
        infos = inspect_torch_zip_checkpoint(
            stream_source,
            max_archive_bytes=max_archive_bytes,
            max_tensor_bytes=max_tensor_bytes,
        )
        config = infer_vggt_omega_config(infos)

    spec = (
        precision
        if isinstance(precision, VggtOmegaPrecisionSpec)
        else resolve_vggt_omega_precision(
            precision,
            group_size=group_size,
            exempt_prefixes=exempt_prefixes,
            fp32_prefixes=fp32_prefixes,
        )
    )

    compute_dtype = spec.compute_dtype
    residual_dtype = spec.residual_dtype
    tensors: dict[str, object] = {}
    qkv_bias_raw: dict[str, np.ndarray] = {}
    qkv_mask_raw: dict[str, np.ndarray] = {}
    pending_eval: list[mx.array] = []
    quantized_count = 0

    def queue_eval(*arrays: mx.array) -> None:
        pending_eval.extend(arrays)
        if len(pending_eval) >= _EVAL_BATCH_TENSORS:
            mx.eval(*pending_eval)
            pending_eval.clear()

    for name, arr in iter_torch_zip_tensors(
        stream_source,
        prefixes=("aggregator.",),
        copy=False,
        max_archive_bytes=max_archive_bytes,
        max_tensor_bytes=max_tensor_bytes,
    ):
        if name == "aggregator.patch_embed.mask_token":
            continue

        if name.endswith(".attn.qkv.bias"):
            block_prefix = name[: -len(".attn.qkv.bias")]
            bias_dtype = spec.linear_weight_dtype(
                f"{block_prefix}.attn.qkv.weight", default_dtype=compute_dtype
            )
            mask = qkv_mask_raw.pop(block_prefix, None)
            if mask is not None:
                folded = fold_qkv_bias(arr, mask, dtype=bias_dtype)
                tensors[f"{block_prefix}.attn.qkv.effective_bias"] = folded
                if folded is not None:
                    queue_eval(folded)
            else:
                qkv_bias_raw[block_prefix] = np.array(arr, copy=True)
            continue

        if name.endswith(".attn.qkv.bias_mask"):
            block_prefix = name[: -len(".attn.qkv.bias_mask")]
            bias_dtype = spec.linear_weight_dtype(
                f"{block_prefix}.attn.qkv.weight", default_dtype=compute_dtype
            )
            bias = qkv_bias_raw.pop(block_prefix, None)
            if bias is not None:
                folded = fold_qkv_bias(bias, arr, dtype=bias_dtype)
                tensors[f"{block_prefix}.attn.qkv.effective_bias"] = folded
                if folded is not None:
                    queue_eval(folded)
            else:
                qkv_mask_raw[block_prefix] = np.array(arr, copy=True)
            continue

        if name == "aggregator.patch_embed.patch_embed.proj.weight":
            proj_dtype = spec.linear_weight_dtype(name, default_dtype=compute_dtype)
            proj_ohwi = mx.array(np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))).astype(
                proj_dtype
            )
            tensors[name] = proj_ohwi
            queue_eval(proj_ohwi)
            continue

        if name in {
            "aggregator.patch_embed.rope_embed.periods",
            "aggregator.rope_embed.periods",
        }:
            periods = mx.array(arr).astype(mx.float32)
            tensors[name] = periods
            queue_eval(periods)
            continue

        if spec.should_quantize_key(name):
            if spec.quant_scale_dtype is None:
                raise ValueError(f"quant_scale_dtype is required for quantized precision {spec.name!r}")
            qmat = quantize_linear_weight(
                arr,
                scale_dtype=spec.quant_scale_dtype,
                group_size=spec.group_size,
                bits=spec.bits,
            )
            tensors[name] = qmat
            quantized_count += 1
            queue_eval(*qmat.arrays())
            continue

        if (
            spec.should_keep_fp32_key(name)
            or name.endswith(".ls1.gamma")
            or name.endswith(".ls2.gamma")
            or name.endswith(".norm1.weight")
            or name.endswith(".norm1.bias")
            or name.endswith(".norm2.weight")
            or name.endswith(".norm2.bias")
            or name.endswith(".q_norm.weight")
            or name.endswith(".q_norm.bias")
            or name.endswith(".k_norm.weight")
            or name.endswith(".k_norm.bias")
            or name
            in {
                "aggregator.patch_embed.norm.weight",
                "aggregator.patch_embed.norm.bias",
                "aggregator.patch_embed.cls_token",
                "aggregator.patch_embed.storage_tokens",
                "aggregator.camera_token",
                "aggregator.register_token",
            }
        ):
            target_dtype = mx.float32 if spec.should_keep_fp32_key(name) else residual_dtype
        else:
            target_dtype = compute_dtype

        tensor = mx.array(arr).astype(target_dtype)
        tensors[name] = tensor
        queue_eval(tensor)

    for block_prefix, bias in qkv_bias_raw.items():
        bias_dtype = spec.linear_weight_dtype(
            f"{block_prefix}.attn.qkv.weight", default_dtype=compute_dtype
        )
        tensor = mx.array(bias).astype(bias_dtype)
        tensors[f"{block_prefix}.attn.qkv.effective_bias"] = tensor
        queue_eval(tensor)
    if qkv_mask_raw:
        raise ValueError(
            f"found qkv.bias_mask without matching qkv.bias for: {sorted(qkv_mask_raw)}"
        )

    if pending_eval:
        mx.eval(*pending_eval)
        pending_eval.clear()

    clear_mlx_cache()

    patch_blocks = tuple(
        _assemble_block(tensors, f"aggregator.patch_embed.blocks.{idx}", expect_qk_norm=False)
        for idx in range(config.patch_embed_depth)
    )
    frame_blocks = tuple(
        _assemble_block(tensors, f"aggregator.frame_blocks.{idx}", expect_qk_norm=True)
        for idx in range(config.aggregator_depth)
    )
    inter_frame_blocks = tuple(
        _assemble_block(tensors, f"aggregator.inter_frame_blocks.{idx}", expect_qk_norm=True)
        for idx in range(config.aggregator_depth)
    )

    patch_proj_weight_ohwi = _pop_mx(tensors, "aggregator.patch_embed.patch_embed.proj.weight")
    patch_proj_bias = _pop_mx(tensors, "aggregator.patch_embed.patch_embed.proj.bias")
    patch_cls_token = _pop_mx(tensors, "aggregator.patch_embed.cls_token")
    patch_storage_tokens = _pop_mx(tensors, "aggregator.patch_embed.storage_tokens")
    patch_rope_periods = _pop_mx(tensors, "aggregator.patch_embed.rope_embed.periods")
    patch_final_norm_weight = _pop_mx(tensors, "aggregator.patch_embed.norm.weight")
    patch_final_norm_bias = _pop_mx(tensors, "aggregator.patch_embed.norm.bias")
    camera_token = _pop_mx(tensors, "aggregator.camera_token")
    register_token = _pop_mx(tensors, "aggregator.register_token")
    aggregator_rope_periods = _pop_mx(tensors, "aggregator.rope_embed.periods")

    if tensors:
        raise ValueError(f"unconsumed aggregator checkpoint tensors: {sorted(tensors)}")

    return VggtOmegaAggregator(
        config=config,
        precision=spec,
        patch_proj_weight_ohwi=patch_proj_weight_ohwi,
        patch_proj_bias=patch_proj_bias,
        patch_cls_token=patch_cls_token,
        patch_storage_tokens=patch_storage_tokens,
        patch_rope_periods=patch_rope_periods,
        patch_blocks=patch_blocks,
        patch_final_norm_weight=patch_final_norm_weight,
        patch_final_norm_bias=patch_final_norm_bias,
        camera_token=camera_token,
        register_token=register_token,
        aggregator_rope_periods=aggregator_rope_periods,
        frame_blocks=frame_blocks,
        inter_frame_blocks=inter_frame_blocks,
        quantized_tensor_count=quantized_count,
    )


def _pop_mx(tensors: dict[str, object], key: str) -> mx.array:
    value = tensors.pop(key, None)
    if not isinstance(value, mx.array):
        raise ValueError(f"missing required aggregator tensor: {key}")
    return value


def _pop_linear(tensors: dict[str, object], key: str):
    value = tensors.pop(key, None)
    if value is None:
        raise ValueError(f"missing required aggregator linear weight: {key}")
    return value


def _assemble_block(
    tensors: dict[str, object],
    prefix: str,
    *,
    expect_qk_norm: bool,
) -> VggtOmegaAttentionBlockWeights:
    qkv_bias_obj = tensors.pop(f"{prefix}.attn.qkv.effective_bias", None)
    qkv_bias = qkv_bias_obj if isinstance(qkv_bias_obj, mx.array) else None

    q_norm_w = _pop_mx(tensors, f"{prefix}.attn.q_norm.weight") if expect_qk_norm else None
    q_norm_b = _pop_mx(tensors, f"{prefix}.attn.q_norm.bias") if expect_qk_norm else None
    k_norm_w = _pop_mx(tensors, f"{prefix}.attn.k_norm.weight") if expect_qk_norm else None
    k_norm_b = _pop_mx(tensors, f"{prefix}.attn.k_norm.bias") if expect_qk_norm else None

    return VggtOmegaAttentionBlockWeights(
        norm1_weight=_pop_mx(tensors, f"{prefix}.norm1.weight"),
        norm1_bias=_pop_mx(tensors, f"{prefix}.norm1.bias"),
        qkv_weight=_pop_linear(tensors, f"{prefix}.attn.qkv.weight"),
        qkv_bias=qkv_bias,
        proj_weight=_pop_linear(tensors, f"{prefix}.attn.proj.weight"),
        proj_bias=_pop_mx(tensors, f"{prefix}.attn.proj.bias"),
        ls1_gamma=_pop_mx(tensors, f"{prefix}.ls1.gamma"),
        norm2_weight=_pop_mx(tensors, f"{prefix}.norm2.weight"),
        norm2_bias=_pop_mx(tensors, f"{prefix}.norm2.bias"),
        fc1_weight=_pop_linear(tensors, f"{prefix}.mlp.fc1.weight"),
        fc1_bias=_pop_mx(tensors, f"{prefix}.mlp.fc1.bias"),
        fc2_weight=_pop_linear(tensors, f"{prefix}.mlp.fc2.weight"),
        fc2_bias=_pop_mx(tensors, f"{prefix}.mlp.fc2.bias"),
        ls2_gamma=_pop_mx(tensors, f"{prefix}.ls2.gamma"),
        q_norm_weight=q_norm_w,
        q_norm_bias=q_norm_b,
        k_norm_weight=k_norm_w,
        k_norm_bias=k_norm_b,
    )


def _slice_and_expand_frame_tokens(
    token: mx.array,
    batch_size: int,
    num_frames: int,
) -> mx.array:
    """Match upstream `slice_expand_and_flatten`: slot 0 for frame 0, slot 1 for frames 1..S-1."""

    if token.ndim != 4 or int(token.shape[1]) < 2:
        raise ValueError(f"expected frame token with shape (1, 2, K, C), got {token.shape}")
    k_tokens, embed_dim = int(token.shape[2]), int(token.shape[3])
    first = mx.broadcast_to(token[:, 0:1, :, :], (batch_size, 1, k_tokens, embed_dim))
    if num_frames == 1:
        return first
    others = mx.broadcast_to(token[:, 1:2, :, :], (batch_size, num_frames - 1, k_tokens, embed_dim))
    return mx.concatenate((first, others), axis=1)


def _probe_indices(
    seq_len: int,
    max_queries: int,
    *,
    prefix_count: int = 0,
    frame_stride: int = 0,
    num_frames: int = 0,
) -> mx.array:
    """Select probe query indices covering camera/register prefix tokens plus patch samples."""

    if max_queries <= 0 or seq_len <= max_queries:
        return mx.arange(seq_len, dtype=mx.int32)

    priority: list[int] = []
    if prefix_count > 0:
        priority.extend(range(min(prefix_count, seq_len)))
    elif frame_stride > 0 and num_frames > 0:
        cam_budget = max(1, max_queries // 2)
        frame_ids = (
            range(num_frames)
            if num_frames <= cam_budget
            else np.unique(np.linspace(0, num_frames - 1, num=cam_budget, dtype=np.int32)).tolist()
        )
        priority.extend(f * frame_stride for f in frame_ids if f * frame_stride < seq_len)

    if len(priority) >= max_queries:
        selected = np.unique(np.array(priority[:max_queries], dtype=np.int32))
        return mx.array(selected)

    remaining = max_queries - len(priority)
    start_patch = min(prefix_count, seq_len - 1) if prefix_count > 0 else 0
    sampled = np.linspace(start_patch, seq_len - 1, num=remaining, dtype=np.int32)
    combined = np.unique(np.concatenate((np.array(priority, dtype=np.int32), sampled)))
    return mx.array(combined)


__all__ = [
    "VggtOmegaAggregator",
    "VggtOmegaAggregatorOutput",
    "load_vggt_omega_aggregator",
]
