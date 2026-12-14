"""Streaming MLX implementation of the VGGT-Omega DINOv3 stem and alternating aggregator."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .torch_checkpoint import inspect_torch_zip_checkpoint, iter_torch_zip_tensors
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

    def forward(
        self,
        images_nhwc: mx.array | np.ndarray,
        *,
        probe_layers: Collection[str] | None = None,
        probe_max_queries: int = 32,
        eval_interval: int = 2,
    ) -> VggtOmegaAggregatorOutput:
        """Run DINOv3 patch encoder and alternating frame / inter-frame attention.

        Args:
            images_nhwc: `[0, 1]` RGB images of shape `(S, H, W, 3)` or `(B, S, H, W, 3)`.
            probe_layers: Optional layer keys such as `"patch.0"`, `"frame.23"`, `"inter.23"`
                for attention-distribution KLD calibration (not used during standard inference).
            probe_max_queries: Maximum query tokens sampled per probed layer.
            eval_interval: Evaluate intermediate token state every N blocks to cap lazy graph RAM.
        """

        images = images_nhwc if isinstance(images_nhwc, mx.array) else mx.array(images_nhwc)
        if images.ndim == 4:
            images = images[None, :, :, :, :]
        if images.ndim != 5 or int(images.shape[-1]) != 3:
            raise ValueError(
                f"images_nhwc must have shape (S, H, W, 3) or (B, S, H, W, 3), got {images.shape}"
            )

        batch_size, num_frames, height, width, _ = (int(dim) for dim in images.shape)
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
        cache_dtype = self.precision.cache_dtype
        probe_set = set(probe_layers) if probe_layers else set()
        probe_sink: dict[str, mx.array] = {}

        # ImageNet normalization in float32 matching upstream Aggregator.forward.
        mean = mx.array(_IMAGENET_MEAN, dtype=mx.float32).reshape(1, 1, 1, 1, 3)
        std = mx.array(_IMAGENET_STD, dtype=mx.float32).reshape(1, 1, 1, 1, 3)
        normed = (images.astype(mx.float32) - mean) / std
        flat_images = normed.reshape(batch_size * num_frames, height, width, 3).astype(compute_dtype)

        # DINOv3 patch_embed stem: Conv2d(3 -> C, k=16, s=16) in NHWC.
        patch_feat = mx.conv2d(
            flat_images,
            self.patch_proj_weight_ohwi,
            stride=patch_size,
            padding=0,
        )
        patch_feat = patch_feat + self.patch_proj_bias.reshape(1, 1, 1, -1)
        patch_tokens = patch_feat.reshape(batch_size * num_frames, num_patches, self.config.embed_dim)
        patch_tokens = patch_tokens.astype(residual_dtype)

        cls_tok = mx.broadcast_to(
            self.patch_cls_token.astype(residual_dtype),
            (batch_size * num_frames, 1, self.config.embed_dim),
        )
        storage_tok = mx.broadcast_to(
            self.patch_storage_tokens.astype(residual_dtype),
            (batch_size * num_frames, self.config.patch_embed_storage_tokens, self.config.embed_dim),
        )
        x_pe = mx.concatenate((cls_tok, storage_tok, patch_tokens), axis=1)
        pe_rope = build_2d_rope_sin_cos(height_patches, width_patches, self.patch_rope_periods)

        for idx, block in enumerate(self.patch_blocks):
            probe_key = f"patch.{idx}"
            use_probe = probe_key in probe_set
            q_idx = _probe_indices(int(x_pe.shape[1]), probe_max_queries) if use_probe else None
            x_pe = run_attention_block(
                x_pe,
                block,
                num_heads=self.config.patch_embed_num_heads,
                compute_dtype=compute_dtype,
                rope_sin_cos=pe_rope,
                probe_query_indices=q_idx,
                probe_sink=probe_sink if use_probe else None,
                probe_name=probe_key if use_probe else None,
            )
            if use_probe:
                mx.eval(probe_sink[probe_key])
            if eval_interval > 0 and ((idx + 1) % eval_interval == 0):
                mx.eval(x_pe)

        x_pe = fast_layer_norm(x_pe, self.patch_final_norm_weight, self.patch_final_norm_bias)
        x_pe = x_pe[:, self.config.patch_embed_prefix_tokens :, :]
        x_pe = x_pe.reshape(batch_size, num_frames, num_patches, self.config.embed_dim)
        mx.eval(x_pe)

        # Prepend frame-0 and non-frame-0 camera + register tokens (patch_token_start = 17).
        cam_tokens = _slice_and_expand_frame_tokens(
            self.camera_token.astype(residual_dtype), batch_size, num_frames
        )
        reg_tokens = _slice_and_expand_frame_tokens(
            self.register_token.astype(residual_dtype), batch_size, num_frames
        )
        tokens = mx.concatenate((cam_tokens, reg_tokens, x_pe), axis=2)

        patch_token_start = self.config.patch_token_start
        tokens_per_frame = patch_token_start + num_patches
        agg_rope = build_2d_rope_sin_cos(height_patches, width_patches, self.aggregator_rope_periods)
        register_only_set = set(self.config.register_only_layers)
        cached_set = set(self.config.cached_layers)
        cached_tokens: dict[int, mx.array] = {}

        for idx in range(self.config.aggregator_depth):
            # 1. Per-frame attention WITH aggregator 2D RoPE (prefix = patch_token_start).
            frame_in = tokens.reshape(batch_size * num_frames, tokens_per_frame, self.config.embed_dim)
            frame_probe_key = f"frame.{idx}"
            use_frame_probe = frame_probe_key in probe_set
            frame_q_idx = (
                _probe_indices(tokens_per_frame, probe_max_queries) if use_frame_probe else None
            )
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

            # 2. Inter-frame attention (NO RoPE for both register-only and global layers).
            inter_probe_key = f"inter.{idx}"
            use_inter_probe = inter_probe_key in probe_set
            if idx in register_only_set:
                reg_in = frame_out[:, :, :patch_token_start, :].reshape(
                    batch_size, num_frames * patch_token_start, self.config.embed_dim
                )
                reg_q_idx = (
                    _probe_indices(num_frames * patch_token_start, probe_max_queries)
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
                    _probe_indices(num_frames * tokens_per_frame, probe_max_queries)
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
                combined = mx.concatenate((frame_out, inter_out), axis=-1)
                cached_tokens[idx] = (
                    combined.astype(cache_dtype) if combined.dtype != cache_dtype else combined
                )

            tokens = inter_out
            eval_targets: list[mx.array] = []
            if use_frame_probe:
                eval_targets.append(probe_sink[frame_probe_key])
            if use_inter_probe:
                eval_targets.append(probe_sink[inter_probe_key])
            should_eval_state = (
                (eval_interval > 0 and (((idx + 1) % eval_interval == 0) or (idx == self.config.aggregator_depth - 1)))
                or (idx in cached_set)
            )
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


def load_vggt_omega_aggregator(
    source: str | Path,
    *,
    config: VggtOmegaModelConfig | None = None,
    precision: str | VggtOmegaPrecisionSpec = "bf16",
    group_size: int = 64,
    exempt_prefixes: Sequence[str] = (),
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None = 16 * 1024**3,
) -> VggtOmegaAggregator:
    """Stream `aggregator.*` weights from `.pt` into RAM with optional in-RAM INT8 quantization."""

    _, checkpoint_path = resolve_vggt_omega_checkpoint(source)
    if config is None:
        infos = inspect_torch_zip_checkpoint(
            checkpoint_path,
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
        )
    )

    compute_dtype = spec.compute_dtype
    residual_dtype = spec.residual_dtype
    tensors: dict[str, mx.array | object] = {}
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
        checkpoint_path,
        prefixes=("aggregator.",),
        copy=False,
        max_archive_bytes=max_archive_bytes,
        max_tensor_bytes=max_tensor_bytes,
    ):
        if name == "aggregator.patch_embed.mask_token":
            continue

        if name.endswith(".attn.qkv.bias"):
            block_prefix = name[: -len(".attn.qkv.bias")]
            mask = qkv_mask_raw.pop(block_prefix, None)
            if mask is not None:
                folded = fold_qkv_bias(arr, mask, dtype=compute_dtype)
                tensors[f"{block_prefix}.attn.qkv.effective_bias"] = folded
                if folded is not None:
                    queue_eval(folded)
            else:
                qkv_bias_raw[block_prefix] = np.array(arr, copy=True)
            continue

        if name.endswith(".attn.qkv.bias_mask"):
            block_prefix = name[: -len(".attn.qkv.bias_mask")]
            bias = qkv_bias_raw.pop(block_prefix, None)
            if bias is not None:
                folded = fold_qkv_bias(bias, arr, dtype=compute_dtype)
                tensors[f"{block_prefix}.attn.qkv.effective_bias"] = folded
                if folded is not None:
                    queue_eval(folded)
            else:
                qkv_mask_raw[block_prefix] = np.array(arr, copy=True)
            continue

        if name == "aggregator.patch_embed.patch_embed.proj.weight":
            proj_ohwi = mx.array(np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))).astype(
                compute_dtype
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
            assert spec.quant_scale_dtype is not None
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
            name.endswith(".ls1.gamma")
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
            target_dtype = residual_dtype
        else:
            target_dtype = compute_dtype

        tensor = mx.array(arr).astype(target_dtype)
        tensors[name] = tensor
        queue_eval(tensor)

    # Handle any qkv.bias without a corresponding bias_mask (defensive fallback).
    for block_prefix, bias in qkv_bias_raw.items():
        tensor = mx.array(bias).astype(compute_dtype)
        tensors[f"{block_prefix}.attn.qkv.effective_bias"] = tensor
        queue_eval(tensor)
    if qkv_mask_raw:
        raise ValueError(
            f"found qkv.bias_mask without matching qkv.bias for: {sorted(qkv_mask_raw)}"
        )

    if pending_eval:
        mx.eval(*pending_eval)
        pending_eval.clear()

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


def _probe_indices(seq_len: int, max_queries: int) -> mx.array:
    if max_queries <= 0 or seq_len <= max_queries:
        return mx.arange(seq_len, dtype=mx.int32)
    idx = np.linspace(0, seq_len - 1, num=max_queries, dtype=np.int32)
    return mx.array(np.unique(idx))


__all__ = [
    "VggtOmegaAggregator",
    "VggtOmegaAggregatorOutput",
    "load_vggt_omega_aggregator",
]
