"""Streaming MLX implementations of VGGT-Omega CameraHead and NHWC DenseHead (DPT)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .mlx_memory import clear_mlx_cache
from .torch_checkpoint import (
    TorchZipCheckpoint,
    _UNSET,
    inspect_torch_zip_checkpoint,
    iter_torch_zip_tensors,
)
from .vggt_omega_aggregator import _probe_indices
from .vggt_omega_assets import (
    VggtOmegaModelConfig,
    infer_vggt_omega_config,
    resolve_vggt_omega_checkpoint,
)
from .vggt_omega_layers import (
    VggtOmegaAttentionBlockWeights,
    bilinear_resize_nhwc,
    create_uv_grid_np,
    fast_layer_norm,
    fold_qkv_bias,
    pixel_shuffle_nhwc,
    position_grid_to_embed_mx,
    run_attention_block,
)
from .vggt_omega_quant import (
    VggtOmegaPrecisionSpec,
    quantize_linear_weight,
    resolve_vggt_omega_precision,
    vggt_omega_linear,
)

_EVAL_BATCH_TENSORS = 16


@dataclass(frozen=True)
class _Conv2dWeights:
    weight_ohwi: mx.array
    bias: mx.array | None = None


@dataclass(frozen=True)
class _ResidualConvUnitWeights:
    conv1: _Conv2dWeights
    conv2: _Conv2dWeights


@dataclass(frozen=True)
class _FeatureFusionBlockWeights:
    out_conv: _Conv2dWeights
    res_conf_unit2: _ResidualConvUnitWeights
    res_conf_unit1: _ResidualConvUnitWeights | None = None


class VggtOmegaCameraHead:
    """MLX VGGT-Omega camera head predicting 9D `[t(3), q_xyzw(4), fov_h, fov_w]`."""

    def __init__(
        self,
        *,
        config: VggtOmegaModelConfig,
        precision: VggtOmegaPrecisionSpec,
        token_norm_weight: mx.array,
        token_norm_bias: mx.array,
        trunk: tuple[VggtOmegaAttentionBlockWeights, ...],
        trunk_norm_weight: mx.array,
        trunk_norm_bias: mx.array,
        branch_fc1_weight: mx.array,
        branch_fc1_bias: mx.array,
        branch_fc2_weight: mx.array,
        branch_fc2_bias: mx.array,
        quantized_tensor_count: int = 0,
    ) -> None:
        self.config = config
        self.precision = precision
        self.token_norm_weight = token_norm_weight
        self.token_norm_bias = token_norm_bias
        self.trunk = trunk
        self.trunk_norm_weight = trunk_norm_weight
        self.trunk_norm_bias = trunk_norm_bias
        self.branch_fc1_weight = branch_fc1_weight
        self.branch_fc1_bias = branch_fc1_bias
        self.branch_fc2_weight = branch_fc2_weight
        self.branch_fc2_bias = branch_fc2_bias
        self.quantized_tensor_count = quantized_tensor_count

    def forward(
        self,
        cached_tokens: Mapping[int, mx.array],
        *,
        patch_token_start: int,
        probe_layers: Collection[str] | None = None,
        probe_max_queries: int = 32,
        probe_sink: dict[str, mx.array] | None = None,
    ) -> mx.array:
        """Predict `(B, S, 9)` camera pose encodings in `float32`."""

        final_layer = self.config.cached_layers[-1]
        tokens = cached_tokens.get(final_layer)
        if tokens is None:
            raise ValueError(f"aggregator did not cache final layer {final_layer} required by CameraHead")
        if tokens.ndim != 4:
            raise ValueError(f"cached tokens must have shape (B, S, N, C), got {tokens.shape}")

        batch_size, num_frames, num_tokens, embed_dim = (int(dim) for dim in tokens.shape)
        if patch_token_start <= 0 or patch_token_start > num_tokens:
            raise ValueError(
                f"patch_token_start ({patch_token_start}) must be in [1, {num_tokens}]"
            )

        prefix_tokens = tokens[:, :, :patch_token_start, :]
        if prefix_tokens.dtype != mx.float32:
            prefix_tokens = prefix_tokens.astype(mx.float32)

        x = fast_layer_norm(prefix_tokens, self.token_norm_weight, self.token_norm_bias)
        seq_len = num_frames * patch_token_start
        x = x.reshape(batch_size, seq_len, embed_dim)

        trunk_compute_dtype = self.precision.camera_trunk_dtype
        probe_set = set(probe_layers) if probe_layers else set()

        for idx, block in enumerate(self.trunk):
            probe_key = f"camera.{idx}"
            use_probe = probe_sink is not None and probe_key in probe_set
            q_idx = (
                _probe_indices(
                    seq_len,
                    probe_max_queries,
                    frame_stride=patch_token_start,
                    num_frames=num_frames,
                )
                if use_probe
                else None
            )
            x = run_attention_block(
                x,
                block,
                num_heads=self.config.camera_trunk_num_heads,
                compute_dtype=trunk_compute_dtype,
                rope_sin_cos=None,
                probe_query_indices=q_idx,
                probe_sink=probe_sink if use_probe else None,
                probe_name=probe_key if use_probe else None,
            )
            if use_probe and probe_sink is not None:
                mx.eval(probe_sink[probe_key])

        x = x.reshape(batch_size, num_frames, patch_token_start, embed_dim)
        cam_tokens = fast_layer_norm(x[:, :, 0, :], self.trunk_norm_weight, self.trunk_norm_bias)

        hidden = vggt_omega_linear(
            cam_tokens,
            self.branch_fc1_weight,
            self.branch_fc1_bias,
            output_dtype=mx.float32,
        )
        hidden = nn.gelu(hidden)
        raw = vggt_omega_linear(
            hidden,
            self.branch_fc2_weight,
            self.branch_fc2_bias,
            output_dtype=mx.float32,
        )
        translation = raw[..., :3]
        quaternion = raw[..., 3:7]
        fov = nn.relu(raw[..., 7:9]) + 0.01
        return mx.concatenate((translation, quaternion, fov), axis=-1)


class VggtOmegaDenseHead:
    """MLX NHWC `float32` DPT dense head predicting `(depth, depth_conf)`."""

    def __init__(
        self,
        *,
        config: VggtOmegaModelConfig,
        norm_weight: mx.array,
        norm_bias: mx.array,
        projects: tuple[_Conv2dWeights, _Conv2dWeights, _Conv2dWeights, _Conv2dWeights],
        resize_layer_0_convt: _Conv2dWeights,
        resize_layer_1_convt: _Conv2dWeights,
        resize_layer_3_conv: _Conv2dWeights,
        layer_rns: tuple[_Conv2dWeights, _Conv2dWeights, _Conv2dWeights, _Conv2dWeights],
        refinenet1: _FeatureFusionBlockWeights,
        refinenet2: _FeatureFusionBlockWeights,
        refinenet3: _FeatureFusionBlockWeights,
        refinenet4: _FeatureFusionBlockWeights,
        proj: _Conv2dWeights,
        proj_conf: _Conv2dWeights,
    ) -> None:
        self.config = config
        self.norm_weight = norm_weight
        self.norm_bias = norm_bias
        self.projects = projects
        self.resize_layer_0_convt = resize_layer_0_convt
        self.resize_layer_1_convt = resize_layer_1_convt
        self.resize_layer_3_conv = resize_layer_3_conv
        self.layer_rns = layer_rns
        self.refinenet1 = refinenet1
        self.refinenet2 = refinenet2
        self.refinenet3 = refinenet3
        self.refinenet4 = refinenet4
        self.proj = proj
        self.proj_conf = proj_conf

    def forward(
        self,
        cached_tokens: Mapping[int, mx.array],
        *,
        image_size_hw: tuple[int, int],
        patch_token_start: int,
        frames_chunk_size: int = 8,
    ) -> tuple[mx.array, mx.array]:
        """Predict `float32` `depth (B, S, H, W, 1)` and `depth_conf (B, S, H, W)` as MLX arrays."""

        batch_size, num_frames, height, width, patch_h, patch_w, layer_indices = (
            self._validate_forward_inputs(
                cached_tokens,
                image_size_hw=image_size_hw,
                patch_token_start=patch_token_start,
                frames_chunk_size=frames_chunk_size,
            )
        )

        pos_cache: dict[tuple[int, int, int], mx.array] = {}
        depth_chunks: list[mx.array] = []
        conf_chunks: list[mx.array] = []
        for start in range(0, num_frames, frames_chunk_size):
            end = min(num_frames, start + frames_chunk_size)
            depth_c, conf_c = self._forward_chunk(
                cached_tokens,
                layer_indices=layer_indices,
                batch_size=batch_size,
                frame_start=start,
                frame_end=end,
                patch_token_start=patch_token_start,
                patch_h=patch_h,
                patch_w=patch_w,
                image_height=height,
                image_width=width,
                pos_cache=pos_cache,
            )
            mx.eval(depth_c, conf_c)
            depth_chunks.append(depth_c)
            conf_chunks.append(conf_c)

        if len(depth_chunks) == 1:
            return depth_chunks[0], conf_chunks[0]
        depth = mx.concatenate(depth_chunks, axis=1)
        depth_conf = mx.concatenate(conf_chunks, axis=1)
        mx.eval(depth, depth_conf)
        return depth, depth_conf

    def forward_numpy(
        self,
        cached_tokens: Mapping[int, mx.array],
        *,
        image_size_hw: tuple[int, int],
        patch_token_start: int,
        frames_chunk_size: int = 8,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stream evaluated DPT chunks straight into pre-allocated NumPy arrays without MLX concat."""

        batch_size, num_frames, height, width, patch_h, patch_w, layer_indices = (
            self._validate_forward_inputs(
                cached_tokens,
                image_size_hw=image_size_hw,
                patch_token_start=patch_token_start,
                frames_chunk_size=frames_chunk_size,
            )
        )

        depth_out = np.empty((batch_size, num_frames, height, width, 1), dtype=np.float32)
        conf_out = np.empty((batch_size, num_frames, height, width), dtype=np.float32)
        pos_cache: dict[tuple[int, int, int], mx.array] = {}

        for start in range(0, num_frames, frames_chunk_size):
            end = min(num_frames, start + frames_chunk_size)
            depth_c, conf_c = self._forward_chunk(
                cached_tokens,
                layer_indices=layer_indices,
                batch_size=batch_size,
                frame_start=start,
                frame_end=end,
                patch_token_start=patch_token_start,
                patch_h=patch_h,
                patch_w=patch_w,
                image_height=height,
                image_width=width,
                pos_cache=pos_cache,
            )
            mx.eval(depth_c, conf_c)
            depth_out[:, start:end] = np.asarray(depth_c.astype(mx.float32))
            conf_out[:, start:end] = np.asarray(conf_c.astype(mx.float32))
            del depth_c, conf_c

        return depth_out, conf_out

    def _validate_forward_inputs(
        self,
        cached_tokens: Mapping[int, mx.array],
        *,
        image_size_hw: tuple[int, int],
        patch_token_start: int,
        frames_chunk_size: int,
    ) -> tuple[int, int, int, int, int, int, tuple[int, ...]]:
        if frames_chunk_size <= 0:
            raise ValueError(f"frames_chunk_size must be positive, got {frames_chunk_size}")
        height, width = int(image_size_hw[0]), int(image_size_hw[1])
        patch_size = self.config.patch_size
        if height <= 0 or width <= 0 or height % patch_size != 0 or width % patch_size != 0:
            raise ValueError(
                f"image_size_hw {(height, width)} must be positive and divisible by patch_size={patch_size}"
            )
        patch_h = height // patch_size
        patch_w = width // patch_size

        layer_indices = self.config.cached_layers
        if len(layer_indices) != 4:
            raise ValueError(f"DenseHead requires 4 cached layers, got {layer_indices}")
        for layer_idx in layer_indices:
            if layer_idx not in cached_tokens:
                raise ValueError(f"aggregator did not cache layer {layer_idx} required by DenseHead")

        sample = cached_tokens[layer_indices[0]]
        if sample.ndim != 4:
            raise ValueError(f"cached tokens must have shape (B, S, N, C), got {sample.shape}")
        batch_size, num_frames, num_tokens, _ = (int(dim) for dim in sample.shape)
        if batch_size <= 0 or num_frames <= 0:
            raise ValueError(
                f"batch_size and num_frames must be positive, got {(batch_size, num_frames)}"
            )
        if patch_token_start < 0 or patch_token_start > num_tokens:
            raise ValueError(
                f"patch_token_start ({patch_token_start}) must be in [0, {num_tokens}]"
            )
        for layer_idx in layer_indices[1:]:
            layer_tok = cached_tokens[layer_idx]
            if layer_tok.ndim != 4 or tuple(layer_tok.shape[:3]) != (batch_size, num_frames, num_tokens):
                raise ValueError(
                    f"cached layer {layer_idx} shape {layer_tok.shape} does not match "
                    f"expected leading dimensions {(batch_size, num_frames, num_tokens)}"
                )
        expected_patches = patch_h * patch_w
        if num_tokens - patch_token_start != expected_patches:
            raise ValueError(
                f"patch token count ({num_tokens - patch_token_start}) does not match "
                f"patch grid {patch_h}x{patch_w}={expected_patches}"
            )
        return batch_size, num_frames, height, width, patch_h, patch_w, layer_indices

    def _forward_chunk(
        self,
        cached_tokens: Mapping[int, mx.array],
        *,
        layer_indices: tuple[int, ...],
        batch_size: int,
        frame_start: int,
        frame_end: int,
        patch_token_start: int,
        patch_h: int,
        patch_w: int,
        image_height: int,
        image_width: int,
        pos_cache: dict[tuple[int, int, int], mx.array],
    ) -> tuple[mx.array, mx.array]:
        chunk_frames = frame_end - frame_start
        n_frames = batch_size * chunk_frames

        multi_scale: list[mx.array] = []
        for feat_idx, layer_idx in enumerate(layer_indices):
            x = cached_tokens[layer_idx][:, frame_start:frame_end, patch_token_start:, :]
            if x.dtype != mx.float32:
                x = x.astype(mx.float32)
            x = x.reshape(n_frames, patch_h * patch_w, -1)
            x = fast_layer_norm(x, self.norm_weight, self.norm_bias)
            x = x.reshape(n_frames, patch_h, patch_w, -1)
            x = _conv2d_nhwc(x, self.projects[feat_idx], stride=1, padding=0)
            x = _apply_cached_pos_embed_nhwc(
                x,
                image_width=image_width,
                image_height=image_height,
                pos_cache=pos_cache,
                ratio=0.1,
            )
            if feat_idx == 0:
                x = _conv_transpose2d_nhwc(x, self.resize_layer_0_convt, stride=4)
            elif feat_idx == 1:
                x = _conv_transpose2d_nhwc(x, self.resize_layer_1_convt, stride=2)
            elif feat_idx == 3:
                x = _conv2d_nhwc(x, self.resize_layer_3_conv, stride=2, padding=1)
            multi_scale.append(x)

        layer_1_rn = _conv2d_nhwc(multi_scale[0], self.layer_rns[0], stride=1, padding=1)
        layer_2_rn = _conv2d_nhwc(multi_scale[1], self.layer_rns[1], stride=1, padding=1)
        layer_3_rn = _conv2d_nhwc(multi_scale[2], self.layer_rns[2], stride=1, padding=1)
        layer_4_rn = _conv2d_nhwc(multi_scale[3], self.layer_rns[3], stride=1, padding=1)

        out = _run_fusion_block(
            layer_4_rn,
            self.refinenet4,
            residual=None,
            target_hw=(int(layer_3_rn.shape[1]), int(layer_3_rn.shape[2])),
        )
        out = _run_fusion_block(
            out,
            self.refinenet3,
            residual=layer_3_rn,
            target_hw=(int(layer_2_rn.shape[1]), int(layer_2_rn.shape[2])),
        )
        out = _run_fusion_block(
            out,
            self.refinenet2,
            residual=layer_2_rn,
            target_hw=(int(layer_1_rn.shape[1]), int(layer_1_rn.shape[2])),
        )
        fused = _run_fusion_block(
            out,
            self.refinenet1,
            residual=layer_1_rn,
            target_hw=(int(layer_1_rn.shape[1]), int(layer_1_rn.shape[2])),
        )
        fused = _apply_cached_pos_embed_nhwc(
            fused,
            image_width=image_width,
            image_height=image_height,
            pos_cache=pos_cache,
            ratio=0.1,
        )

        upsample = self.config.dpt_upsample_factor
        depth_logits = pixel_shuffle_nhwc(_conv2d_nhwc(fused, self.proj, stride=1, padding=0), upsample)
        conf_logits = pixel_shuffle_nhwc(
            _conv2d_nhwc(fused, self.proj_conf, stride=1, padding=0), upsample
        )[..., 0]

        depth = mx.exp(depth_logits).reshape(
            batch_size, chunk_frames, int(depth_logits.shape[1]), int(depth_logits.shape[2]), 1
        )
        depth_conf = (1.0 + mx.exp(conf_logits)).reshape(
            batch_size, chunk_frames, int(conf_logits.shape[1]), int(conf_logits.shape[2])
        )
        return depth, depth_conf


def load_vggt_omega_camera_head(
    source: str | Path | TorchZipCheckpoint,
    *,
    config: VggtOmegaModelConfig | None = None,
    precision: str | VggtOmegaPrecisionSpec = "bf16",
    group_size: int = 64,
    exempt_prefixes: Sequence[str] = (),
    fp32_prefixes: Sequence[str] = (),
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None | object = _UNSET,
) -> VggtOmegaCameraHead:
    """Stream `camera_head.*` weights directly from `.pt` into MLX arrays."""

    stream_source: str | Path | TorchZipCheckpoint
    if isinstance(source, TorchZipCheckpoint):
        stream_source = source
        source_label = source.path
    else:
        _, stream_source = resolve_vggt_omega_checkpoint(source)
        source_label = stream_source

    if config is None:
        infos = inspect_torch_zip_checkpoint(
            stream_source,
            max_archive_bytes=max_archive_bytes,
            max_tensor_bytes=max_tensor_bytes,
        )
        config = infer_vggt_omega_config(infos)
    if not config.has_camera_head:
        raise ValueError(f"checkpoint does not contain camera_head weights: {source_label}")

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

    trunk_dtype = spec.camera_trunk_dtype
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
        prefixes=("camera_head.",),
        copy=False,
        max_archive_bytes=max_archive_bytes,
        max_tensor_bytes=max_tensor_bytes,
    ):
        if name.endswith(".attn.qkv.bias"):
            block_prefix = name[: -len(".attn.qkv.bias")]
            bias_dtype = spec.linear_weight_dtype(
                f"{block_prefix}.attn.qkv.weight", default_dtype=trunk_dtype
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
                f"{block_prefix}.attn.qkv.weight", default_dtype=trunk_dtype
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

        is_trunk_linear_param = name.startswith("camera_head.trunk.") and (
            name.endswith(".attn.qkv.weight")
            or name.endswith(".attn.proj.weight")
            or name.endswith(".attn.proj.bias")
            or name.endswith(".mlp.fc1.weight")
            or name.endswith(".mlp.fc1.bias")
            or name.endswith(".mlp.fc2.weight")
            or name.endswith(".mlp.fc2.bias")
        )
        if is_trunk_linear_param:
            target_dtype = spec.linear_weight_dtype(name, default_dtype=trunk_dtype)
        else:
            target_dtype = mx.float32

        tensor = mx.array(arr).astype(target_dtype)
        tensors[name] = tensor
        queue_eval(tensor)

    for block_prefix, bias in qkv_bias_raw.items():
        bias_dtype = spec.linear_weight_dtype(
            f"{block_prefix}.attn.qkv.weight", default_dtype=trunk_dtype
        )
        tensor = mx.array(bias).astype(bias_dtype)
        tensors[f"{block_prefix}.attn.qkv.effective_bias"] = tensor
        queue_eval(tensor)
    if qkv_mask_raw:
        raise ValueError(
            f"found camera_head qkv.bias_mask without matching qkv.bias for: {sorted(qkv_mask_raw)}"
        )

    if pending_eval:
        mx.eval(*pending_eval)
        pending_eval.clear()

    clear_mlx_cache()

    trunk = tuple(
        _assemble_camera_trunk_block(tensors, f"camera_head.trunk.{idx}")
        for idx in range(config.camera_trunk_depth)
    )
    token_norm_w = _pop_mx(tensors, "camera_head.token_norm.weight")
    token_norm_b = _pop_mx(tensors, "camera_head.token_norm.bias")
    trunk_norm_w = _pop_mx(tensors, "camera_head.trunk_norm.weight")
    trunk_norm_b = _pop_mx(tensors, "camera_head.trunk_norm.bias")
    branch0_w = _pop_mx(tensors, "camera_head.camera_branch.0.weight")
    branch0_b = _pop_mx(tensors, "camera_head.camera_branch.0.bias")
    branch2_w = _pop_mx(tensors, "camera_head.camera_branch.2.weight")
    branch2_b = _pop_mx(tensors, "camera_head.camera_branch.2.bias")

    if tensors:
        raise ValueError(f"unconsumed camera_head checkpoint tensors: {sorted(tensors)}")

    return VggtOmegaCameraHead(
        config=config,
        precision=spec,
        token_norm_weight=token_norm_w,
        token_norm_bias=token_norm_b,
        trunk=trunk,
        trunk_norm_weight=trunk_norm_w,
        trunk_norm_bias=trunk_norm_b,
        branch_fc1_weight=branch0_w,
        branch_fc1_bias=branch0_b,
        branch_fc2_weight=branch2_w,
        branch_fc2_bias=branch2_b,
        quantized_tensor_count=quantized_count,
    )


def load_vggt_omega_dense_head(
    source: str | Path | TorchZipCheckpoint,
    *,
    config: VggtOmegaModelConfig | None = None,
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None | object = _UNSET,
) -> VggtOmegaDenseHead:
    """Stream `dense_head.*` weights from `.pt` into `float32` NHWC MLX tensors."""

    stream_source: str | Path | TorchZipCheckpoint
    if isinstance(source, TorchZipCheckpoint):
        stream_source = source
        source_label = source.path
    else:
        _, stream_source = resolve_vggt_omega_checkpoint(source)
        source_label = stream_source

    if config is None:
        infos = inspect_torch_zip_checkpoint(
            stream_source,
            max_archive_bytes=max_archive_bytes,
            max_tensor_bytes=max_tensor_bytes,
        )
        config = infer_vggt_omega_config(infos)
    if not config.has_dense_head:
        raise ValueError(f"checkpoint does not contain dense_head weights: {source_label}")

    convt_keys = {
        "dense_head.resize_layers.0.weight",
        "dense_head.resize_layers.1.weight",
    }
    tensors: dict[str, mx.array] = {}
    pending_eval: list[mx.array] = []

    for name, arr in iter_torch_zip_tensors(
        stream_source,
        prefixes=("dense_head.",),
        copy=False,
        max_archive_bytes=max_archive_bytes,
        max_tensor_bytes=max_tensor_bytes,
    ):
        if name in convt_keys:
            # PyTorch ConvTranspose2d (in_ch, out_ch, kH, kW) -> MLX (out_ch, kH, kW, in_ch)
            tensor = mx.array(np.ascontiguousarray(np.transpose(arr, (1, 2, 3, 0)))).astype(mx.float32)
        elif arr.ndim == 4:
            # PyTorch Conv2d (out_ch, in_ch, kH, kW) -> MLX (out_ch, kH, kW, in_ch)
            tensor = mx.array(np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))).astype(mx.float32)
        else:
            tensor = mx.array(arr).astype(mx.float32)
        tensors[name] = tensor
        pending_eval.append(tensor)
        if len(pending_eval) >= _EVAL_BATCH_TENSORS:
            mx.eval(*pending_eval)
            pending_eval.clear()

    if pending_eval:
        mx.eval(*pending_eval)
        pending_eval.clear()

    clear_mlx_cache()

    norm_w = _pop_mx(tensors, "dense_head.norm.weight")
    norm_b = _pop_mx(tensors, "dense_head.norm.bias")
    projects = (
        _pop_conv(tensors, "dense_head.projects.0", has_bias=True),
        _pop_conv(tensors, "dense_head.projects.1", has_bias=True),
        _pop_conv(tensors, "dense_head.projects.2", has_bias=True),
        _pop_conv(tensors, "dense_head.projects.3", has_bias=True),
    )
    resize_0 = _pop_conv(tensors, "dense_head.resize_layers.0", has_bias=True)
    resize_1 = _pop_conv(tensors, "dense_head.resize_layers.1", has_bias=True)
    resize_3 = _pop_conv(tensors, "dense_head.resize_layers.3", has_bias=True)
    layer_rns = (
        _pop_conv(tensors, "dense_head.scratch.layer1_rn", has_bias=False),
        _pop_conv(tensors, "dense_head.scratch.layer2_rn", has_bias=False),
        _pop_conv(tensors, "dense_head.scratch.layer3_rn", has_bias=False),
        _pop_conv(tensors, "dense_head.scratch.layer4_rn", has_bias=False),
    )
    ref1 = _pop_fusion_block(tensors, "dense_head.scratch.refinenet1", has_residual=True)
    ref2 = _pop_fusion_block(tensors, "dense_head.scratch.refinenet2", has_residual=True)
    ref3 = _pop_fusion_block(tensors, "dense_head.scratch.refinenet3", has_residual=True)
    ref4 = _pop_fusion_block(tensors, "dense_head.scratch.refinenet4", has_residual=False)
    proj = _pop_conv(tensors, "dense_head.proj", has_bias=True)
    proj_conf = _pop_conv(tensors, "dense_head.proj_conf", has_bias=True)

    if tensors:
        raise ValueError(f"unconsumed dense_head checkpoint tensors: {sorted(tensors)}")

    return VggtOmegaDenseHead(
        config=config,
        norm_weight=norm_w,
        norm_bias=norm_b,
        projects=projects,
        resize_layer_0_convt=resize_0,
        resize_layer_1_convt=resize_1,
        resize_layer_3_conv=resize_3,
        layer_rns=layer_rns,
        refinenet1=ref1,
        refinenet2=ref2,
        refinenet3=ref3,
        refinenet4=ref4,
        proj=proj,
        proj_conf=proj_conf,
    )


def _apply_cached_pos_embed_nhwc(
    x_nhwc: mx.array,
    *,
    image_width: int,
    image_height: int,
    pos_cache: dict[tuple[int, int, int], mx.array],
    ratio: float = 0.1,
) -> mx.array:
    feat_h, feat_w, channels = int(x_nhwc.shape[1]), int(x_nhwc.shape[2]), int(x_nhwc.shape[3])
    key = (feat_h, feat_w, channels)
    pos_embed = pos_cache.get(key)
    if pos_embed is None:
        uv_grid = create_uv_grid_np(
            feat_w, feat_h, aspect_ratio=float(image_width) / float(image_height)
        )
        pos_embed = (position_grid_to_embed_mx(uv_grid, channels) * float(ratio))[None, :, :, :]
        mx.eval(pos_embed)
        pos_cache[key] = pos_embed
    if pos_embed.dtype != x_nhwc.dtype:
        pos_embed = pos_embed.astype(x_nhwc.dtype)
    return x_nhwc + pos_embed


def _conv2d_nhwc(x: mx.array, conv: _Conv2dWeights, *, stride: int, padding: int) -> mx.array:
    y = mx.conv2d(x, conv.weight_ohwi, stride=stride, padding=padding)
    if conv.bias is not None:
        y = y + conv.bias.reshape(1, 1, 1, -1)
    return y


def _conv_transpose2d_nhwc(x: mx.array, conv: _Conv2dWeights, *, stride: int) -> mx.array:
    y = mx.conv_transpose2d(x, conv.weight_ohwi, stride=stride, padding=0)
    if conv.bias is not None:
        y = y + conv.bias.reshape(1, 1, 1, -1)
    return y


def _run_rcu(x: mx.array, unit: _ResidualConvUnitWeights) -> mx.array:
    out = nn.relu(x)
    out = _conv2d_nhwc(out, unit.conv1, stride=1, padding=1)
    out = nn.relu(out)
    out = _conv2d_nhwc(out, unit.conv2, stride=1, padding=1)
    return out + x


def _run_fusion_block(
    x: mx.array,
    block: _FeatureFusionBlockWeights,
    *,
    residual: mx.array | None,
    target_hw: tuple[int, int],
) -> mx.array:
    output = x
    if block.res_conf_unit1 is not None:
        if residual is None:
            raise ValueError("FeatureFusionBlock with resConfUnit1 requires a residual feature map")
        output = output + _run_rcu(residual, block.res_conf_unit1)
    output = _run_rcu(output, block.res_conf_unit2)
    output = bilinear_resize_nhwc(output, target_hw[0], target_hw[1], align_corners=True)
    return _conv2d_nhwc(output, block.out_conv, stride=1, padding=0)


def _pop_mx(tensors: dict[str, object], key: str) -> mx.array:
    value = tensors.pop(key, None)
    if not isinstance(value, mx.array):
        raise ValueError(f"missing required head tensor: {key}")
    return value


def _pop_linear(tensors: dict[str, object], key: str):
    value = tensors.pop(key, None)
    if value is None:
        raise ValueError(f"missing required head linear weight: {key}")
    return value


def _pop_conv(tensors: dict[str, mx.array], prefix: str, *, has_bias: bool) -> _Conv2dWeights:
    weight = _pop_mx(tensors, f"{prefix}.weight")  # type: ignore[arg-type]
    bias = _pop_mx(tensors, f"{prefix}.bias") if has_bias else None  # type: ignore[arg-type]
    return _Conv2dWeights(weight_ohwi=weight, bias=bias)


def _pop_rcu(tensors: dict[str, mx.array], prefix: str) -> _ResidualConvUnitWeights:
    return _ResidualConvUnitWeights(
        conv1=_pop_conv(tensors, f"{prefix}.conv1", has_bias=True),
        conv2=_pop_conv(tensors, f"{prefix}.conv2", has_bias=True),
    )


def _pop_fusion_block(
    tensors: dict[str, mx.array],
    prefix: str,
    *,
    has_residual: bool,
) -> _FeatureFusionBlockWeights:
    return _FeatureFusionBlockWeights(
        out_conv=_pop_conv(tensors, f"{prefix}.out_conv", has_bias=True),
        res_conf_unit1=_pop_rcu(tensors, f"{prefix}.resConfUnit1") if has_residual else None,
        res_conf_unit2=_pop_rcu(tensors, f"{prefix}.resConfUnit2"),
    )


def _assemble_camera_trunk_block(
    tensors: dict[str, object],
    prefix: str,
) -> VggtOmegaAttentionBlockWeights:
    qkv_bias_obj = tensors.pop(f"{prefix}.attn.qkv.effective_bias", None)
    qkv_bias = qkv_bias_obj if isinstance(qkv_bias_obj, mx.array) else None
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
    )


__all__ = [
    "VggtOmegaCameraHead",
    "VggtOmegaDenseHead",
    "load_vggt_omega_camera_head",
    "load_vggt_omega_dense_head",
]
