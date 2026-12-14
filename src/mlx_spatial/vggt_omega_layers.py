"""MLX layers, 2D RoPE, DPT positional embeddings, and NHWC spatial ops for VGGT-Omega."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .vggt_omega_metal import (
    VGGT_OMEGA_METAL_QKV_HEAD_DIM,
    fused_bilinear_resize_nhwc,
    fused_qkv_prep_d64,
)
from .vggt_omega_quant import LinearWeight, vggt_omega_linear

VGGT_OMEGA_LAYER_NORM_EPS = 1e-5
VGGT_OMEGA_QUERY_CHUNK_THRESHOLD = 65536
VGGT_OMEGA_QUERY_CHUNK_SIZE = 16384


@dataclass(frozen=True)
class VggtOmegaAttentionBlockWeights:
    """Weights for one VGGT-Omega / DINOv3 `SelfAttentionBlock`."""

    norm1_weight: mx.array
    norm1_bias: mx.array
    qkv_weight: LinearWeight
    qkv_bias: mx.array | None
    proj_weight: LinearWeight
    proj_bias: mx.array | None
    ls1_gamma: mx.array
    norm2_weight: mx.array
    norm2_bias: mx.array
    fc1_weight: LinearWeight
    fc1_bias: mx.array | None
    fc2_weight: LinearWeight
    fc2_bias: mx.array | None
    ls2_gamma: mx.array
    q_norm_weight: mx.array | None = None
    q_norm_bias: mx.array | None = None
    k_norm_weight: mx.array | None = None
    k_norm_bias: mx.array | None = None

    def arrays(self) -> list[mx.array]:
        result: list[mx.array] = [
            self.norm1_weight,
            self.norm1_bias,
            self.ls1_gamma,
            self.norm2_weight,
            self.norm2_bias,
            self.ls2_gamma,
        ]
        for weight in (self.qkv_weight, self.proj_weight, self.fc1_weight, self.fc2_weight):
            if isinstance(weight, mx.array):
                result.append(weight)
            else:
                result.extend(weight.arrays())
        for optional in (
            self.qkv_bias,
            self.proj_bias,
            self.fc1_bias,
            self.fc2_bias,
            self.q_norm_weight,
            self.q_norm_bias,
            self.k_norm_weight,
            self.k_norm_bias,
        ):
            if optional is not None:
                result.append(optional)
        return result


def fold_qkv_bias(
    bias: np.ndarray,
    mask: np.ndarray,
    *,
    dtype: mx.Dtype,
) -> mx.array | None:
    """Fold `LinearKMaskedBias` (`bias * bias_mask`) safely without `0 * nan` poisoning."""

    if bias.shape != mask.shape:
        raise ValueError(f"qkv.bias shape {bias.shape} does not match bias_mask shape {mask.shape}")
    mask_f = mask.astype(np.float32)
    bias_f = bias.astype(np.float32)
    effective = np.zeros_like(bias_f, dtype=np.float32)
    active = mask_f != 0.0
    if np.any(active):
        effective[active] = bias_f[active] * mask_f[active]
    if not np.any(effective):
        return None
    return mx.array(effective).astype(dtype)


def fast_layer_norm(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    *,
    eps: float = VGGT_OMEGA_LAYER_NORM_EPS,
) -> mx.array:
    """Run `mx.fast.layer_norm` with matching parameter dtype."""

    w = weight.astype(x.dtype) if weight.dtype != x.dtype else weight
    b = bias.astype(x.dtype) if bias.dtype != x.dtype else bias
    return mx.fast.layer_norm(x, w, b, eps)


def build_2d_rope_sin_cos(
    height_patches: int,
    width_patches: int,
    periods: mx.array,
) -> tuple[mx.array, mx.array]:
    """Build DINOv3 / VGGT-Omega 2D RoPE `(sin, cos)` with `normalize_coords='max'` in `float32`."""

    if height_patches <= 0 or width_patches <= 0:
        raise ValueError(f"patch grid must be positive, got {(height_patches, width_patches)}")
    periods_f32 = periods.astype(mx.float32)
    if periods_f32.ndim != 1 or int(periods_f32.shape[0]) <= 0:
        raise ValueError(f"periods must be a non-empty 1D array, got shape {periods_f32.shape}")

    max_hw = float(max(height_patches, width_patches))
    coords_h = (mx.arange(height_patches, dtype=mx.float32) + 0.5) / max_hw
    coords_w = (mx.arange(width_patches, dtype=mx.float32) + 0.5) / max_hw

    grid_h = mx.broadcast_to(coords_h[:, None], (height_patches, width_patches))
    grid_w = mx.broadcast_to(coords_w[None, :], (height_patches, width_patches))
    coords = mx.stack((grid_h, grid_w), axis=-1).reshape(height_patches * width_patches, 2)
    coords = 2.0 * coords - 1.0

    angles = (2.0 * math.pi) * coords[:, :, None] / periods_f32[None, None, :]
    angles = angles.reshape(height_patches * width_patches, -1)
    angles = mx.concatenate((angles, angles), axis=-1)
    return mx.sin(angles), mx.cos(angles)


def _rope_rotate_half(x: mx.array) -> mx.array:
    x1, x2 = mx.split(x, 2, axis=-1)
    return mx.concatenate((-x2, x1), axis=-1)


def apply_2d_rope_with_prefix_skip(
    q: mx.array,
    k: mx.array,
    sin: mx.array,
    cos: mx.array,
) -> tuple[mx.array, mx.array]:
    """Apply 2D RoPE to trailing patch tokens in `float32`, preserving leading prefix tokens."""

    q_dtype = q.dtype
    k_dtype = k.dtype
    rope_dtype = sin.dtype
    seq_len = int(q.shape[2])
    patch_len = int(sin.shape[0])
    prefix = seq_len - patch_len
    if prefix < 0:
        raise ValueError(
            f"sequence length ({seq_len}) is smaller than RoPE patch token count ({patch_len})"
        )

    q_f = q.astype(rope_dtype) if q.dtype != rope_dtype else q
    k_f = k.astype(rope_dtype) if k.dtype != rope_dtype else k
    sin_b = sin[None, None, :, :]
    cos_b = cos[None, None, :, :]

    if prefix > 0:
        q_prefix = q_f[:, :, :prefix, :]
        q_patch = q_f[:, :, prefix:, :]
        k_prefix = k_f[:, :, :prefix, :]
        k_patch = k_f[:, :, prefix:, :]
        q_patch = (q_patch * cos_b) + (_rope_rotate_half(q_patch) * sin_b)
        k_patch = (k_patch * cos_b) + (_rope_rotate_half(k_patch) * sin_b)
        q_out = mx.concatenate((q_prefix, q_patch), axis=2)
        k_out = mx.concatenate((k_prefix, k_patch), axis=2)
    else:
        q_out = (q_f * cos_b) + (_rope_rotate_half(q_f) * sin_b)
        k_out = (k_f * cos_b) + (_rope_rotate_half(k_f) * sin_b)

    return (
        q_out.astype(q_dtype) if q_out.dtype != q_dtype else q_out,
        k_out.astype(k_dtype) if k_out.dtype != k_dtype else k_out,
    )


def _scaled_dot_product_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    query_chunk_threshold: int | None = None,
    query_chunk_size: int = VGGT_OMEGA_QUERY_CHUNK_SIZE,
) -> mx.array:
    """Run MLX fast SDPA directly so steel_attention NAX keeps its zero-copy output layout."""

    seq_len = int(q.shape[2])
    if query_chunk_threshold is None or seq_len <= query_chunk_threshold:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    if query_chunk_size <= 0:
        raise ValueError(f"query_chunk_size must be positive, got {query_chunk_size}")
    chunks: list[mx.array] = []
    for start in range(0, seq_len, query_chunk_size):
        end = min(seq_len, start + query_chunk_size)
        chunks.append(mx.fast.scaled_dot_product_attention(q[:, :, start:end, :], k, v, scale=scale))
    return mx.concatenate(chunks, axis=2)


def _linear_effective_dtype(weight: LinearWeight, default_dtype: mx.Dtype) -> mx.Dtype:
    if isinstance(weight, mx.array) and weight.dtype == mx.float32:
        return mx.float32
    return default_dtype


def run_attention_block(
    x: mx.array,
    block: VggtOmegaAttentionBlockWeights,
    *,
    num_heads: int,
    compute_dtype: mx.Dtype,
    rope_sin_cos: tuple[mx.array, mx.array] | None = None,
    probe_query_indices: mx.array | None = None,
    probe_sink: dict[str, mx.array] | None = None,
    probe_name: str | None = None,
) -> mx.array:
    """Execute one VGGT-Omega / DINOv3 `SelfAttentionBlock` with residual preservation."""

    residual_dtype = x.dtype
    batch_size, seq_len, embed_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    head_dim = embed_dim // num_heads
    scale = head_dim**-0.5

    attn_dtype = _linear_effective_dtype(block.qkv_weight, compute_dtype)
    mlp_hidden_dtype = (
        mx.float32
        if _linear_effective_dtype(block.fc1_weight, compute_dtype) == mx.float32
        or _linear_effective_dtype(block.fc2_weight, compute_dtype) == mx.float32
        else compute_dtype
    )

    # Attention sub-block: LayerNorm runs in residual dtype (fp32 under autocast).
    x_norm1 = fast_layer_norm(x, block.norm1_weight, block.norm1_bias)
    qkv = vggt_omega_linear(
        x_norm1,
        block.qkv_weight,
        block.qkv_bias,
        output_dtype=attn_dtype,
    )
    qkv = qkv.reshape(batch_size, seq_len, 3, num_heads, head_dim)
    # Keep V as a zero-copy strided view; steel_attention reads it faster than copying.
    v = mx.transpose(qkv[:, :, 2, :, :], (0, 2, 1, 3))

    qk_norm_fields = (
        block.q_norm_weight,
        block.q_norm_bias,
        block.k_norm_weight,
        block.k_norm_bias,
    )
    has_any_qk_norm = any(field is not None for field in qk_norm_fields)
    if has_any_qk_norm and any(field is None for field in qk_norm_fields):
        raise ValueError("QK-norm requires q_norm_weight, q_norm_bias, k_norm_weight, and k_norm_bias")

    fused_qk: tuple[mx.array, mx.array] | None = None
    if (has_any_qk_norm or rope_sin_cos is not None) and head_dim == VGGT_OMEGA_METAL_QKV_HEAD_DIM:
        fused_qk = fused_qkv_prep_d64(
            qkv,
            out_dtype=attn_dtype,
            q_norm_weight=block.q_norm_weight,
            q_norm_bias=block.q_norm_bias,
            k_norm_weight=block.k_norm_weight,
            k_norm_bias=block.k_norm_bias,
            rope_sin_cos=rope_sin_cos,
            eps=VGGT_OMEGA_LAYER_NORM_EPS,
        )

    if fused_qk is not None:
        q, k = fused_qk
    else:
        q = mx.transpose(qkv[:, :, 0, :, :], (0, 2, 1, 3))
        k = mx.transpose(qkv[:, :, 1, :, :], (0, 2, 1, 3))
        if has_any_qk_norm:
            q_norm_w, q_norm_b, k_norm_w, k_norm_b = qk_norm_fields
            if rope_sin_cos is not None:
                q_f = q.astype(mx.float32) if q.dtype != mx.float32 else q
                k_f = k.astype(mx.float32) if k.dtype != mx.float32 else k
                q_f = fast_layer_norm(q_f, q_norm_w, q_norm_b)  # type: ignore[arg-type]
                k_f = fast_layer_norm(k_f, k_norm_w, k_norm_b)  # type: ignore[arg-type]
                q_f, k_f = apply_2d_rope_with_prefix_skip(q_f, k_f, rope_sin_cos[0], rope_sin_cos[1])
                q = q_f.astype(attn_dtype) if attn_dtype != mx.float32 else q_f
                k = k_f.astype(attn_dtype) if attn_dtype != mx.float32 else k_f
            else:
                # Normalize and downcast q before upcasting k to halve fp32 peak on long global sequences.
                q_f = q.astype(mx.float32) if q.dtype != mx.float32 else q
                q_f = fast_layer_norm(q_f, q_norm_w, q_norm_b)  # type: ignore[arg-type]
                q = q_f.astype(attn_dtype) if attn_dtype != mx.float32 else q_f
                k_f = k.astype(mx.float32) if k.dtype != mx.float32 else k
                k_f = fast_layer_norm(k_f, k_norm_w, k_norm_b)  # type: ignore[arg-type]
                k = k_f.astype(attn_dtype) if attn_dtype != mx.float32 else k_f
        elif rope_sin_cos is not None:
            q, k = apply_2d_rope_with_prefix_skip(q, k, rope_sin_cos[0], rope_sin_cos[1])

    if probe_sink is not None and probe_name is not None:
        q_sel = mx.take(q, probe_query_indices, axis=2) if probe_query_indices is not None else q
        q_probe = q_sel.astype(mx.float32)
        k_probe = k.astype(mx.float32)
        logits = mx.matmul(q_probe, mx.swapaxes(k_probe, -1, -2)) * scale
        probe_sink[probe_name] = mx.softmax(logits, axis=-1)

    attn = _scaled_dot_product_attention(
        q,
        k,
        v,
        scale=scale,
        query_chunk_threshold=VGGT_OMEGA_QUERY_CHUNK_THRESHOLD,
    )
    attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(batch_size, seq_len, embed_dim)
    attn_proj = vggt_omega_linear(
        attn,
        block.proj_weight,
        block.proj_bias,
        output_dtype=residual_dtype,
    )
    ls1 = block.ls1_gamma.astype(residual_dtype) if block.ls1_gamma.dtype != residual_dtype else block.ls1_gamma
    x = x + attn_proj * ls1

    # MLP sub-block: GELU (exact erf) matching PyTorch nn.GELU().
    x_norm2 = fast_layer_norm(x, block.norm2_weight, block.norm2_bias)
    hidden = vggt_omega_linear(
        x_norm2,
        block.fc1_weight,
        block.fc1_bias,
        output_dtype=mlp_hidden_dtype,
    )
    hidden = nn.gelu(hidden)
    mlp_out = vggt_omega_linear(
        hidden,
        block.fc2_weight,
        block.fc2_bias,
        output_dtype=residual_dtype,
    )
    ls2 = block.ls2_gamma.astype(residual_dtype) if block.ls2_gamma.dtype != residual_dtype else block.ls2_gamma
    return x + mlp_out * ls2


def _bilinear_resize_nhwc_pure_mlx(
    x: mx.array,
    out_height: int,
    out_width: int,
    *,
    align_corners: bool = True,
) -> mx.array:
    in_height, in_width = int(x.shape[1]), int(x.shape[2])
    out = x
    if in_height != out_height:
        out = _bilinear_resize_1d(out, out_height, axis=1, align_corners=align_corners)
    if in_width != out_width:
        out = _bilinear_resize_1d(out, out_width, axis=2, align_corners=align_corners)
    return out


def bilinear_resize_nhwc(
    x: mx.array,
    out_height: int,
    out_width: int,
    *,
    align_corners: bool = True,
) -> mx.array:
    """2D bilinear resize on `NHWC` tensors matching PyTorch `F.interpolate`.

    Uses a single-pass fused Metal kernel on GPU and falls back to separable 1D MLX ops
    on CPU or unsupported dtypes.
    """

    if x.ndim != 4:
        raise ValueError(f"bilinear_resize_nhwc expects 4D NHWC tensor, got shape {x.shape}")
    if out_height <= 0 or out_width <= 0:
        raise ValueError(f"target size must be positive, got {(out_height, out_width)}")

    in_height, in_width = int(x.shape[1]), int(x.shape[2])
    if in_height <= 0 or in_width <= 0:
        raise ValueError(f"input spatial size must be positive, got {(in_height, in_width)}")
    if in_height == out_height and in_width == out_width:
        return x

    fused = fused_bilinear_resize_nhwc(x, out_height, out_width, align_corners=align_corners)
    if fused is not None:
        return fused
    return _bilinear_resize_nhwc_pure_mlx(x, out_height, out_width, align_corners=align_corners)


def _bilinear_resize_1d(
    x: mx.array,
    out_size: int,
    *,
    axis: int,
    align_corners: bool,
) -> mx.array:
    in_size = int(x.shape[axis])
    if in_size == out_size:
        return x
    if in_size == 1:
        idx = mx.zeros((out_size,), dtype=mx.int32)
        return mx.take(x, idx, axis=axis)

    if align_corners:
        if out_size == 1:
            coords = mx.zeros((1,), dtype=mx.float32)
        else:
            coords = mx.arange(out_size, dtype=mx.float32) * ((in_size - 1.0) / (out_size - 1.0))
    else:
        scale = float(in_size) / float(out_size)
        coords = (mx.arange(out_size, dtype=mx.float32) + 0.5) * scale - 0.5
        coords = mx.clip(coords, 0.0, float(in_size - 1))

    lo = mx.floor(coords).astype(mx.int32)
    hi = mx.minimum(lo + 1, in_size - 1)
    w_hi = (coords - lo.astype(mx.float32)).astype(x.dtype)
    w_lo = (1.0 - w_hi).astype(x.dtype)

    shape = [1, 1, 1, 1]
    shape[axis] = out_size
    w_lo = w_lo.reshape(tuple(shape))
    w_hi = w_hi.reshape(tuple(shape))
    return mx.take(x, lo, axis=axis) * w_lo + mx.take(x, hi, axis=axis) * w_hi


def pixel_shuffle_nhwc(x: mx.array, upscale_factor: int) -> mx.array:
    """Apply PyTorch-equivalent `PixelShuffle(r)` directly on `NHWC` `(N, H, W, C*r*r)`."""

    if x.ndim != 4:
        raise ValueError(f"pixel_shuffle_nhwc expects 4D NHWC tensor, got shape {x.shape}")
    if upscale_factor <= 0:
        raise ValueError(f"upscale_factor must be positive, got {upscale_factor}")
    if upscale_factor == 1:
        return x

    batch_size, height, width, channels = (int(dim) for dim in x.shape)
    factor_sq = upscale_factor * upscale_factor
    if channels % factor_sq != 0:
        raise ValueError(
            f"channel count ({channels}) must be divisible by upscale_factor^2 ({factor_sq})"
        )
    out_channels = channels // factor_sq
    reshaped = x.reshape(batch_size, height, width, out_channels, upscale_factor, upscale_factor)
    transposed = mx.transpose(reshaped, (0, 1, 4, 2, 5, 3))
    return transposed.reshape(batch_size, height * upscale_factor, width * upscale_factor, out_channels)


def create_uv_grid_np(
    width: int,
    height: int,
    *,
    aspect_ratio: float | None = None,
) -> np.ndarray:
    """Create normalized `(height, width, 2)` UV grid matching upstream `heads/utils.py`."""

    if width <= 0 or height <= 0:
        raise ValueError(f"grid dimensions must be positive, got width={width}, height={height}")
    ar = float(width) / float(height) if aspect_ratio is None else float(aspect_ratio)
    diag = math.sqrt(ar * ar + 1.0)
    span_x = ar / diag
    span_y = 1.0 / diag

    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height

    x_coords = np.linspace(left_x, right_x, num=width, dtype=np.float64)
    y_coords = np.linspace(top_y, bottom_y, num=height, dtype=np.float64)
    uu, vv = np.meshgrid(x_coords, y_coords, indexing="xy")
    return np.stack((uu, vv), axis=-1).astype(np.float32)


def position_grid_to_embed_mx(
    pos_grid_hw2: np.ndarray,
    embed_dim: int,
    *,
    omega_0: float = 100.0,
) -> mx.array:
    """Convert `(H, W, 2)` UV coordinates to `(H, W, embed_dim)` sinusoidal embeddings in `float32`."""

    if pos_grid_hw2.ndim != 3 or pos_grid_hw2.shape[2] != 2:
        raise ValueError(f"pos_grid_hw2 must have shape (H, W, 2), got {pos_grid_hw2.shape}")
    if embed_dim <= 0 or embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be a positive multiple of 4, got {embed_dim}")

    height, width, _ = pos_grid_hw2.shape
    half_dim = embed_dim // 2
    quarter_dim = half_dim // 2
    omega = np.arange(quarter_dim, dtype=np.float64) / float(quarter_dim)
    omega = 1.0 / (float(omega_0) ** omega)

    flat = pos_grid_hw2.reshape(-1, 2).astype(np.float64)
    out_x = np.outer(flat[:, 0], omega)
    out_y = np.outer(flat[:, 1], omega)
    emb = np.concatenate(
        (np.sin(out_x), np.cos(out_x), np.sin(out_y), np.cos(out_y)),
        axis=1,
    ).astype(np.float32)
    return mx.array(emb.reshape(height, width, embed_dim))


def apply_dense_pos_embed_nhwc(
    x_nhwc: mx.array,
    *,
    image_width: int,
    image_height: int,
    ratio: float = 0.1,
) -> mx.array:
    """Apply upstream `DenseHead._apply_pos_embed` directly on `NHWC` feature maps."""

    if x_nhwc.ndim != 4:
        raise ValueError(f"expected 4D NHWC tensor, got shape {x_nhwc.shape}")
    feat_h, feat_w, channels = int(x_nhwc.shape[1]), int(x_nhwc.shape[2]), int(x_nhwc.shape[3])
    uv_grid = create_uv_grid_np(feat_w, feat_h, aspect_ratio=float(image_width) / float(image_height))
    pos_embed = position_grid_to_embed_mx(uv_grid, channels) * float(ratio)
    if pos_embed.dtype != x_nhwc.dtype:
        pos_embed = pos_embed.astype(x_nhwc.dtype)
    return x_nhwc + pos_embed[None, :, :, :]


__all__ = [
    "VGGT_OMEGA_LAYER_NORM_EPS",
    "VGGT_OMEGA_QUERY_CHUNK_SIZE",
    "VGGT_OMEGA_QUERY_CHUNK_THRESHOLD",
    "VggtOmegaAttentionBlockWeights",
    "apply_2d_rope_with_prefix_skip",
    "apply_dense_pos_embed_nhwc",
    "bilinear_resize_nhwc",
    "build_2d_rope_sin_cos",
    "create_uv_grid_np",
    "fast_layer_norm",
    "fold_qkv_bias",
    "pixel_shuffle_nhwc",
    "position_grid_to_embed_mx",
    "run_attention_block",
]
