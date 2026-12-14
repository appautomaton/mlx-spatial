"""In-RAM runtime mixed-precision and M5 Max INT8 NAX linear quantization for VGGT-Omega."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

VGGT_OMEGA_PRECISIONS = (
    "fp32",
    "bf16",
    "int8-backbone",
    "int8-trunk",
)
VGGT_OMEGA_VALID_GROUP_SIZES = (64, 128)


@dataclass(frozen=True)
class VggtOmegaPrecisionSpec:
    """Resolved runtime dtype, per-layer mixed-precision overrides, and INT8 policy."""

    name: str
    compute_dtype: mx.Dtype
    camera_trunk_dtype: mx.Dtype
    residual_dtype: mx.Dtype
    cache_dtype: mx.Dtype
    quantize_aggregator: bool
    quantize_camera_trunk: bool
    quant_scale_dtype: mx.Dtype | None
    group_size: int
    bits: int = 8
    exempt_prefixes: tuple[str, ...] = ()
    fp32_prefixes: tuple[str, ...] = ()

    @property
    def uses_int8(self) -> bool:
        return self.quantize_aggregator or self.quantize_camera_trunk

    def should_keep_fp32_key(self, key: str) -> bool:
        if any(key.startswith(prefix) for prefix in self.fp32_prefixes):
            return True
        if key.endswith(".bias"):
            weight_key = f"{key[:-5]}.weight"
            return any(weight_key.startswith(prefix) for prefix in self.fp32_prefixes)
        return False

    def should_quantize_key(self, key: str) -> bool:
        if not key.endswith(".weight"):
            return False
        if self.should_keep_fp32_key(key):
            return False
        if any(key.startswith(prefix) for prefix in self.exempt_prefixes):
            return False
        if self.quantize_aggregator and (
            key.startswith("aggregator.patch_embed.blocks.")
            or key.startswith("aggregator.frame_blocks.")
            or key.startswith("aggregator.inter_frame_blocks.")
        ):
            return (
                key.endswith(".attn.qkv.weight")
                or key.endswith(".attn.proj.weight")
                or key.endswith(".mlp.fc1.weight")
                or key.endswith(".mlp.fc2.weight")
            )
        if self.quantize_camera_trunk and key.startswith("camera_head.trunk."):
            return (
                key.endswith(".attn.qkv.weight")
                or key.endswith(".attn.proj.weight")
                or key.endswith(".mlp.fc1.weight")
                or key.endswith(".mlp.fc2.weight")
            )
        return False

    def linear_weight_dtype(self, key: str, *, default_dtype: mx.Dtype) -> mx.Dtype:
        if self.should_keep_fp32_key(key):
            return mx.float32
        return default_dtype


@dataclass(frozen=True)
class VggtOmegaQuantizedMatrix:
    """Packed affine INT8 weight matrix aligned with MLX `quantized_matmul` / M5 Max NAX."""

    weight: mx.array
    scales: mx.array
    biases: mx.array
    group_size: int
    bits: int
    mode: str
    compute_dtype: mx.Dtype
    out_features: int
    in_features: int

    def arrays(self) -> tuple[mx.array, mx.array, mx.array]:
        return (self.weight, self.scales, self.biases)


LinearWeight = mx.array | VggtOmegaQuantizedMatrix


def resolve_vggt_omega_precision(
    precision: str = "bf16",
    *,
    group_size: int = 64,
    exempt_prefixes: Sequence[str] = (),
    fp32_prefixes: Sequence[str] = (),
) -> VggtOmegaPrecisionSpec:
    """Resolve a precision mode string into concrete compute and mixed-precision settings."""

    if precision not in VGGT_OMEGA_PRECISIONS:
        raise ValueError(f"precision must be one of {VGGT_OMEGA_PRECISIONS}, got {precision!r}")
    if group_size not in VGGT_OMEGA_VALID_GROUP_SIZES:
        raise ValueError(
            f"group_size must be one of {VGGT_OMEGA_VALID_GROUP_SIZES}, got {group_size}"
        )

    exempt = tuple(str(prefix) for prefix in exempt_prefixes if str(prefix))
    fp32_only = tuple(str(prefix) for prefix in fp32_prefixes if str(prefix))

    if precision == "fp32":
        return VggtOmegaPrecisionSpec(
            name=precision,
            compute_dtype=mx.float32,
            camera_trunk_dtype=mx.float32,
            residual_dtype=mx.float32,
            cache_dtype=mx.float32,
            quantize_aggregator=False,
            quantize_camera_trunk=False,
            quant_scale_dtype=None,
            group_size=group_size,
            exempt_prefixes=exempt,
            fp32_prefixes=fp32_only,
        )
    if precision == "bf16":
        return VggtOmegaPrecisionSpec(
            name=precision,
            compute_dtype=mx.bfloat16,
            camera_trunk_dtype=mx.bfloat16,
            residual_dtype=mx.float32,
            cache_dtype=mx.bfloat16,
            quantize_aggregator=False,
            quantize_camera_trunk=False,
            quant_scale_dtype=None,
            group_size=group_size,
            exempt_prefixes=exempt,
            fp32_prefixes=fp32_only,
        )
    if precision == "int8-backbone":
        return VggtOmegaPrecisionSpec(
            name=precision,
            compute_dtype=mx.bfloat16,
            camera_trunk_dtype=mx.bfloat16,
            residual_dtype=mx.float32,
            cache_dtype=mx.bfloat16,
            quantize_aggregator=True,
            quantize_camera_trunk=False,
            quant_scale_dtype=mx.bfloat16,
            group_size=group_size,
            exempt_prefixes=exempt,
            fp32_prefixes=fp32_only,
        )
    return VggtOmegaPrecisionSpec(
        name=precision,
        compute_dtype=mx.bfloat16,
        camera_trunk_dtype=mx.bfloat16,
        residual_dtype=mx.float32,
        cache_dtype=mx.bfloat16,
        quantize_aggregator=True,
        quantize_camera_trunk=True,
        quant_scale_dtype=mx.bfloat16,
        group_size=group_size,
        exempt_prefixes=exempt,
        fp32_prefixes=fp32_only,
    )


def quantize_linear_weight(
    weight: np.ndarray | mx.array,
    *,
    scale_dtype: mx.Dtype = mx.bfloat16,
    group_size: int = 64,
    bits: int = 8,
) -> VggtOmegaQuantizedMatrix:
    """Quantize a 2D `(out_features, in_features)` weight in RAM with 16-bit NAX scales.

    Always casts to `scale_dtype` (`mx.bfloat16` or `mx.float16`) before calling
    `mx.quantize` so `scales` and `biases` stay 16-bit and satisfy M5 Max INT8 NAX
    dispatch preconditions without silent `float32` promotion.
    """

    if scale_dtype not in (mx.bfloat16, mx.float16):
        raise ValueError(
            f"INT8 quantization requires 16-bit scales (bfloat16 or float16), got {scale_dtype}"
        )
    if bits != 8:
        raise ValueError(f"VGGT-Omega INT8 quantization expects bits=8, got {bits}")
    if group_size not in VGGT_OMEGA_VALID_GROUP_SIZES:
        raise ValueError(
            f"group_size must be one of {VGGT_OMEGA_VALID_GROUP_SIZES}, got {group_size}"
        )

    w_arr = weight if isinstance(weight, mx.array) else mx.array(weight)
    if w_arr.ndim != 2:
        raise ValueError(f"linear weight must be 2D, got shape {w_arr.shape}")
    out_features, in_features = int(w_arr.shape[0]), int(w_arr.shape[1])
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size})"
        )

    w_16 = w_arr.astype(scale_dtype) if w_arr.dtype != scale_dtype else w_arr
    packed, scales, biases = mx.quantize(w_16, group_size=group_size, bits=bits, mode="affine")
    return VggtOmegaQuantizedMatrix(
        weight=packed,
        scales=scales,
        biases=biases,
        group_size=group_size,
        bits=bits,
        mode="affine",
        compute_dtype=scale_dtype,
        out_features=out_features,
        in_features=in_features,
    )


def vggt_omega_linear(
    x: mx.array,
    weight: LinearWeight,
    bias: mx.array | None = None,
    *,
    output_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Apply a dense or INT8 affine-quantized linear projection."""

    if isinstance(weight, VggtOmegaQuantizedMatrix):
        x_in = x.astype(weight.compute_dtype) if x.dtype != weight.compute_dtype else x
        y = mx.quantized_matmul(
            x_in,
            weight.weight,
            scales=weight.scales,
            biases=weight.biases,
            transpose=True,
            group_size=weight.group_size,
            bits=weight.bits,
            mode=weight.mode,
        )
    else:
        x_in = x.astype(weight.dtype) if x.dtype != weight.dtype else x
        y = mx.matmul(x_in, weight.T)

    if bias is not None:
        if output_dtype == mx.float32 and bias.dtype == mx.float32:
            if y.dtype != mx.float32:
                y = y.astype(mx.float32)
            y = y + bias
        else:
            b_in = bias.astype(y.dtype) if bias.dtype != y.dtype else bias
            y = y + b_in
    if output_dtype is not None and y.dtype != output_dtype:
        y = y.astype(output_dtype)
    return y


__all__ = [
    "LinearWeight",
    "VGGT_OMEGA_PRECISIONS",
    "VGGT_OMEGA_VALID_GROUP_SIZES",
    "VggtOmegaPrecisionSpec",
    "VggtOmegaQuantizedMatrix",
    "quantize_linear_weight",
    "resolve_vggt_omega_precision",
    "vggt_omega_linear",
]
