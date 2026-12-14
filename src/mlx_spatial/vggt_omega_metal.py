"""Compile-once custom Metal fused kernels for VGGT-Omega on Apple Silicon."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

VGGT_OMEGA_METAL_QKV_HEAD_DIM = 64

_QKV_PREP_D64_SOURCE = """
uint lane = thread_index_in_simdgroup;
uint vec_idx = thread_position_in_grid.y;
uint B = uint(batch_size);
uint H = uint(num_heads);
uint L = uint(seq_len);
uint total_vecs = B * H * L;
if (vec_idx >= total_vecs) {
    return;
}

uint l_idx = vec_idx % L;
uint tmp = vec_idx / L;
uint h_idx = tmp % H;
uint b_idx = tmp / H;

size_t bl_offset = (size_t(b_idx) * size_t(L) + size_t(l_idx)) * 3ul * size_t(H);
size_t q_base = (bl_offset + size_t(h_idx)) * 64ul;
size_t k_base = (bl_offset + size_t(H) + size_t(h_idx)) * 64ul;
size_t out_base = size_t(vec_idx) * 64ul;

// Bit-exact fast path for unrotated prefix tokens when QK-Norm is disabled (patch_embed).
if (!HAS_QKNORM && HAS_ROPE) {
    uint pref = uint(prefix_tokens);
    if (l_idx < pref) {
        q_out[out_base + lane] = static_cast<OutT>(qkv[q_base + lane]);
        q_out[out_base + lane + 32u] = static_cast<OutT>(qkv[q_base + lane + 32u]);
        k_out[out_base + lane] = static_cast<OutT>(qkv[k_base + lane]);
        k_out[out_base + lane + 32u] = static_cast<OutT>(qkv[k_base + lane + 32u]);
        return;
    }
}

float q0 = static_cast<float>(qkv[q_base + lane]);
float q1 = static_cast<float>(qkv[q_base + lane + 32u]);
float k0 = static_cast<float>(qkv[k_base + lane]);
float k1 = static_cast<float>(qkv[k_base + lane + 32u]);

if (HAS_QKNORM) {
    float q_mean = simd_sum(q0 + q1) * (1.0f / 64.0f);
    float qd0 = q0 - q_mean;
    float qd1 = q1 - q_mean;
    float q_var = simd_sum(qd0 * qd0 + qd1 * qd1) * (1.0f / 64.0f);
    float q_inv = metal::rsqrt(q_var + eps);
    q0 = (qd0 * q_inv) * static_cast<float>(q_weight[lane]) + static_cast<float>(q_bias[lane]);
    q1 = (qd1 * q_inv) * static_cast<float>(q_weight[lane + 32u]) + static_cast<float>(q_bias[lane + 32u]);

    float k_mean = simd_sum(k0 + k1) * (1.0f / 64.0f);
    float kd0 = k0 - k_mean;
    float kd1 = k1 - k_mean;
    float k_var = simd_sum(kd0 * kd0 + kd1 * kd1) * (1.0f / 64.0f);
    float k_inv = metal::rsqrt(k_var + eps);
    k0 = (kd0 * k_inv) * static_cast<float>(k_weight[lane]) + static_cast<float>(k_bias[lane]);
    k1 = (kd1 * k_inv) * static_cast<float>(k_weight[lane + 32u]) + static_cast<float>(k_bias[lane + 32u]);
}

if (HAS_ROPE) {
    uint pref = uint(prefix_tokens);
    if (l_idx >= pref) {
        size_t r_base = size_t(l_idx - pref) * 64ul;
        float s0 = static_cast<float>(rope_sin[r_base + lane]);
        float s1 = static_cast<float>(rope_sin[r_base + lane + 32u]);
        float c0 = static_cast<float>(rope_cos[r_base + lane]);
        float c1 = static_cast<float>(rope_cos[r_base + lane + 32u]);

        float qr0 = q0 * c0 - q1 * s0;
        float qr1 = q1 * c1 + q0 * s1;
        q0 = qr0;
        q1 = qr1;

        float kr0 = k0 * c0 - k1 * s0;
        float kr1 = k1 * c1 + k0 * s1;
        k0 = kr0;
        k1 = kr1;
    }
}

q_out[out_base + lane] = static_cast<OutT>(q0);
q_out[out_base + lane + 32u] = static_cast<OutT>(q1);
k_out[out_base + lane] = static_cast<OutT>(k0);
k_out[out_base + lane + 32u] = static_cast<OutT>(k1);
"""

_BILINEAR_NHWC_VEC4_F32_SOURCE = """
uint c4 = thread_position_in_grid.x;
uint pix = thread_position_in_grid.y;
uint C4 = uint(channels) >> 2;
uint H_out = uint(out_h);
uint W_out = uint(out_w);
uint total_pix = uint(batch_size) * H_out * W_out;
if (c4 >= C4 || pix >= total_pix) {
    return;
}

uint ow = pix % W_out;
uint tmp = pix / W_out;
uint oh = tmp % H_out;
uint n = tmp / H_out;

uint H_in = uint(in_h);
uint W_in = uint(in_w);

float coord_h;
if (H_in == 1u) {
    coord_h = 0.0f;
} else if (ALIGN_CORNERS) {
    coord_h = (H_out == 1u) ? 0.0f : float(oh) * scale_h;
} else {
    coord_h = metal::clamp((float(oh) + 0.5f) * scale_h - 0.5f, 0.0f, float(H_in - 1u));
}

float coord_w;
if (W_in == 1u) {
    coord_w = 0.0f;
} else if (ALIGN_CORNERS) {
    coord_w = (W_out == 1u) ? 0.0f : float(ow) * scale_w;
} else {
    coord_w = metal::clamp((float(ow) + 0.5f) * scale_w - 0.5f, 0.0f, float(W_in - 1u));
}

float fh = metal::floor(coord_h);
float fw = metal::floor(coord_w);
uint ih0 = uint(int(fh));
uint iw0 = uint(int(fw));
uint ih1 = metal::min(ih0 + 1u, H_in - 1u);
uint iw1 = metal::min(iw0 + 1u, W_in - 1u);

float wh1 = coord_h - fh;
float wh0 = 1.0f - wh1;
float ww1 = coord_w - fw;
float ww0 = 1.0f - ww1;

size_t row0 = (size_t(n) * size_t(H_in) + size_t(ih0)) * size_t(W_in);
size_t row1 = (size_t(n) * size_t(H_in) + size_t(ih1)) * size_t(W_in);
size_t i00 = ((row0 + size_t(iw0)) * size_t(C4) + size_t(c4)) << 2;
size_t i01 = ((row0 + size_t(iw1)) * size_t(C4) + size_t(c4)) << 2;
size_t i10 = ((row1 + size_t(iw0)) * size_t(C4) + size_t(c4)) << 2;
size_t i11 = ((row1 + size_t(iw1)) * size_t(C4) + size_t(c4)) << 2;

// Scalar-indexed float4 loads stay compatible with both constant and device address spaces.
float4 v00 = float4(x[i00], x[i00 + 1ul], x[i00 + 2ul], x[i00 + 3ul]);
float4 v01 = float4(x[i01], x[i01 + 1ul], x[i01 + 2ul], x[i01 + 3ul]);
float4 v10 = float4(x[i10], x[i10 + 1ul], x[i10 + 2ul], x[i10 + 3ul]);
float4 v11 = float4(x[i11], x[i11 + 1ul], x[i11 + 2ul], x[i11 + 3ul]);

float4 res = (v00 * wh0 + v10 * wh1) * ww0 + (v01 * wh0 + v11 * wh1) * ww1;
size_t o_idx = (size_t(pix) * size_t(C4) + size_t(c4)) << 2;
out[o_idx] = res.x;
out[o_idx + 1ul] = res.y;
out[o_idx + 2ul] = res.z;
out[o_idx + 3ul] = res.w;
"""

_BILINEAR_NHWC_SCALAR_SOURCE = """
uint c = thread_position_in_grid.x;
uint pix = thread_position_in_grid.y;
uint C = uint(channels);
uint H_out = uint(out_h);
uint W_out = uint(out_w);
uint total_pix = uint(batch_size) * H_out * W_out;
if (c >= C || pix >= total_pix) {
    return;
}

uint ow = pix % W_out;
uint tmp = pix / W_out;
uint oh = tmp % H_out;
uint n = tmp / H_out;

uint H_in = uint(in_h);
uint W_in = uint(in_w);

float coord_h;
if (H_in == 1u) {
    coord_h = 0.0f;
} else if (ALIGN_CORNERS) {
    coord_h = (H_out == 1u) ? 0.0f : float(oh) * scale_h;
} else {
    coord_h = metal::clamp((float(oh) + 0.5f) * scale_h - 0.5f, 0.0f, float(H_in - 1u));
}

float coord_w;
if (W_in == 1u) {
    coord_w = 0.0f;
} else if (ALIGN_CORNERS) {
    coord_w = (W_out == 1u) ? 0.0f : float(ow) * scale_w;
} else {
    coord_w = metal::clamp((float(ow) + 0.5f) * scale_w - 0.5f, 0.0f, float(W_in - 1u));
}

float fh = metal::floor(coord_h);
float fw = metal::floor(coord_w);
uint ih0 = uint(int(fh));
uint iw0 = uint(int(fw));
uint ih1 = metal::min(ih0 + 1u, H_in - 1u);
uint iw1 = metal::min(iw0 + 1u, W_in - 1u);

float wh1 = static_cast<float>(static_cast<T>(coord_h - fh));
float wh0 = static_cast<float>(static_cast<T>(1.0f - wh1));
float ww1 = static_cast<float>(static_cast<T>(coord_w - fw));
float ww0 = static_cast<float>(static_cast<T>(1.0f - ww1));

size_t row0 = (size_t(n) * size_t(H_in) + size_t(ih0)) * size_t(W_in);
size_t row1 = (size_t(n) * size_t(H_in) + size_t(ih1)) * size_t(W_in);
size_t i00 = (row0 + size_t(iw0)) * size_t(C) + size_t(c);
size_t i01 = (row0 + size_t(iw1)) * size_t(C) + size_t(c);
size_t i10 = (row1 + size_t(iw0)) * size_t(C) + size_t(c);
size_t i11 = (row1 + size_t(iw1)) * size_t(C) + size_t(c);

float v00 = static_cast<float>(x[i00]);
float v01 = static_cast<float>(x[i01]);
float v10 = static_cast<float>(x[i10]);
float v11 = static_cast<float>(x[i11]);

float res = (v00 * wh0 + v10 * wh1) * ww0 + (v01 * wh0 + v11 * wh1) * ww1;
size_t o_idx = size_t(pix) * size_t(C) + size_t(c);
out[o_idx] = static_cast<T>(res);
"""

_SUPPORTED_METAL_DTYPES = (mx.float32, mx.bfloat16, mx.float16)
_MAX_METAL_GRID_DIM = 2_147_483_647  # Signed 32-bit int ceiling for MLX nanobind grid & MSL uint arithmetic.


def metal_kernels_available() -> bool:
    """Return True when the active MLX default device is Metal GPU."""

    return mx.default_device().type == mx.gpu


@lru_cache(maxsize=1)
def _dummy_f32_scalar() -> mx.array:
    arr = mx.zeros((1,), dtype=mx.float32)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=1)
def _qkv_prep_d64_kernel():
    return mx.fast.metal_kernel(
        name="mlx_spatial_vggt_omega_qkv_prep_d64",
        input_names=[
            "qkv",
            "q_weight",
            "q_bias",
            "k_weight",
            "k_bias",
            "rope_sin",
            "rope_cos",
            "batch_size",
            "num_heads",
            "seq_len",
            "prefix_tokens",
            "eps",
        ],
        output_names=["q_out", "k_out"],
        source=_QKV_PREP_D64_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _bilinear_nhwc_vec4_f32_kernel():
    return mx.fast.metal_kernel(
        name="mlx_spatial_vggt_omega_bilinear_nhwc_vec4_f32",
        input_names=[
            "x",
            "batch_size",
            "in_h",
            "in_w",
            "out_h",
            "out_w",
            "channels",
            "scale_h",
            "scale_w",
        ],
        output_names=["out"],
        source=_BILINEAR_NHWC_VEC4_F32_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _bilinear_nhwc_scalar_kernel():
    return mx.fast.metal_kernel(
        name="mlx_spatial_vggt_omega_bilinear_nhwc_scalar",
        input_names=[
            "x",
            "batch_size",
            "in_h",
            "in_w",
            "out_h",
            "out_w",
            "channels",
            "scale_h",
            "scale_w",
        ],
        output_names=["out"],
        source=_BILINEAR_NHWC_SCALAR_SOURCE,
        ensure_row_contiguous=True,
    )


def fused_qkv_prep_d64(
    qkv: mx.array,
    *,
    out_dtype: mx.Dtype,
    q_norm_weight: mx.array | None = None,
    q_norm_bias: mx.array | None = None,
    k_norm_weight: mx.array | None = None,
    k_norm_bias: mx.array | None = None,
    rope_sin_cos: tuple[mx.array, mx.array] | None = None,
    eps: float = 1e-5,
) -> tuple[mx.array, mx.array] | None:
    """Fuse Q/K gather, fp32 `simd_sum` QK-LayerNorm, and prefix-skipping 2D RoPE for `head_dim=64`.

    Reads row-contiguous `qkv` of shape `(B, L, 3, H, 64)` directly and writes row-contiguous
    `(q_out, k_out)` of shape `(B, H, L, 64)` in `out_dtype`. Returns `None` if the Metal path
    is not applicable (non-GPU device, unsupported dtype, or `head_dim != 64`).
    """

    if not metal_kernels_available():
        return None
    if qkv.ndim != 5 or int(qkv.shape[2]) != 3 or int(qkv.shape[4]) != VGGT_OMEGA_METAL_QKV_HEAD_DIM:
        return None
    if qkv.dtype not in _SUPPORTED_METAL_DTYPES or out_dtype not in _SUPPORTED_METAL_DTYPES:
        return None

    batch_size, seq_len, _, num_heads, _ = (int(dim) for dim in qkv.shape)
    total_vecs = batch_size * num_heads * seq_len

    qk_params = (q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias)
    has_qknorm = any(param is not None for param in qk_params)
    if has_qknorm:
        if any(param is None for param in qk_params):
            raise ValueError(
                "fused_qkv_prep_d64 requires q_norm_weight, q_norm_bias, k_norm_weight, and k_norm_bias"
            )
        for param in qk_params:
            assert param is not None
            if param.ndim != 1 or int(param.shape[0]) != VGGT_OMEGA_METAL_QKV_HEAD_DIM:
                raise ValueError(
                    f"QK-norm parameter must have shape ({VGGT_OMEGA_METAL_QKV_HEAD_DIM},), got {param.shape}"
                )
            if param.dtype not in _SUPPORTED_METAL_DTYPES:
                return None
        q_w, q_b, k_w, k_b = qk_params  # type: ignore[misc]
    else:
        dummy = _dummy_f32_scalar()
        q_w = q_b = k_w = k_b = dummy

    has_rope = rope_sin_cos is not None
    if has_rope:
        rope_sin, rope_cos = rope_sin_cos
        if (
            rope_sin.ndim != 2
            or rope_cos.shape != rope_sin.shape
            or int(rope_sin.shape[1]) != VGGT_OMEGA_METAL_QKV_HEAD_DIM
        ):
            raise ValueError(
                f"rope_sin/rope_cos must share shape (P, {VGGT_OMEGA_METAL_QKV_HEAD_DIM}), "
                f"got {rope_sin.shape} and {rope_cos.shape}"
            )
        if rope_sin.dtype not in _SUPPORTED_METAL_DTYPES or rope_cos.dtype not in _SUPPORTED_METAL_DTYPES:
            return None
        patch_len = int(rope_sin.shape[0])
        prefix_tokens = seq_len - patch_len
        if prefix_tokens < 0:
            raise ValueError(
                f"sequence length ({seq_len}) is smaller than RoPE patch token count ({patch_len})"
            )
    else:
        dummy = _dummy_f32_scalar()
        rope_sin = rope_cos = dummy
        prefix_tokens = 0

    if total_vecs == 0:
        empty = mx.zeros((batch_size, num_heads, seq_len, VGGT_OMEGA_METAL_QKV_HEAD_DIM), dtype=out_dtype)
        return empty, empty
    if total_vecs > _MAX_METAL_GRID_DIM:
        return None

    tg_y = max(1, min(8, total_vecs))
    kernel = _qkv_prep_d64_kernel()
    q_out, k_out = kernel(
        inputs=[
            qkv,
            q_w,
            q_b,
            k_w,
            k_b,
            rope_sin,
            rope_cos,
            mx.array(batch_size, dtype=mx.uint32),
            mx.array(num_heads, dtype=mx.uint32),
            mx.array(seq_len, dtype=mx.uint32),
            mx.array(prefix_tokens, dtype=mx.uint32),
            mx.array(float(eps), dtype=mx.float32),
        ],
        template=[
            ("OutT", out_dtype),
            ("HAS_QKNORM", has_qknorm),
            ("HAS_ROPE", has_rope),
        ],
        grid=(32, total_vecs, 1),
        threadgroup=(32, tg_y, 1),
        output_shapes=[
            (batch_size, num_heads, seq_len, VGGT_OMEGA_METAL_QKV_HEAD_DIM),
            (batch_size, num_heads, seq_len, VGGT_OMEGA_METAL_QKV_HEAD_DIM),
        ],
        output_dtypes=[out_dtype, out_dtype],
    )
    return q_out, k_out


def fused_bilinear_resize_nhwc(
    x: mx.array,
    out_height: int,
    out_width: int,
    *,
    align_corners: bool = True,
) -> mx.array | None:
    """Single-pass NHWC 2D bilinear resize on Metal GPU (vec4 f32 fast path + generic scalar path).

    Returns `None` if the active MLX device is not Metal GPU or the dtype is unsupported.
    """

    if not metal_kernels_available():
        return None
    if x.ndim != 4 or x.dtype not in _SUPPORTED_METAL_DTYPES:
        return None
    if out_height <= 0 or out_width <= 0:
        raise ValueError(f"target size must be positive, got {(out_height, out_width)}")

    batch_size, in_height, in_width, channels = (int(dim) for dim in x.shape)
    if in_height == out_height and in_width == out_width:
        return x
    if batch_size == 0 or channels == 0:
        return mx.zeros((batch_size, out_height, out_width, channels), dtype=x.dtype)
    if in_height <= 0 or in_width <= 0:
        raise ValueError(f"input spatial size must be positive, got {(in_height, in_width)}")

    if align_corners:
        scale_h = (in_height - 1.0) / (out_height - 1.0) if out_height > 1 else 0.0
        scale_w = (in_width - 1.0) / (out_width - 1.0) if out_width > 1 else 0.0
    else:
        scale_h = float(in_height) / float(out_height)
        scale_w = float(in_width) / float(out_width)

    total_pix = batch_size * out_height * out_width
    if total_pix > _MAX_METAL_GRID_DIM or channels > _MAX_METAL_GRID_DIM:
        return None
    common_inputs = [
        x,
        mx.array(batch_size, dtype=mx.uint32),
        mx.array(in_height, dtype=mx.uint32),
        mx.array(in_width, dtype=mx.uint32),
        mx.array(out_height, dtype=mx.uint32),
        mx.array(out_width, dtype=mx.uint32),
        mx.array(channels, dtype=mx.uint32),
        mx.array(scale_h, dtype=mx.float32),
        mx.array(scale_w, dtype=mx.float32),
    ]

    if x.dtype == mx.float32 and (channels % 4 == 0):
        c4 = channels // 4
        tg_x = min(64, 1 << (c4 - 1).bit_length())
        tg_y = max(1, min(total_pix, 256 // tg_x))
        kernel = _bilinear_nhwc_vec4_f32_kernel()
        (out,) = kernel(
            inputs=common_inputs,
            template=[("ALIGN_CORNERS", bool(align_corners))],
            grid=(c4, total_pix, 1),
            threadgroup=(tg_x, tg_y, 1),
            output_shapes=[(batch_size, out_height, out_width, channels)],
            output_dtypes=[mx.float32],
        )
        return out

    tg_x = min(64, 1 << (channels - 1).bit_length())
    tg_y = max(1, min(total_pix, 256 // tg_x))
    kernel = _bilinear_nhwc_scalar_kernel()
    (out,) = kernel(
        inputs=common_inputs,
        template=[("T", x.dtype), ("ALIGN_CORNERS", bool(align_corners))],
        grid=(channels, total_pix, 1),
        threadgroup=(tg_x, tg_y, 1),
        output_shapes=[(batch_size, out_height, out_width, channels)],
        output_dtypes=[x.dtype],
    )
    return out


__all__ = [
    "VGGT_OMEGA_METAL_QKV_HEAD_DIM",
    "fused_bilinear_resize_nhwc",
    "fused_qkv_prep_d64",
    "metal_kernels_available",
]
