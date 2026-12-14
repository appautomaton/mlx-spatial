"""Parity and fallback tests for VGGT-Omega custom Metal fused kernels."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_spatial.vggt_omega_layers import (
    VGGT_OMEGA_LAYER_NORM_EPS,
    VggtOmegaAttentionBlockWeights,
    _bilinear_resize_nhwc_pure_mlx,
    apply_2d_rope_with_prefix_skip,
    bilinear_resize_nhwc,
    build_2d_rope_sin_cos,
    fast_layer_norm,
    run_attention_block,
)
from mlx_spatial.vggt_omega_metal import (
    _qkv_prep_d64_kernel,
    fused_bilinear_resize_nhwc,
    fused_qkv_prep_d64,
    metal_kernels_available,
)


def _pure_mlx_qkv_prep_reference(
    qkv: mx.array,
    *,
    out_dtype: mx.Dtype,
    q_norm_weight: mx.array | None,
    q_norm_bias: mx.array | None,
    k_norm_weight: mx.array | None,
    k_norm_bias: mx.array | None,
    rope_sin_cos: tuple[mx.array, mx.array] | None,
) -> tuple[mx.array, mx.array]:
    q = mx.transpose(qkv[:, :, 0, :, :], (0, 2, 1, 3))
    k = mx.transpose(qkv[:, :, 1, :, :], (0, 2, 1, 3))
    if q_norm_weight is not None:
        assert q_norm_bias is not None and k_norm_weight is not None and k_norm_bias is not None
        q_f = fast_layer_norm(q.astype(mx.float32), q_norm_weight, q_norm_bias, eps=VGGT_OMEGA_LAYER_NORM_EPS)
        k_f = fast_layer_norm(k.astype(mx.float32), k_norm_weight, k_norm_bias, eps=VGGT_OMEGA_LAYER_NORM_EPS)
        if rope_sin_cos is not None:
            q_f, k_f = apply_2d_rope_with_prefix_skip(q_f, k_f, rope_sin_cos[0], rope_sin_cos[1])
        return q_f.astype(out_dtype), k_f.astype(out_dtype)
    if rope_sin_cos is not None:
        q_r, k_r = apply_2d_rope_with_prefix_skip(q, k, rope_sin_cos[0], rope_sin_cos[1])
        return q_r.astype(out_dtype), k_r.astype(out_dtype)
    return q.astype(out_dtype), k.astype(out_dtype)


@pytest.mark.parametrize("has_qknorm", [False, True])
@pytest.mark.parametrize("has_rope,prefix_tokens", [(False, 0), (True, 0), (True, 5), (True, 17)])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_qkv_prep_d64_metal_vs_pure_mlx_parity(
    has_qknorm: bool,
    has_rope: bool,
    prefix_tokens: int,
    dtype: mx.Dtype,
) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    rng = np.random.default_rng(123 + int(has_qknorm) * 10 + prefix_tokens)
    batch_size, num_heads, head_dim = 2, 4, 64
    patch_h, patch_w = 4, 5
    patch_len = patch_h * patch_w
    seq_len = prefix_tokens + patch_len

    with mx.stream(mx.gpu):
        qkv_np = rng.standard_normal((batch_size, seq_len, 3, num_heads, head_dim)).astype(np.float32)
        qkv = mx.array(qkv_np).astype(dtype)

        if has_qknorm:
            q_w = mx.array(rng.uniform(0.5, 1.5, size=(head_dim,)).astype(np.float32))
            q_b = mx.array(rng.uniform(-0.3, 0.3, size=(head_dim,)).astype(np.float32))
            k_w = mx.array(rng.uniform(0.5, 1.5, size=(head_dim,)).astype(np.float32))
            k_b = mx.array(rng.uniform(-0.3, 0.3, size=(head_dim,)).astype(np.float32))
        else:
            q_w = q_b = k_w = k_b = None

        rope = None
        if has_rope:
            periods = mx.array(np.geomspace(1.0, 100.0, num=head_dim // 4).astype(np.float32))
            rope = build_2d_rope_sin_cos(patch_h, patch_w, periods)

        fused = fused_qkv_prep_d64(
            qkv,
            out_dtype=dtype,
            q_norm_weight=q_w,
            q_norm_bias=q_b,
            k_norm_weight=k_w,
            k_norm_bias=k_b,
            rope_sin_cos=rope,
            eps=VGGT_OMEGA_LAYER_NORM_EPS,
        )
        assert fused is not None
        q_metal, k_metal = fused
        q_ref, k_ref = _pure_mlx_qkv_prep_reference(
            qkv,
            out_dtype=dtype,
            q_norm_weight=q_w,
            q_norm_bias=q_b,
            k_norm_weight=k_w,
            k_norm_bias=k_b,
            rope_sin_cos=rope,
        )
        mx.eval(q_metal, k_metal, q_ref, k_ref)

    tol = 2e-6 if dtype == mx.float32 else (0.03125 if dtype == mx.bfloat16 else 2e-3)
    np.testing.assert_allclose(
        np.asarray(q_metal.astype(mx.float32)),
        np.asarray(q_ref.astype(mx.float32)),
        atol=tol,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(k_metal.astype(mx.float32)),
        np.asarray(k_ref.astype(mx.float32)),
        atol=tol,
        rtol=0.0,
    )

    # Bit-exact prefix preservation when QK-Norm is disabled and RoPE is enabled (patch_embed).
    if not has_qknorm and has_rope and prefix_tokens > 0:
        np.testing.assert_array_equal(
            np.asarray(q_metal[:, :, :prefix_tokens, :].astype(mx.float32)),
            np.asarray(q_ref[:, :, :prefix_tokens, :].astype(mx.float32)),
        )
        np.testing.assert_array_equal(
            np.asarray(k_metal[:, :, :prefix_tokens, :].astype(mx.float32)),
            np.asarray(k_ref[:, :, :prefix_tokens, :].astype(mx.float32)),
        )


def test_qkv_prep_d64_non_contiguous_dynamic_shapes_and_fallbacks(monkeypatch) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    import mlx_spatial.vggt_omega_metal as vggt_metal

    rng = np.random.default_rng(77)

    with mx.stream(mx.gpu):
        assert metal_kernels_available()
        periods = mx.array(np.geomspace(1.0, 100.0, num=16).astype(np.float32))

        # Non-contiguous sliced qkv + dynamic seq_len sweep must compile kernel only once.
        for patch_h, patch_w in [(4, 4), (5, 6), (8, 4)]:
            rope = build_2d_rope_sin_cos(patch_h, patch_w, periods)
            seq_len = 5 + patch_h * patch_w
            padded = mx.array(rng.standard_normal((2, seq_len + 2, 3, 2, 64)).astype(np.float32))
            qkv_slice = padded[:, 1 : 1 + seq_len, :, :, :]  # non-contiguous view
            fused = fused_qkv_prep_d64(qkv_slice, out_dtype=mx.float32, rope_sin_cos=rope)
            assert fused is not None
            ref = _pure_mlx_qkv_prep_reference(
                qkv_slice,
                out_dtype=mx.float32,
                q_norm_weight=None,
                q_norm_bias=None,
                k_norm_weight=None,
                k_norm_bias=None,
                rope_sin_cos=rope,
            )
            mx.eval(fused[0], fused[1], ref[0], ref[1])
            np.testing.assert_allclose(np.asarray(fused[0]), np.asarray(ref[0]), atol=2e-6)
            np.testing.assert_allclose(np.asarray(fused[1]), np.asarray(ref[1]), atol=2e-6)

        assert _qkv_prep_d64_kernel.cache_info().currsize == 1

        # Unsupported head_dim returns None cleanly (e.g. CameraHead head_dim=128 or tiny test head_dim=32)
        for bad_dim in (32, 128):
            qkv_other = mx.zeros((1, 8, 3, 2, bad_dim), dtype=mx.float32)
            assert fused_qkv_prep_d64(qkv_other, out_dtype=mx.float32) is None

        # Full run_attention_block parity: GPU Metal kernel vs GPU pure-MLX fallback on the same stream
        embed_dim, num_heads = 128, 2  # head_dim = 64
        block = VggtOmegaAttentionBlockWeights(
            norm1_weight=mx.ones((embed_dim,), dtype=mx.float32),
            norm1_bias=mx.zeros((embed_dim,), dtype=mx.float32),
            qkv_weight=mx.array(rng.standard_normal((3 * embed_dim, embed_dim)).astype(np.float32) * 0.05),
            qkv_bias=mx.array(rng.standard_normal((3 * embed_dim,)).astype(np.float32) * 0.01),
            proj_weight=mx.array(rng.standard_normal((embed_dim, embed_dim)).astype(np.float32) * 0.05),
            proj_bias=mx.zeros((embed_dim,), dtype=mx.float32),
            ls1_gamma=mx.full((embed_dim,), 0.5, dtype=mx.float32),
            norm2_weight=mx.ones((embed_dim,), dtype=mx.float32),
            norm2_bias=mx.zeros((embed_dim,), dtype=mx.float32),
            fc1_weight=mx.array(rng.standard_normal((2 * embed_dim, embed_dim)).astype(np.float32) * 0.05),
            fc1_bias=mx.zeros((2 * embed_dim,), dtype=mx.float32),
            fc2_weight=mx.array(rng.standard_normal((embed_dim, 2 * embed_dim)).astype(np.float32) * 0.05),
            fc2_bias=mx.zeros((embed_dim,), dtype=mx.float32),
            ls2_gamma=mx.full((embed_dim,), 0.5, dtype=mx.float32),
            q_norm_weight=mx.array(rng.uniform(0.8, 1.2, size=(64,)).astype(np.float32)),
            q_norm_bias=mx.array(rng.uniform(-0.1, 0.1, size=(64,)).astype(np.float32)),
            k_norm_weight=mx.array(rng.uniform(0.8, 1.2, size=(64,)).astype(np.float32)),
            k_norm_bias=mx.array(rng.uniform(-0.1, 0.1, size=(64,)).astype(np.float32)),
        )
        rope_blk = build_2d_rope_sin_cos(4, 4, periods)
        x_in = mx.array(rng.standard_normal((2, 17 + 16, embed_dim)).astype(np.float32))
        out_gpu_metal = run_attention_block(
            x_in, block, num_heads=num_heads, compute_dtype=mx.float32, rope_sin_cos=rope_blk
        )
        with monkeypatch.context() as mp:
            mp.setattr(vggt_metal, "metal_kernels_available", lambda: False)
            out_gpu_pure = run_attention_block(
                x_in, block, num_heads=num_heads, compute_dtype=mx.float32, rope_sin_cos=rope_blk
            )
        # Verify query_chunk_threshold wiring inside run_attention_block matches unchunked SDPA
        import mlx_spatial.vggt_omega_layers as vggt_layers

        with monkeypatch.context() as mp:
            mp.setattr(vggt_layers, "VGGT_OMEGA_QUERY_CHUNK_THRESHOLD", 8)
            mp.setattr(vggt_layers, "VGGT_OMEGA_QUERY_CHUNK_SIZE", 8)
            out_gpu_chunked = run_attention_block(
                x_in, block, num_heads=num_heads, compute_dtype=mx.float32, rope_sin_cos=rope_blk
            )
        mx.eval(out_gpu_metal, out_gpu_pure, out_gpu_chunked)
        np.testing.assert_allclose(np.asarray(out_gpu_metal), np.asarray(out_gpu_pure), atol=5e-6)
        np.testing.assert_allclose(np.asarray(out_gpu_chunked), np.asarray(out_gpu_metal), atol=5e-6)

        # Zero-size edge cases return empty tensors cleanly without kernel crash
        q_empty, k_empty = fused_qkv_prep_d64(
            mx.zeros((0, 8, 3, 2, 64), dtype=mx.float32), out_dtype=mx.float32
        )  # type: ignore[misc]
        assert q_empty.shape == (0, 2, 8, 64) and k_empty.shape == (0, 2, 8, 64)
        q_seq0, k_seq0 = fused_qkv_prep_d64(
            mx.zeros((2, 0, 3, 2, 64), dtype=mx.float32), out_dtype=mx.float32
        )  # type: ignore[misc]
        assert q_seq0.shape == (2, 2, 0, 64) and k_seq0.shape == (2, 2, 0, 64)

    # CPU stream context disables Metal cleanly and executes the pure-MLX path
    with mx.stream(mx.cpu):
        assert not metal_kernels_available()
        assert fused_qkv_prep_d64(mx.zeros((1, 8, 3, 2, 64), dtype=mx.float32), out_dtype=mx.float32) is None
        out_cpu = run_attention_block(
            x_in, block, num_heads=num_heads, compute_dtype=mx.float32, rope_sin_cos=rope_blk
        )
        mx.eval(out_cpu)
    np.testing.assert_allclose(np.asarray(out_gpu_metal), np.asarray(out_cpu), atol=5e-3)


@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("channels", [4, 13, 256])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "in_hw,out_hw",
    [
        ((8, 10), (16, 20)),
        ((7, 5), (13, 9)),
        ((1, 4), (5, 4)),
        ((4, 1), (4, 6)),
        ((4, 4), (1, 1)),
        ((1, 1), (3, 3)),
    ],
)
def test_bilinear_resize_nhwc_metal_vs_pure_mlx_parity(
    align_corners: bool,
    channels: int,
    dtype: mx.Dtype,
    in_hw: tuple[int, int],
    out_hw: tuple[int, int],
) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    rng = np.random.default_rng(404 + channels + in_hw[0] * 7 + out_hw[1])
    with mx.stream(mx.gpu):
        x = mx.array(rng.standard_normal((2, in_hw[0], in_hw[1], channels)).astype(np.float32)).astype(dtype)

        out_metal = fused_bilinear_resize_nhwc(x, out_hw[0], out_hw[1], align_corners=align_corners)
        assert out_metal is not None
        out_ref = _bilinear_resize_nhwc_pure_mlx(x, out_hw[0], out_hw[1], align_corners=align_corners)
        mx.eval(out_metal, out_ref)

    tol = 3e-6 if dtype == mx.float32 else (2e-3 if dtype == mx.float16 else 0.03125)
    np.testing.assert_allclose(
        np.asarray(out_metal.astype(mx.float32)),
        np.asarray(out_ref.astype(mx.float32)),
        atol=tol,
        rtol=0.0 if dtype == mx.float32 else 1e-2,
    )


def test_bilinear_resize_nhwc_tiny_constant_space_non_contiguous_and_cpu_fallback() -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    rng = np.random.default_rng(99)
    with mx.stream(mx.gpu):
        # Tiny (1, 1, 1, 4) array binds in Metal's constant address space; must compile & match cleanly.
        tiny = mx.array([[[[1.0, 2.0, 3.0, 4.0]]]], dtype=mx.float32)
        out_tiny = bilinear_resize_nhwc(tiny, 3, 2, align_corners=True)
        mx.eval(out_tiny)
        assert out_tiny.shape == (1, 3, 2, 4)
        np.testing.assert_allclose(np.asarray(out_tiny)[0, 2, 1], [1.0, 2.0, 3.0, 4.0], atol=1e-6)

        # Non-contiguous slice input
        full = mx.array(rng.standard_normal((2, 10, 12, 16)).astype(np.float32))
        sliced = full[:, 1:9, 2:10, :]
        out_slice = bilinear_resize_nhwc(sliced, 16, 16, align_corners=True)
        ref_slice = _bilinear_resize_nhwc_pure_mlx(sliced, 16, 16, align_corners=True)
        mx.eval(out_slice, ref_slice)
        np.testing.assert_allclose(np.asarray(out_slice), np.asarray(ref_slice), atol=3e-6)

        # Zero-batch and zero-channel empty tensors return empty cleanly
        b0 = fused_bilinear_resize_nhwc(mx.zeros((0, 4, 4, 8), dtype=mx.float32), 8, 8)
        c0 = fused_bilinear_resize_nhwc(mx.zeros((2, 4, 4, 0), dtype=mx.float32), 8, 8)
        assert b0 is not None and b0.shape == (0, 8, 8, 8)
        assert c0 is not None and c0.shape == (2, 8, 8, 0)

    # CPU stream fallback
    with mx.stream(mx.cpu):
        assert fused_bilinear_resize_nhwc(sliced, 16, 16, align_corners=True) is None
        out_cpu = bilinear_resize_nhwc(sliced, 16, 16, align_corners=True)
        mx.eval(out_cpu)
    np.testing.assert_allclose(np.asarray(out_cpu), np.asarray(ref_slice), atol=3e-6)


def test_metal_entrypoints_partial_qknorm_dtype_and_grid_bound_guards(monkeypatch) -> None:
    """[M2] Validate partial QK-Norm rejection, validation before empty return, dtype, and grid bounds."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    import mlx_spatial.vggt_omega_metal as vggt_metal

    with mx.stream(mx.gpu):
        qkv = mx.zeros((1, 4, 3, 2, 64), dtype=mx.float32)
        qkv_empty = mx.zeros((0, 4, 3, 2, 64), dtype=mx.float32)
        p64 = mx.ones((64,), dtype=mx.float32)

        # Partial QK-Norm with q_norm_weight=None must raise ValueError (not silently skip!)
        with pytest.raises(ValueError, match="requires q_norm_weight"):
            fused_qkv_prep_d64(qkv, out_dtype=mx.float32, k_norm_weight=p64)
        # Shape validation must still execute even when total_vecs == 0
        with pytest.raises(ValueError, match="requires q_norm_weight"):
            fused_qkv_prep_d64(qkv_empty, out_dtype=mx.float32, k_norm_bias=p64)
        with pytest.raises(ValueError, match="rope_sin/rope_cos"):
            fused_qkv_prep_d64(
                qkv_empty,
                out_dtype=mx.float32,
                rope_sin_cos=(mx.zeros((4, 32), dtype=mx.float32), mx.zeros((4, 32), dtype=mx.float32)),
            )

        # Unsupported norm / rope dtype falls back cleanly by returning None
        p64_i32 = mx.ones((64,), dtype=mx.int32)
        assert (
            fused_qkv_prep_d64(
                qkv,
                out_dtype=mx.float32,
                q_norm_weight=p64_i32,
                q_norm_bias=p64,
                k_norm_weight=p64,
                k_norm_bias=p64,
            )
            is None
        )
        assert (
            fused_qkv_prep_d64(
                qkv,
                out_dtype=mx.float32,
                rope_sin_cos=(mx.zeros((4, 64), dtype=mx.int32), mx.zeros((4, 64), dtype=mx.float32)),
            )
            is None
        )

        # Grid upper-bound guard returns None cleanly for pure-MLX fallback
        with monkeypatch.context() as mp:
            mp.setattr(vggt_metal, "_MAX_METAL_GRID_DIM", 4)
            assert fused_qkv_prep_d64(qkv, out_dtype=mx.float32) is None  # total_vecs = 8 > 4
            assert fused_bilinear_resize_nhwc(mx.zeros((1, 2, 2, 8), dtype=mx.float32), 4, 4) is None


@pytest.mark.integration
def test_end_to_end_gpu_pipeline_head_dim_64_sliding_window_metal_vs_pure_mlx(
    tmp_path,
    monkeypatch,
) -> None:
    """[M4] Full GPU VggtOmegaInferencePipeline with head_dim=64 exercises all 3 Metal QKV templates + vec4 DPT."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    from PIL import Image

    import mlx_spatial.vggt_omega_metal as vggt_metal
    from mlx_spatial.vggt_omega_assets import VGGT_OMEGA_CHECKPOINT_FILENAME
    from mlx_spatial.vggt_omega_inference import VggtOmegaInferencePipeline
    from tests.vggt_omega_test_utils import write_synthetic_vggt_omega_checkpoint

    weights_dir = tmp_path / "weights_d64"
    # embed_dim=128, num_heads=2 -> head_dim=64 (exercises real Metal fused_qkv_prep_d64 in all 3 block families!)
    write_synthetic_vggt_omega_checkpoint(
        weights_dir / VGGT_OMEGA_CHECKPOINT_FILENAME,
        embed_dim=128,
        num_heads=2,
        patch_embed_depth=2,
        aggregator_depth=4,
        camera_trunk_depth=2,
        seed=101,
    )
    img_dir = tmp_path / "frames6"
    img_dir.mkdir()
    for idx in range(6):
        arr = np.zeros((48, 64, 3), dtype=np.uint8)
        arr[:, :, 0] = (idx * 35 + 20) % 255
        arr[:, :, 1] = np.linspace(0, 255, 64, dtype=np.uint8)[None, :]
        arr[:, :, 2] = np.linspace(0, 255, 48, dtype=np.uint8)[:, None]
        Image.fromarray(arr).save(img_dir / f"view_{idx:02d}.png")

    with mx.stream(mx.gpu):
        with VggtOmegaInferencePipeline(weights_dir, precision="bf16", staged_unload=False) as pipe:
            res_metal = pipe.reconstruct(
                img_dir,
                image_resolution=48,
                mode="max_size",
                window_size=4,
                window_overlap=2,
                output_dir=None,
            )
            with monkeypatch.context() as mp:
                mp.setattr(vggt_metal, "metal_kernels_available", lambda: False)
                res_pure = pipe.reconstruct(
                    img_dir,
                    image_resolution=48,
                    mode="max_size",
                    window_size=4,
                    window_overlap=2,
                    output_dir=None,
                )

    assert res_metal.ready and res_pure.ready
    assert res_metal.predictions is not None and res_pure.predictions is not None
    assert res_metal.trace is not None and res_metal.trace.window_count == 2
    assert len(res_metal.trace.window_alignments) == 1
    np.testing.assert_allclose(
        res_metal.predictions.pose_enc, res_pure.predictions.pose_enc, atol=2e-3, rtol=1e-2
    )
    np.testing.assert_allclose(
        res_metal.predictions.depth, res_pure.predictions.depth, atol=5e-3, rtol=2e-2
    )
    np.testing.assert_allclose(
        res_metal.predictions.world_points, res_pure.predictions.world_points, atol=2e-2, rtol=2e-2
    )

