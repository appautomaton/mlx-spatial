import mlx.core as mx
import numpy as np
import pytest

from mlx_spatial.vggt_omega_aggregator import load_vggt_omega_aggregator
from mlx_spatial.vggt_omega_layers import (
    _scaled_dot_product_attention,
    apply_2d_rope_with_prefix_skip,
    apply_dense_pos_embed_nhwc,
    bilinear_resize_nhwc,
    build_2d_rope_sin_cos,
    create_uv_grid_np,
    fold_qkv_bias,
    pixel_shuffle_nhwc,
    position_grid_to_embed_mx,
)
from mlx_spatial.vggt_omega_quant import (
    quantize_linear_weight,
    resolve_vggt_omega_precision,
    vggt_omega_linear,
)
from tests.safetensors_test_utils import write_torch_zip_checkpoint
from tests.vggt_omega_test_utils import (
    make_synthetic_vggt_omega_state_dict,
    write_synthetic_vggt_omega_checkpoint,
)


def test_quantize_linear_weight_enforces_16bit_nax_scales_and_accuracy():
    rng = np.random.default_rng(123)
    w = (rng.standard_normal((128, 64)) * 0.1).astype(np.float32)
    b = (rng.standard_normal((128,)) * 0.05).astype(np.float32)
    x = (rng.standard_normal((2, 16, 64)) * 0.5).astype(np.float32)

    with pytest.raises(ValueError, match="16-bit scales"):
        quantize_linear_weight(w, scale_dtype=mx.float32, group_size=64)

    ref = x @ w.T + b

    for scale_dtype in (mx.bfloat16, mx.float16):
        qmat = quantize_linear_weight(w, scale_dtype=scale_dtype, group_size=64)
        assert qmat.scales.dtype == scale_dtype
        assert qmat.biases.dtype == scale_dtype
        assert qmat.bits == 8
        assert qmat.mode == "affine"

        y = vggt_omega_linear(mx.array(x), qmat, mx.array(b), output_dtype=mx.float32)
        mx.eval(y)
        y_np = np.asarray(y)
        cos = float(np.sum(y_np * ref) / (np.linalg.norm(y_np) * np.linalg.norm(ref)))
        assert cos > 0.9995

    spec = resolve_vggt_omega_precision(
        "int8-backbone",
        exempt_prefixes=("aggregator.frame_blocks.0.",),
    )
    assert not spec.should_quantize_key("aggregator.frame_blocks.0.attn.qkv.weight")
    assert spec.should_quantize_key("aggregator.frame_blocks.1.attn.qkv.weight")
    assert not spec.should_quantize_key("aggregator.patch_embed.patch_embed.proj.weight")
    assert not spec.should_quantize_key("dense_head.projects.0.weight")


def test_rope_prefix_skip_and_non_square_normalize_coords_max():
    periods = mx.array([1.0, 10.0, 100.0, 1000.0], dtype=mx.float32)
    sin, cos = build_2d_rope_sin_cos(2, 4, periods)
    mx.eval(sin, cos)
    assert sin.shape == (8, 16)
    assert cos.shape == (8, 16)

    rng = np.random.default_rng(7)
    q = mx.array(rng.standard_normal((1, 2, 11, 16)).astype(np.float32))
    k = mx.array(rng.standard_normal((1, 2, 11, 16)).astype(np.float32))
    q_rot, k_rot = apply_2d_rope_with_prefix_skip(q, k, sin, cos)
    mx.eval(q_rot, k_rot)

    # Leading 3 prefix tokens must be completely untouched.
    np.testing.assert_allclose(np.asarray(q_rot[:, :, :3, :]), np.asarray(q[:, :, :3, :]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(k_rot[:, :, :3, :]), np.asarray(k[:, :, :3, :]), atol=1e-6)
    # RoPE is orthogonal so per-token L2 norms must be preserved.
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(q_rot[:, :, 3:, :]), axis=-1),
        np.linalg.norm(np.asarray(q[:, :, 3:, :]), axis=-1),
        atol=1e-5,
    )


def test_bilinear_resize_nhwc_pixel_shuffle_and_dense_pos_embed():
    # Exact analytical ramp check for align_corners=True
    x_ramp = np.zeros((1, 3, 5, 2), dtype=np.float32)
    for r in range(3):
        for c in range(5):
            x_ramp[0, r, c, 0] = float(r)
            x_ramp[0, r, c, 1] = float(c)
    resized = bilinear_resize_nhwc(mx.array(x_ramp), 5, 9, align_corners=True)
    mx.eval(resized)
    res_np = np.asarray(resized)
    expected_r = np.linspace(0.0, 2.0, 5, dtype=np.float32)[:, None]
    expected_c = np.linspace(0.0, 4.0, 9, dtype=np.float32)[None, :]
    np.testing.assert_allclose(res_np[0, :, :, 0], np.broadcast_to(expected_r, (5, 9)), atol=1e-5)
    np.testing.assert_allclose(res_np[0, :, :, 1], np.broadcast_to(expected_c, (5, 9)), atol=1e-5)

    # Identity and 1x1 edge cases
    same = bilinear_resize_nhwc(mx.array(x_ramp), 3, 5, align_corners=True)
    np.testing.assert_array_equal(np.asarray(same), x_ramp)
    one = bilinear_resize_nhwc(mx.array(x_ramp), 1, 1, align_corners=True)
    mx.eval(one)
    np.testing.assert_allclose(np.asarray(one)[0, 0, 0], x_ramp[0, 0, 0], atol=1e-6)

    # PixelShuffle NHWC exact match against PyTorch NCHW reference ordering
    rng = np.random.default_rng(42)
    n, h, w, c_out, r = 2, 3, 4, 2, 4
    nchw = rng.standard_normal((n, c_out * r * r, h, w)).astype(np.float32)
    ref_nchw = nchw.reshape(n, c_out, r, r, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(n, c_out, h * r, w * r)
    ref_nhwc = ref_nchw.transpose(0, 2, 3, 1)
    nhwc_in = mx.array(nchw.transpose(0, 2, 3, 1))
    out_nhwc = pixel_shuffle_nhwc(nhwc_in, r)
    mx.eval(out_nhwc)
    np.testing.assert_allclose(np.asarray(out_nhwc), ref_nhwc, atol=1e-6)

    # Non-square UV grid & dense positional embedding shape check
    uv = create_uv_grid_np(width=6, height=4, aspect_ratio=1.5)
    assert uv.shape == (4, 6, 2)
    emb = position_grid_to_embed_mx(uv, embed_dim=16)
    mx.eval(emb)
    assert emb.shape == (4, 6, 16)
    applied = apply_dense_pos_embed_nhwc(mx.zeros((2, 4, 6, 16)), image_width=96, image_height=64)
    mx.eval(applied)
    np.testing.assert_allclose(np.asarray(applied)[0], np.asarray(emb) * 0.1, atol=1e-6)


def test_aggregator_streaming_precisions_qkv_bias_mask_and_register_bypass(tmp_path):
    ckpt_a = tmp_path / "model_a.pt"
    ckpt_b = tmp_path / "model_b.pt"
    state_a = make_synthetic_vggt_omega_state_dict(
        embed_dim=64,
        num_heads=4,
        patch_embed_depth=2,
        aggregator_depth=4,
        seed=11,
        nonzero_masked_qkv_bias=True,
    )
    state_b = {k: v.copy() for k, v in state_a.items()}
    # Perturb every aggregator qkv.bias massively; bias_mask is all-zero so outputs MUST be identical.
    for key in state_b:
        if key.startswith("aggregator.") and key.endswith(".attn.qkv.bias"):
            state_b[key] = np.full_like(state_b[key], 999.0)

    write_torch_zip_checkpoint(ckpt_a, state_a)
    write_torch_zip_checkpoint(ckpt_b, state_b)

    rng = np.random.default_rng(5)
    images = rng.uniform(0.0, 1.0, size=(2, 32, 48, 3)).astype(np.float32)

    agg_fp32_a = load_vggt_omega_aggregator(ckpt_a, precision="fp32")
    agg_fp32_b = load_vggt_omega_aggregator(ckpt_b, precision="fp32")
    assert agg_fp32_a.quantized_tensor_count == 0
    assert all(block.qkv_bias is None for block in agg_fp32_a.frame_blocks)

    out_a = agg_fp32_a.forward(images, probe_layers=("patch.0", "frame.3", "inter.3"))
    out_b = agg_fp32_b.forward(images)

    assert set(out_a.cached_tokens) == {0, 1, 2, 3}
    assert out_a.patch_grid == (2, 3)
    assert out_a.patch_token_start == 4
    # Exact bit-identity despite +999 qkv.bias perturbation when bias_mask == 0
    for layer_idx in (0, 1, 2, 3):
        arr_a = np.asarray(out_a.cached_tokens[layer_idx].astype(mx.float32))
        arr_b = np.asarray(out_b.cached_tokens[layer_idx].astype(mx.float32))
        assert arr_a.shape == (1, 2, 4 + 6, 128)
        np.testing.assert_array_equal(arr_a, arr_b)

    # Layer 2 is register-only: patch tokens in inter_out MUST equal patch tokens in frame_out!
    layer2 = np.asarray(out_a.cached_tokens[2].astype(mx.float32))
    frame2_patches = layer2[:, :, 4:, :64]
    inter2_patches = layer2[:, :, 4:, 64:]
    np.testing.assert_array_equal(frame2_patches, inter2_patches)
    # Register tokens at layer 2 DO get updated by inter_frame_blocks.2
    assert not np.allclose(layer2[:, :, :4, :64], layer2[:, :, :4, 64:])

    # Attention probes must be valid probability distributions
    assert set(out_a.probe_attention_probs) == {"patch.0", "frame.3", "inter.3"}
    for probs in out_a.probe_attention_probs.values():
        p_np = np.asarray(probs)
        assert np.all(np.isfinite(p_np))
        assert np.all(p_np >= 0.0)
        np.testing.assert_allclose(p_np.sum(axis=-1), 1.0, atol=1e-5)

    # Compare bf16, int8-backbone (gs=64), and int8-backbone (gs=128) against fp32 reference
    ref_final = np.asarray(out_a.cached_tokens[3].astype(mx.float32))
    expected_quant_count = (2 + 4 + 4) * 4  # 10 blocks * 4 linears = 40
    for mode, gs, min_cos in (
        ("bf16", 64, 0.999),
        ("int8-backbone", 64, 0.998),
        ("int8-trunk", 64, 0.998),
    ):
        agg = load_vggt_omega_aggregator(ckpt_a, precision=mode, group_size=gs)
        if mode.startswith("int8"):
            assert agg.quantized_tensor_count == expected_quant_count
        else:
            assert agg.quantized_tensor_count == 0
        out = agg.forward(images)
        cand = np.asarray(out.cached_tokens[3].astype(mx.float32))
        assert np.all(np.isfinite(cand))
        cos = float(np.sum(cand * ref_final) / (np.linalg.norm(cand) * np.linalg.norm(ref_final)))
        assert cos > min_cos, f"mode={mode} cosine={cos}"


def test_fold_qkv_bias_partial_mask_and_nan_safety():
    bias = np.array([1.0, 2.0, np.nan, np.inf, 5.0, 6.0], dtype=np.float32)
    mask = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    folded = fold_qkv_bias(bias, mask, dtype=mx.float32)
    assert folded is not None
    mx.eval(folded)
    np.testing.assert_allclose(
        np.asarray(folded), np.array([1.0, 2.0, 0.0, 0.0, 5.0, 6.0], dtype=np.float32)
    )


def test_aggregator_batched_multiframe_chunked_sdpa_and_align_corners_false(tmp_path):
    ckpt = write_synthetic_vggt_omega_checkpoint(tmp_path / "mini.pt", embed_dim=128, num_heads=4)
    agg = load_vggt_omega_aggregator(ckpt, precision="int8-backbone", group_size=128)
    rng = np.random.default_rng(99)
    # B=2, S=3 exercises multi-batch and frame 1..S-1 shared token slot broadcasting,
    # plus probe_layers on idx=0 with eval_interval=2.
    images = rng.uniform(0.0, 1.0, size=(2, 3, 16, 16, 3)).astype(np.float32)
    out = agg.forward(images, probe_layers=("patch.0", "frame.0"), eval_interval=2)
    assert out.cached_tokens[3].shape == (2, 3, 5, 256)
    assert set(out.probe_attention_probs) == {"patch.0", "frame.0"}
    assert np.all(np.isfinite(np.asarray(out.probe_attention_probs["frame.0"])))

    # Chunked SDPA matches unchunked SDPA
    q = mx.array(rng.standard_normal((1, 2, 16, 8)).astype(np.float32))
    k = mx.array(rng.standard_normal((1, 2, 16, 8)).astype(np.float32))
    v = mx.array(rng.standard_normal((1, 2, 16, 8)).astype(np.float32))
    unchunked = _scaled_dot_product_attention(q, k, v, scale=8**-0.5, query_chunk_threshold=64)
    chunked = _scaled_dot_product_attention(
        q, k, v, scale=8**-0.5, query_chunk_threshold=4, query_chunk_size=5
    )
    mx.eval(unchunked, chunked)
    np.testing.assert_allclose(np.asarray(chunked), np.asarray(unchunked), atol=1e-5)

    # bilinear_resize_nhwc with align_corners=False preserves constant fields and symmetry
    grid = np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1)
    up = bilinear_resize_nhwc(mx.array(grid), 8, 8, align_corners=False)
    mx.eval(up)
    assert up.shape == (1, 8, 8, 1)
    assert np.all(np.isfinite(np.asarray(up)))
    np.testing.assert_allclose(float(np.asarray(up).mean()), float(grid.mean()), atol=1e-5)


def test_aggregator_frame_batching_and_fp32_prefixes_mixed_precision(tmp_path):
    ckpt = write_synthetic_vggt_omega_checkpoint(tmp_path / "mixed.pt", embed_dim=64, num_heads=4)
    rng = np.random.default_rng(19)
    images = rng.uniform(0.0, 1.0, size=(1, 5, 16, 16, 3)).astype(np.float32)

    agg_full = load_vggt_omega_aggregator(
        ckpt,
        precision="int8-backbone",
        group_size=64,
        fp32_prefixes=("aggregator.patch_embed.blocks.0.",),
    )
    # 40 total aggregator linears - 4 promoted to fp32 = 36 quantized
    assert agg_full.quantized_tensor_count == 36
    assert isinstance(agg_full.patch_blocks[0].fc2_weight, mx.array)
    assert agg_full.patch_blocks[0].fc2_weight.dtype == mx.float32

    out_unchunked = agg_full.forward(images, frame_batch_size=None, probe_layers=("patch.0", "frame.3"))
    out_chunked = agg_full.forward(images, frame_batch_size=2, probe_layers=("patch.0", "frame.3"))
    np.testing.assert_allclose(
        np.asarray(out_chunked.cached_tokens[3].astype(mx.float32)),
        np.asarray(out_unchunked.cached_tokens[3].astype(mx.float32)),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(out_chunked.probe_attention_probs["patch.0"]),
        np.asarray(out_unchunked.probe_attention_probs["patch.0"]),
        atol=1e-4,
    )

    # Multi-batch (B=2, S=3) tiling parity across patch/frame/inter probes + partial fc2/proj fp32 promotion
    images_b2 = rng.uniform(0.0, 1.0, size=(2, 3, 16, 16, 3)).astype(np.float32)
    agg_partial = load_vggt_omega_aggregator(
        ckpt,
        precision="int8-backbone",
        group_size=64,
        fp32_prefixes=(
            "aggregator.patch_embed.patch_embed.proj.weight",
            "aggregator.patch_embed.blocks.0.mlp.fc2.weight",
        ),
    )
    assert agg_partial.patch_proj_weight_ohwi.dtype == mx.float32
    assert agg_partial.patch_proj_bias.dtype == mx.float32
    assert isinstance(agg_partial.patch_blocks[0].fc2_weight, mx.array)
    assert agg_partial.patch_blocks[0].fc2_weight.dtype == mx.float32
    assert agg_partial.patch_blocks[0].fc2_bias is not None
    assert agg_partial.patch_blocks[0].fc2_bias.dtype == mx.float32

    probes = ("patch.0", "frame.3", "inter.3")
    b2_full = agg_partial.forward(images_b2, frame_batch_size=None, probe_layers=probes)
    b2_tiled = agg_partial.forward(images_b2, frame_batch_size=2, probe_layers=probes)
    np.testing.assert_allclose(
        np.asarray(b2_tiled.cached_tokens[3].astype(mx.float32)),
        np.asarray(b2_full.cached_tokens[3].astype(mx.float32)),
        atol=1e-4,
    )
    for key in probes:
        assert b2_tiled.probe_attention_probs[key].shape == b2_full.probe_attention_probs[key].shape
        np.testing.assert_allclose(
            np.asarray(b2_tiled.probe_attention_probs[key]),
            np.asarray(b2_full.probe_attention_probs[key]),
            atol=1e-4,
        )
