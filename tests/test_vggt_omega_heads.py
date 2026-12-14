import mlx.core as mx
import numpy as np

from mlx_spatial.vggt_omega_aggregator import load_vggt_omega_aggregator
from mlx_spatial.vggt_omega_heads import (
    load_vggt_omega_camera_head,
    load_vggt_omega_dense_head,
)
from tests.safetensors_test_utils import write_torch_zip_checkpoint
from tests.vggt_omega_test_utils import make_synthetic_vggt_omega_state_dict


def test_camera_head_masks_k_bias_preserves_qv_bias_and_applies_fov_activation(tmp_path):
    state_a = make_synthetic_vggt_omega_state_dict(
        embed_dim=64,
        num_heads=4,
        patch_embed_depth=2,
        aggregator_depth=4,
        camera_trunk_depth=2,
        seed=21,
    )
    dim2 = 128
    # Perturb K bias (middle third) massively: mask is (1, 0, 1) so outputs MUST be bit-identical.
    state_k_perturbed = {k: v.copy() for k, v in state_a.items()}
    state_k_perturbed["camera_head.trunk.0.attn.qkv.bias"][dim2 : 2 * dim2] = 777.0

    # Perturb Q bias (first third): mask is 1 so outputs MUST change.
    state_q_perturbed = {k: v.copy() for k, v in state_a.items()}
    state_q_perturbed["camera_head.trunk.0.attn.qkv.bias"][:dim2] += 1.5

    ckpt_a = tmp_path / "a.pt"
    ckpt_k = tmp_path / "k.pt"
    ckpt_q = tmp_path / "q.pt"
    write_torch_zip_checkpoint(ckpt_a, state_a)
    write_torch_zip_checkpoint(ckpt_k, state_k_perturbed)
    write_torch_zip_checkpoint(ckpt_q, state_q_perturbed)

    agg = load_vggt_omega_aggregator(ckpt_a, precision="fp32")
    rng = np.random.default_rng(1)
    images = rng.uniform(0.0, 1.0, size=(2, 32, 48, 3)).astype(np.float32)
    agg_out = agg.forward(images)

    cam_a = load_vggt_omega_camera_head(ckpt_a, precision="bf16")
    cam_k = load_vggt_omega_camera_head(ckpt_k, precision="bf16")
    cam_q = load_vggt_omega_camera_head(ckpt_q, precision="bf16")
    assert cam_a.quantized_tensor_count == 0
    assert isinstance(cam_a.trunk[0].qkv_weight, mx.array)
    assert cam_a.trunk[0].qkv_weight.dtype == mx.bfloat16

    cam_probes: dict[str, mx.array] = {}
    pose_a = cam_a.forward(
        agg_out.cached_tokens,
        patch_token_start=agg_out.patch_token_start,
        probe_layers=("camera.0", "camera.1"),
        probe_sink=cam_probes,
    )
    pose_k = cam_k.forward(agg_out.cached_tokens, patch_token_start=agg_out.patch_token_start)
    pose_q = cam_q.forward(agg_out.cached_tokens, patch_token_start=agg_out.patch_token_start)
    mx.eval(pose_a, pose_k, pose_q)
    assert set(cam_probes) == {"camera.0", "camera.1"}
    for probs in cam_probes.values():
        p_np = np.asarray(probs)
        assert np.all(np.isfinite(p_np))
        np.testing.assert_allclose(p_np.sum(axis=-1), 1.0, atol=1e-5)

    arr_a = np.asarray(pose_a)
    arr_k = np.asarray(pose_k)
    arr_q = np.asarray(pose_q)
    assert arr_a.shape == (1, 2, 9)
    assert arr_a.dtype == np.float32
    assert np.all(arr_a[..., 7:9] >= 0.01)
    np.testing.assert_array_equal(arr_a, arr_k)
    assert not np.allclose(arr_a, arr_q)

    # int8-trunk quantizes all 2 * 4 = 8 trunk linear matrices and stays close to fp32
    cam_int8 = load_vggt_omega_camera_head(ckpt_a, precision="int8-trunk", group_size=64)
    assert cam_int8.quantized_tensor_count == 8
    pose_int8 = cam_int8.forward(agg_out.cached_tokens, patch_token_start=agg_out.patch_token_start)
    mx.eval(pose_int8)
    arr_int8 = np.asarray(pose_int8)
    assert arr_int8.shape == (1, 2, 9)
    assert np.all(np.isfinite(arr_int8))
    np.testing.assert_allclose(arr_int8, arr_a, atol=5e-2)


def test_dense_head_outputs_positive_fp32_depth_conf_and_matches_across_chunk_sizes(tmp_path):
    ckpt = tmp_path / "dense.pt"
    write_torch_zip_checkpoint(
        ckpt,
        make_synthetic_vggt_omega_state_dict(
            embed_dim=64,
            num_heads=4,
            patch_embed_depth=2,
            aggregator_depth=4,
            seed=33,
        ),
    )

    agg = load_vggt_omega_aggregator(ckpt, precision="bf16")
    dense = load_vggt_omega_dense_head(ckpt)
    rng = np.random.default_rng(9)
    # Non-square multi-frame batch (3 frames, 32x48 -> 2x3 patches)
    images = rng.uniform(0.0, 1.0, size=(3, 32, 48, 3)).astype(np.float32)
    agg_out = agg.forward(images)

    depth_all, conf_all = dense.forward(
        agg_out.cached_tokens,
        image_size_hw=(32, 48),
        patch_token_start=agg_out.patch_token_start,
        frames_chunk_size=8,
    )
    depth_chunked, conf_chunked = dense.forward(
        agg_out.cached_tokens,
        image_size_hw=(32, 48),
        patch_token_start=agg_out.patch_token_start,
        frames_chunk_size=2,
    )

    d_all = np.asarray(depth_all)
    c_all = np.asarray(conf_all)
    d_chk = np.asarray(depth_chunked)
    c_chk = np.asarray(conf_chunked)

    assert d_all.shape == (1, 3, 32, 48, 1)
    assert c_all.shape == (1, 3, 32, 48)
    assert d_all.dtype == np.float32
    assert c_all.dtype == np.float32
    assert np.all(np.isfinite(d_all)) and np.all(d_all > 0.0)
    assert np.all(np.isfinite(c_all)) and np.all(c_all > 1.0)
    np.testing.assert_allclose(d_all, d_chk, atol=1e-5)
    np.testing.assert_allclose(c_all, c_chk, atol=1e-5)

    # frames_chunk_size=1, forward_numpy streaming, and batch_size=2 parity
    depth_c1, conf_c1 = dense.forward(
        agg_out.cached_tokens,
        image_size_hw=(32, 48),
        patch_token_start=agg_out.patch_token_start,
        frames_chunk_size=1,
    )
    depth_np_stream, conf_np_stream = dense.forward_numpy(
        agg_out.cached_tokens,
        image_size_hw=(32, 48),
        patch_token_start=agg_out.patch_token_start,
        frames_chunk_size=1,
    )
    np.testing.assert_allclose(np.asarray(depth_c1), d_all, atol=1e-5)
    np.testing.assert_allclose(np.asarray(conf_c1), c_all, atol=1e-5)
    np.testing.assert_allclose(depth_np_stream, d_all, atol=1e-5)
    np.testing.assert_allclose(conf_np_stream, c_all, atol=1e-5)

    batched_imgs = rng.uniform(0.0, 1.0, size=(2, 2, 32, 32, 3)).astype(np.float32)
    b_out = agg.forward(batched_imgs)
    cam = load_vggt_omega_camera_head(ckpt, precision="bf16")
    b_pose = cam.forward(b_out.cached_tokens, patch_token_start=b_out.patch_token_start)
    b_depth, b_conf = dense.forward(
        b_out.cached_tokens,
        image_size_hw=(32, 32),
        patch_token_start=b_out.patch_token_start,
        frames_chunk_size=1,
    )
    mx.eval(b_pose, b_depth, b_conf)
    assert b_pose.shape == (2, 2, 9)
    assert b_depth.shape == (2, 2, 32, 32, 1)
    assert b_conf.shape == (2, 2, 32, 32)


def test_dense_head_matches_independent_numpy_nchw_reference(tmp_path):
    """Verify Conv2d (0,2,3,1), ConvTranspose2d (1,2,3,0), refinenet4..1, and pixel_shuffle(4)."""

    state = make_synthetic_vggt_omega_state_dict(
        embed_dim=16,
        num_heads=4,
        patch_embed_depth=1,
        aggregator_depth=4,
        dpt_features=4,
        dpt_out_channels=(4, 4, 8, 8),
        dpt_upsample_factor=4,
        seed=71,
    )
    ckpt = tmp_path / "ref_dense.pt"
    write_torch_zip_checkpoint(ckpt, state)

    dense = load_vggt_omega_dense_head(ckpt)
    rng = np.random.default_rng(17)
    patch_h, patch_w = 2, 3
    img_h, img_w = patch_h * 16, patch_w * 16
    patch_start = 4
    n_tokens = patch_start + patch_h * patch_w
    cached_np = {
        idx: (rng.standard_normal((1, 2, n_tokens, 32)) * 0.3).astype(np.float32)
        for idx in (0, 1, 2, 3)
    }
    cached_mx = {idx: mx.array(val) for idx, val in cached_np.items()}

    mlx_depth, mlx_conf = dense.forward(
        cached_mx,
        image_size_hw=(img_h, img_w),
        patch_token_start=patch_start,
        frames_chunk_size=2,
    )
    mx.eval(mlx_depth, mlx_conf)

    # Pure-NumPy NCHW reference directly using PyTorch-layout weights in `state`.
    def np_ln(x, w, b, eps=1e-5):
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + eps) * w + b

    def np_conv2d_nchw(x, w, b=None, stride=1, pad=0):
        n, c_in, h, wi = x.shape
        c_out, _, kh, kw = w.shape
        x_p = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else x
        oh = (h + 2 * pad - kh) // stride + 1
        ow = (wi + 2 * pad - kw) // stride + 1
        out = np.zeros((n, c_out, oh, ow), dtype=np.float64)
        for y in range(oh):
            for x0 in range(ow):
                patch = x_p[:, :, y * stride : y * stride + kh, x0 * stride : x0 * stride + kw]
                out[:, :, y, x0] = np.einsum("nchw,ochw->no", patch, w)
        if b is not None:
            out += b[None, :, None, None]
        return out.astype(np.float32)

    def np_convt_nchw(x, w, b=None, stride=1):
        # PyTorch ConvTranspose2d weight: (c_in, c_out, kh, kw)
        n, c_in, h, wi = x.shape
        _, c_out, kh, kw = w.shape
        oh = (h - 1) * stride + kh
        ow = (wi - 1) * stride + kw
        out = np.zeros((n, c_out, oh, ow), dtype=np.float64)
        for y in range(h):
            for x0 in range(wi):
                out[:, :, y * stride : y * stride + kh, x0 * stride : x0 * stride + kw] += np.einsum(
                    "nc,cohw->nohw", x[:, :, y, x0], w
                )
        if b is not None:
            out += b[None, :, None, None]
        return out.astype(np.float32)

    def np_bilinear_align_true(x, out_h, out_w):
        n, c, in_h, in_w = x.shape
        if (in_h, in_w) == (out_h, out_w):
            return x
        ys = np.arange(out_h, dtype=np.float64) * ((in_h - 1.0) / max(out_h - 1.0, 1.0)) if out_h > 1 else np.zeros(1)
        xs = np.arange(out_w, dtype=np.float64) * ((in_w - 1.0) / max(out_w - 1.0, 1.0)) if out_w > 1 else np.zeros(1)
        y0 = np.floor(ys).astype(int)
        y1 = np.minimum(y0 + 1, in_h - 1)
        wy = (ys - y0)[None, None, :, None]
        tmp = x[:, :, y0, :] * (1.0 - wy) + x[:, :, y1, :] * wy
        x0 = np.floor(xs).astype(int)
        x1 = np.minimum(x0 + 1, in_w - 1)
        wx = (xs - x0)[None, None, None, :]
        return (tmp[:, :, :, x0] * (1.0 - wx) + tmp[:, :, :, x1] * wx).astype(np.float32)

    def np_pos_embed_nchw(x):
        _, c, fh, fw = x.shape
        ar = float(img_w) / float(img_h)
        diag = np.sqrt(ar * ar + 1.0)
        sx, sy = ar / diag, 1.0 / diag
        xc = np.linspace(-sx * (fw - 1) / fw, sx * (fw - 1) / fw, fw, dtype=np.float64)
        yc = np.linspace(-sy * (fh - 1) / fh, sy * (fh - 1) / fh, fh, dtype=np.float64)
        uu, vv = np.meshgrid(xc, yc, indexing="xy")
        qd = c // 4
        omega = 1.0 / (100.0 ** (np.arange(qd, dtype=np.float64) / qd))
        ox = np.outer(uu.reshape(-1), omega)
        oy = np.outer(vv.reshape(-1), omega)
        emb = np.concatenate([np.sin(ox), np.cos(ox), np.sin(oy), np.cos(oy)], axis=1)
        emb = emb.reshape(fh, fw, c).transpose(2, 0, 1)[None].astype(np.float32)
        return x + 0.1 * emb

    def np_rcu(x, prefix):
        out = np.maximum(x, 0.0)
        out = np_conv2d_nchw(out, state[f"{prefix}.conv1.weight"], state[f"{prefix}.conv1.bias"], pad=1)
        out = np.maximum(out, 0.0)
        out = np_conv2d_nchw(out, state[f"{prefix}.conv2.weight"], state[f"{prefix}.conv2.bias"], pad=1)
        return out + x

    def np_fusion(x, res, prefix, target_hw):
        out = x if res is None else x + np_rcu(res, f"{prefix}.resConfUnit1")
        out = np_rcu(out, f"{prefix}.resConfUnit2")
        out = np_bilinear_align_true(out, target_hw[0], target_hw[1])
        return np_conv2d_nchw(out, state[f"{prefix}.out_conv.weight"], state[f"{prefix}.out_conv.bias"])

    feats = []
    for fidx, lidx in enumerate((0, 1, 2, 3)):
        x = cached_np[lidx][0, :, patch_start:, :]
        x = np_ln(x, state["dense_head.norm.weight"], state["dense_head.norm.bias"])
        x = x.transpose(0, 2, 1).reshape(2, 32, patch_h, patch_w)
        x = np_conv2d_nchw(x, state[f"dense_head.projects.{fidx}.weight"], state[f"dense_head.projects.{fidx}.bias"])
        x = np_pos_embed_nchw(x)
        if fidx == 0:
            x = np_convt_nchw(x, state["dense_head.resize_layers.0.weight"], state["dense_head.resize_layers.0.bias"], stride=4)
        elif fidx == 1:
            x = np_convt_nchw(x, state["dense_head.resize_layers.1.weight"], state["dense_head.resize_layers.1.bias"], stride=2)
        elif fidx == 3:
            x = np_conv2d_nchw(x, state["dense_head.resize_layers.3.weight"], state["dense_head.resize_layers.3.bias"], stride=2, pad=1)
        feats.append(x)

    rns = [np_conv2d_nchw(feats[i], state[f"dense_head.scratch.layer{i + 1}_rn.weight"], pad=1) for i in range(4)]
    out = np_fusion(rns[3], None, "dense_head.scratch.refinenet4", rns[2].shape[2:])
    out = np_fusion(out, rns[2], "dense_head.scratch.refinenet3", rns[1].shape[2:])
    out = np_fusion(out, rns[1], "dense_head.scratch.refinenet2", rns[0].shape[2:])
    fused = np_fusion(out, rns[0], "dense_head.scratch.refinenet1", rns[0].shape[2:])
    fused = np_pos_embed_nchw(fused)

    def np_ps(x, r=4):
        n, c, h, w = x.shape
        return x.reshape(n, c // (r * r), r, r, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(n, c // (r * r), h * r, w * r)

    d_log = np_ps(np_conv2d_nchw(fused, state["dense_head.proj.weight"], state["dense_head.proj.bias"]), 4)
    c_log = np_ps(np_conv2d_nchw(fused, state["dense_head.proj_conf.weight"], state["dense_head.proj_conf.bias"]), 4)
    ref_depth = np.exp(d_log.transpose(0, 2, 3, 1))[None]
    ref_conf = (1.0 + np.exp(c_log.transpose(0, 2, 3, 1)[..., 0]))[None]

    np.testing.assert_allclose(np.asarray(mlx_depth), ref_depth, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(mlx_conf), ref_conf, atol=1e-4, rtol=1e-4)
