"""Synthetic miniature VGGT-Omega `.pt` checkpoint builder for Torch-free unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.safetensors_test_utils import write_torch_zip_checkpoint


def make_synthetic_vggt_omega_state_dict(
    *,
    patch_size: int = 16,
    embed_dim: int = 64,
    num_heads: int = 4,
    patch_embed_depth: int = 2,
    aggregator_depth: int = 4,
    mlp_ratio: int = 2,
    patch_embed_storage_tokens: int = 2,
    num_register_tokens: int = 3,
    camera_trunk_depth: int = 2,
    camera_branch_hidden_dim: int = 64,
    dpt_features: int = 16,
    dpt_out_channels: tuple[int, int, int, int] = (16, 32, 64, 64),
    dpt_upsample_factor: int = 4,
    seed: int = 7,
    nonzero_masked_qkv_bias: bool = True,
) -> dict[str, np.ndarray]:
    """Build a small deterministic state dict matching the exact VGGT-Omega tensor schema."""

    rng = np.random.default_rng(seed)
    head_dim = embed_dim // num_heads
    if embed_dim % num_heads != 0 or head_dim % 4 != 0:
        raise ValueError(f"embed_dim={embed_dim}, num_heads={num_heads} must give head_dim divisible by 4")

    mlp_hidden = embed_dim * mlp_ratio
    double_dim = 2 * embed_dim
    state: dict[str, np.ndarray] = {}

    def randw(shape: tuple[int, ...], scale: float = 0.04) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def ones(shape: tuple[int, ...]) -> np.ndarray:
        return np.ones(shape, dtype=np.float32)

    def zeros(shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)

    # DINOv3-style patch_embed stem
    state["aggregator.patch_embed.cls_token"] = randw((1, 1, embed_dim))
    state["aggregator.patch_embed.storage_tokens"] = randw((1, patch_embed_storage_tokens, embed_dim))
    state["aggregator.patch_embed.mask_token"] = zeros((1, embed_dim))
    state["aggregator.patch_embed.patch_embed.proj.weight"] = randw((embed_dim, 3, patch_size, patch_size))
    state["aggregator.patch_embed.patch_embed.proj.bias"] = zeros((embed_dim,))
    periods = (100.0 ** (np.arange(head_dim // 4, dtype=np.float32) / (head_dim // 4))).astype(np.float32)
    state["aggregator.patch_embed.rope_embed.periods"] = periods.copy()
    state["aggregator.patch_embed.norm.weight"] = ones((embed_dim,))
    state["aggregator.patch_embed.norm.bias"] = zeros((embed_dim,))

    def add_block(
        prefix: str,
        dim: int,
        hidden: int,
        *,
        qk_norm_dim: int | None,
        bias_mask_pattern: str,
    ) -> None:
        state[f"{prefix}.norm1.weight"] = ones((dim,))
        state[f"{prefix}.norm1.bias"] = zeros((dim,))
        state[f"{prefix}.attn.qkv.weight"] = randw((3 * dim, dim))
        qkv_bias = randw((3 * dim,), scale=2.5) if nonzero_masked_qkv_bias else zeros((3 * dim,))
        state[f"{prefix}.attn.qkv.bias"] = qkv_bias
        if bias_mask_pattern == "all_zero":
            state[f"{prefix}.attn.qkv.bias_mask"] = zeros((3 * dim,))
        elif bias_mask_pattern == "mask_k":
            mask = np.ones((3 * dim,), dtype=np.float32)
            mask[dim : 2 * dim] = 0.0
            state[f"{prefix}.attn.qkv.bias_mask"] = mask
        else:
            raise ValueError(f"unknown bias_mask_pattern: {bias_mask_pattern}")
        if qk_norm_dim is not None:
            state[f"{prefix}.attn.q_norm.weight"] = ones((qk_norm_dim,))
            state[f"{prefix}.attn.q_norm.bias"] = zeros((qk_norm_dim,))
            state[f"{prefix}.attn.k_norm.weight"] = ones((qk_norm_dim,))
            state[f"{prefix}.attn.k_norm.bias"] = zeros((qk_norm_dim,))
        state[f"{prefix}.attn.proj.weight"] = randw((dim, dim))
        state[f"{prefix}.attn.proj.bias"] = zeros((dim,))
        state[f"{prefix}.ls1.gamma"] = np.full((dim,), 0.2, dtype=np.float32)
        state[f"{prefix}.norm2.weight"] = ones((dim,))
        state[f"{prefix}.norm2.bias"] = zeros((dim,))
        state[f"{prefix}.mlp.fc1.weight"] = randw((hidden, dim))
        state[f"{prefix}.mlp.fc1.bias"] = zeros((hidden,))
        state[f"{prefix}.mlp.fc2.weight"] = randw((dim, hidden))
        state[f"{prefix}.mlp.fc2.bias"] = zeros((dim,))
        state[f"{prefix}.ls2.gamma"] = np.full((dim,), 0.2, dtype=np.float32)

    for idx in range(patch_embed_depth):
        add_block(
            f"aggregator.patch_embed.blocks.{idx}",
            embed_dim,
            mlp_hidden,
            qk_norm_dim=None,
            bias_mask_pattern="all_zero",
        )

    # Aggregator tokens, RoPE, frame_blocks, inter_frame_blocks
    state["aggregator.camera_token"] = randw((1, 2, 1, embed_dim))
    state["aggregator.register_token"] = randw((1, 2, num_register_tokens, embed_dim))
    state["aggregator.rope_embed.periods"] = periods.copy()

    for idx in range(aggregator_depth):
        add_block(
            f"aggregator.frame_blocks.{idx}",
            embed_dim,
            mlp_hidden,
            qk_norm_dim=head_dim,
            bias_mask_pattern="all_zero",
        )
        add_block(
            f"aggregator.inter_frame_blocks.{idx}",
            embed_dim,
            mlp_hidden,
            qk_norm_dim=head_dim,
            bias_mask_pattern="all_zero",
        )

    # Camera head
    state["camera_head.token_norm.weight"] = ones((double_dim,))
    state["camera_head.token_norm.bias"] = zeros((double_dim,))
    for idx in range(camera_trunk_depth):
        add_block(
            f"camera_head.trunk.{idx}",
            double_dim,
            double_dim * mlp_ratio,
            qk_norm_dim=None,
            bias_mask_pattern="mask_k",
        )
    state["camera_head.trunk_norm.weight"] = ones((double_dim,))
    state["camera_head.trunk_norm.bias"] = zeros((double_dim,))
    state["camera_head.camera_branch.0.weight"] = randw((camera_branch_hidden_dim, double_dim))
    state["camera_head.camera_branch.0.bias"] = zeros((camera_branch_hidden_dim,))
    state["camera_head.camera_branch.2.weight"] = randw((9, camera_branch_hidden_dim))
    # Initialize bias so quaternion is close to identity [0, 0, 0, 1] and FoV is reasonable (~1 rad)
    cam_bias = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    state["camera_head.camera_branch.2.bias"] = cam_bias

    # Dense head
    state["dense_head.norm.weight"] = ones((double_dim,))
    state["dense_head.norm.bias"] = zeros((double_dim,))
    for idx, out_ch in enumerate(dpt_out_channels):
        state[f"dense_head.projects.{idx}.weight"] = randw((out_ch, double_dim, 1, 1))
        state[f"dense_head.projects.{idx}.bias"] = zeros((out_ch,))

    state["dense_head.resize_layers.0.weight"] = randw((dpt_out_channels[0], dpt_out_channels[0], 4, 4))
    state["dense_head.resize_layers.0.bias"] = zeros((dpt_out_channels[0],))
    state["dense_head.resize_layers.1.weight"] = randw((dpt_out_channels[1], dpt_out_channels[1], 2, 2))
    state["dense_head.resize_layers.1.bias"] = zeros((dpt_out_channels[1],))
    state["dense_head.resize_layers.3.weight"] = randw((dpt_out_channels[3], dpt_out_channels[3], 3, 3))
    state["dense_head.resize_layers.3.bias"] = zeros((dpt_out_channels[3],))

    for idx, in_ch in enumerate(dpt_out_channels, start=1):
        state[f"dense_head.scratch.layer{idx}_rn.weight"] = randw((dpt_features, in_ch, 3, 3))

    for ref_idx in (1, 2, 3, 4):
        prefix = f"dense_head.scratch.refinenet{ref_idx}"
        state[f"{prefix}.out_conv.weight"] = randw((dpt_features, dpt_features, 1, 1))
        state[f"{prefix}.out_conv.bias"] = zeros((dpt_features,))
        units = ("resConfUnit2",) if ref_idx == 4 else ("resConfUnit1", "resConfUnit2")
        for unit in units:
            state[f"{prefix}.{unit}.conv1.weight"] = randw((dpt_features, dpt_features, 3, 3))
            state[f"{prefix}.{unit}.conv1.bias"] = zeros((dpt_features,))
            state[f"{prefix}.{unit}.conv2.weight"] = randw((dpt_features, dpt_features, 3, 3))
            state[f"{prefix}.{unit}.conv2.bias"] = zeros((dpt_features,))

    proj_out = dpt_upsample_factor * dpt_upsample_factor
    state["dense_head.proj.weight"] = randw((proj_out, dpt_features, 1, 1))
    state["dense_head.proj.bias"] = zeros((proj_out,))
    state["dense_head.proj_conf.weight"] = randw((proj_out, dpt_features, 1, 1))
    state["dense_head.proj_conf.bias"] = zeros((proj_out,))

    return state


def write_synthetic_vggt_omega_checkpoint(
    path: str | Path,
    **kwargs: object,
) -> Path:
    """Write a synthetic VGGT-Omega `.pt` checkpoint to disk and return its path."""

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state = make_synthetic_vggt_omega_state_dict(**kwargs)
    write_torch_zip_checkpoint(checkpoint_path, state)
    return checkpoint_path
