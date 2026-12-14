"""VGGT-Omega asset validation and zero-payload PyTorch checkpoint inspection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .torch_checkpoint import (
    TorchCheckpointTensorInfo,
    TorchZipCheckpoint,
    _UNSET,
    inspect_torch_zip_checkpoint,
)

VGGT_OMEGA_REPO_ID = "facebook/VGGT-Omega"
VGGT_OMEGA_MODEL_URL = "https://huggingface.co/facebook/VGGT-Omega"
VGGT_OMEGA_ACCESS_NOTE = (
    "facebook/VGGT-Omega is a gated Hugging Face repository released under the "
    "FAIR Noncommercial Research License; request access and authenticate with `hf auth login` "
    "before downloading weights."
)
VGGT_OMEGA_DEFAULT_ROOT = "weights/vggt-omega"
VGGT_OMEGA_CHECKPOINT_FILENAME = "vggt_omega_1b_512.pt"
VGGT_OMEGA_REGISTER_ONLY_LAYERS = (2, 6, 9, 14, 20)
VGGT_OMEGA_DEFAULT_CACHED_LAYERS = (4, 11, 17, 23)
VGGT_OMEGA_COMPONENT_GROUPS = (
    "patch_embed",
    "aggregator_tokens",
    "frame_blocks",
    "inter_frame_blocks",
    "camera_head",
    "dense_head",
)


@dataclass(frozen=True)
class VggtOmegaAssetValidation:
    """Deterministic presence report for a local VGGT-Omega checkpoint location."""

    root: Path
    checkpoint_path: Path
    present: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return not self.missing


@dataclass(frozen=True)
class VggtOmegaModelConfig:
    """Architecture configuration inferred directly from a VGGT-Omega `.pt` header."""

    patch_size: int
    embed_dim: int
    patch_embed_depth: int
    patch_embed_num_heads: int
    patch_embed_head_dim: int
    patch_embed_mlp_hidden_dim: int
    patch_embed_storage_tokens: int
    aggregator_depth: int
    num_heads: int
    head_dim: int
    mlp_hidden_dim: int
    num_register_tokens: int
    register_only_layers: tuple[int, ...]
    cached_layers: tuple[int, ...]
    camera_trunk_depth: int
    camera_trunk_dim: int
    camera_trunk_num_heads: int
    camera_branch_hidden_dim: int
    dpt_features: int
    dpt_out_channels: tuple[int, int, int, int]
    dpt_upsample_factor: int
    has_camera_head: bool = True
    has_dense_head: bool = True

    @property
    def patch_token_start(self) -> int:
        return 1 + self.num_register_tokens

    @property
    def patch_embed_prefix_tokens(self) -> int:
        return 1 + self.patch_embed_storage_tokens

    def as_dict(self) -> dict[str, object]:
        return {
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
            "patch_embed_depth": self.patch_embed_depth,
            "patch_embed_num_heads": self.patch_embed_num_heads,
            "patch_embed_head_dim": self.patch_embed_head_dim,
            "patch_embed_mlp_hidden_dim": self.patch_embed_mlp_hidden_dim,
            "patch_embed_storage_tokens": self.patch_embed_storage_tokens,
            "aggregator_depth": self.aggregator_depth,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "mlp_hidden_dim": self.mlp_hidden_dim,
            "num_register_tokens": self.num_register_tokens,
            "patch_token_start": self.patch_token_start,
            "register_only_layers": list(self.register_only_layers),
            "cached_layers": list(self.cached_layers),
            "camera_trunk_depth": self.camera_trunk_depth,
            "camera_trunk_dim": self.camera_trunk_dim,
            "camera_trunk_num_heads": self.camera_trunk_num_heads,
            "camera_branch_hidden_dim": self.camera_branch_hidden_dim,
            "dpt_features": self.dpt_features,
            "dpt_out_channels": list(self.dpt_out_channels),
            "dpt_upsample_factor": self.dpt_upsample_factor,
            "has_camera_head": self.has_camera_head,
            "has_dense_head": self.has_dense_head,
        }


@dataclass(frozen=True)
class VggtOmegaComponentGroup:
    """Checkpoint tensor keys grouped by VGGT-Omega module family."""

    name: str
    keys: tuple[str, ...]

    @property
    def present(self) -> bool:
        return bool(self.keys)

    @property
    def count(self) -> int:
        return len(self.keys)


@dataclass(frozen=True)
class VggtOmegaAssetBlocker:
    """Structured setup or checkpoint validation blocker before model execution."""

    stage: str
    operation: str
    reason: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class VggtOmegaCheckpointInspection:
    """Header-only checkpoint metadata without reading tensor payloads from disk."""

    validation: VggtOmegaAssetValidation
    config: VggtOmegaModelConfig | None
    groups: tuple[VggtOmegaComponentGroup, ...]
    tensor_count: int
    parameter_count: int
    dtypes: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    blocker: VggtOmegaAssetBlocker | None

    @property
    def ready(self) -> bool:
        return self.blocker is None

    @property
    def missing_groups(self) -> tuple[str, ...]:
        return tuple(group.name for group in self.groups if not group.present)


def resolve_vggt_omega_checkpoint(source: str | Path = VGGT_OMEGA_DEFAULT_ROOT) -> tuple[Path, Path]:
    """Resolve either an asset directory or direct `.pt` path to `(root_dir, checkpoint_path)`."""

    path = Path(source)
    if path.is_dir():
        return path, path / VGGT_OMEGA_CHECKPOINT_FILENAME
    if path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
        return path.parent, path
    return path, path / VGGT_OMEGA_CHECKPOINT_FILENAME


def validate_vggt_omega_assets(
    source: str | Path = VGGT_OMEGA_DEFAULT_ROOT,
) -> VggtOmegaAssetValidation:
    """Check whether the local VGGT-Omega `.pt` checkpoint file exists without reading tensors."""

    root_path, checkpoint_path = resolve_vggt_omega_checkpoint(source)
    label = checkpoint_path.name
    if checkpoint_path.is_file():
        return VggtOmegaAssetValidation(
            root=root_path,
            checkpoint_path=checkpoint_path,
            present=(label,),
            missing=(),
        )
    return VggtOmegaAssetValidation(
        root=root_path,
        checkpoint_path=checkpoint_path,
        present=(),
        missing=(label,),
    )


def vggt_omega_download_command(root: str | Path = VGGT_OMEGA_DEFAULT_ROOT) -> str:
    """Return the Hugging Face CLI command to download the official VGGT-Omega checkpoint."""

    return f"hf download {VGGT_OMEGA_REPO_ID} {VGGT_OMEGA_CHECKPOINT_FILENAME} --local-dir {root}"


def infer_vggt_omega_config(
    tensor_infos: Sequence[TorchCheckpointTensorInfo],
) -> VggtOmegaModelConfig:
    """Infer model dimensions and block counts directly from PyTorch ZIP tensor headers."""

    by_name = {info.name: info.shape for info in tensor_infos}

    proj_shape = _require_shape(by_name, "aggregator.patch_embed.patch_embed.proj.weight", ndim=4)
    embed_dim, in_channels, patch_h, patch_w = proj_shape
    if in_channels != 3 or patch_h != patch_w or patch_h <= 0:
        raise ValueError(f"unsupported patch_embed.proj.weight shape: {proj_shape}")

    storage_shape = _require_shape(by_name, "aggregator.patch_embed.storage_tokens", ndim=3)
    patch_embed_storage_tokens = storage_shape[1]

    pe_periods_shape = _require_shape(by_name, "aggregator.patch_embed.rope_embed.periods", ndim=1)
    patch_embed_head_dim = pe_periods_shape[0] * 4
    if patch_embed_head_dim <= 0 or embed_dim % patch_embed_head_dim != 0:
        raise ValueError(
            f"patch_embed embed_dim={embed_dim} is not divisible by head_dim={patch_embed_head_dim}"
        )
    patch_embed_num_heads = embed_dim // patch_embed_head_dim

    patch_embed_depth = _infer_contiguous_block_count(by_name, "aggregator.patch_embed.blocks")
    if patch_embed_depth <= 0:
        raise ValueError("checkpoint is missing aggregator.patch_embed.blocks")
    pe_fc1_shape = _require_shape(by_name, "aggregator.patch_embed.blocks.0.mlp.fc1.weight", ndim=2)
    patch_embed_mlp_hidden_dim = pe_fc1_shape[0]

    register_shape = _require_shape(by_name, "aggregator.register_token", ndim=4)
    num_register_tokens = register_shape[2]
    _require_shape(by_name, "aggregator.camera_token", ndim=4)
    agg_periods_shape = _require_shape(by_name, "aggregator.rope_embed.periods", ndim=1)

    frame_depth = _infer_contiguous_block_count(by_name, "aggregator.frame_blocks")
    inter_depth = _infer_contiguous_block_count(by_name, "aggregator.inter_frame_blocks")
    if frame_depth <= 0 or frame_depth != inter_depth:
        raise ValueError(
            f"frame_blocks depth ({frame_depth}) must be positive and match inter_frame_blocks depth ({inter_depth})"
        )

    q_norm_shape = _require_shape(by_name, "aggregator.frame_blocks.0.attn.q_norm.weight", ndim=1)
    head_dim = q_norm_shape[0]
    if head_dim <= 0 or embed_dim % head_dim != 0:
        raise ValueError(f"aggregator embed_dim={embed_dim} is not divisible by head_dim={head_dim}")
    if agg_periods_shape[0] * 4 != head_dim:
        raise ValueError(
            f"aggregator.rope_embed.periods length ({agg_periods_shape[0]}) * 4 "
            f"does not match head_dim ({head_dim})"
        )
    num_heads = embed_dim // head_dim

    agg_fc1_shape = _require_shape(by_name, "aggregator.frame_blocks.0.mlp.fc1.weight", ndim=2)
    mlp_hidden_dim = agg_fc1_shape[0]

    if frame_depth == 24:
        register_only_layers = VGGT_OMEGA_REGISTER_ONLY_LAYERS
        cached_layers = VGGT_OMEGA_DEFAULT_CACHED_LAYERS
    else:
        register_only_layers = tuple(i for i in VGGT_OMEGA_REGISTER_ONLY_LAYERS if i < frame_depth)
        cached_layers = _default_cached_layers(frame_depth)

    has_camera_head = "camera_head.token_norm.weight" in by_name
    if has_camera_head:
        camera_trunk_dim = _require_shape(by_name, "camera_head.token_norm.weight", ndim=1)[0]
        camera_trunk_depth = _infer_contiguous_block_count(by_name, "camera_head.trunk")
        if camera_trunk_depth <= 0:
            raise ValueError("camera_head is missing trunk blocks")
        camera_branch_hidden_dim = _require_shape(by_name, "camera_head.camera_branch.0.weight", ndim=2)[0]
        camera_trunk_num_heads = num_heads
        if camera_trunk_dim % camera_trunk_num_heads != 0:
            raise ValueError(
                f"camera_head dim={camera_trunk_dim} is not divisible by num_heads={camera_trunk_num_heads}"
            )
    else:
        camera_trunk_dim = 2 * embed_dim
        camera_trunk_depth = 0
        camera_trunk_num_heads = num_heads
        camera_branch_hidden_dim = embed_dim

    has_dense_head = "dense_head.norm.weight" in by_name
    if has_dense_head:
        dpt_features = _require_shape(by_name, "dense_head.scratch.layer1_rn.weight", ndim=4)[0]
        out_channels = tuple(
            _require_shape(by_name, f"dense_head.projects.{index}.weight", ndim=4)[0]
            for index in range(4)
        )
        proj_out = _require_shape(by_name, "dense_head.proj.weight", ndim=4)[0]
        dpt_upsample_factor = int(math.isqrt(proj_out))
        if dpt_upsample_factor * dpt_upsample_factor != proj_out or dpt_upsample_factor <= 0:
            raise ValueError(f"dense_head.proj.weight output channels must be a perfect square, got {proj_out}")
        if 4 * dpt_upsample_factor != patch_h:
            raise ValueError(
                f"dense_head upsample factor ({dpt_upsample_factor}) * 4 does not match patch_size ({patch_h})"
            )
    else:
        dpt_features = 256
        out_channels = (256, 512, 1024, 1024)
        dpt_upsample_factor = 4

    return VggtOmegaModelConfig(
        patch_size=patch_h,
        embed_dim=embed_dim,
        patch_embed_depth=patch_embed_depth,
        patch_embed_num_heads=patch_embed_num_heads,
        patch_embed_head_dim=patch_embed_head_dim,
        patch_embed_mlp_hidden_dim=patch_embed_mlp_hidden_dim,
        patch_embed_storage_tokens=patch_embed_storage_tokens,
        aggregator_depth=frame_depth,
        num_heads=num_heads,
        head_dim=head_dim,
        mlp_hidden_dim=mlp_hidden_dim,
        num_register_tokens=num_register_tokens,
        register_only_layers=register_only_layers,
        cached_layers=cached_layers,
        camera_trunk_depth=camera_trunk_depth,
        camera_trunk_dim=camera_trunk_dim,
        camera_trunk_num_heads=camera_trunk_num_heads,
        camera_branch_hidden_dim=camera_branch_hidden_dim,
        dpt_features=dpt_features,
        dpt_out_channels=(out_channels[0], out_channels[1], out_channels[2], out_channels[3]),
        dpt_upsample_factor=dpt_upsample_factor,
        has_camera_head=has_camera_head,
        has_dense_head=has_dense_head,
    )


def inspect_vggt_omega_checkpoint(
    source: str | Path | TorchZipCheckpoint = VGGT_OMEGA_DEFAULT_ROOT,
    *,
    required_groups: Sequence[str] = VGGT_OMEGA_COMPONENT_GROUPS,
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None | object = _UNSET,
) -> VggtOmegaCheckpointInspection:
    """Inspect a local VGGT-Omega `.pt` checkpoint header without reading weights."""

    open_handle = source if isinstance(source, TorchZipCheckpoint) else None
    validation = validate_vggt_omega_assets(open_handle.path if open_handle is not None else source)
    empty_groups = tuple(VggtOmegaComponentGroup(name=group, keys=()) for group in VGGT_OMEGA_COMPONENT_GROUPS)
    if not validation.ready:
        return VggtOmegaCheckpointInspection(
            validation=validation,
            config=None,
            groups=empty_groups,
            tensor_count=0,
            parameter_count=0,
            dtypes=(),
            unexpected_keys=(),
            blocker=VggtOmegaAssetBlocker(
                stage="assets",
                operation="validate_vggt_omega_assets",
                reason="VGGT-Omega checkpoint file is missing.",
                metadata={
                    "root": str(validation.root),
                    "checkpoint_path": str(validation.checkpoint_path),
                    "missing": list(validation.missing),
                    "download_command": vggt_omega_download_command(validation.root),
                    "access_note": VGGT_OMEGA_ACCESS_NOTE,
                    "model_url": VGGT_OMEGA_MODEL_URL,
                },
            ),
        )

    try:
        tensor_infos = inspect_torch_zip_checkpoint(
            open_handle if open_handle is not None else validation.checkpoint_path,
            max_archive_bytes=max_archive_bytes,
            max_tensor_bytes=max_tensor_bytes,
        )
    except Exception as error:
        return VggtOmegaCheckpointInspection(
            validation=validation,
            config=None,
            groups=empty_groups,
            tensor_count=0,
            parameter_count=0,
            dtypes=(),
            unexpected_keys=(),
            blocker=VggtOmegaAssetBlocker(
                stage="checkpoint",
                operation="inspect_torch_zip_checkpoint",
                reason=f"Failed to parse VGGT-Omega checkpoint metadata: {error}",
                metadata={"checkpoint_path": str(validation.checkpoint_path)},
            ),
        )

    grouped: dict[str, list[str]] = {group: [] for group in VGGT_OMEGA_COMPONENT_GROUPS}
    unexpected: list[str] = []
    parameter_count = 0
    dtypes_seen: set[str] = set()

    for info in tensor_infos:
        parameter_count += math.prod(info.shape)
        dtypes_seen.add(info.dtype)
        group_name = _classify_vggt_omega_tensor(info.name)
        if group_name is None:
            unexpected.append(info.name)
        else:
            grouped[group_name].append(info.name)

    groups = tuple(
        VggtOmegaComponentGroup(name=group, keys=tuple(grouped[group]))
        for group in VGGT_OMEGA_COMPONENT_GROUPS
    )

    try:
        config = infer_vggt_omega_config(tensor_infos)
    except Exception as error:
        return VggtOmegaCheckpointInspection(
            validation=validation,
            config=None,
            groups=groups,
            tensor_count=len(tensor_infos),
            parameter_count=parameter_count,
            dtypes=tuple(sorted(dtypes_seen)),
            unexpected_keys=tuple(unexpected),
            blocker=VggtOmegaAssetBlocker(
                stage="checkpoint",
                operation="infer_vggt_omega_config",
                reason=f"Failed to infer VGGT-Omega architecture from checkpoint: {error}",
                metadata={"checkpoint_path": str(validation.checkpoint_path)},
            ),
        )

    missing_required = [group for group in required_groups if not grouped.get(group)]
    blocker: VggtOmegaAssetBlocker | None = None
    if missing_required:
        blocker = VggtOmegaAssetBlocker(
            stage="checkpoint",
            operation="check_required_groups",
            reason=f"Checkpoint is missing required component groups: {', '.join(missing_required)}",
            metadata={"missing_groups": missing_required},
        )

    return VggtOmegaCheckpointInspection(
        validation=validation,
        config=config,
        groups=groups,
        tensor_count=len(tensor_infos),
        parameter_count=parameter_count,
        dtypes=tuple(sorted(dtypes_seen)),
        unexpected_keys=tuple(unexpected),
        blocker=blocker,
    )


def _classify_vggt_omega_tensor(name: str) -> str | None:
    if name.startswith("aggregator.patch_embed."):
        return "patch_embed"
    if name in {
        "aggregator.camera_token",
        "aggregator.register_token",
        "aggregator.rope_embed.periods",
    }:
        return "aggregator_tokens"
    if name.startswith("aggregator.frame_blocks."):
        return "frame_blocks"
    if name.startswith("aggregator.inter_frame_blocks."):
        return "inter_frame_blocks"
    if name.startswith("camera_head."):
        return "camera_head"
    if name.startswith("dense_head."):
        return "dense_head"
    return None


def _require_shape(by_name: dict[str, tuple[int, ...]], key: str, *, ndim: int) -> tuple[int, ...]:
    shape = by_name.get(key)
    if shape is None:
        raise ValueError(f"missing required checkpoint tensor: {key}")
    if len(shape) != ndim:
        raise ValueError(f"tensor {key} has rank {len(shape)}, expected {ndim} (shape={shape})")
    return shape


def _infer_contiguous_block_count(by_name: dict[str, tuple[int, ...]], prefix: str) -> int:
    indices: set[int] = set()
    dot_prefix = f"{prefix}."
    for key in by_name:
        if not key.startswith(dot_prefix):
            continue
        remainder = key[len(dot_prefix) :]
        token = remainder.split(".", 1)[0]
        if token.isdigit():
            indices.add(int(token))
    if not indices:
        return 0
    expected = set(range(max(indices) + 1))
    if indices != expected:
        raise ValueError(f"non-contiguous block indices under {prefix}: {sorted(indices)}")
    return len(indices)


def _default_cached_layers(depth: int) -> tuple[int, int, int, int]:
    if depth <= 0:
        raise ValueError(f"aggregator depth must be positive, got {depth}")
    last = depth - 1
    candidates = (
        min(last, max(0, round((depth * 1) / 4) - 1)),
        min(last, max(0, round((depth * 2) / 4) - 1)),
        min(last, max(0, round((depth * 3) / 4) - 1)),
        last,
    )
    return candidates


__all__ = [
    "VGGT_OMEGA_ACCESS_NOTE",
    "VGGT_OMEGA_CHECKPOINT_FILENAME",
    "VGGT_OMEGA_COMPONENT_GROUPS",
    "VGGT_OMEGA_DEFAULT_CACHED_LAYERS",
    "VGGT_OMEGA_DEFAULT_ROOT",
    "VGGT_OMEGA_MODEL_URL",
    "VGGT_OMEGA_REGISTER_ONLY_LAYERS",
    "VGGT_OMEGA_REPO_ID",
    "VggtOmegaAssetBlocker",
    "VggtOmegaAssetValidation",
    "VggtOmegaCheckpointInspection",
    "VggtOmegaComponentGroup",
    "VggtOmegaModelConfig",
    "infer_vggt_omega_config",
    "inspect_vggt_omega_checkpoint",
    "resolve_vggt_omega_checkpoint",
    "validate_vggt_omega_assets",
    "vggt_omega_download_command",
]
