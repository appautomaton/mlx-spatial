from mlx_spatial.model_assets import VGGT_OMEGA_ASSETS, validate_model_assets
from mlx_spatial.vggt_omega_assets import (
    VGGT_OMEGA_CHECKPOINT_FILENAME,
    VGGT_OMEGA_COMPONENT_GROUPS,
    inspect_vggt_omega_checkpoint,
    resolve_vggt_omega_checkpoint,
    validate_vggt_omega_assets,
    vggt_omega_download_command,
)
from tests.vggt_omega_test_utils import write_synthetic_vggt_omega_checkpoint


def test_vggt_omega_asset_validation_missing_and_present(tmp_path):
    missing_dir = tmp_path / "missing"
    validation = validate_vggt_omega_assets(missing_dir)
    assert not validation.ready
    assert validation.missing == (VGGT_OMEGA_CHECKPOINT_FILENAME,)

    inspection = inspect_vggt_omega_checkpoint(missing_dir)
    assert not inspection.ready
    assert inspection.blocker is not None
    assert inspection.blocker.stage == "assets"
    assert "facebook/VGGT-Omega" in vggt_omega_download_command(missing_dir)

    ckpt_path = write_synthetic_vggt_omega_checkpoint(missing_dir / VGGT_OMEGA_CHECKPOINT_FILENAME)
    assert validate_vggt_omega_assets(missing_dir).ready
    assert validate_vggt_omega_assets(ckpt_path).ready
    assert validate_model_assets(missing_dir, VGGT_OMEGA_ASSETS).ready
    assert resolve_vggt_omega_checkpoint(ckpt_path) == (missing_dir, ckpt_path)


def test_inspect_vggt_omega_checkpoint_infers_architecture_from_synthetic_pt(tmp_path):
    ckpt_path = write_synthetic_vggt_omega_checkpoint(
        tmp_path / VGGT_OMEGA_CHECKPOINT_FILENAME,
        embed_dim=64,
        num_heads=4,
        patch_embed_depth=2,
        aggregator_depth=4,
        patch_embed_storage_tokens=2,
        num_register_tokens=3,
        camera_trunk_depth=2,
        dpt_features=16,
        dpt_out_channels=(16, 32, 64, 64),
    )

    inspection = inspect_vggt_omega_checkpoint(ckpt_path)
    assert inspection.ready
    assert inspection.blocker is None
    assert inspection.unexpected_keys == ()
    assert inspection.missing_groups == ()
    assert tuple(group.name for group in inspection.groups) == VGGT_OMEGA_COMPONENT_GROUPS
    assert inspection.dtypes == ("float32",)
    assert inspection.parameter_count > 0

    cfg = inspection.config
    assert cfg is not None
    assert cfg.patch_size == 16
    assert cfg.embed_dim == 64
    assert cfg.num_heads == 4
    assert cfg.head_dim == 16
    assert cfg.patch_embed_depth == 2
    assert cfg.aggregator_depth == 4
    assert cfg.patch_embed_prefix_tokens == 3
    assert cfg.patch_token_start == 4
    assert cfg.register_only_layers == (2,)
    assert cfg.cached_layers == (0, 1, 2, 3)
    assert cfg.camera_trunk_depth == 2
    assert cfg.camera_trunk_dim == 128
    assert cfg.dpt_features == 16
    assert cfg.dpt_out_channels == (16, 32, 64, 64)
    assert cfg.dpt_upsample_factor == 4


def test_vggt_omega_assets_handles_dir_suffix_missing_heads_and_corrupt_archive(tmp_path):
    from tests.safetensors_test_utils import write_torch_zip_checkpoint
    from tests.vggt_omega_test_utils import make_synthetic_vggt_omega_state_dict

    # A directory whose name ends in ".ckpt" must still resolve as a directory root.
    dir_with_suffix = tmp_path / "run.ckpt"
    dir_with_suffix.mkdir()
    assert resolve_vggt_omega_checkpoint(dir_with_suffix) == (
        dir_with_suffix,
        dir_with_suffix / VGGT_OMEGA_CHECKPOINT_FILENAME,
    )

    # Checkpoint missing camera_head & dense_head still infers aggregator config and flags missing groups.
    state = make_synthetic_vggt_omega_state_dict()
    agg_only = {k: v for k, v in state.items() if k.startswith("aggregator.")}
    agg_ckpt = tmp_path / "agg_only.pt"
    write_torch_zip_checkpoint(agg_ckpt, agg_only)

    insp = inspect_vggt_omega_checkpoint(agg_ckpt)
    assert not insp.ready
    assert insp.config is not None
    assert not insp.config.has_camera_head
    assert not insp.config.has_dense_head
    assert set(insp.missing_groups) == {"camera_head", "dense_head"}

    # Non-contiguous block indices produce a structured blocker.
    gapped = {k: v for k, v in state.items() if not k.startswith("aggregator.frame_blocks.1.")}
    gapped_ckpt = tmp_path / "gapped.pt"
    write_torch_zip_checkpoint(gapped_ckpt, gapped)
    gapped_insp = inspect_vggt_omega_checkpoint(gapped_ckpt)
    assert not gapped_insp.ready
    assert gapped_insp.blocker is not None
    assert "non-contiguous" in gapped_insp.blocker.reason

    # Corrupt file produces a structured blocker instead of crashing.
    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(b"not a zip file")
    bad_insp = inspect_vggt_omega_checkpoint(bad_ckpt)
    assert not bad_insp.ready
    assert bad_insp.blocker is not None
    assert bad_insp.blocker.stage == "checkpoint"
