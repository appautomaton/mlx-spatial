from pathlib import Path

import mlx.core as mx
import pytest
from tests.safetensors_test_utils import save_file

from mlx_spatial.sam3d_contract import (
    SAM3D_REQUIRED_CONTRACT_COMPONENTS,
    audit_sam3d_source_weight_contract,
)


SAM3D_MLX_ROOT = Path("weights/sam-3d-objects-mlx")
SAM3D_MLX_PIPELINE = SAM3D_MLX_ROOT / "checkpoints" / "pipeline.yaml"


def _write_contract_fixture(root: Path, *, unknown_target: bool = False, omit_prefix: str | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    pipeline = """
_target_: sam3d_objects.pipeline.inference_pipeline_pointmap.InferencePipelinePointMap
ss_generator_config_path: ss_generator.yaml
ss_generator_ckpt_path: ss_generator.safetensors
slat_generator_config_path: slat_generator.yaml
slat_generator_ckpt_path: slat_generator.safetensors
ss_decoder_config_path: ss_decoder.yaml
ss_decoder_ckpt_path: ss_decoder.safetensors
slat_decoder_gs_config_path: slat_decoder_gs.yaml
slat_decoder_gs_ckpt_path: slat_decoder_gs.safetensors
slat_decoder_mesh_config_path: slat_decoder_mesh.yaml
slat_decoder_mesh_ckpt_path: slat_decoder_mesh.safetensors
ss_preprocessor:
  _target_: sam3d_objects.data.dataset.tdfy.preprocessor.PreProcessor
depth_model:
  _target_: sam3d_objects.pipeline.depth_models.moge.MoGe
"""
    (root / "pipeline.yaml").write_text(pipeline.strip(), encoding="utf-8")
    ss_condition_target = (
        "sam3d_objects.model.backbone.unknown.UnknownCondition"
        if unknown_target
        else "sam3d_objects.model.backbone.dit.embedder.embedder_fuser.EmbedderFuser"
    )
    (root / "ss_generator.yaml").write_text(
        f"""
module:
  condition_embedder:
    backbone:
      _target_: {ss_condition_target}
  generator:
    backbone:
      _target_: sam3d_objects.model.backbone.generator.shortcut.model.ShortCut
      reverse_fn:
        _target_: sam3d_objects.model.backbone.generator.classifier_free_guidance.ClassifierFreeGuidanceWithExternalUnconditionalProbability
        backbone:
          _target_: sam3d_objects.model.backbone.tdfy_dit.models.mot_sparse_structure_flow.SparseStructureFlowTdfyWrapper
""".strip(),
        encoding="utf-8",
    )
    (root / "slat_generator.yaml").write_text(
        """
module:
  condition_embedder:
    backbone:
      _target_: sam3d_objects.model.backbone.dit.embedder.embedder_fuser.EmbedderFuser
  generator:
    backbone:
      _target_: sam3d_objects.model.backbone.generator.flow_matching.model.FlowMatching
      reverse_fn:
        _target_: sam3d_objects.model.backbone.generator.classifier_free_guidance.ClassifierFreeGuidance
        backbone:
          _target_: sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_flow.SLatFlowModelTdfyWrapper
""".strip(),
        encoding="utf-8",
    )
    (root / "ss_decoder.yaml").write_text(
        "_target_: sam3d_objects.model.backbone.tdfy_dit.models.sparse_structure_vae.SparseStructureDecoderTdfyWrapper\n",
        encoding="utf-8",
    )
    (root / "slat_decoder_gs.yaml").write_text(
        "_target_: sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_vae.decoder_gs.SLatGaussianDecoderTdfyWrapper\n",
        encoding="utf-8",
    )
    (root / "slat_decoder_mesh.yaml").write_text(
        "_target_: sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_vae.decoder_mesh.SLatMeshDecoderTdfyWrapper\n",
        encoding="utf-8",
    )
    _write_checkpoint(
        root / "ss_generator.safetensors",
        ("_base_models.condition_embedder.", "_base_models.generator."),
        omit_prefix=omit_prefix,
    )
    _write_checkpoint(
        root / "slat_generator.safetensors",
        ("_base_models.condition_embedder.", "_base_models.generator."),
        omit_prefix=omit_prefix,
    )
    _write_checkpoint(
        root / "ss_decoder.safetensors",
        ("input_layer.", "blocks.", "middle_block.", "out_layer."),
        omit_prefix=omit_prefix,
    )
    _write_checkpoint(
        root / "slat_decoder_gs.safetensors",
        ("input_layer.", "blocks.", "out_layer.", "offset_perturbation"),
        omit_prefix=omit_prefix,
    )
    _write_checkpoint(
        root / "slat_decoder_mesh.safetensors",
        ("input_layer.", "blocks.", "out_layer.", "upsample."),
        omit_prefix=omit_prefix,
    )


def _write_checkpoint(path: Path, prefixes: tuple[str, ...], *, omit_prefix: str | None) -> None:
    tensors = {
        f"{prefix}weight": mx.array([1.0], dtype=mx.float32)
        for prefix in prefixes
        if prefix != omit_prefix
    }
    save_file(tensors, path)


@pytest.mark.heavy
@pytest.mark.real_assets
@pytest.mark.skipif(not SAM3D_MLX_PIPELINE.is_file(), reason="SAM3D MLX weights absent")
def test_real_sam3d_mlx_contract_maps_source_targets_and_weight_prefixes():
    audit = audit_sam3d_source_weight_contract(SAM3D_MLX_ROOT)

    assert audit.ready, [issue.reason for issue in audit.issues]
    components = {item.component: item for item in audit.component_mappings}
    assert set(SAM3D_REQUIRED_CONTRACT_COMPONENTS).issubset(components)
    assert components["ss_condition"].required_prefixes == ("_base_models.condition_embedder.",)
    assert components["ss_generator"].required_prefixes == ("_base_models.generator.",)
    assert components["ss_decoder"].required_prefixes == ("input_layer.", "blocks.", "middle_block.", "out_layer.")
    assert components["slat_condition"].required_prefixes == ("_base_models.condition_embedder.",)
    assert components["slat_generator"].required_prefixes == ("_base_models.generator.",)
    assert components["gs_decoder"].required_prefixes == ("input_layer.", "blocks.", "out_layer.", "offset_perturbation")
    assert components["mesh_decoder"].required_prefixes == ("input_layer.", "blocks.", "out_layer.", "upsample.")
    assert all(mapping.tensor_count > 0 for mapping in audit.prefix_mappings)


def test_sam3d_contract_fails_on_unmapped_active_target(tmp_path):
    _write_contract_fixture(tmp_path, unknown_target=True)

    audit = audit_sam3d_source_weight_contract(tmp_path)

    assert not audit.ready
    assert any(issue.code == "unmapped-active-target" for issue in audit.issues)
    assert any(issue.metadata.get("target") == "sam3d_objects.model.backbone.unknown.UnknownCondition" for issue in audit.issues)


def test_sam3d_contract_fails_on_missing_required_prefix(tmp_path):
    _write_contract_fixture(tmp_path, omit_prefix="_base_models.generator.")

    audit = audit_sam3d_source_weight_contract(tmp_path)

    assert not audit.ready
    missing = [issue for issue in audit.issues if issue.code == "missing-required-prefix"]
    assert missing
    assert any(issue.metadata["component"] in {"ss_generator", "slat_generator"} for issue in missing)


def test_sam3d_inference_releases_stage_checkpoints_and_unneeded_gaussians(tmp_path, monkeypatch):
    import gc
    from types import SimpleNamespace
    import weakref

    import numpy as np
    from PIL import Image

    import mlx_spatial.sam3d_inference as sam3d_inference
    from mlx_spatial.sam3d_condition import Sam3dConditionStackOutput
    from mlx_spatial.sam3d_decoder import Sam3dMeshDecoderConfig, Sam3dSLatDecoderConfig
    from mlx_spatial.sam3d_inference import Sam3dInferencePipeline
    from mlx_spatial.sam3d_mesh import Sam3dMeshDecoderFeatureResult, Sam3dMeshExtractResult
    from mlx_spatial.sam3d_slat import Sam3dSLatFlowOutput
    from mlx_spatial.sam3d_ss import Sam3dSSDecoderOutput
    from mlx_spatial.sam3d_ss_flow import Sam3dSSFlowOutput

    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "weights"
    _write_contract_fixture(weights)
    image = tmp_path / "image.png"
    mask = tmp_path / "mask.png"
    pointmap_path = tmp_path / "pointmap.npy"
    Image.fromarray(np.full((2, 2, 3), 127, dtype=np.uint8), mode="RGB").save(image)
    Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8), mode="L").save(mask)
    np.save(
        pointmap_path,
        np.array(
            [
                [[-0.1, -0.1, 1.0], [0.1, -0.1, 1.0]],
                [[-0.1, 0.1, 1.2], [0.1, 0.1, 1.2]],
            ],
            dtype=np.float32,
        ),
    )

    class _TrackedDict(dict):
        pass

    class _TrackedFields:
        def __init__(self, inner):
            self.xyz = inner.xyz
            self.features_dc = inner.features_dc
            self.opacity = inner.opacity
            self.scale = inner.scale
            self.rotation = inner.rotation
            self.metadata = inner.metadata

    live_refs: dict[str, weakref.ref] = {}
    alive_at_load: dict[str, dict[str, bool]] = {}
    clear_events: list[str] = []

    def _snapshot_alive() -> dict[str, bool]:
        gc.collect()
        return {name: ref() is not None for name, ref in live_refs.items()}

    def _make_tracked(name: str) -> _TrackedDict:
        alive_at_load[name] = _snapshot_alive()
        payload = _TrackedDict()
        live_refs[name] = weakref.ref(payload)
        return payload

    condition_calls = iter(("ss_condition", "slat_condition"))
    real_clear = sam3d_inference.clear_mlx_cache
    real_decode_gaussians = sam3d_inference.decode_sam3d_gaussian_fields
    slat_coords = np.array([[0, 0, 0, 0], [0, 4, 4, 4]], dtype=np.int32)

    def spy_clear_cache() -> None:
        real_clear()
        clear_events.append("clear")

    def spy_decode_gaussians(coords, raw_gaussian_np, *, config):
        fields = _TrackedFields(real_decode_gaussians(coords, raw_gaussian_np, config=config))
        live_refs["gaussian_fields"] = weakref.ref(fields)
        return fields

    def spy_extract_mesh(*_args, **_kwargs):
        alive_at_load["extract_mesh"] = _snapshot_alive()
        return Sam3dMeshExtractResult(
            vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int64),
            vertex_attrs=None,
            colors=None,
            metadata={"vertex_count": 3, "face_count": 1},
            blocker=None,
        )

    monkeypatch.setattr(sam3d_inference, "clear_mlx_cache", spy_clear_cache)
    monkeypatch.setattr(
        sam3d_inference,
        "load_sam3d_condition_tensors",
        lambda *_args, **_kwargs: _make_tracked(next(condition_calls)),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "run_sam3d_ss_condition_stack",
        lambda *_args, **_kwargs: Sam3dConditionStackOutput(
            tokens=mx.zeros((1, 2, 1), dtype=mx.float32),
            metadata={"fixture": True},
        ),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "load_sam3d_ss_generator_tensors",
        lambda *_args, **_kwargs: _make_tracked("ss_generator"),
    )
    monkeypatch.setattr(sam3d_inference, "infer_sam3d_ss_flow_config", lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(
        sam3d_inference,
        "run_sam3d_ss_shortcut_flow",
        lambda *_args, **_kwargs: Sam3dSSFlowOutput(
            latents={
                "shape": mx.zeros((1, 1, 1), dtype=mx.float32),
                "6drotation_normalized": mx.zeros((1, 1, 6), dtype=mx.float32),
                "translation": mx.zeros((1, 1, 3), dtype=mx.float32),
                "scale": mx.ones((1, 1, 3), dtype=mx.float32),
                "translation_scale": mx.ones((1, 1, 1), dtype=mx.float32),
            },
            metadata={"fixture": True},
        ),
    )
    monkeypatch.setattr(sam3d_inference, "read_sam3d_ss_decoder_config", lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(
        sam3d_inference,
        "load_sam3d_ss_decoder_tensors",
        lambda *_args, **_kwargs: _make_tracked("ss_decoder"),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "run_sam3d_ss_decoder",
        lambda *_args, **_kwargs: Sam3dSSDecoderOutput(
            occupancy=np.ones((1, 1, 1, 1, 1), dtype=np.float32),
            coords_original=slat_coords,
            coords=slat_coords,
            downsample_factor=1,
            metadata={"fixture": True, "coords_count": int(slat_coords.shape[0])},
        ),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "decode_sam3d_scale_shift_invariant_pose",
        lambda *_args, **_kwargs: SimpleNamespace(metadata={"fixture": True}),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "run_sam3d_slat_condition_stack",
        lambda *_args, **_kwargs: Sam3dConditionStackOutput(
            tokens=mx.zeros((1, 2, 1), dtype=mx.float32),
            metadata={"fixture": True},
        ),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "load_sam3d_slat_generator_tensors",
        lambda *_args, **_kwargs: _make_tracked("slat_generator"),
    )
    monkeypatch.setattr(sam3d_inference, "infer_sam3d_slat_flow_config", lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(
        sam3d_inference,
        "run_sam3d_slat_flow",
        lambda *_args, **_kwargs: Sam3dSLatFlowOutput(
            coords=slat_coords,
            feats=mx.ones((2, 1), dtype=mx.float32),
            metadata={"fixture": True},
        ),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "read_sam3d_slat_decoder_config",
        lambda *_args, **_kwargs: Sam3dSLatDecoderConfig(
            resolution=2,
            model_channels=1,
            latent_channels=1,
            num_blocks=0,
            num_heads=1,
            window_size=1,
        ),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "load_sam3d_slat_decoder_tensors",
        lambda *_args, **_kwargs: _make_tracked("gs_decoder"),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "run_sam3d_slat_decoder_network",
        lambda *_args, **_kwargs: mx.zeros((slat_coords.shape[0], 448), dtype=mx.float32),
    )
    monkeypatch.setattr(sam3d_inference, "decode_sam3d_gaussian_fields", spy_decode_gaussians)
    monkeypatch.setattr(
        sam3d_inference,
        "read_sam3d_mesh_decoder_config",
        lambda *_args, **_kwargs: Sam3dMeshDecoderConfig(
            resolution=2,
            model_channels=1,
            latent_channels=1,
            num_blocks=0,
            num_heads=1,
            window_size=1,
            use_color=False,
        ),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "load_sam3d_mesh_decoder_tensors",
        lambda *_args, **_kwargs: _make_tracked("mesh_decoder"),
    )
    monkeypatch.setattr(
        sam3d_inference,
        "run_sam3d_mesh_decoder_features",
        lambda *_args, **_kwargs: Sam3dMeshDecoderFeatureResult(
            coords=np.zeros((1, 4), dtype=np.int32),
            feats=mx.zeros((1, 53), dtype=mx.float32),
            metadata={"fixture": True},
        ),
    )
    monkeypatch.setattr(sam3d_inference, "extract_sam3d_mesh_from_features", spy_extract_mesh)

    pipeline = Sam3dInferencePipeline(weights)
    result = pipeline.generate_gaussians_ply(
        image,
        mask_path=mask,
        pointmap_path=pointmap_path,
        output_path="outputs/sam3d/gaussians.ply",
        glb_output_path="outputs/sam3d/mesh.glb",
        glb_postprocess="basic",
        glb_texture="none",
        stage1_steps=1,
        stage2_steps=1,
    )

    assert result.trace.ready is True, result.trace.blocker
    assert alive_at_load["ss_generator"]["ss_condition"] is False
    assert alive_at_load["ss_decoder"]["ss_generator"] is False
    assert alive_at_load["slat_condition"]["ss_decoder"] is False
    assert alive_at_load["slat_generator"]["slat_condition"] is False
    assert alive_at_load["gs_decoder"]["slat_generator"] is False
    assert alive_at_load["mesh_decoder"]["gs_decoder"] is False
    assert alive_at_load["mesh_decoder"]["gaussian_fields"] is False
    assert alive_at_load["extract_mesh"]["mesh_decoder"] is False
    assert len(clear_events) >= 7
