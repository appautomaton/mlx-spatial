# Architecture

`mlx-spatial` is organized as pipeline-specific command surfaces over shared spatial primitives.

## Shared Primitives

- `checkpoint.py`: safetensors inspection and selected tensor loading.
- `model_assets.py`: dependency-light asset manifests and local readiness checks.
- `grid.py`, `ovoxel.py`, `topology.py`, `sparse_conv.py`, `spatial_interp.py`: coordinate, topology, sparse feature movement, and interpolation primitives.
- `gs_rasterize.py` and `metal/gs_rasterize.metal`: Gaussian rasterization CPU reference and Metal-backed runtime path.
- `mesh_to_fdg.py`, `export_utils.py`: mesh and export helpers used by generated geometry paths.

These modules should remain model-neutral unless a pipeline contract requires otherwise.

## SpatialKit Boundary

`mlx_spatial.spatialkit` is an integrated namespace inside the one
`mlx-spatial` distribution, not a separately published package. Its native
sources live under `native/spatialkit/` and its Python orchestration lives under
`src/mlx_spatial/spatialkit/`.

The Python boundary is split by responsibility: `contracts.py` validates the
model-neutral decoded O-Voxel boundary, `export.py` orchestrates conversion,
`uv.py` owns UV mesh generation, `glb.py` owns serialization, `quality.py`
separates model-neutral artifact health from model-specific reference verdicts,
`pixal3d_quality.py` owns measured verdicts and parity gates,
`pixal3d_reporting.py` owns fixture lineage and report summaries. UV unwrap is
implemented by native code; there is no Python xatlas runtime.

SpatialKit owns decoded-field mesh extraction, mesh cleanup and diagnostics,
experimental single-layer QEM conversion, UV generation, Metal PBR texture
baking, and GLB writing. Dense QEM arithmetic and conflict selection use MLX
custom Metal kernels; irregular topology rebuilds use deterministic native C++
multicore code. CUDA implementations are architecture references only and are
never runtime dependencies on Apple Silicon.

Pixal3D and TRELLIS.2 produce the same decoded shape/PBR contract, free
model-stage memory, and call SpatialKit as their only textured GLB exporter. By
default across all unified-memory tiers, they hand a validated in-memory
`DecodedOVoxelInputs` bundle directly to SpatialKit so normal runs avoid
intermediate `.npz` SSD writes. When `--save-decoded` is explicitly passed, they
write `decoded/shape_decoder_fields.npz` and `decoded/texture_decoder_pbr.npz`
to disk before freeing MLX memory. Export quality experiments still operate on
saved decoded directories without rerunning inference.

### Adding An O-Voxel Model

Keep model-specific preprocessing, conditioning, sampling, and decoding in the
model namespace. Reuse the shared export path only when the decoder produces
the documented FlexiDualGrid shape fields and six-channel PBR voxel contract:

1. Check `mlx_memory.should_persist_decoded_ovoxel_artifacts(save_decoded)` and
   either build an in-memory `DecodedOVoxelInputs` bundle with
   `ovoxel_artifacts.build_in_memory_decoded_ovoxel` or write
   `shape_decoder_fields.npz` and `texture_decoder_pbr.npz` with
   `ovoxel_artifacts.py`.
2. Record `model_family` and `source_coordinate_system` in both metadata dicts.
3. Release model tensors and call `mlx_memory.clear_mlx_cache()` before
   CPU/native export work.
4. Call `ovoxel_export.export_ovoxel_glb` instead of adding a model-local mesh,
   UV, texture-bake, or GLB writer.

Models that produce a different representation, such as Gaussian splats or a
scene point bundle, should keep their own typed export boundary instead of
being forced through O-Voxel.

## SAM3D Boundary

Entry point: `mlx_spatial.sam3d:main`, exposed as `mlx-spatial-sam3d`.

Main modules:

- `sam3d_assets.py`: download command, validation, inspection, and conversion to safetensors.
- `sam3d_preprocess.py`: image, mask, crop, pointmap, and official tensor preprocessing.
- `sam3d_moge.py`: MoGe pointmap loading and inference boundary.
- `sam3d_condition.py`, `sam3d_transformer.py`, `sam3d_flow.py`, `sam3d_ss_flow.py`: conditioning and flow model support.
- `sam3d_ss.py`, `sam3d_slat.py`: sparse-structure and SLat stages.
- `sam3d_decoder.py`, `sam3d_gaussian.py`, `sam3d_mesh.py`: decoder and representation outputs.
- `sam3d_export.py`: PLY and GLB export helpers.
- `sam3d_inference.py`: staged orchestration, trace metadata, blockers, quality gates, and final artifacts.

Keep asset conversion, model execution, and export behavior separate. That separation makes source-vs-converted weight audits and reference parity checks tractable.

## TRELLIS.2 Boundary

Entry point: `mlx_spatial.trellis2:main`, exposed as `mlx-spatial-trellis2`.

Main modules:

- `trellis2.py`: CLI command routing and asset helpers.
- `trellis2_preprocess.py`: image preprocessing and optional RMBG alpha generation boundary.
- `trellis2_rmbg.py`, `trellis2_rmbg_forward.py`: local RMBG asset inspection and MLX forward path.
- `trellis2_dinov3.py`, `trellis2_dinov3_forward.py`: DINOv3 asset inspection and conditioning path.
- `trellis2_sparse_structure.py`, `trellis2_slat.py`, `trellis2_forward.py`, `trellis2_decode.py`: staged generation and decode path.
- `trellis2_export.py`: shape-only OBJ and sparse-preview helpers.
- `trellis2_texturing.py`: standalone existing-mesh conditioning before the shared decoded O-Voxel export boundary.
- `trellis2_inference.py`: forward traces, shape generation, textured GLB generation, structured blockers, and runtime options.

TRELLIS.2 uses separate roots for model assets, RMBG, and DINOv3. Keep those dependencies explicit in docs and commands.

## HY-World-2.0 Boundary

Entry point: `mlx_spatial.hyworld2:main`, exposed as `mlx-spatial-hyworld2`.

Main modules:

- `hyworld2_assets.py`: WorldMirror asset validation, config resolution, and checkpoint inspection.
- `hyworld2_preprocess.py`: input preparation.
- `hyworld2_camera.py`, `hyworld2_geometry.py`, `hyworld2_grid.py`: camera, geometry, and positional utilities.
- `hyworld2_layers.py`, `hyworld2_transformer.py`, `hyworld2_vit.py`, `hyworld2_heads.py`: MLX model components.
- `hyworld2_inference.py`: staged reconstruction and trace output.
- `hyworld2_export.py`, `hyworld2_sh.py`: export and spherical harmonics helpers.
- `hyworld2_parity.py`: dev-only tensor bundle comparison against reference outputs.

HY-World parity tooling is a development aid. Do not make reference bundles or vendor code part of package artifacts.

## LiTo Boundary

Entry point: `mlx_spatial.lito:main`, exposed as `mlx-spatial-lito`.

LiTo is a checkpoint-backed image-to-3DGS pipeline for Apple Silicon. The default path validates converted safetensors, preprocesses the input image, runs local MLX image conditioning, DiT sampling, voxel/TRELLIS init-coordinate decode, Gaussian Perceiver decode, and exports a Gaussian Splat PLY. Synthetic source-contract smoke generation remains available behind an explicit CLI flag for framework probes. Mesh extraction is not part of the release runtime contract.

Main modules:

- `lito_assets.py`: Apple CDN checkpoint download command, local `.ckpt` to safetensors conversion, validation, and inspection.
- `lito_condition.py`: source-contract image-conditioning adapter used by synthetic fixture tests.
- `lito_tokenizer.py`: source-contract point-cloud and ray feature tokenizer producing `8192 x 32` latent tokens for fixture tests.
- `lito_dit.py`: MLX flow-matching DiT contract, recommended step count, and LiTo memory-profile definitions.
- `lito_render.py`: LF-conditioned Gaussian adapter around `gs_rasterize.py`.
- `lito_inference.py`: end-to-end orchestration, per-stage metrics, memory thresholds, and export surface.
- `lito_real_backend.py`: checkpoint-backed backend boundary for the direct safetensors-to-MLX path. It has no Torch, CUDA, or vendor runtime dependency. It loads/remaps patch-encoder, DiT, voxel, and Gaussian decoder tensors, runs local conditioning and sampling, decodes Gaussian fields, and writes checkpoint-backed PLY only after a valid Gaussian dict returns.

LiTo reuses `gs_rasterize.py`, `metal/gs_rasterize.metal`, `hyworld2_sh.py`, and camera/export helpers where the contracts are model-neutral. CUDA is not a runtime option. Upstream CUDA, PyTorch, and gsplat paths are static architecture references only; optional Torch/MPS parity stays dev-only and non-blocking.

Local source-contract fixtures under `tests/fixtures/lito/` are deterministic synthetic fixtures, not vendor numerical captures. They lock tensor contracts while keeping vendor checkouts, generated Apple samples, and converted weights out of package artifacts.

## MapAnything Boundary

Entry point: `mlx_spatial.mapanything:main`, exposed as `mlx-spatial-mapanything`.

MapAnything is a checkpoint-backed multi-view scene geometry pipeline. The
supported MLX runtime validates the local `facebook/map-anything` assets,
preprocesses image-only scene views with fixed-mapping DINOv2 normalization,
runs the full DINOv2 encoder, fusion normalization, alternating-attention
info-sharing blocks, dense/pose/scale heads, and writes a scene `.npz` tensor
bundle. Mesh and Gaussian-splat export are downstream visualization/export work,
not part of the runtime contract.

Main modules:

- `mapanything.py`: CLI command routing for download, validate, inspect, and generation.
- `mapanything_assets.py`: local HF asset validation, config parsing, checkpoint inspection, and component routing.
- `mapanything_preprocess.py`: image discovery, fixed-mapping resize/crop, and DINOv2 normalization.
- `mapanything_model.py`: DINOv2 encoder and info-sharing MLX forward path.
- `mapanything_heads.py`: fusion norm plus dense, pose, and scale prediction heads.
- `mapanything_geometry.py`: depth, confidence, masks, intrinsics, camera pose, and world-point postprocessing.
- `mapanything_scene.py`: end-to-end scene orchestration, trace metadata, blockers, and `.npz` writing.
- `mapanything_parity.py`: dev-only tensor bundle comparison against Torch reference captures.

The MLX scene output intentionally uses clean top-level keys:
`images`, `depth`, `confidence`, `masks`, `intrinsics`, `camera_poses`,
`extrinsics`, and `world_points`. Torch reference captures from the vendored
pipeline use `scene.*` prefixes for the same semantic tensors. Torch,
TorchVision, UniCeption, OpenCV, and vendor Python imports are not part of this
project environment. Any new upstream capture must run in a separate reference
environment.

## Pixal3D Boundary

Entry point: `mlx_spatial.pixal3d:main`, exposed as `mlx-spatial-pixal3d`.

Pixal3D is a projection-conditioned image-to-3D implementation track. The
runtime currently validates TencentARC Pixal3D assets, derives camera params
from the existing converted MLX MoGe pointmap/intrinsics runtime when manual
FOV is omitted, preserves manual-FOV camera params as an override, runs
sparse-stage DINOv3 hidden-state extraction through the shared MLX DINOv3
helper, builds view-aligned projection conditioning, supports
`image_attn_mode="proj"` in the shared sparse-structure and SLat flow
boundaries, can execute the sparse FlowEuler probe when assets are mapped,
extracts sparse decoder coordinates when compatible sparse decoder assets are
available, builds coordinate-sampled MLX NAF projections from converted local
NAF weights, runs the 512 and 1024 shape SLat probes, upsamples guarded HR
coordinates through the shared shape decoder helper, runs the 1024 texture SLat
probe, runs shared shape/texture decoder execution, reuses shared mesh
extraction and texture baking, records cascade stage plans, and writes a
Pixal3D-labeled textured GLB (keeping decoded O-Voxel buffers in memory by
default across all unified-memory tiers, persisting `decoded/*.npz` only when
`--save-decoded` is requested, and persisting debug stage `.npz` files only
when `--save-intermediates` is requested). The auto-camera path is MoGe-derived through the
available converted runtime and does not claim exact upstream MoGe v2 parity.

Main modules:

- `pixal3d.py`: CLI command routing for download, validate, inspect, probe, and generation.
- `pixal3d_assets.py`: upstream asset manifest, pipeline config parsing, checkpoint probes, and license/access note.
- `pixal3d_camera.py`: upstream-compatible MoGe-intrinsics and manual-FOV camera math, cascade HR token planning, and HR coordinate selection.
- `pixal3d_projection.py`: projection grid, front-view transform, FOV projection, feature sampling, coordinate-indexed feature selection, and explicit NAF map override support.
- `naf.py`: converted NAF safetensors loading, image encoder/RoPE, and coordinate-sampled neighborhood attention without Torch or NATTEN runtime imports.
- `pixal3d_export.py`: intermediate projection, sparse-coordinate, HR-coordinate, shape-SLat, texture-SLat, and compatibility wrappers for the shared decoded O-Voxel artifact writers.
- `pixal3d_inference.py`: staged orchestration, trace metadata, memory snapshots, export settings, and blockers.
- `pixal3d_parity.py`: dev-only reference bundle helpers gated away from runtime imports.

Pixal3D reuses `trellis2_sparse_structure.py`, `trellis2_slat.py`, and
`trellis2_decode.py` for shared flow and decoder math. Both pipelines then
converge on `ovoxel_artifacts.py`, `ovoxel_export.py`, and SpatialKit; decoded
metadata preserves model-specific coordinate systems and GLB labels.

## VGGT-Omega Boundary

Entry point: `mlx_spatial.vggt_omega:main`, exposed as `mlx-spatial-vggt-omega`.

VGGT-Omega is a Torch-free multi-view camera, depth, and point-cloud pipeline
that streams tensors directly from the official `facebook/VGGT-Omega` `.pt`
archive via `torch_checkpoint.iter_torch_zip_tensors` with optional in-RAM INT8
affine quantization (`bfloat16` scales, `group_size=64` or `128`) so no
quantized shadow checkpoint is written to SSD. See `docs/vggt-omega.md` for
calibration measurements and CLI usage.

Main modules:

- `vggt_omega.py`: CLI command routing for download, validate, inspect, reconstruct, and calibrate.
- `vggt_omega_assets.py`: header-only `.pt` validation, component inventory, and architecture inference.
- `vggt_omega_preprocess.py`: image discovery, alpha-over-white compositing, aspect cropping, patch-16 resizing, and white center padding.
- `vggt_omega_video.py`: zero-SSD `ffprobe`/`ffmpeg` streaming video ingestion with DisplayMatrix rotation handling and Pillow-parity resizing.
- `vggt_omega_quant.py`: runtime precision resolver, 16-bit-scale INT8 NAX linear quantizer, and linear dispatch.
- `vggt_omega_metal.py`: compile-once `mx.fast.metal_kernel` fused QK-Norm+RoPE (`head_dim=64`) and single-pass NHWC 2D bilinear resize kernels with CPU/fallback guards.
- `vggt_omega_layers.py`: `mx.fast.layer_norm`, 2D RoPE with `normalize_coords="max"`, `SelfAttentionBlock`, Metal-accelerated NHWC bilinear resize, `pixel_shuffle_nhwc`, and DPT UV embeddings.
- `vggt_omega_aggregator.py`: streaming DINOv3 patch encoder (`encode_patches`) and 24-layer alternating frame/inter-frame aggregator (`forward_from_patches`) with register-only bypass.
- `vggt_omega_heads.py`: streaming `CameraHead` and pure NHWC `float32` DPT `DenseHead` (`frames_chunk_size=2` default).
- `vggt_omega_geometry.py`: quaternion/matrix conversion, 9D pose decoding, SE(3) inversion, depth unprojection, confidence masking, and COLMAP intrinsics remapping.
- `vggt_omega_stitch.py`: overlapping sliding-window planner, log-weighted Umeyama + Huber/Tukey IRLS `Sim(3)` solver, 2-tier camera fallback, and exact window transform/midpoint handoff.
- `vggt_omega_export.py`: `cameras.json`, `trace.json`, optional compressed `scene.npz` (`--export-npz`), shared single-pass point selection, and binary colored `.ply` point-cloud writers.
- `vggt_omega_scene_glb.py`: zero-dependency glTF 2.0 Scene `.glb` exporter combining linear-RGB colored point clouds with 3D Turbo-colored camera frustums.
- `vggt_omega_colmap.py`: standard COLMAP sparse reconstruction exporter (`colmap/sparse/0/{cameras.txt,images.txt,points3D.txt,points3D.ply}`) for 3DGS and NeRF toolchains.
- `vggt_omega_inference.py`: staged pipeline orchestration, optional `staged_unload` memory release, trace snapshots, and artifact export.
- `vggt_omega_calibration.py`: zero-SSD sequential in-RAM KLD and 3D geometry calibration across precision candidates.

## CLI And Script Split

Package CLIs under `[project.scripts]` are the supported runtime surfaces. Repository scripts under `scripts/` are readable wrappers and maintenance tools that encode recommended settings for users and maintainers.

Add a script only when it is reusable, has argparse help, writes under `outputs/` by default, and does not depend on hidden local session state.

## Local Asset Rule

The package can inspect, validate, convert, and run local model assets, but the source distribution and wheel must not include:

- `.agent/`, `.antigravitycli/`, `.claude/`, `.codex/`, `.opencode/`
- `weights/`, `inputs/`, `outputs/`, `vendors/`
- `.venv/`, caches, `build/`, `*.egg-info/`, generated probes

The artifact checker in `scripts/packaging/check_release_artifacts.py` enforces this release boundary.
