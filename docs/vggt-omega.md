# VGGT-Omega MLX Pipeline

`mlx-spatial` includes a Torch-free MLX inference pipeline for Meta's [`facebook/VGGT-Omega`](https://huggingface.co/facebook/VGGT-Omega) (`vggt_omega_1b_512.pt`, 1.14B parameters). It streams tensors straight from the official `.pt` ZIP archive in RAM via single-open `os.pread` reads without writing duplicate safetensors or quantized shadow files to SSD.

## Checkpoint Setup & Access

`facebook/VGGT-Omega` is a gated Hugging Face repository distributed under the [FAIR Noncommercial Research License](https://huggingface.co/facebook/VGGT-Omega). Request access on Hugging Face and authenticate with `hf auth login`, then download the checkpoint into your local weights root (outside Git, symlinked under `weights/vggt-omega`):

```bash
uv run mlx-spatial-vggt-omega download-command
uv run mlx-spatial-vggt-omega validate
uv run mlx-spatial-vggt-omega inspect
```

`inspect` validates the ZIP central directory and infers the full model configuration (1,411 tensors, 1,144,059,977 parameters) without reading tensor payloads from disk.

## Architecture Summary

1. **Streaming Torch-Free Loader (`torch_checkpoint.py`):** `open_torch_zip_checkpoint` parses `data.pkl` once per run and reads uncompressed (`ZIP_STORED`) tensor storages via `os.pread` (bypassing `ZipExtFile` / `zlib.crc32` with zero `mmap` lifetime risk), supporting `FloatStorage`, `HalfStorage`, `BFloat16Storage`, and integer/bool storages. Tensors are cast or quantized on the fly and materialized in 16-tensor `mx.eval()` batches followed by `clear_mlx_cache()`.
2. **DINOv3 Patch Stem + Alternating Aggregator + Custom Metal Kernels (`vggt_omega_aggregator.py`, `vggt_omega_metal.py`, `vggt_omega_layers.py`):**
   - `Conv2d(3 -> 1024, k=16, s=16)` in NHWC followed by 24 DINOv3 blocks with 2D RoPE (`normalize_coords="max"`, `float32` `periods`) and 5 prefix tokens (`cls` + 4 storage tokens).
   - 24 alternating `frame_blocks` (QK-norm in `float32` before 2D RoPE, 17 prefix tokens) and `inter_frame_blocks` (no RoPE, register-only bypass at layers `2, 6, 9, 14, 20`, global attention on the remaining 19 layers).
   - Compile-once custom Metal kernel `mlx_spatial_vggt_omega_qkv_prep_d64` fuses `qkv` Q/K gather, register-resident `fp32` `simd_sum` QK-LayerNorm, and prefix-skipping 2D RoPE directly across all 72 `head_dim=64` aggregator blocks while keeping `V` as a zero-copy strided view (delivering `6.0x–8.9x` op speedup and `-256 MB` lower aggregator peak VRAM, with transparent pure-MLX fallback on CPU or `head_dim != 64`).
   - Global SDPA engages query chunking (`VGGT_OMEGA_QUERY_CHUNK_THRESHOLD = 65536`) automatically on unwindowed `S >= 64` runs so macOS IOGPU command buffers stay within watchdog limits.
   - Frame-independent `patch_embed` and `frame_blocks` automatically tile across `frame_batch_size` (default `16`) so stem activation memory stays $O(1)$ on long sequences. `encode_patches` + `forward_from_patches` allow sliding-window runs to execute DINOv3 once globally over all `S` frames.
   - `LinearKMaskedBias` folds `bias * bias_mask` once at load time (zeroing aggregator `qkv` biases and masking the `K` slice in `camera_head.trunk`).
   - Residual streams accumulate in `float32`, while attention and matmuls run in `bfloat16` or INT8 affine `quantized_matmul` directly through `mx.fast.scaled_dot_product_attention`. Cached layers `(4, 11, 17, 23)` are stored in `bfloat16` (matching `fp32` cache accuracy within `0.001°` rotation error while halving cache RAM).
3. **Heads, Geometry & Export (`vggt_omega_heads.py`, `vggt_omega_geometry.py`, `vggt_omega_export.py`, `vggt_omega_scene_glb.py`, `vggt_omega_colmap.py`):**
   - `CameraHead`: 4 cross-frame attention blocks over the 17 camera/register tokens (`bfloat16` under `bf16`/`int8-backbone`, INT8 NAX under `int8-trunk`, `float32` under `fp32`) with `float32` norms and `camera_branch` predicting 9D `[tx, ty, tz, qx, qy, qz, qw, fov_h, fov_w]` (`ReLU(fov) + 0.01`).
   - `DenseHead`: pure NHWC `float32` DPT head using compile-once single-pass Metal `mlx_spatial_vggt_omega_bilinear_nhwc` (`10x–15x` faster than 2-pass gather/lerp, saving `840 MB` of transient intermediates per 8 frames), per-run cached UV sinusoidal positional embeddings (`ratio=0.1`), `pixel_shuffle(4)`, `exp` depth, and `1 + exp` confidence, streaming chunks (`frames_chunk_size=2` by default, cutting end-to-end peak VRAM by `2.3 GiB`) directly into pre-allocated NumPy outputs.
   - Geometry uses BLAS batched unprojection (defaulting to COLMAP `pixel_center_offset=0.5`, pass `--pixel-center-offset 0.0` for verbatim `demo_gradio.py` indices), `w >= 0` canonical quaternions, exact processed-to-original intrinsics remapping, and default 3x3 relative depth-discontinuity ("flying pixel") filtering (`--edge-rtol 0.03`).
   - Exporting runs single-pass point selection once per run and writes `cameras.json` (with `extrinsics_w2c_3x4`, `extrinsics_c2w_4x4`, `crop_box_xyxy`, `pad_top_left_hw`, and video timestamps when applicable), index-first stratified binary colored `points.ply`, zero-dependency glTF 2.0 `scene.glb` (enabled by default, disable via `--no-glb`), optional compressed `scene.npz` (opt-in via `--export-npz`; `--no-npz` kept as a backward-compatible no-op), optional COLMAP sparse output under `colmap/sparse/0/` (`--export-colmap`), and `trace.json`.
   - When `--export-npz` (`export_npz=True`) is enabled, `scene.npz` is written atomically via `np.savez_compressed`, stores `images` compactly as `uint8` (`0..255`), records `pixel_center_offset` (`float32`), and omits recomputable `world_points`. Reconstruct `world_points` deterministically from `scene.npz` with `unproject_depth_to_world_points(bundle["depth"], bundle["extrinsics"], bundle["intrinsics"], pixel_center_offset=float(bundle["pixel_center_offset"]))`.

## Zero-SSD Video Ingestion & Long-Sequence Sliding-Window Sim(3) (`S=64..256+`)

- **Direct Video Input (`vggt_omega_video.py`):**
  - Pass a single `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, or `.m4v` file directly to `reconstruct` or `calibrate`.
  - Streams raw `rgb24` frames directly from `ffmpeg` into a single reusable raw buffer and writes resized frames straight into a single pre-allocated `float32` NHWC batch (never writing extracted PNGs to SSD and avoiding a parallel `uint8` + `float32` ingest peak), probes `Display Matrix` rotation via `ffprobe` for exact portrait phone orientation (`-autorotate` when `exif_transpose=True`, `-noautorotate` when `--no-exif-transpose`), and applies Pillow bicubic patch-aligned resizing matching image ingestion bit for bit.
  - Sampling flags: `--video-fps`, `--stride`, `--max-frames` (video defaults to `DEFAULT_VIDEO_MAX_FRAMES = 300`; pass `--max-frames 0` / `max_frames=0` for unlimited decoding, logged and recorded in `trace.json`), `--start-sec`, `--end-sec`. When `ffmpeg`/`ffprobe` is missing, `reconstruct` returns a structured `VggtOmegaBlocker(stage="video")` before touching checkpoints.
- **Overlapping Sliding-Window `Sim(3)` Stitching (`vggt_omega_stitch.py`):**
  - Global attention on Apple M5 Max hits the SLC working-set cliff above `S=32` (`2.52x` SDPA slowdown at `S=40`). For long sequences (`S >= 48`), enable `--window-size 24` (with automatic `--window-overlap 6`, or override explicitly).
  - Runs frame-independent DINOv3 `patch_embed` once per frame in disjoint frame chunks across all `S` frames, then runs alternating attention + heads per full-size overlapping window. With `--staged-unload` (`staged_unload=True`), `patch_embed` weights and Metal cache are unloaded immediately after patch encoding (before loading `camera_head` and `dense_head`), consumed `patch_tokens` chunks and per-window `cached_tokens` are freed between windows with `clear_mlx_cache()`, and remaining trunk/head weights unload once stitching finishes.
  - Aligns each consecutive window onto the global canvas via log-compressed confidence-weighted Umeyama `Sim(3)` + Huber/Tukey IRLS (`float64`) with deterministic 2-tier camera fallback (`camera_sim3` -> `camera_se3_scale`), per-frame interior midpoint handoff (zero depth ghosting and zero COLMAP reprojection bias), and per-window alignment metrics logged in `trace.json`.

## Scene GLB & COLMAP Export

When `--output-dir` is passed, `mlx-spatial-vggt-omega reconstruct` writes two downstream-ready scene exports alongside `cameras.json` and `points.ply` (plus optional `--export-npz` `scene.npz`):

- **Scene `.glb` (`scene.glb`, default on, `--no-glb` to skip):**
  - Pure-NumPy glTF 2.0 binary file with zero third-party mesh dependencies (`KHR_materials_unlit` declared in `extensionsUsed`).
  - Converts OpenCV right-handed Y-down world coordinates into glTF 2.0 right-handed Y-up (`(x, -y, -z)`, `det = +1`). Pass `--align-to-frame0` to place camera 0 at `(0, 0, 0)` looking along `-Z` with `+Y` up.
  - Combines a `PointCloud` (`mode=0 POINTS`, 4-byte-aligned linear RGB `COLOR_0` via IEC 61966-2-1 EOTF) and `CameraFrustums` (`mode=4 TRIANGLES`: translucent 5-vertex pyramid walls plus solid 3D triangular-prism struts and a top-edge up-orientation fin colored across a 16-stop Turbo ramp). Each frustum uses the frame's active unpadded aspect ratio and scales automatically with scene extent (`--frustum-scale`, default `0.05`).
  - **Viewer compatibility:** Three.js, viser, Babylon.js, `<model-viewer>`, and Open3D render both the colored `POINTS` cloud and 3D `CameraFrustums` directly. Blender imports both nodes cleanly (`PointCloud` vertices with linear `Color` attribute and full `CameraFrustums` meshes). macOS Quick Look opens `.usdz` rather than `.glb` directly, and RealityKit/SceneKit skip glTF `mode=0 POINTS` primitives while still displaying the `TRIANGLES` camera frustums.
- **COLMAP Sparse Reconstruction (`colmap/sparse/0/`, opt-in via `--export-colmap`):**
  - Writes standard text and PLY artifacts directly consumable by Brush, gsplat, Nerfstudio, official `gaussian-splatting`, and Postshot:
    - `cameras.txt`: 1-indexed `PINHOLE` cameras remapped to `--colmap-space original` (default, inverting center-padding, bicubic patch-16 resizing, and aspect cropping back to each frame's post-EXIF original `(H, W)`) or `--colmap-space processed` (matching the padded `processed_size` canvas). Both modes compensate `pixel_center_offset` (`0.5` or `0.0`) exactly into COLMAP's `+0.5` pixel-center convention.
    - `images.txt`: 1-indexed OpenCV camera-from-world extrinsics with scalar-first `QW QX QY QZ` unit quaternions, collision-free POSIX relative names, and the required blank `POINTS2D[]` line per image.
    - `points3D.txt` and `points3D.ply`: the exact same filtered point cloud (`points3D.ply` includes zero `nx, ny, nz` float normals at 27 bytes/point for official 3DGS `fetchPly()` compatibility).
    - **Materializing PNGs from video for 3DGS / Brush / Nerfstudio:** Zero-SSD video mode intentionally skips writing PNG frames while naming cameras `frame_000000.png .. frame_NNNNNN.png` (0-indexed) in `images.txt`. Because `ffmpeg`'s `%06d` output defaults to `-start_number 1`, pass `-start_number 0` with the exact same sampling flags (`-autorotate` / `-noautorotate`, `-ss`, `-t`, `-vf`, `-fps_mode passthrough`, `-frames:v`) to avoid a 1-frame pose shift:

      ```bash
      mkdir -p outputs/vggt-omega/video_demo/colmap/images
      ffmpeg -autorotate -i path/to/clip.mov \
        -vf "fps=2.0" -fps_mode passthrough -frames:v 128 \
        -start_number 0 outputs/vggt-omega/video_demo/colmap/images/frame_%06d.png
      ```

## Runtime Mixed Precision & In-RAM INT8 Calibration

All precision modes stream straight from `vggt_omega_1b_512.pt` in RAM with zero SSD weight duplication:

- `bf16`: `bfloat16` aggregator and `camera_head.trunk` with `float32` norms, residuals, `camera_branch`, and `DenseHead` (`2.23 GB` resident weights).
- `int8-backbone`: affine INT8 (`bits=8`, `group_size=64`, `bfloat16` scales) across all 288 aggregator linears, `bfloat16` `camera_head.trunk`, and `float32` heads/norms (`1.44 GB` resident weights).
- `int8-trunk` (recommended 8-bit preset): affine INT8 (`bits=8`, `group_size=64`, `bfloat16` scales) across all 304 Transformer linears (aggregator + `camera_head.trunk`) with `float32` norms, residuals, `camera_branch`, and `DenseHead` (`1.26 GB` resident weights).
- `fp32`: full `float32` reference mode for calibration.
- **Per-layer surgical overrides:** pass `--exempt-prefixes` (keep matching layers in `bfloat16`) or `--fp32-prefixes` (promote specific accuracy-critical layers to `float32`, e.g., `aggregator.patch_embed.blocks.0.,aggregator.patch_embed.blocks.1.`).

All INT8 modes enforce `bfloat16` scales and `group_size` in `{64, 128}` so standard MLX `mx.quantized_matmul` runs on PyPI `mlx>=0.32.5` and automatically dispatches Apple M5 Max INT8 NAX (`qmm_int_nax`) on local MLX builds. `float16` scales are excluded because real 1B activations in `patch_embed.blocks.0.mlp.fc2` already exceed `46,500` (near the `65,504` `float16` ceiling).

### Measured Real-Weight Calibration v2 (Apple M5 Max, `.local-dev` MLX)

Measured on `weights/vggt-omega/vggt_omega_1b_512.pt` at 512px (`balanced` mode, zero SSD writes, including `patch.1`, register-only `inter.2`, and `camera.0` / `camera.3` probes):

| Scene (vs `fp32`) | Mode (`gs=64`) | Attn KLD (`p1` / `cam0`) | Prefix / Patch Cos | Conf Mask IoU | Rot Error (deg) | Depth AbsRel | Depth delta < 1.05 | WP nRMSE | Normal Cos | Staged Peak MLX |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `desk` 2 views | `bf16` | 0.0196 (`0.202` / `0.0007`) | 0.99995 / 0.9891 | 0.9971 | 0.055 | 0.00464 | 99.60% | 0.0303 | 0.9975 | 2.36 GB |
| `desk` 2 views | `int8-backbone` | 0.0277 (`0.257` / `0.0006`) | 0.99994 / 0.9807 | 0.9953 | 0.090 | 0.00289 | 99.38% | 0.0391 | 0.9963 | 2.08 GB |
| `desk` 2 views | `int8-trunk` | 0.0278 (`0.257` / `0.0024`) | 0.99994 / 0.9807 | 0.9953 | 0.057 | 0.00289 | 99.38% | 0.0392 | 0.9963 | 2.08 GB |
| `small-room` 4 views | `bf16` | 0.0401 (`0.389` / `0.0034`) | 0.99991 / 0.9869 | 0.9839 | 0.089 | 0.00644 | 100.0% | 0.0178 | 0.9994 | 2.95 GB |
| `small-room` 4 views | `int8-trunk` | 0.0557 (`0.516` / `0.0038`) | 0.99989 / 0.9782 | 0.9846 | 0.156 | 0.00980 | 99.99% | 0.0228 | 0.9992 | 2.86 GB |
| `small-room` 4 views | `int8-trunk` + `fp32(patch.0+1)` | 0.0198 (`0.117` / `0.0030`) | 0.99988 / 0.9820 | 0.9825 | 0.146 | 0.00516 | 99.99% | 0.0195 | 0.9992 | 2.86 GB |

On 16 views (`small-room-16`, `416x624`) with `int8-trunk` (`staged_unload=True`, custom Metal kernels, and default `frames_chunk_size=2`), full cold end-to-end reconstruction plus `cameras.json`, optional `--export-npz` `scene.npz`, 500K `depth_edge`-filtered binary `points.ply`, `scene.glb`, and `trace.json` runs in `5.92s` (`0.68s` cold `.pt` load + INT8 quantization, `4.40s` aggregator, `0.22s` DPT, `0.039s` BLAS unproject, `0.24s` 5-file export with `--export-npz`; default `--output-dir` writes 4 files) at `2.33 GB` peak MLX memory (down from `7.42s` and `4.30 GB` before Metal fusion and `frames_chunk_size=2`).

On a 64-frame real `Small_Room` MP4 (`416x624`, `int8-trunk`, `--window-size 24 --window-overlap 6`, `staged_unload=True`), zero-SSD streaming video decode (`0.46s`), one global `patch_embed` (`3.54s`), 4 overlapping windows with 3 `Sim(3)` alignments (`0.51s`, zero fallbacks, `0.924–1.000` inliers), 500K-point `scene.glb` (`72.2 ms`), and 64-view `colmap/sparse/0/` (`0.00015 px` max original-space reprojection error) complete in `31.98s` at `3.54 GB` peak MLX memory.

## CLI Usage

```bash
# Pure in-RAM reconstruction (no files written unless --output-dir is set)
uv run mlx-spatial-vggt-omega reconstruct path/to/frames --precision int8-trunk

# Reconstruct with surgical fp32 protection, aligned Scene GLB, optional compressed scene.npz, and COLMAP export
uv run mlx-spatial-vggt-omega reconstruct path/to/frames \
  --precision int8-trunk \
  --fp32-prefixes aggregator.patch_embed.blocks.0.,aggregator.patch_embed.blocks.1. \
  --staged-unload \
  --align-to-frame0 \
  --export-npz \
  --export-colmap \
  --colmap-space original \
  --output-dir outputs/vggt-omega/demo

# Long video reconstruction (zero-SSD ffmpeg pipe + sliding-window Sim(3) stitching;
# video defaults to --max-frames 300, pass --max-frames 0 for unlimited)
uv run mlx-spatial-vggt-omega reconstruct path/to/clip.mov \
  --video-fps 2.0 \
  --max-frames 128 \
  --window-size 24 \
  --window-overlap 6 \
  --precision int8-trunk \
  --staged-unload \
  --align-to-frame0 \
  --export-colmap \
  --output-dir outputs/vggt-omega/video_demo

# Run in-RAM Calibration v2 across precisions and group sizes
uv run mlx-spatial-vggt-omega calibrate path/to/frames \
  --reference bf16 \
  --precisions bf16,int8-backbone,int8-trunk \
  --group-sizes 64,128 \
  --max-frames 4
```
