# VGGT-Omega MLX Pipeline

`mlx-spatial` includes a Torch-free MLX inference pipeline for Meta's `facebook/VGGT-Omega` (`vggt_omega_1b_512.pt`, 1.14B parameters). It streams tensors straight from the official `.pt` ZIP archive in RAM without writing duplicate safetensors or quantized shadow files to SSD.

## Checkpoint Setup

Download the official checkpoint into your local weights root (outside Git, symlinked under `weights/vggt-omega`):

```bash
uv run mlx-spatial-vggt-omega download-command
uv run mlx-spatial-vggt-omega validate
uv run mlx-spatial-vggt-omega inspect
```

`inspect` validates the ZIP central directory and infers the full model configuration (1,411 tensors, 1,144,059,977 parameters) without reading tensor payloads from disk.

## Architecture Summary

1. **Streaming Torch-Free Loader (`torch_checkpoint.py`):** `iter_torch_zip_tensors` reads one uncompressed ZIP member at a time, frees single-reference storages immediately, and materializes MLX buffers in small `mx.eval()` batches so peak load memory stays under ~1.0 GB in `int8-backbone` and ~1.7 GB in `bf16`.
2. **DINOv3 Patch Stem + Alternating Aggregator (`vggt_omega_aggregator.py`):**
   - `Conv2d(3 -> 1024, k=16, s=16)` in NHWC followed by 24 DINOv3 blocks with 2D RoPE (`normalize_coords="max"`, `float32` `periods`) and 5 prefix tokens (`cls` + 4 storage tokens).
   - 24 alternating `frame_blocks` (with QK-norm in `float32` before 2D RoPE, 17 prefix tokens) and `inter_frame_blocks` (no RoPE, register-only bypass at layers `2, 6, 9, 14, 20`, global attention on the remaining 19 layers).
   - `LinearKMaskedBias` weights fold `bias * bias_mask` once at load time (zeroing all aggregator `qkv` biases and masking the `K` slice in `camera_head.trunk`).
   - Residual streams accumulate in `float32` while matrix multiplications and `mx.fast.scaled_dot_product_attention` run in `bfloat16` or INT8 affine `quantized_matmul`.
3. **Heads & Geometry (`vggt_omega_heads.py`, `vggt_omega_geometry.py`):**
   - `CameraHead`: 4 cross-frame attention blocks over the 17 camera/register tokens predicting 9D `[tx, ty, tz, qx, qy, qz, qw, fov_h, fov_w]` with `ReLU(fov) + 0.01`, decoded to OpenCV camera-from-world `(3, 4)` extrinsics and `(3, 3)` intrinsics.
   - `DenseHead`: pure NHWC `float32` DPT head over cached layers `(4, 11, 17, 23)` with separable 1D bilinear interpolation (`align_corners=True`), UV sinusoidal positional embeddings (`ratio=0.1`), `pixel_shuffle(4)`, `exp` depth, and `1 + exp` confidence, chunked across frames.
   - Unprojection defaults to COLMAP pixel centers (`pixel_center_offset=0.5`, matching `training/losses/unprojection.py` and `(cx, cy) = (W/2, H/2)`). Pass `--pixel-center-offset 0.0` to match upstream `demo_gradio.py` integer pixel indices.

## Runtime Precision & In-RAM INT8 Calibration

All precision modes stream straight from `vggt_omega_1b_512.pt` in RAM:

- `bf16` (default): `bfloat16` aggregator compute with `float32` residuals and `float32` heads, matching upstream CUDA autocast.
- `int8-backbone`: runtime `mx.quantize(..., bits=8, group_size=64, mode="affine")` with `bfloat16` scales across all 288 aggregator linear matrices. Keeps `patch_embed.proj`, norms, LayerScale, RoPE, `camera_head`, and `dense_head` unquantized.
- `int8-trunk`: extends `int8-backbone` to the 16 `camera_head.trunk` linear matrices (304 quantized matrices total).
- `fp32`: full `float32` reference mode for calibration.

All INT8 modes use `bfloat16` scales (`group_size=64` or `128`) so standard MLX `mx.quantized_matmul` runs on PyPI `mlx>=0.32.5` and automatically dispatches Apple M5 Max INT8 NAX kernels on local MLX builds. `float16` scales are intentionally excluded because real 1B checkpoint activations in `patch_embed.blocks.0.mlp.fc2` already exceed `46,500` (near the `65,504` `float16` ceiling).

### Measured Real-Weight Calibration (Apple M5 Max, `.local-dev` MLX)

Measured on `weights/vggt-omega/vggt_omega_1b_512.pt` at 512px (`balanced` mode, zero SSD writes):

| Scene & Reference | Precision (`gs`) | Attn KLD (mean / max) | Conf Spatial KLD | Token Cosine | Rot Error (deg) | Depth AbsRel | Depth delta < 1.05 | World-Point RMSE | Normal Cosine | Peak MLX |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `desk` 2 views vs `fp32` | `bf16` | 0.00395 / 0.01395 | 0.000084 | 0.98972 | 0.054 | 0.00464 | 99.60% | 0.0281 | 0.9975 | 2.38 GB |
| `desk` 2 views vs `fp32` | `int8-backbone` (64) | 0.01156 / 0.03046 | 0.000153 | 0.98176 | 0.078 | 0.00289 | 99.38% | 0.0364 | 0.9963 | 2.09 GB |
| `desk` 2 views vs `fp32` | `int8-backbone` (128) | 0.01113 / 0.02888 | 0.000330 | 0.98025 | 0.035 | 0.00547 | 98.82% | 0.0853 | 0.9913 | 2.09 GB |
| `desk` 2 views vs `fp32` | `int8-trunk` (64) | 0.01156 / 0.03046 | 0.000153 | 0.98176 | 0.057 | 0.00289 | 99.38% | 0.0364 | 0.9963 | 2.09 GB |
| `small-room` 4 views vs `bf16` | `int8-backbone` (64) | 0.01319 / 0.03489 | 0.000054 | 0.98348 | 0.161 | 0.00481 | 99.99% | 0.0053 | 0.9996 | 2.85 GB |
| `small-room` 4 views vs `bf16` | `int8-trunk` (64) | 0.01319 / 0.03489 | 0.000054 | 0.98348 | 0.178 | 0.00481 | 99.99% | 0.0052 | 0.9996 | 2.85 GB |

`int8-backbone` (`group_size=64`) reduces aggregator active weight memory by 45% (`1.76 GB -> 0.96 GB`), matches or beats `bf16` latency on M5 Max across 2 to 16 views (e.g., `1.99s` vs `2.39s` warm aggregator at 8 views, `2.53 GB` vs `3.23 GB` peak MLX), and keeps `depth delta < 1.05` above `99.3%` and surface normal cosine similarity above `0.996`.

## CLI Usage

```bash
# Pure in-RAM reconstruction (no files written unless --output-dir is set)
uv run mlx-spatial-vggt-omega reconstruct path/to/frames --precision int8-backbone

# Reconstruct and export cameras.json, scene.npz, and binary colored points.ply
uv run mlx-spatial-vggt-omega reconstruct path/to/frames \
  --precision int8-backbone \
  --staged-unload \
  --output-dir outputs/vggt-omega/demo

# Run in-RAM KLD and 3D geometry calibration across precision modes
uv run mlx-spatial-vggt-omega calibrate path/to/frames \
  --reference bf16 \
  --precisions bf16,int8-backbone,int8-trunk \
  --max-frames 4
```
