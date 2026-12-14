"""VGGT-Omega image discovery and upstream-compatible preprocessing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

VGGT_OMEGA_IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png", ".webp", ".bmp")
VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION = 512
VGGT_OMEGA_DEFAULT_PATCH_SIZE = 16
VGGT_OMEGA_RESIZE_MODES = ("balanced", "max_size")
VGGT_OMEGA_MIN_ASPECT_RATIO = 0.5
VGGT_OMEGA_MAX_ASPECT_RATIO = 2.0


@dataclass(frozen=True)
class VggtOmegaPreprocessedInput:
    """Preprocessed multi-view image batch ready for MLX NHWC ingestion."""

    image_paths: tuple[Path, ...]
    images_nhwc: np.ndarray
    valid_masks: np.ndarray
    original_sizes: tuple[tuple[int, int], ...]
    resized_sizes: tuple[tuple[int, int], ...]
    processed_size: tuple[int, int]
    patch_grid: tuple[int, int]
    image_resolution: int
    mode: str

    @property
    def frame_count(self) -> int:
        return int(self.images_nhwc.shape[0])


def discover_vggt_omega_images(
    inputs: str | Path | Sequence[str | Path],
    *,
    stride: int = 1,
    max_frames: int | None = None,
) -> tuple[Path, ...]:
    """Resolve one file, a directory of images, or an explicit path list."""

    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive when set, got {max_frames}")

    raw_paths: list[Path] = []
    items: Sequence[str | Path] = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    if not items:
        raise ValueError("at least one input image or directory is required")

    for item in items:
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"VGGT-Omega input path not found: {path}")
        if path.is_dir():
            discovered = sorted(
                candidate
                for candidate in path.iterdir()
                if candidate.is_file() and candidate.suffix.lower() in VGGT_OMEGA_IMAGE_EXTENSIONS
            )
            if not discovered:
                raise ValueError(f"no supported images found in directory: {path}")
            raw_paths.extend(discovered)
        elif path.is_file():
            raw_paths.append(path)
        else:
            raise ValueError(f"unsupported input path: {path}")

    selected = raw_paths[::stride]
    if max_frames is not None:
        selected = selected[:max_frames]
    if not selected:
        raise ValueError("no input images selected after applying stride and max_frames")
    return tuple(selected)


def compute_vggt_omega_target_size(
    height: int,
    width: int,
    *,
    image_resolution: int = VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    mode: str = "balanced",
    patch_size: int = VGGT_OMEGA_DEFAULT_PATCH_SIZE,
) -> tuple[int, int]:
    """Compute patch-aligned `(target_height, target_width)` matching upstream `load_fn.py`."""

    if height <= 0 or width <= 0:
        raise ValueError(f"image dimensions must be positive, got {(height, width)}")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if image_resolution < patch_size or image_resolution % patch_size != 0:
        raise ValueError(
            f"image_resolution must be a positive multiple of patch_size ({patch_size}), "
            f"got {image_resolution}"
        )
    if mode not in VGGT_OMEGA_RESIZE_MODES:
        raise ValueError(f"mode must be one of {VGGT_OMEGA_RESIZE_MODES}, got {mode!r}")

    aspect_ratio = height / width
    if mode == "balanced":
        token_number = (image_resolution // patch_size) ** 2
        width_patches = max(1, int(round(math.sqrt(token_number / aspect_ratio))))
        height_patches = max(1, int(round(token_number / math.sqrt(token_number / aspect_ratio))))
        return height_patches * patch_size, width_patches * patch_size

    if width >= height:
        new_width = image_resolution
        new_height = max(
            patch_size,
            int(round(height * (new_width / width) / patch_size)) * patch_size,
        )
    else:
        new_height = image_resolution
        new_width = max(
            patch_size,
            int(round(width * (new_height / height) / patch_size)) * patch_size,
        )
    return new_height, new_width


def preprocess_vggt_omega_pil_images(
    images: Sequence[Image.Image],
    *,
    image_paths: Sequence[Path] | None = None,
    image_resolution: int = VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    mode: str = "balanced",
    patch_size: int = VGGT_OMEGA_DEFAULT_PATCH_SIZE,
) -> VggtOmegaPreprocessedInput:
    """Preprocess PIL images matching upstream `load_and_preprocess_images` exactly.

    Steps:
    1. Alpha-composite RGBA images onto white, then convert to RGB.
    2. Center-crop extreme aspect ratios (`height / width`) into `[0.5, 2.0]`.
    3. Resize with bicubic filtering to patch-aligned `(H, W)` using `balanced` or `max_size`.
    4. Center-pad mixed-shape batches with constant white (`1.0`) to `(max_H, max_W)`.
    """

    if not images:
        raise ValueError("at least one image is required")
    if image_paths is not None and len(image_paths) != len(images):
        raise ValueError("image_paths length must match images length")

    resolved_paths = (
        tuple(Path(p) for p in image_paths)
        if image_paths is not None
        else tuple(Path(f"<memory:{index}>") for index in range(len(images)))
    )

    processed_arrays: list[np.ndarray] = []
    original_sizes: list[tuple[int, int]] = []
    resized_sizes: list[tuple[int, int]] = []

    for raw_img in images:
        orig_w, orig_h = raw_img.size
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError(f"image dimensions must be positive, got {(orig_h, orig_w)}")
        original_sizes.append((orig_h, orig_w))

        has_alpha = raw_img.mode in {"RGBA", "LA", "PA"} or (
            raw_img.mode == "P" and "transparency" in raw_img.info
        )
        if has_alpha:
            rgba = raw_img if raw_img.mode == "RGBA" else raw_img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            img = raw_img.convert("RGB")

        width, height = img.size
        aspect_ratio = height / width
        if aspect_ratio > VGGT_OMEGA_MAX_ASPECT_RATIO:
            new_height = max(1, int(width * VGGT_OMEGA_MAX_ASPECT_RATIO))
            top = (height - new_height) // 2
            img = img.crop((0, top, width, top + new_height))
        elif aspect_ratio < VGGT_OMEGA_MIN_ASPECT_RATIO:
            new_width = max(1, int(height / VGGT_OMEGA_MIN_ASPECT_RATIO))
            left = (width - new_width) // 2
            img = img.crop((left, 0, left + new_width, height))

        width, height = img.size
        target_h, target_w = compute_vggt_omega_target_size(
            height,
            width,
            image_resolution=image_resolution,
            mode=mode,
            patch_size=patch_size,
        )
        img = img.resize((target_w, target_h), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        processed_arrays.append(arr)
        resized_sizes.append((target_h, target_w))

    max_height = max(size[0] for size in resized_sizes)
    max_width = max(size[1] for size in resized_sizes)

    batch = np.ones((len(processed_arrays), max_height, max_width, 3), dtype=np.float32)
    valid_masks = np.zeros((len(processed_arrays), max_height, max_width), dtype=np.bool_)

    for index, (arr, (height, width)) in enumerate(zip(processed_arrays, resized_sizes, strict=True)):
        pad_top = (max_height - height) // 2
        pad_left = (max_width - width) // 2
        batch[index, pad_top : pad_top + height, pad_left : pad_left + width, :] = arr
        valid_masks[index, pad_top : pad_top + height, pad_left : pad_left + width] = True

    return VggtOmegaPreprocessedInput(
        image_paths=resolved_paths,
        images_nhwc=batch,
        valid_masks=valid_masks,
        original_sizes=tuple(original_sizes),
        resized_sizes=tuple(resized_sizes),
        processed_size=(max_height, max_width),
        patch_grid=(max_height // patch_size, max_width // patch_size),
        image_resolution=image_resolution,
        mode=mode,
    )


def load_and_preprocess_vggt_omega_images(
    inputs: str | Path | Sequence[str | Path],
    *,
    image_resolution: int = VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    mode: str = "balanced",
    patch_size: int = VGGT_OMEGA_DEFAULT_PATCH_SIZE,
    stride: int = 1,
    max_frames: int | None = None,
) -> VggtOmegaPreprocessedInput:
    """Discover image files from disk and preprocess them for VGGT-Omega inference."""

    paths = discover_vggt_omega_images(inputs, stride=stride, max_frames=max_frames)
    loaded: list[Image.Image] = []
    try:
        for path in paths:
            with Image.open(path) as handle:
                loaded.append(handle.copy())
        return preprocess_vggt_omega_pil_images(
            loaded,
            image_paths=paths,
            image_resolution=image_resolution,
            mode=mode,
            patch_size=patch_size,
        )
    finally:
        for img in loaded:
            img.close()


__all__ = [
    "VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION",
    "VGGT_OMEGA_DEFAULT_PATCH_SIZE",
    "VGGT_OMEGA_IMAGE_EXTENSIONS",
    "VGGT_OMEGA_MAX_ASPECT_RATIO",
    "VGGT_OMEGA_MIN_ASPECT_RATIO",
    "VGGT_OMEGA_RESIZE_MODES",
    "VggtOmegaPreprocessedInput",
    "compute_vggt_omega_target_size",
    "discover_vggt_omega_images",
    "load_and_preprocess_vggt_omega_images",
    "preprocess_vggt_omega_pil_images",
]
