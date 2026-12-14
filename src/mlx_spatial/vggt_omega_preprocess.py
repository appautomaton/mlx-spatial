"""VGGT-Omega image discovery and upstream-compatible streaming preprocessing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

VGGT_OMEGA_IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png", ".webp", ".bmp")
VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION = 512
VGGT_OMEGA_DEFAULT_PATCH_SIZE = 16
VGGT_OMEGA_RESIZE_MODES = ("balanced", "max_size")
VGGT_OMEGA_MIN_ASPECT_RATIO = 0.5
VGGT_OMEGA_MAX_ASPECT_RATIO = 2.0

_NATURAL_SORT_RE = re.compile(r"(\d+)")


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
    crop_boxes_xyxy: tuple[tuple[int, int, int, int], ...] = ()
    pad_top_left_hw: tuple[tuple[int, int], ...] = ()
    exif_transposed: bool = True
    source_type: str = "images"
    source_video_path: Path | None = None
    frame_timestamps_s: tuple[float, ...] = ()

    @property
    def frame_count(self) -> int:
        return int(self.images_nhwc.shape[0])


def _natural_sort_key(path: Path) -> tuple[tuple[int, int | str], ...]:
    parts = _NATURAL_SORT_RE.split(path.name.lower())
    tokens = [(0, int(part)) if part.isdigit() else (1, part) for part in parts if part]
    tokens.append((2, path.name))
    return tuple(tokens)


def discover_vggt_omega_images(
    inputs: str | Path | Sequence[str | Path],
    *,
    stride: int = 1,
    max_frames: int | None = None,
) -> tuple[Path, ...]:
    """Resolve one file, a directory of images, or an explicit path list.

    Directory discovery skips hidden dotfiles (such as macOS AppleDouble `._*.jpg`)
    and uses natural filename ordering so `frame_2.png` precedes `frame_10.png`.
    """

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
                (
                    candidate
                    for candidate in path.iterdir()
                    if candidate.is_file()
                    and not candidate.name.startswith(".")
                    and candidate.suffix.lower() in VGGT_OMEGA_IMAGE_EXTENSIONS
                ),
                key=_natural_sort_key,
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


def compute_vggt_omega_crop_box_xyxy(width: int, height: int) -> tuple[int, int, int, int]:
    """Compute center crop box `(left, top, right, bottom)` clamping `H / W` into `[0.5, 2.0]`."""

    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {(height, width)}")
    aspect_ratio = height / width
    if aspect_ratio > VGGT_OMEGA_MAX_ASPECT_RATIO:
        new_height = max(1, int(width * VGGT_OMEGA_MAX_ASPECT_RATIO))
        top = (height - new_height) // 2
        return (0, top, width, top + new_height)
    if aspect_ratio < VGGT_OMEGA_MIN_ASPECT_RATIO:
        new_width = max(1, int(height / VGGT_OMEGA_MIN_ASPECT_RATIO))
        left = (width - new_width) // 2
        return (left, 0, left + new_width, height)
    return (0, 0, width, height)


def _preprocess_single_pil_image(
    raw_img: Image.Image,
    *,
    image_resolution: int,
    mode: str,
    patch_size: int,
    exif_transpose: bool,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int], tuple[int, int, int, int]]:
    if exif_transpose and raw_img.getexif().get(274, 1) != 1:
        img_in = ImageOps.exif_transpose(raw_img)
    else:
        img_in = raw_img
    orig_w, orig_h = img_in.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"image dimensions must be positive, got {(orig_h, orig_w)}")

    has_alpha = img_in.mode in {"RGBA", "LA", "PA"} or (
        img_in.mode in {"P", "L", "RGB"} and "transparency" in img_in.info
    )
    if has_alpha:
        rgba = img_in if img_in.mode == "RGBA" else img_in.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, rgba).convert("RGB")
    elif img_in.mode == "RGB":
        img = img_in
    else:
        img = img_in.convert("RGB")

    width, height = img.size
    crop_box = compute_vggt_omega_crop_box_xyxy(width, height)
    if crop_box != (0, 0, width, height):
        img = img.crop(crop_box)

    width, height = img.size
    target_h, target_w = compute_vggt_omega_target_size(
        height,
        width,
        image_resolution=image_resolution,
        mode=mode,
        patch_size=patch_size,
    )
    img = img.resize((target_w, target_h), Image.Resampling.BICUBIC)
    arr = np.array(img, dtype=np.float32)
    arr *= np.float32(1.0 / 255.0)
    return arr, (orig_h, orig_w), (target_h, target_w), crop_box


def _assemble_preprocessed_batch(
    processed_arrays: list[np.ndarray],
    resolved_paths: tuple[Path, ...],
    original_sizes: list[tuple[int, int]],
    resized_sizes: list[tuple[int, int]],
    crop_boxes_xyxy: list[tuple[int, int, int, int]],
    *,
    image_resolution: int,
    mode: str,
    patch_size: int,
    exif_transposed: bool = True,
) -> VggtOmegaPreprocessedInput:
    max_height = max(size[0] for size in resized_sizes)
    max_width = max(size[1] for size in resized_sizes)

    batch = np.ones((len(processed_arrays), max_height, max_width, 3), dtype=np.float32)
    valid_masks = np.zeros((len(processed_arrays), max_height, max_width), dtype=np.bool_)
    pad_top_left: list[tuple[int, int]] = []

    for index, (arr, (height, width)) in enumerate(zip(processed_arrays, resized_sizes, strict=True)):
        pad_top = (max_height - height) // 2
        pad_left = (max_width - width) // 2
        batch[index, pad_top : pad_top + height, pad_left : pad_left + width, :] = arr
        valid_masks[index, pad_top : pad_top + height, pad_left : pad_left + width] = True
        pad_top_left.append((pad_top, pad_left))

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
        crop_boxes_xyxy=tuple(crop_boxes_xyxy),
        pad_top_left_hw=tuple(pad_top_left),
        exif_transposed=bool(exif_transposed),
    )


def preprocess_vggt_omega_pil_images(
    images: Sequence[Image.Image],
    *,
    image_paths: Sequence[Path] | None = None,
    image_resolution: int = VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    mode: str = "balanced",
    patch_size: int = VGGT_OMEGA_DEFAULT_PATCH_SIZE,
    exif_transpose: bool = True,
) -> VggtOmegaPreprocessedInput:
    """Preprocess PIL images matching upstream `load_and_preprocess_images`.

    Steps:
    1. Optionally apply EXIF orientation (`exif_transpose=True` prevents rotated phone JPEGs;
       set `False` for verbatim raw-pixel parity).
    2. Alpha-composite RGBA/LA/PA/transparent-palette images onto white, then convert to RGB.
    3. Center-crop extreme aspect ratios (`height / width`) into `[0.5, 2.0]`.
    4. Resize with bicubic filtering to patch-aligned `(H, W)` using `balanced` or `max_size`.
    5. Center-pad mixed-shape batches with constant white (`1.0`) to `(max_H, max_W)`.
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
    crop_boxes: list[tuple[int, int, int, int]] = []

    for raw_img in images:
        arr, orig_hw, target_hw, crop_box = _preprocess_single_pil_image(
            raw_img,
            image_resolution=image_resolution,
            mode=mode,
            patch_size=patch_size,
            exif_transpose=exif_transpose,
        )
        processed_arrays.append(arr)
        original_sizes.append(orig_hw)
        resized_sizes.append(target_hw)
        crop_boxes.append(crop_box)

    return _assemble_preprocessed_batch(
        processed_arrays,
        resolved_paths,
        original_sizes,
        resized_sizes,
        crop_boxes,
        image_resolution=image_resolution,
        mode=mode,
        patch_size=patch_size,
        exif_transposed=exif_transpose,
    )


def load_and_preprocess_vggt_omega_images(
    inputs: str | Path | Sequence[str | Path],
    *,
    image_resolution: int = VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    mode: str = "balanced",
    patch_size: int = VGGT_OMEGA_DEFAULT_PATCH_SIZE,
    stride: int = 1,
    max_frames: int | None = None,
    exif_transpose: bool = True,
) -> VggtOmegaPreprocessedInput:
    """Discover image files from disk and stream-resize one image at a time."""

    paths = discover_vggt_omega_images(inputs, stride=stride, max_frames=max_frames)
    processed_arrays: list[np.ndarray] = []
    original_sizes: list[tuple[int, int]] = []
    resized_sizes: list[tuple[int, int]] = []
    crop_boxes: list[tuple[int, int, int, int]] = []

    for path in paths:
        with Image.open(path) as handle:
            arr, orig_hw, target_hw, crop_box = _preprocess_single_pil_image(
                handle,
                image_resolution=image_resolution,
                mode=mode,
                patch_size=patch_size,
                exif_transpose=exif_transpose,
            )
        processed_arrays.append(arr)
        original_sizes.append(orig_hw)
        resized_sizes.append(target_hw)
        crop_boxes.append(crop_box)

    return _assemble_preprocessed_batch(
        processed_arrays,
        paths,
        original_sizes,
        resized_sizes,
        crop_boxes,
        image_resolution=image_resolution,
        mode=mode,
        patch_size=patch_size,
        exif_transposed=exif_transpose,
    )


__all__ = [
    "VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION",
    "VGGT_OMEGA_DEFAULT_PATCH_SIZE",
    "VGGT_OMEGA_IMAGE_EXTENSIONS",
    "VGGT_OMEGA_MAX_ASPECT_RATIO",
    "VGGT_OMEGA_MIN_ASPECT_RATIO",
    "VGGT_OMEGA_RESIZE_MODES",
    "VggtOmegaPreprocessedInput",
    "compute_vggt_omega_crop_box_xyxy",
    "compute_vggt_omega_target_size",
    "discover_vggt_omega_images",
    "load_and_preprocess_vggt_omega_images",
    "preprocess_vggt_omega_pil_images",
]
