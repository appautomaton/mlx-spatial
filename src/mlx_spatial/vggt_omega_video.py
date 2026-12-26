"""Zero-SSD streaming video ingestion for VGGT-Omega via `ffprobe` and `ffmpeg`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import threading

import numpy as np
from PIL import Image

from .vggt_omega_preprocess import (
    VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    VGGT_OMEGA_DEFAULT_PATCH_SIZE,
    VggtOmegaPreprocessedInput,
    compute_vggt_omega_crop_box_xyxy,
    compute_vggt_omega_target_size,
)

VGGT_OMEGA_VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
DEFAULT_VIDEO_MAX_FRAMES = 300
_MAX_UNBOUNDED_INITIAL_CAPACITY = 512
_MAX_STDERR_BYTES = 65_536

logger = logging.getLogger(__name__)


def resolve_video_max_frames(max_frames: int | None) -> tuple[int | None, str]:
    """Resolve `max_frames` into `(effective_limit, policy)` for video ingestion.

    - `None` -> `(DEFAULT_VIDEO_MAX_FRAMES, "default_cap")`
    - `0` -> `(None, "unlimited")`
    - `> 0` -> `(int(max_frames), "explicit_cap")`
    """

    if max_frames is None:
        return (DEFAULT_VIDEO_MAX_FRAMES, "default_cap")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 0:
        raise ValueError(
            f"max_frames must be a non-negative integer when set (pass 0 for unlimited), got {max_frames!r}"
        )
    if max_frames == 0:
        return (None, "unlimited")
    return (int(max_frames), "explicit_cap")


def _estimate_video_frame_capacity(
    info: VggtOmegaVideoInfo,
    *,
    video_fps: float | None,
    stride: int,
    effective_max_frames: int | None,
    start_sec: float | None,
    end_sec: float | None,
) -> int:
    clip_duration: float | None = None
    if start_sec is not None and end_sec is not None:
        clip_duration = max(0.0, end_sec - start_sec)
    elif end_sec is not None:
        clip_duration = min(end_sec, info.duration_s) if info.duration_s is not None else end_sec
    elif start_sec is not None:
        if info.duration_s is not None:
            clip_duration = max(0.0, info.duration_s - start_sec)
    else:
        clip_duration = info.duration_s

    est_raw: int | None = None
    if video_fps is not None and clip_duration is not None:
        est_raw = max(1, math.ceil(clip_duration * video_fps) + 1)
    elif (
        start_sec is None
        and end_sec is None
        and video_fps is None
        and info.frame_count_est is not None
    ):
        est_raw = info.frame_count_est
    elif clip_duration is not None and info.fps is not None:
        est_raw = max(1, math.ceil(clip_duration * info.fps) + 1)

    est_frames = max(1, math.ceil(est_raw / stride)) if est_raw is not None else None
    if effective_max_frames is not None and est_frames is not None:
        return min(effective_max_frames, est_frames)
    if effective_max_frames is not None:
        return min(effective_max_frames, 32)
    if est_frames is not None:
        return min(est_frames, _MAX_UNBOUNDED_INITIAL_CAPACITY)
    return 32


class VggtOmegaVideoDependencyError(RuntimeError):
    """Raised when `ffmpeg` or `ffprobe` is unavailable on `PATH`."""

    def __init__(
        self,
        missing_binaries: Sequence[str],
        *,
        install_hint: str = "Install FFmpeg (macOS Homebrew: `brew install ffmpeg`)",
    ) -> None:
        self.missing_binaries = tuple(missing_binaries)
        self.install_hint = install_hint
        missing_str = ", ".join(self.missing_binaries)
        super().__init__(
            f"VGGT-Omega video ingestion requires {missing_str} on PATH. {install_hint}"
        )


@dataclass(frozen=True)
class VggtOmegaVideoInfo:
    """Probed metadata for a video stream without reading frame payloads."""

    path: Path
    coded_width: int
    coded_height: int
    display_width: int
    display_height: int
    rotation_deg: int
    fps: float | None
    duration_s: float | None
    frame_count_est: int | None
    pix_fmt: str | None
    codec_name: str | None
    format_name: str | None
    stream_index: int = 0


def is_vggt_omega_video_path(path: str | Path) -> bool:
    """Return True if `path` has a supported video container extension."""

    return Path(path).suffix.lower() in VGGT_OMEGA_VIDEO_EXTENSIONS


def resolve_vggt_omega_input_source(
    inputs: str | Path | Sequence[str | Path],
) -> tuple[str, Path | None]:
    """Classify inputs as `('video', Path)` or `('images', None)`.

    Handles both single `str`/`Path` inputs and 1-element CLI `nargs='+'` lists.
    Rejects multiple videos or mixed video + image inputs explicitly.
    """

    items: Sequence[str | Path] = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    if not items:
        raise ValueError("at least one input image, directory, or video file is required")

    video_items = [Path(item) for item in items if is_vggt_omega_video_path(item)]
    if len(items) == 1 and len(video_items) == 1:
        video_path = video_items[0]
        if video_path.is_dir():
            raise ValueError(f"expected a video file, got directory: {video_path}")
        return ("video", video_path)
    if video_items:
        raise ValueError(
            "pass either a single video file or image file(s)/directories, "
            "not multiple or mixed video inputs"
        )
    return ("images", None)


def resolve_ffmpeg_binaries(
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> tuple[str, str]:
    """Locate `ffmpeg` and `ffprobe` executables or raise `VggtOmegaVideoDependencyError`."""

    resolved_ffmpeg = ffmpeg_bin if ffmpeg_bin is not None else shutil.which("ffmpeg")
    resolved_ffprobe = ffprobe_bin if ffprobe_bin is not None else shutil.which("ffprobe")
    missing: list[str] = []
    if not resolved_ffmpeg:
        missing.append("ffmpeg")
    if not resolved_ffprobe:
        missing.append("ffprobe")
    if missing:
        raise VggtOmegaVideoDependencyError(missing)
    assert resolved_ffmpeg is not None and resolved_ffprobe is not None
    return resolved_ffmpeg, resolved_ffprobe


def _parse_rational_fps(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw or raw == "N/A":
        return None
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
        except ValueError:
            return None
        if den <= 0.0 or num <= 0.0 or not math.isfinite(num / den):
            return None
        return num / den
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _parse_optional_positive_float(raw: object) -> float | None:
    if raw is None or raw == "N/A":
        return None
    try:
        val = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _parse_optional_positive_int(raw: object) -> int | None:
    if raw is None or raw == "N/A":
        return None
    try:
        val = int(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _extract_stream_rotation_deg(stream: dict[str, object]) -> float:
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for entry in side_data:
            if not isinstance(entry, dict):
                continue
            sd_type = str(entry.get("side_data_type", "")).lower()
            if "display matrix" in sd_type and "rotation" in entry:
                try:
                    rot = float(entry["rotation"])  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    continue
                if math.isfinite(rot):
                    return rot

    tags = stream.get("tags")
    if isinstance(tags, dict) and "rotate" in tags:
        try:
            rot = float(tags["rotate"])  # type: ignore[arg-type]
            if math.isfinite(rot):
                return rot
        except (TypeError, ValueError):
            pass
    return 0.0


def probe_vggt_omega_video(
    video_path: str | Path,
    *,
    ffprobe_bin: str | None = None,
) -> VggtOmegaVideoInfo:
    """Inspect a video file's dimensions, DisplayMatrix rotation, and timing via `ffprobe`."""

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"VGGT-Omega video file not found: {path}")
    if path.is_dir():
        raise ValueError(f"expected a video file, got directory: {path}")

    if ffprobe_bin is None:
        resolved_ffprobe = shutil.which("ffprobe")
        if not resolved_ffprobe:
            raise VggtOmegaVideoDependencyError(("ffprobe",))
    else:
        resolved_ffprobe = ffprobe_bin

    cmd = [
        resolved_ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        "-i",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffprobe failed on {path}: {err_msg}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path}: {error}") from error

    streams = payload.get("streams")
    if not isinstance(streams, list) or not streams:
        raise ValueError(f"no video stream found in {path}")
    valid_streams = [entry for entry in streams if isinstance(entry, dict)]
    if not valid_streams:
        raise ValueError(f"no video stream found in {path}")

    # Skip embedded cover-art thumbnails (`attached_pic=1`) and prefer the highest-resolution
    # video stream (lowest index on tie), matching ffmpeg's primary video stream selection.
    non_attached = [
        entry
        for entry in valid_streams
        if not (
            isinstance(entry.get("disposition"), dict)
            and int(entry["disposition"].get("attached_pic", 0)) == 1
        )
    ]
    if not non_attached:
        raise ValueError(f"no non-thumbnail video stream found in {path}")
    stream = max(
        non_attached,
        key=lambda entry: (
            (_parse_optional_positive_int(entry.get("width")) or 0)
            * (_parse_optional_positive_int(entry.get("height")) or 0),
            -int(entry.get("index", 0)),
        ),
    )
    stream_index = int(stream.get("index", 0))
    fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}

    coded_w = _parse_optional_positive_int(stream.get("width"))
    coded_h = _parse_optional_positive_int(stream.get("height"))
    if coded_w is None or coded_h is None:
        raise ValueError(f"video stream in {path} has invalid dimensions: {(coded_w, coded_h)}")

    rotation_raw = _extract_stream_rotation_deg(stream)
    swaps_dims = abs((abs(rotation_raw) % 180.0) - 90.0) < 1.0
    display_w, display_h = (coded_h, coded_w) if swaps_dims else (coded_w, coded_h)
    rotation_deg = int(round(rotation_raw)) % 360

    fps = _parse_rational_fps(stream.get("avg_frame_rate"))
    if fps is None:
        fps = _parse_rational_fps(stream.get("r_frame_rate"))
    duration_s = _parse_optional_positive_float(stream.get("duration"))
    if duration_s is None:
        duration_s = _parse_optional_positive_float(fmt.get("duration"))
    frame_count_est = _parse_optional_positive_int(stream.get("nb_frames"))
    if frame_count_est is None and duration_s is not None and fps is not None:
        frame_count_est = max(1, int(round(duration_s * fps)))

    pix_fmt = str(stream["pix_fmt"]) if stream.get("pix_fmt") else None
    codec_name = str(stream["codec_name"]) if stream.get("codec_name") else None
    format_name = str(fmt["format_name"]) if fmt.get("format_name") else None

    return VggtOmegaVideoInfo(
        path=path,
        coded_width=coded_w,
        coded_height=coded_h,
        display_width=display_w,
        display_height=display_h,
        rotation_deg=rotation_deg,
        fps=fps,
        duration_s=duration_s,
        frame_count_est=frame_count_est,
        pix_fmt=pix_fmt,
        codec_name=codec_name,
        format_name=format_name,
        stream_index=stream_index,
    )


def _safe_video_label(name: str) -> str:
    cleaned = "".join(ch for ch in name if ord(ch) >= 32 and ch not in "<>:")
    cleaned = cleaned.strip()
    return cleaned or "video"


def load_and_preprocess_vggt_omega_video(
    video_path: str | Path,
    *,
    image_resolution: int = VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    mode: str = "balanced",
    patch_size: int = VGGT_OMEGA_DEFAULT_PATCH_SIZE,
    video_fps: float | None = None,
    stride: int = 1,
    max_frames: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    exif_transpose: bool = True,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> VggtOmegaPreprocessedInput:
    """Stream video frames from `ffmpeg` directly into RAM with bounded ingest memory.

    Never writes extracted frames to SSD. Defaults to `DEFAULT_VIDEO_MAX_FRAMES` when
    `max_frames is None`; pass `max_frames=0` for unlimited decoding. Streams resized
    frames directly into a single pre-allocated `float32` NHWC buffer without retaining
    a parallel `uint8` frame list, applying the exact same aspect-ratio center crop and
    Pillow bicubic patch-aligned resize as `load_and_preprocess_vggt_omega_images`.
    `frame_timestamps_s` records nominal uniform sampling grid timestamps
    (`start_sec + idx * stride / eff_fps`).
    """

    if video_fps is not None and (not math.isfinite(video_fps) or video_fps <= 0.0):
        raise ValueError(f"video_fps must be finite and positive when set, got {video_fps}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    effective_max_frames, max_frames_policy = resolve_video_max_frames(max_frames)
    if start_sec is not None and (not math.isfinite(start_sec) or start_sec < 0.0):
        raise ValueError(f"start_sec must be finite and non-negative when set, got {start_sec}")
    if end_sec is not None and (not math.isfinite(end_sec) or end_sec <= 0.0):
        raise ValueError(f"end_sec must be finite and positive when set, got {end_sec}")
    if start_sec is not None and end_sec is not None and end_sec <= start_sec:
        raise ValueError(f"end_sec ({end_sec}) must be greater than start_sec ({start_sec})")

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"VGGT-Omega video file not found: {path}")
    if path.is_dir():
        raise ValueError(f"expected a video file, got directory: {path}")

    if max_frames_policy == "unlimited":
        logger.info(
            "VGGT-Omega video ingestion running with unlimited frames (max_frames=0) for %s",
            path,
        )

    resolved_ffmpeg, resolved_ffprobe = resolve_ffmpeg_binaries(
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    info = probe_vggt_omega_video(path, ffprobe_bin=resolved_ffprobe)

    if exif_transpose:
        stream_w, stream_h = info.display_width, info.display_height
    else:
        stream_w, stream_h = info.coded_width, info.coded_height

    crop_box = compute_vggt_omega_crop_box_xyxy(stream_w, stream_h)
    crop_w = crop_box[2] - crop_box[0]
    crop_h = crop_box[3] - crop_box[1]
    target_h, target_w = compute_vggt_omega_target_size(
        crop_h,
        crop_w,
        image_resolution=image_resolution,
        mode=mode,
        patch_size=patch_size,
    )
    needs_crop = crop_box != (0, 0, stream_w, stream_h)

    cmd: list[str] = [
        resolved_ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-autorotate" if exif_transpose else "-noautorotate",
    ]
    if start_sec is not None:
        cmd.extend(["-ss", f"{start_sec:.6f}"])
    cmd.extend(["-i", str(path), "-map", f"0:{info.stream_index}"])
    if end_sec is not None:
        duration = end_sec - (start_sec if start_sec is not None else 0.0)
        cmd.extend(["-t", f"{duration:.6f}"])

    vf_parts: list[str] = []
    if video_fps is not None:
        vf_parts.append(f"fps={video_fps:.9g}")
    if stride > 1:
        vf_parts.append(f"select=not(mod(n\\,{stride}))")
    if vf_parts:
        cmd.extend(["-vf", ",".join(vf_parts)])
    cmd.extend(["-fps_mode", "passthrough"])
    if effective_max_frames is not None:
        cmd.extend(["-frames:v", str(effective_max_frames)])
    cmd.extend(["-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])

    frame_bytes = stream_w * stream_h * 3
    raw_buf = bytearray(frame_bytes)
    raw_view = memoryview(raw_buf)
    initial_cap = _estimate_video_frame_capacity(
        info,
        video_fps=video_fps,
        stride=stride,
        effective_max_frames=effective_max_frames,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    images_nhwc: np.ndarray | None = None
    capacity = 0
    num_frames = 0
    scale_u8 = np.float32(1.0 / 255.0)
    stderr_chunks: list[bytes] = []
    stderr_total = 0

    def _drain_stderr(pipe) -> None:
        nonlocal stderr_total
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                if stderr_total < _MAX_STDERR_BYTES:
                    keep = chunk[: _MAX_STDERR_BYTES - stderr_total]
                    stderr_chunks.append(keep)
                    stderr_total += len(keep)
        finally:
            pipe.close()

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=min(frame_bytes, 4 * 1024 * 1024),
    )
    assert proc.stdout is not None and proc.stderr is not None
    stderr_thread = threading.Thread(
        target=_drain_stderr,
        args=(proc.stderr,),
        name="mlx-spatial-ffmpeg-stderr",
        daemon=True,
    )
    stderr_thread.start()

    reached_eof = False
    stopped_early = False
    try:
        while True:
            offset = 0
            while offset < frame_bytes:
                n_read = proc.stdout.readinto(raw_view[offset:])
                if not n_read:
                    break
                offset += n_read
            if offset == 0:
                reached_eof = True
                break
            if offset < frame_bytes:
                raise RuntimeError(
                    f"truncated raw video frame from ffmpeg on {path}: "
                    f"expected {frame_bytes} bytes ({stream_w}x{stream_h} rgb24), got {offset}"
                )

            pil_img = Image.frombuffer("RGB", (stream_w, stream_h), raw_buf, "raw", "RGB", 0, 1)
            if needs_crop:
                pil_img = pil_img.crop(crop_box)
            resized = pil_img.resize((target_w, target_h), Image.Resampling.BICUBIC)
            if images_nhwc is None:
                capacity = max(1, initial_cap)
                images_nhwc = np.empty((capacity, target_h, target_w, 3), dtype=np.float32)
            elif num_frames >= capacity:
                new_cap = capacity + max(16, capacity // 2)
                if effective_max_frames is not None:
                    new_cap = min(effective_max_frames, new_cap)
                images_nhwc.resize((new_cap, target_h, target_w, 3), refcheck=False)
                capacity = new_cap
            # Stream straight into pre-allocated float32 NHWC without holding a parallel uint8 list.
            images_nhwc[num_frames] = np.asarray(resized, dtype=np.uint8)
            images_nhwc[num_frames] *= scale_u8
            num_frames += 1
            if effective_max_frames is not None and num_frames >= effective_max_frames:
                stopped_early = True
                break
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
        if proc.poll() is None:
            if reached_eof:
                proc.wait()
            else:
                # Terminate on early stop, Exception, OR BaseException (KeyboardInterrupt/SystemExit).
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        stderr_thread.join(timeout=2.0)

    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
    if not stopped_early and proc.returncode not in (0, None):
        raise RuntimeError(
            f"ffmpeg failed decoding {path} (exit {proc.returncode}): {stderr_text or 'unknown error'}"
        )

    if num_frames == 0 or images_nhwc is None:
        detail = f": {stderr_text}" if stderr_text else ""
        raise ValueError(f"no video frames decoded from {path}{detail}")

    if num_frames < capacity:
        images_nhwc.resize((num_frames, target_h, target_w, 3), refcheck=False)

    if max_frames_policy == "default_cap" and stopped_early:
        logger.warning(
            "VGGT-Omega video ingestion reached default frame cap (%d frames) for %s; "
            "pass max_frames=0 (--max-frames 0) for unlimited decoding.",
            effective_max_frames,
            path,
        )

    valid_masks = np.ones((num_frames, target_h, target_w), dtype=np.bool_)
    safe_name = _safe_video_label(path.name)
    image_paths = tuple(Path(f"<video:{safe_name}:frame_{idx:06d}>") for idx in range(num_frames))

    eff_fps = video_fps if video_fps is not None else info.fps
    t0 = float(start_sec) if start_sec is not None else 0.0
    if eff_fps is not None and eff_fps > 0.0:
        timestamps = tuple(t0 + (idx * stride) / eff_fps for idx in range(num_frames))
    else:
        timestamps = ()

    return VggtOmegaPreprocessedInput(
        image_paths=image_paths,
        images_nhwc=images_nhwc,
        valid_masks=valid_masks,
        original_sizes=((stream_h, stream_w),) * num_frames,
        resized_sizes=((target_h, target_w),) * num_frames,
        processed_size=(target_h, target_w),
        patch_grid=(target_h // patch_size, target_w // patch_size),
        image_resolution=image_resolution,
        mode=mode,
        crop_boxes_xyxy=(crop_box,) * num_frames,
        pad_top_left_hw=((0, 0),) * num_frames,
        exif_transposed=bool(exif_transpose),
        source_type="video",
        source_video_path=path,
        frame_timestamps_s=timestamps,
    )


__all__ = [
    "DEFAULT_VIDEO_MAX_FRAMES",
    "VGGT_OMEGA_VIDEO_EXTENSIONS",
    "VggtOmegaVideoDependencyError",
    "VggtOmegaVideoInfo",
    "is_vggt_omega_video_path",
    "load_and_preprocess_vggt_omega_video",
    "probe_vggt_omega_video",
    "resolve_ffmpeg_binaries",
    "resolve_vggt_omega_input_source",
    "resolve_video_max_frames",
]
