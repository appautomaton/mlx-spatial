"""Tests for zero-SSD VGGT-Omega video ingestion via `ffprobe` and `ffmpeg`."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from mlx_spatial.vggt_omega_geometry import remap_vggt_omega_intrinsics_for_colmap
from mlx_spatial.vggt_omega_inference import VggtOmegaInferencePipeline
from mlx_spatial.vggt_omega_preprocess import load_and_preprocess_vggt_omega_images
from mlx_spatial.vggt_omega_video import (
    VggtOmegaVideoDependencyError,
    is_vggt_omega_video_path,
    load_and_preprocess_vggt_omega_video,
    probe_vggt_omega_video,
    resolve_ffmpeg_binaries,
    resolve_vggt_omega_input_source,
)

_HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _write_synthetic_video(
    out_path: Path,
    *,
    width: int = 160,
    height: int = 120,
    num_frames: int = 12,
    fps: int = 10,
    display_rotation: int | None = None,
) -> Path:
    """Create a deterministic synthetic MP4 video with per-frame corner color markers via ffmpeg."""

    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    rot_input_flags = (
        ["-noautorotate", "-display_rotation", str(display_rotation)]
        if display_rotation is not None
        else []
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        *rot_input_flags,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-crf",
        "0",
        "-pix_fmt",
        "yuv444p",
        str(out_path),
    ]

    raw_frames = bytearray()
    for idx in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = (idx * 20 + 25) % 255
        frame[:, :, 1] = 80
        frame[:, :, 2] = 160
        # Distinct corner markers so orientation / DisplayMatrix rotation is unambiguously testable:
        # top-left = pure red, top-right = pure green, bottom-left = pure blue, bottom-right = white
        qh, qw = max(4, height // 4), max(4, width // 4)
        frame[:qh, :qw] = (255, 0, 0)
        frame[:qh, width - qw :] = (0, 255, 0)
        frame[height - qh :, :qw] = (0, 0, 255)
        frame[height - qh :, width - qw :] = (255, 255, 255)
        raw_frames.extend(frame.tobytes())

    proc = subprocess.run(cmd, input=bytes(raw_frames), capture_output=True, check=False)
    if proc.returncode != 0:
        # Fallback to mpeg4 if libx264 is unavailable in a minimal ffmpeg build
        fallback_cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            *rot_input_flags,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "mpeg4",
            "-q:v",
            "1",
            str(out_path),
        ]
        proc2 = subprocess.run(fallback_cmd, input=bytes(raw_frames), capture_output=True, check=False)
        assert proc2.returncode == 0, proc2.stderr.decode("utf-8", errors="replace")
    return out_path


def test_video_input_classification_and_missing_ffmpeg_blocker(tmp_path: Path, monkeypatch) -> None:
    assert is_vggt_omega_video_path("clip.mp4")
    assert is_vggt_omega_video_path(Path("/tmp/MOVIE.MOV"))
    assert not is_vggt_omega_video_path("frame.png")

    clip = tmp_path / "sample.mp4"
    clip.write_bytes(b"placeholder")
    img = tmp_path / "frame.png"
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(img)

    # Single string, Path, and 1-element CLI list[str] all classify as video
    assert resolve_vggt_omega_input_source(str(clip)) == ("video", clip)
    assert resolve_vggt_omega_input_source(clip) == ("video", clip)
    assert resolve_vggt_omega_input_source([str(clip)]) == ("video", clip)
    assert resolve_vggt_omega_input_source([str(img)]) == ("images", None)
    assert resolve_vggt_omega_input_source(tmp_path) == ("images", None)

    # Directory named *.mp4 and mixed/multiple video inputs raise cleanly
    fake_dir = tmp_path / "folder.mp4"
    fake_dir.mkdir()
    with pytest.raises(ValueError, match="expected a video file, got directory"):
        resolve_vggt_omega_input_source(fake_dir)
    with pytest.raises(ValueError, match="multiple or mixed video inputs"):
        resolve_vggt_omega_input_source([clip, img])
    with pytest.raises(ValueError, match="multiple or mixed video inputs"):
        resolve_vggt_omega_input_source([clip, clip])

    # Missing ffmpeg/ffprobe raises VggtOmegaVideoDependencyError and returns structured blocker in reconstruct()
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(VggtOmegaVideoDependencyError) as exc_info:
        resolve_ffmpeg_binaries()
    assert exc_info.value.missing_binaries == ("ffmpeg", "ffprobe")

    pipe = VggtOmegaInferencePipeline(tmp_path / "nonexistent_weights")
    res = pipe.reconstruct([str(clip)])
    assert not res.ready
    assert res.blocker is not None
    assert res.blocker.stage == "video"
    assert res.blocker.operation == "resolve_ffmpeg_binaries"
    assert res.blocker.metadata["missing_binaries"] == ["ffmpeg", "ffprobe"]


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_video_ingestion_bit_for_bit_parity_sampling_and_zero_temp_files(tmp_path: Path) -> None:
    work_dir = tmp_path / "video_work"
    work_dir.mkdir()
    clip = _write_synthetic_video(work_dir / "clip.mp4", width=160, height=120, num_frames=12, fps=10)

    info = probe_vggt_omega_video(clip)
    assert (info.coded_width, info.coded_height) == (160, 120)
    assert (info.display_width, info.display_height) == (160, 120)
    assert info.rotation_deg == 0
    assert info.fps == pytest.approx(10.0, rel=1e-2)

    # Stream video directly into RAM and verify zero extracted PNG/JPG files exist anywhere in work_dir.
    pre_vid = load_and_preprocess_vggt_omega_video(
        clip,
        image_resolution=64,
        mode="max_size",
        patch_size=16,
        stride=2,
        max_frames=4,
    )
    assert list(work_dir.rglob("*.png")) == []
    assert list(work_dir.rglob("*.jpg")) == []
    assert pre_vid.source_type == "video"
    assert pre_vid.source_video_path == clip
    assert pre_vid.frame_count == 4
    assert pre_vid.exif_transposed is True
    assert pre_vid.original_sizes == ((120, 160),) * 4
    assert pre_vid.processed_size == (48, 64)
    assert pre_vid.image_paths[0] == Path("<video:clip.mp4:frame_000000>")
    assert len(pre_vid.frame_timestamps_s) == 4
    assert pre_vid.frame_timestamps_s[1] - pre_vid.frame_timestamps_s[0] == pytest.approx(0.2, abs=1e-3)

    # Bit-for-bit parity against extracting the exact same frames to PNG and running image preprocessing!
    png_dir = tmp_path / "extracted_pngs"
    png_dir.mkdir()
    subprocess.run(
        [
            shutil.which("ffmpeg"),  # type: ignore[list-item]
            "-loglevel",
            "error",
            "-i",
            str(clip),
            "-vf",
            "select=not(mod(n\\,2))",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "4",
            str(png_dir / "frame_%04d.png"),
        ],
        check=True,
    )
    pre_img = load_and_preprocess_vggt_omega_images(
        png_dir,
        image_resolution=64,
        mode="max_size",
        patch_size=16,
    )
    assert pre_img.frame_count == 4
    np.testing.assert_array_equal(pre_vid.images_nhwc, pre_img.images_nhwc)
    np.testing.assert_array_equal(pre_vid.valid_masks, pre_img.valid_masks)

    # Test video_fps + start_sec + end_sec + clean early stop on longer clip
    pre_sub = load_and_preprocess_vggt_omega_video(
        clip,
        image_resolution=64,
        mode="max_size",
        patch_size=16,
        video_fps=5.0,
        start_sec=0.2,
        end_sec=1.0,
        max_frames=3,
    )
    assert pre_sub.frame_count == 3
    assert pre_sub.frame_timestamps_s[0] == pytest.approx(0.2, abs=1e-4)
    assert pre_sub.frame_timestamps_s[1] == pytest.approx(0.4, abs=1e-4)


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
@pytest.mark.parametrize("display_rotation", [90, -90])
def test_video_display_matrix_portrait_rotation_no_double_rotate(
    tmp_path: Path,
    display_rotation: int,
) -> None:
    clip = _write_synthetic_video(
        tmp_path / f"rot_{display_rotation}.mp4",
        width=160,
        height=120,
        num_frames=4,
        fps=10,
        display_rotation=display_rotation,
    )
    info = probe_vggt_omega_video(clip)
    assert (info.coded_width, info.coded_height) == (160, 120)
    assert (info.display_width, info.display_height) == (120, 160)

    pre_auto = load_and_preprocess_vggt_omega_video(
        clip, image_resolution=64, mode="max_size", patch_size=16, exif_transpose=True
    )
    assert pre_auto.exif_transposed is True
    assert pre_auto.original_sizes[0] == (160, 120)  # portrait H > W
    assert pre_auto.processed_size == (64, 48)

    # Verify rotated frame corner colors match ffmpeg's own autorotated PNG (zero double rotation or skew)
    ref_png = tmp_path / f"ref_{display_rotation}.png"
    subprocess.run(
        [
            shutil.which("ffmpeg"),  # type: ignore[list-item]
            "-loglevel",
            "error",
            "-autorotate",
            "-i",
            str(clip),
            "-frames:v",
            "1",
            str(ref_png),
        ],
        check=True,
    )
    pre_ref = load_and_preprocess_vggt_omega_images(
        [ref_png], image_resolution=64, mode="max_size", patch_size=16
    )
    np.testing.assert_array_equal(pre_auto.images_nhwc[0], pre_ref.images_nhwc[0])

    # exif_transpose=False disables autorotation and keeps coded landscape dimensions (120, 160)
    pre_raw = load_and_preprocess_vggt_omega_video(
        clip, image_resolution=64, mode="max_size", patch_size=16, exif_transpose=False
    )
    assert pre_raw.exif_transposed is False
    assert pre_raw.original_sizes[0] == (120, 160)
    assert pre_raw.processed_size == (48, 64)


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_video_ultrawide_crop_and_colmap_original_intrinsics(tmp_path: Path) -> None:
    clip = _write_synthetic_video(
        tmp_path / "ultrawide.mp4", width=320, height=100, num_frames=3, fps=10
    )
    pre = load_and_preprocess_vggt_omega_video(
        clip, image_resolution=64, mode="max_size", patch_size=16
    )
    # 320x100 has H/W = 0.3125 < 0.5 -> center cropped horizontally to 200x100 -> box (60, 0, 260, 100)
    assert pre.original_sizes[0] == (100, 320)
    assert pre.crop_boxes_xyxy[0] == (60, 0, 260, 100)
    assert pre.processed_size == (32, 64)

    intr = np.repeat(
        np.array([[[50.0, 0.0, 32.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]]], dtype=np.float64),
        3,
        axis=0,
    )
    remapped, sizes = remap_vggt_omega_intrinsics_for_colmap(
        intr,
        processed_size_hw=pre.processed_size,
        original_sizes_hw=pre.original_sizes,
        resized_sizes_hw=pre.resized_sizes,
        crop_boxes_xyxy=pre.crop_boxes_xyxy,
        pad_top_left_hw=pre.pad_top_left_hw,
        space="original",
    )
    assert sizes[0] == (100, 320)
    # sx = 200/64 = 3.125, sy = 100/32 = 3.125, cx = 3.125 * 32 + 60 = 160.0, cy = 3.125 * 16 = 50.0
    assert remapped[0, 0, 0] == pytest.approx(50.0 * 3.125)
    assert remapped[0, 0, 2] == pytest.approx(160.0)
    assert remapped[0, 1, 2] == pytest.approx(50.0)


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_video_attached_pic_stream_selection_180_rotation_and_error_edges(tmp_path: Path) -> None:
    ff = shutil.which("ffmpeg")
    assert ff is not None

    # 1. Container where stream v:0 is a 64x48 attached_pic cover image and v:1 is 160x120 main video
    cover_jpg = tmp_path / "cover.jpg"
    Image.fromarray(np.full((48, 64, 3), 200, dtype=np.uint8)).save(cover_jpg)
    main_mp4 = _write_synthetic_video(tmp_path / "main.mp4", width=160, height=120, num_frames=4, fps=10)
    mkv_path = tmp_path / "with_cover.mkv"
    subprocess.run(
        [
            ff,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(cover_jpg),
            "-i",
            str(main_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:v:0",
            "-c",
            "copy",
            "-disposition:v:0",
            "attached_pic",
            str(mkv_path),
        ],
        check=True,
    )
    info = probe_vggt_omega_video(mkv_path)
    assert info.stream_index == 1
    assert (info.coded_width, info.coded_height) == (160, 120)
    pre_mkv = load_and_preprocess_vggt_omega_video(
        mkv_path, image_resolution=64, mode="max_size", patch_size=16
    )
    assert pre_mkv.frame_count == 4
    assert pre_mkv.original_sizes[0] == (120, 160)

    # 2. 180-degree DisplayMatrix rotation preserves landscape dims (160x120) while flipping image orientation
    rot180 = _write_synthetic_video(
        tmp_path / "rot180.mp4", width=160, height=120, num_frames=2, fps=10, display_rotation=180
    )
    info180 = probe_vggt_omega_video(rot180)
    assert info180.rotation_deg == 180
    assert (info180.display_width, info180.display_height) == (160, 120)
    pre180 = load_and_preprocess_vggt_omega_video(
        rot180, image_resolution=64, mode="max_size", patch_size=16, exif_transpose=True
    )
    assert pre180.original_sizes[0] == (120, 160)

    # 3. Audio-only container raises "no video stream found"
    audio_mp4 = tmp_path / "audio_only.mp4"
    subprocess.run(
        [
            ff,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            "0.2",
            "-c:a",
            "aac",
            str(audio_mp4),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="no video stream found"):
        probe_vggt_omega_video(audio_mp4)

    # 4. start_sec beyond duration yields 0 frames -> clean ValueError
    with pytest.raises(ValueError, match="no video frames decoded"):
        load_and_preprocess_vggt_omega_video(main_mp4, start_sec=30.0)

    # 5. Relative filename starting with "-" is passed via `-i` and probed/decoded cleanly ([L1])
    dash_mp4 = _write_synthetic_video(
        tmp_path / "-leading_dash.mp4", width=160, height=120, num_frames=2, fps=10
    )
    import os

    prev_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        dash_info = probe_vggt_omega_video(Path("-leading_dash.mp4"))
        assert (dash_info.coded_width, dash_info.coded_height) == (160, 120)
        pre_dash = load_and_preprocess_vggt_omega_video(
            Path("-leading_dash.mp4"), image_resolution=64, mode="max_size", patch_size=16
        )
        assert pre_dash.frame_count == 2
    finally:
        os.chdir(prev_cwd)

    # 6. Audio-only container with an attached_pic=1 album cover raises instead of decoding cover art ([L1])
    audio_cover_mp4 = tmp_path / "audio_with_cover.mp4"
    subprocess.run(
        [
            ff,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(audio_mp4),
            "-i",
            str(cover_jpg),
            "-map",
            "0:a:0",
            "-map",
            "1:v:0",
            "-c",
            "copy",
            "-disposition:v:0",
            "attached_pic",
            str(audio_cover_mp4),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="no non-thumbnail video stream found"):
        probe_vggt_omega_video(audio_cover_mp4)


def test_video_keyboard_interrupt_terminates_ffmpeg_subprocess(tmp_path: Path, monkeypatch) -> None:
    """[M1] BaseException (KeyboardInterrupt) during stdout read must terminate ffmpeg, never hang."""

    import io
    import mlx_spatial.vggt_omega_video as vggt_video

    fake_clip = tmp_path / "hang.mp4"
    fake_clip.write_bytes(b"fake")

    monkeypatch.setattr(vggt_video, "resolve_ffmpeg_binaries", lambda **_kw: ("/usr/bin/ffmpeg", "/usr/bin/ffprobe"))
    monkeypatch.setattr(
        vggt_video,
        "probe_vggt_omega_video",
        lambda _p, **_kw: vggt_video.VggtOmegaVideoInfo(
            path=fake_clip,
            coded_width=64,
            coded_height=48,
            display_width=64,
            display_height=48,
            rotation_deg=0,
            fps=10.0,
            duration_s=1.0,
            frame_count_est=10,
            pix_fmt="yuv420p",
            codec_name="h264",
            format_name="mp4",
            stream_index=0,
        ),
    )

    events: list[str] = []

    class _InterruptStdout:
        def readinto(self, _buf):
            raise KeyboardInterrupt("simulated ctrl-c")

        def close(self):
            events.append("stdout.close")

    class _FakeProc:
        def __init__(self):
            self.stdout = _InterruptStdout()
            self.stderr = io.BytesIO(b"")
            self.returncode = None
            self._alive = True

        def poll(self):
            return None if self._alive else 0

        def terminate(self):
            events.append("terminate")
            self._alive = False
            self.returncode = -15

        def kill(self):
            events.append("kill")
            self._alive = False
            self.returncode = -9

        def wait(self, timeout=None):
            events.append(f"wait({timeout})")
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _FakeProc())

    with pytest.raises(KeyboardInterrupt, match="simulated ctrl-c"):
        load_and_preprocess_vggt_omega_video(fake_clip, image_resolution=64, mode="max_size")

    assert "terminate" in events
    assert "wait(None)" not in events


