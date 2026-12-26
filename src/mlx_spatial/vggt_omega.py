"""CLI entrypoint for Torch-free MLX VGGT-Omega inspection, inference, and INT8 calibration."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys

import numpy as np

from .vggt_omega_assets import (
    VGGT_OMEGA_ACCESS_NOTE,
    VGGT_OMEGA_DEFAULT_ROOT,
    VGGT_OMEGA_MODEL_URL,
    inspect_vggt_omega_checkpoint,
    validate_vggt_omega_assets,
    vggt_omega_download_command,
)
from .vggt_omega_calibration import calibrate_vggt_omega_quantization
from .vggt_omega_colmap import VGGT_OMEGA_COLMAP_SPACES
from .vggt_omega_inference import VggtOmegaInferencePipeline
from .vggt_omega_preprocess import (
    VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    VGGT_OMEGA_RESIZE_MODES,
)
from .vggt_omega_quant import VGGT_OMEGA_PRECISIONS, VGGT_OMEGA_VALID_GROUP_SIZES
from .vggt_omega_stitch import (
    VGGT_OMEGA_RECOMMENDED_WINDOW_OVERLAP,
    VGGT_OMEGA_RECOMMENDED_WINDOW_SIZE,
)
from .vggt_omega_video import DEFAULT_VIDEO_MAX_FRAMES


def _parse_csv_prefixes(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx-spatial-vggt-omega",
        description="Torch-free MLX VGGT-Omega multi-view 3D geometry pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_validate = subparsers.add_parser("validate", help="Check local VGGT-Omega checkpoint presence.")
    p_validate.add_argument("--root", default=VGGT_OMEGA_DEFAULT_ROOT)

    p_inspect = subparsers.add_parser(
        "inspect",
        help="Inspect `.pt` checkpoint headers and inferred architecture without reading weights.",
    )
    p_inspect.add_argument("--root", default=VGGT_OMEGA_DEFAULT_ROOT)
    p_inspect.add_argument("--json", action="store_true", dest="as_json")

    p_dl = subparsers.add_parser(
        "download-command",
        help="Print the Hugging Face CLI command to download the official checkpoint.",
    )
    p_dl.add_argument("--root", default=VGGT_OMEGA_DEFAULT_ROOT)

    p_rec = subparsers.add_parser(
        "reconstruct",
        help="Run multi-view camera pose, depth, and world-point reconstruction.",
    )
    p_rec.add_argument("inputs", nargs="+", help="Image file(s), image directory, or a single video file.")
    p_rec.add_argument("--root", default=VGGT_OMEGA_DEFAULT_ROOT)
    p_rec.add_argument(
        "--output-dir",
        default=None,
        help="Directory for cameras.json, points.ply, scene.glb, trace.json, and optional scene.npz / colmap/sparse/0/.",
    )
    p_rec.add_argument("--precision", default="bf16", choices=VGGT_OMEGA_PRECISIONS)
    p_rec.add_argument("--group-size", type=int, default=64, choices=VGGT_OMEGA_VALID_GROUP_SIZES)
    p_rec.add_argument(
        "--exempt-prefixes",
        default="",
        help="Comma-separated tensor prefixes kept in bf16 instead of INT8.",
    )
    p_rec.add_argument(
        "--fp32-prefixes",
        default="",
        help="Comma-separated tensor prefixes promoted to float32 for accuracy-critical layers.",
    )
    p_rec.add_argument("--resolution", type=int, default=VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION)
    p_rec.add_argument("--mode", default="balanced", choices=VGGT_OMEGA_RESIZE_MODES)
    p_rec.add_argument("--stride", type=int, default=1)
    p_rec.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=(
            f"Maximum frames to ingest (video defaults to {DEFAULT_VIDEO_MAX_FRAMES}; "
            "pass 0 for unlimited)."
        ),
    )
    p_rec.add_argument(
        "--video-fps",
        type=float,
        default=None,
        help="Target sampling rate (frames/sec) when input is a video file.",
    )
    p_rec.add_argument(
        "--start-sec",
        type=float,
        default=None,
        help="Start timestamp in seconds when input is a video file.",
    )
    p_rec.add_argument(
        "--end-sec",
        type=float,
        default=None,
        help="End timestamp in seconds when input is a video file.",
    )
    p_rec.add_argument("--no-exif-transpose", action="store_true")
    p_rec.add_argument(
        "--window-size",
        type=int,
        default=None,
        help=(
            "Enable overlapping sliding-window Sim(3) reconstruction "
            f"(recommended {VGGT_OMEGA_RECOMMENDED_WINDOW_SIZE} for S >= 48)."
        ),
    )
    p_rec.add_argument(
        "--window-overlap",
        type=int,
        default=None,
        help=(
            "Overlap frames between consecutive windows "
            f"(recommended {VGGT_OMEGA_RECOMMENDED_WINDOW_OVERLAP} at window-size "
            f"{VGGT_OMEGA_RECOMMENDED_WINDOW_SIZE}; defaults to clamp(window_size // 4, 2, window_size - 1))."
        ),
    )
    p_rec.add_argument(
        "--frame-batch-size",
        type=int,
        default=16,
        help="Frame tile size for stem and frame attention (pass 0 to disable tiling).",
    )
    p_rec.add_argument("--frames-chunk-size", type=int, default=2)
    p_rec.add_argument("--pixel-center-offset", type=float, default=0.5)
    p_rec.add_argument("--conf-percentile", type=float, default=20.0)
    p_rec.add_argument("--min-conf", type=float, default=None)
    p_rec.add_argument("--max-depth", type=float, default=None)
    p_rec.add_argument("--edge-rtol", type=float, default=0.03)
    p_rec.add_argument("--no-edge-filter", action="store_true")
    p_rec.add_argument(
        "--max-points",
        type=int,
        default=500_000,
        help="Maximum exported cloud vertices shared across PLY/GLB/COLMAP (pass 0 for unlimited).",
    )
    p_rec.add_argument("--staged-unload", action="store_true")
    p_rec.add_argument(
        "--export-npz",
        dest="export_npz",
        action="store_true",
        help="Opt in to writing compressed scene.npz (uint8 images + depth/cameras, omitting recomputable world_points).",
    )
    p_rec.add_argument(
        "--no-npz",
        dest="export_npz",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Skip writing scene.npz (default; kept for backward compatibility).",
    )
    p_rec.set_defaults(export_npz=False)
    p_rec.add_argument("--no-ply", action="store_true")
    p_rec.add_argument("--no-glb", action="store_true", help="Skip writing scene.glb.")
    p_rec.add_argument(
        "--frustum-scale",
        type=float,
        default=0.05,
        help="Camera frustum depth as a fraction of scene extent in scene.glb.",
    )
    p_rec.add_argument(
        "--align-to-frame0",
        action="store_true",
        help="Place camera 0 at the glTF origin looking down -Z in scene.glb.",
    )
    p_rec.add_argument(
        "--export-colmap",
        action="store_true",
        help="Write a COLMAP sparse model under <output-dir>/colmap/sparse/0/.",
    )
    p_rec.add_argument(
        "--colmap-space",
        default="original",
        choices=VGGT_OMEGA_COLMAP_SPACES,
        help="Pixel space for COLMAP cameras.txt intrinsics (original post-EXIF or processed).",
    )
    p_rec.add_argument("--json", action="store_true", dest="as_json")

    p_cal = subparsers.add_parser(
        "calibrate",
        help="Measure zero-SSD in-RAM KLD and 3D geometry parity across precision modes.",
    )
    p_cal.add_argument("inputs", nargs="+", help="Image file(s), image directory, or a single video file.")
    p_cal.add_argument("--root", default=VGGT_OMEGA_DEFAULT_ROOT)
    p_cal.add_argument("--reference", default="bf16", choices=VGGT_OMEGA_PRECISIONS)
    p_cal.add_argument(
        "--precisions",
        default="bf16,int8-backbone,int8-trunk",
        help="Comma-separated candidate precisions.",
    )
    p_cal.add_argument("--group-size", type=int, default=64, choices=VGGT_OMEGA_VALID_GROUP_SIZES)
    p_cal.add_argument(
        "--group-sizes",
        default="",
        help="Optional comma-separated group sizes (e.g. '64,128') to sweep for INT8 candidates.",
    )
    p_cal.add_argument("--exempt-prefixes", default="")
    p_cal.add_argument("--fp32-prefixes", default="")
    p_cal.add_argument(
        "--resident",
        action="store_true",
        help="Keep modules resident (staged_unload=False) to measure session memory footprint.",
    )
    p_cal.add_argument("--resolution", type=int, default=VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION)
    p_cal.add_argument("--mode", default="balanced", choices=VGGT_OMEGA_RESIZE_MODES)
    p_cal.add_argument("--stride", type=int, default=1)
    p_cal.add_argument("--max-frames", type=int, default=4)
    p_cal.add_argument("--video-fps", type=float, default=None)
    p_cal.add_argument("--start-sec", type=float, default=None)
    p_cal.add_argument("--end-sec", type=float, default=None)
    p_cal.add_argument("--no-exif-transpose", action="store_true")
    p_cal.add_argument(
        "--frame-batch-size",
        type=int,
        default=16,
        help="Frame tile size for stem and frame attention (pass 0 to disable tiling).",
    )
    p_cal.add_argument("--frames-chunk-size", type=int, default=2)
    p_cal.add_argument("--pixel-center-offset", type=float, default=0.5)
    p_cal.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download-command":
        print(vggt_omega_download_command(args.root))
        return 0

    if args.command == "validate":
        val = validate_vggt_omega_assets(args.root)
        status = "ready" if val.ready else "missing"
        print(f"VGGT-Omega [{status}] root={val.root} checkpoint={val.checkpoint_path}")
        if val.missing:
            print(f"missing: {', '.join(val.missing)}")
            print(f"download: {vggt_omega_download_command(val.root)}")
            print(f"note: {VGGT_OMEGA_ACCESS_NOTE} ({VGGT_OMEGA_MODEL_URL})")
            return 1
        return 0

    if args.command == "inspect":
        insp = inspect_vggt_omega_checkpoint(args.root)
        payload = {
            "ready": insp.ready,
            "checkpoint_path": str(insp.validation.checkpoint_path),
            "tensor_count": insp.tensor_count,
            "parameter_count": insp.parameter_count,
            "dtypes": list(insp.dtypes),
            "groups": {group.name: group.count for group in insp.groups},
            "unexpected_keys": list(insp.unexpected_keys),
            "config": insp.config.as_dict() if insp.config else None,
            "blocker": insp.blocker.reason if insp.blocker else None,
            "model_url": VGGT_OMEGA_MODEL_URL,
            "access_note": VGGT_OMEGA_ACCESS_NOTE,
        }
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"VGGT-Omega ready={insp.ready} tensors={insp.tensor_count} "
                f"params={insp.parameter_count:,} dtypes={','.join(insp.dtypes)}"
            )
            for group in insp.groups:
                print(f"  {group.name}: {group.count}")
            if insp.blocker is not None:
                print(f"blocker: {insp.blocker.reason}")
        return 0 if insp.ready else 1

    if args.command == "reconstruct":
        if args.export_colmap and not args.output_dir:
            parser.error("--export-colmap requires --output-dir")
        if args.export_npz and not args.output_dir:
            parser.error("--export-npz requires --output-dir")
        max_points = None if args.max_points == 0 else args.max_points
        frame_batch_size = None if args.frame_batch_size == 0 else args.frame_batch_size
        edge_rtol = None if args.no_edge_filter else args.edge_rtol
        try:
            with VggtOmegaInferencePipeline(
                args.root,
                precision=args.precision,
                group_size=args.group_size,
                exempt_prefixes=_parse_csv_prefixes(args.exempt_prefixes),
                fp32_prefixes=_parse_csv_prefixes(args.fp32_prefixes),
                staged_unload=args.staged_unload,
            ) as pipeline:
                result = pipeline.reconstruct(
                    args.inputs,
                    image_resolution=args.resolution,
                    mode=args.mode,
                    stride=args.stride,
                    max_frames=args.max_frames,
                    video_fps=args.video_fps,
                    start_sec=args.start_sec,
                    end_sec=args.end_sec,
                    exif_transpose=not args.no_exif_transpose,
                    window_size=args.window_size,
                    window_overlap=args.window_overlap,
                    frame_batch_size=frame_batch_size,
                    frames_chunk_size=args.frames_chunk_size,
                    pixel_center_offset=args.pixel_center_offset,
                    output_dir=args.output_dir,
                    export_npz=args.export_npz,
                    export_ply=not args.no_ply,
                    export_glb=not args.no_glb,
                    frustum_scale=args.frustum_scale,
                    align_to_frame0=args.align_to_frame0,
                    export_colmap=args.export_colmap,
                    colmap_space=args.colmap_space,
                    conf_percentile=args.conf_percentile,
                    min_conf=args.min_conf,
                    max_depth=args.max_depth,
                    edge_rtol=edge_rtol,
                    max_points=max_points,
                )
        except (OSError, ValueError, RuntimeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        if not result.ready or result.trace is None or result.predictions is None:
            reason = result.blocker.reason if result.blocker else "VGGT-Omega reconstruction failed"
            print(f"error: {reason}", file=sys.stderr)
            return 1

        valid_mask = result.predictions.valid_masks
        valid_depth = result.predictions.depth[..., 0][valid_mask]
        valid_conf = result.predictions.depth_conf[valid_mask]
        summary = {
            "ready": True,
            "trace": result.trace.as_dict(),
            "artifacts": {key: str(val) for key, val in result.artifacts.items()},
            "depth_min": float(valid_depth.min()) if valid_depth.size else 0.0,
            "depth_max": float(valid_depth.max()) if valid_depth.size else 0.0,
            "depth_conf_mean": float(valid_conf.mean()) if valid_conf.size else 0.0,
        }
        if args.as_json:
            print(json.dumps(summary, indent=2))
        else:
            t = result.trace.stage_timings_s
            print(
                f"VGGT-Omega reconstructed {result.trace.frame_count} frame(s) "
                f"at {result.trace.processed_size_hw[0]}x{result.trace.processed_size_hw[1]} "
                f"precision={result.trace.precision} total={t.get('total', 0.0):.2f}s"
            )
            for key, path in result.artifacts.items():
                print(f"  {key}: {path}")
        return 0

    if args.command == "calibrate":
        precisions = list(
            dict.fromkeys(item.strip() for item in args.precisions.split(",") if item.strip())
        )
        if not precisions:
            parser.error("--precisions must specify at least one precision mode")
        invalid = [name for name in precisions if name not in VGGT_OMEGA_PRECISIONS]
        if invalid:
            parser.error(
                f"invalid precision(s) {invalid!r}; expected values from {VGGT_OMEGA_PRECISIONS}"
            )
        if args.group_sizes:
            try:
                gs_list = list(
                    dict.fromkeys(
                        int(item.strip()) for item in args.group_sizes.split(",") if item.strip()
                    )
                )
            except ValueError as error:
                parser.error(f"invalid --group-sizes: {error}")
            if not gs_list or any(gs not in VGGT_OMEGA_VALID_GROUP_SIZES for gs in gs_list):
                parser.error(
                    f"--group-sizes values must be in {VGGT_OMEGA_VALID_GROUP_SIZES}, got {gs_list!r}"
                )
        else:
            gs_list = [int(args.group_size)]

        candidates: list[tuple[str, int]] = []
        for name in precisions:
            if name.startswith("int8"):
                for gs in gs_list:
                    candidates.append((name, gs))
            else:
                candidates.append((name, 64))

        frame_batch_size = None if args.frame_batch_size == 0 else args.frame_batch_size
        try:
            report = calibrate_vggt_omega_quantization(
                args.inputs,
                source=args.root,
                reference_precision=args.reference,
                reference_group_size=int(args.group_size),
                candidates=candidates,
                exempt_prefixes=_parse_csv_prefixes(args.exempt_prefixes),
                fp32_prefixes=_parse_csv_prefixes(args.fp32_prefixes),
                staged_unload=not args.resident,
                image_resolution=args.resolution,
                mode=args.mode,
                stride=args.stride,
                max_frames=args.max_frames,
                video_fps=args.video_fps,
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                exif_transpose=not args.no_exif_transpose,
                frame_batch_size=frame_batch_size,
                frames_chunk_size=args.frames_chunk_size,
                pixel_center_offset=args.pixel_center_offset,
            )
        except (OSError, ValueError, RuntimeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1

        if args.as_json:
            print(json.dumps(report.as_dict(), indent=2))
        else:
            print(
                f"VGGT-Omega calibration reference={report.reference_precision} "
                f"frames={report.frame_count} size={report.processed_size_hw[0]}x{report.processed_size_hw[1]} "
                f"staged_unload={report.staged_unload}"
            )
            for entry in report.entries:
                peak_gb = (
                    f"{entry.peak_mlx_bytes / (1024**3):.2f}GB"
                    if entry.peak_mlx_bytes is not None
                    else "n/a"
                )
                print(
                    f"  {entry.precision} (gs={entry.group_size}): "
                    f"attn_kld={entry.attn_kld_mean:.6f} (max={entry.attn_kld_max:.6f}) "
                    f"pref/patch_cos={entry.prefix_token_cosine_sim:.5f}/{entry.patch_token_cosine_sim:.5f} "
                    f"conf_iou={entry.conf_mask_iou:.4f} "
                    f"rot={entry.rot_error_deg_mean:.4f}deg "
                    f"abs_rel={entry.depth_abs_rel:.5f} "
                    f"wp_nrmse={entry.world_point_nrmse:.5f} "
                    f"norm_cos={entry.normal_cosine_sim:.5f} "
                    f"agg={entry.aggregator_s:.2f}s peak={peak_gb}"
                )
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
