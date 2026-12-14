"""CLI entrypoint for Torch-free MLX VGGT-Omega inspection, inference, and INT8 calibration."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .vggt_omega_assets import (
    VGGT_OMEGA_DEFAULT_ROOT,
    inspect_vggt_omega_checkpoint,
    validate_vggt_omega_assets,
    vggt_omega_download_command,
)
from .vggt_omega_calibration import calibrate_vggt_omega_quantization
from .vggt_omega_inference import VggtOmegaInferencePipeline
from .vggt_omega_preprocess import (
    VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION,
    VGGT_OMEGA_RESIZE_MODES,
)
from .vggt_omega_quant import VGGT_OMEGA_PRECISIONS, VGGT_OMEGA_VALID_GROUP_SIZES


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
    p_rec.add_argument("inputs", nargs="+", help="Image file(s) or directory of images.")
    p_rec.add_argument("--root", default=VGGT_OMEGA_DEFAULT_ROOT)
    p_rec.add_argument("--output-dir", default=None, help="Directory for cameras.json/scene.npz/points.ply.")
    p_rec.add_argument("--precision", default="bf16", choices=VGGT_OMEGA_PRECISIONS)
    p_rec.add_argument("--group-size", type=int, default=64, choices=VGGT_OMEGA_VALID_GROUP_SIZES)
    p_rec.add_argument("--resolution", type=int, default=VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION)
    p_rec.add_argument("--mode", default="balanced", choices=VGGT_OMEGA_RESIZE_MODES)
    p_rec.add_argument("--stride", type=int, default=1)
    p_rec.add_argument("--max-frames", type=int, default=None)
    p_rec.add_argument("--frames-chunk-size", type=int, default=8)
    p_rec.add_argument("--pixel-center-offset", type=float, default=0.5)
    p_rec.add_argument("--conf-percentile", type=float, default=20.0)
    p_rec.add_argument("--max-points", type=int, default=500_000)
    p_rec.add_argument("--staged-unload", action="store_true")
    p_rec.add_argument("--no-npz", action="store_true")
    p_rec.add_argument("--no-ply", action="store_true")
    p_rec.add_argument("--json", action="store_true", dest="as_json")

    p_cal = subparsers.add_parser(
        "calibrate",
        help="Measure zero-SSD in-RAM KLD and 3D geometry parity across precision modes.",
    )
    p_cal.add_argument("inputs", nargs="+", help="Image file(s) or directory of images.")
    p_cal.add_argument("--root", default=VGGT_OMEGA_DEFAULT_ROOT)
    p_cal.add_argument("--reference", default="bf16", choices=VGGT_OMEGA_PRECISIONS)
    p_cal.add_argument(
        "--precisions",
        default="bf16,int8-backbone,int8-trunk",
        help="Comma-separated candidate precisions.",
    )
    p_cal.add_argument("--group-size", type=int, default=64, choices=VGGT_OMEGA_VALID_GROUP_SIZES)
    p_cal.add_argument("--resolution", type=int, default=VGGT_OMEGA_DEFAULT_IMAGE_RESOLUTION)
    p_cal.add_argument("--mode", default="balanced", choices=VGGT_OMEGA_RESIZE_MODES)
    p_cal.add_argument("--stride", type=int, default=1)
    p_cal.add_argument("--max-frames", type=int, default=4)
    p_cal.add_argument("--frames-chunk-size", type=int, default=8)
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
        try:
            with VggtOmegaInferencePipeline(
                args.root,
                precision=args.precision,
                group_size=args.group_size,
                staged_unload=args.staged_unload,
            ) as pipeline:
                result = pipeline.reconstruct(
                    args.inputs,
                    image_resolution=args.resolution,
                    mode=args.mode,
                    stride=args.stride,
                    max_frames=args.max_frames,
                    frames_chunk_size=args.frames_chunk_size,
                    pixel_center_offset=args.pixel_center_offset,
                    output_dir=args.output_dir,
                    export_npz=not args.no_npz,
                    export_ply=not args.no_ply,
                    conf_percentile=args.conf_percentile,
                    max_points=args.max_points,
                )
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        if not result.ready or result.trace is None or result.predictions is None:
            reason = result.blocker.reason if result.blocker else "VGGT-Omega reconstruction failed"
            print(f"error: {reason}", file=sys.stderr)
            return 1
        summary = {
            "ready": True,
            "trace": result.trace.as_dict(),
            "artifacts": {key: str(val) for key, val in result.artifacts.items()},
            "depth_min": float(result.predictions.depth.min()),
            "depth_max": float(result.predictions.depth.max()),
            "depth_conf_mean": float(result.predictions.depth_conf.mean()),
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
        precisions = [item.strip() for item in args.precisions.split(",") if item.strip()]
        if not precisions:
            parser.error("--precisions must specify at least one precision mode")
        invalid = [name for name in precisions if name not in VGGT_OMEGA_PRECISIONS]
        if invalid:
            parser.error(
                f"invalid precision(s) {invalid!r}; expected values from {VGGT_OMEGA_PRECISIONS}"
            )
        candidates = [(name, int(args.group_size)) for name in precisions]
        try:
            report = calibrate_vggt_omega_quantization(
                args.inputs,
                source=args.root,
                reference_precision=args.reference,
                reference_group_size=int(args.group_size),
                candidates=candidates,
                image_resolution=args.resolution,
                mode=args.mode,
                stride=args.stride,
                max_frames=args.max_frames,
                frames_chunk_size=args.frames_chunk_size,
                pixel_center_offset=args.pixel_center_offset,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(report.as_dict(), indent=2))
        else:
            print(
                f"VGGT-Omega calibration reference={report.reference_precision} "
                f"frames={report.frame_count} size={report.processed_size_hw[0]}x{report.processed_size_hw[1]}"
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
                    f"tok_cos={entry.token_cosine_sim:.6f} "
                    f"rot={entry.rot_error_deg_mean:.4f}deg "
                    f"abs_rel={entry.depth_abs_rel:.5f} "
                    f"wp_rmse={entry.world_point_rmse:.5f} "
                    f"norm_cos={entry.normal_cosine_sim:.5f} "
                    f"agg={entry.aggregator_s:.2f}s peak={peak_gb}"
                )
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
