"""Standalone worker for scene boundary detection (TransNetV2 + ffmpeg fallback) and global AutoCrop."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _bootstrap_paths() -> None:
    nunif_dir = Path(__file__).resolve().parent.parent.parent
    if (nunif_dir / "iw3").is_dir() and str(nunif_dir) not in sys.path:
        sys.path.insert(0, str(nunif_dir))


def _ffmpeg_scene_fallback(
    video_path: str,
    ffmpeg_exe: str,
    max_fps: float,
    threshold: float = 0.3,
) -> set[int]:
    from nunif.utils.video.metadata import VideoMetadata, convert_fps_fraction

    meta = VideoMetadata.from_file(video_path)
    src_fps = meta.get_fps()
    if src_fps is None:
        return set()
    eff_fps = src_fps
    max_fps_frac = convert_fps_fraction(max_fps)
    if max_fps_frac is not None and float(src_fps) > float(max_fps_frac):
        eff_fps = max_fps_frac

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        video_path,
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    pts_set: set[int] = set()
    pts_re = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
    for line in proc.stderr.splitlines():
        m = pts_re.search(line)
        if not m:
            continue
        t_sec = float(m.group(1))
        # Match FPSFilter output frame index; scene_pts marks the last frame BEFORE the cut.
        new_scene_pts = int(t_sec * float(eff_fps) + 0.5)
        if new_scene_pts > 0:
            pts_set.add(new_scene_pts - 1)
    return pts_set


def _cmd_scene(args: argparse.Namespace) -> int:
    import nunif.utils.shot_boundary_detection as SBD
    from iw3 import scene_boundary_cache as SceneBoundaryCache
    from iw3.chunker.fps_patch import install_fps_filter_patch
    from iw3.hub_dir import HUB_MODEL_DIR
    from nunif.device import create_device
    from nunif.utils.ui import TorchHubDir
    from nunif.utils.video import pyav_init_cuda_primary_context

    pyav_init_cuda_primary_context()
    install_fps_filter_patch()

    video_path = args.input
    max_fps = float(args.max_fps)
    out_cache = args.output_cache
    segment_pts: set[int] | None = None

    if not args.no_cache:
        segment_pts = SceneBoundaryCache.try_load_cache(
            video_path,
            max_fps=max_fps,
            start_time=None,
            end_time=None,
        )
        if segment_pts is not None:
            print(f"[scene] Loaded {len(segment_pts)} scene boundaries from iw3 cache.")

    if segment_pts is None:
        device = create_device([args.gpu])
        try:
            print(f"[scene] Running TransNetV2 on device={device} ...")
            with TorchHubDir(HUB_MODEL_DIR):
                segment_pts = SBD.detect_boundary(
                    video_path,
                    max_fps=max_fps,
                    device=device,
                    hwaccel=args.hwaccel or None,
                    disable_software_fallback=args.disable_software_fallback,
                    tqdm_title=f"{Path(video_path).name}: Scene Detection",
                )
            print(f"[scene] Detected {len(segment_pts)} scene boundaries via TransNetV2.")
        except Exception as exc:
            if args.fallback_ffmpeg and os.path.isfile(args.fallback_ffmpeg):
                print(
                    f"[scene] WARN: TransNetV2 failed ({exc}); falling back to ffmpeg scene detection.",
                    file=sys.stderr,
                )
                segment_pts = _ffmpeg_scene_fallback(video_path, args.fallback_ffmpeg, max_fps=max_fps)
                print(f"[scene] Detected {len(segment_pts)} scene boundaries via ffmpeg fallback.")
            else:
                raise

        if not args.no_cache:
            try:
                SceneBoundaryCache.save_cache(
                    video_path,
                    segment_pts,
                    max_fps=max_fps,
                    start_time=None,
                    end_time=None,
                )
            except Exception as exc:
                print(f"[scene] WARN: Could not update iw3 shared scene cache: {exc}", file=sys.stderr)

    SceneBoundaryCache.save_cache_with_filename(
        out_cache,
        video_path,
        segment_pts,
        max_fps=max_fps,
        start_time=None,
        end_time=None,
    )
    print(f"[scene] Saved {len(segment_pts)} boundaries to {out_cache}")
    return 0


def _cmd_autocrop(args: argparse.Namespace) -> int:
    from nunif.device import create_device
    from nunif.utils.autocrop import AutoCrop
    from nunif.utils.video import pyav_init_cuda_primary_context

    pyav_init_cuda_primary_context()
    device = create_device([args.gpu])
    print(f"[autocrop] Analyzing {Path(args.input).name} (mode={args.mode}, device={device}) ...")
    crop = AutoCrop.from_video_file(
        args.input,
        mode=args.mode,
        uncrop_enabled=False,
        vf=args.vf or "",
        hwaccel=args.hwaccel or None,
        disable_software_fallback=args.disable_software_fallback,
        device=device,
        batch_size=args.batch_size,
        tqdm_title=f"{Path(args.input).name}: AutoCrop Analysis",
    ).get_crop()

    result = {"crop": list(crop) if crop is not None else None}
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f)
    print(f"[autocrop] Result: {result['crop']}")
    return 0


def load_scene_pts_from_cache(cache_file: Path) -> set[int] | None:
    if not cache_file.is_file():
        return None
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        pts = data.get("pts")
        if isinstance(pts, list):
            return {int(v) for v in pts}
    except Exception:
        return None
    return None


def main(argv: list[str] | None = None) -> int:
    _bootstrap_paths()
    parser = argparse.ArgumentParser(description="iw3-chunker scene/autocrop helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scene = sub.add_parser("scene")
    p_scene.add_argument("-i", "--input", required=True)
    p_scene.add_argument("--output-cache", required=True)
    p_scene.add_argument("--max-fps", type=float, default=30.0)
    p_scene.add_argument("--gpu", type=int, default=0)
    p_scene.add_argument("--hwaccel", type=str, default="")
    p_scene.add_argument("--disable-software-fallback", action="store_true")
    p_scene.add_argument("--no-cache", action="store_true")
    p_scene.add_argument("--fallback-ffmpeg", type=str, default="")

    p_crop = sub.add_parser("autocrop")
    p_crop.add_argument("-i", "--input", required=True)
    p_crop.add_argument("--output-json", required=True)
    p_crop.add_argument("--mode", required=True)
    p_crop.add_argument("--vf", type=str, default="")
    p_crop.add_argument("--gpu", type=int, default=0)
    p_crop.add_argument("--batch-size", type=int, default=2)
    p_crop.add_argument("--hwaccel", type=str, default="")
    p_crop.add_argument("--disable-software-fallback", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "scene":
        return _cmd_scene(args)
    if args.cmd == "autocrop":
        return _cmd_autocrop(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
