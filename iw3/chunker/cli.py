"""CLI entry point for iw3-chunker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config_loader import format_settings_summary, load_iw3_settings
from .paths import discover_paths, list_presets, resolve_cfg_path
from .runner import ChunkRunner, RunOptions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iw3-chunker",
        description="Render a movie in scene-aligned overlapping chunks using iw3 GUI settings.",
    )
    parser.add_argument("-i", "--input", type=str, help="Input movie file path")
    parser.add_argument("-o", "--output", type=str, help="Output directory")
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Named iw3 GUI preset from presets/ (default: current iw3-gui.cfg)",
    )
    parser.add_argument(
        "--chunk-minutes",
        type=float,
        default=15.0,
        help="Target chunk length in minutes (default: 15)",
    )
    parser.add_argument(
        "--max-chunk-gb",
        type=float,
        default=None,
        help="Max temp PNG export size per chunk in GiB (overrides --chunk-minutes; auto-sized to selected movie)",
    )
    parser.add_argument(
        "--padding-sec",
        type=float,
        default=2.0,
        help="Overlap padding in seconds at each chunk boundary (default: 2.0)",
    )
    parser.add_argument(
        "--temp-dir",
        type=str,
        default=None,
        help="Temp working directory (default: iw3/chunker/temp/_work_<stem>)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan chunks, check disk space, and print commands without rendering",
    )
    parser.add_argument(
        "--scan-scenes",
        action="store_true",
        help="With --dry-run, run TransNetV2 scene scan if not cached",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep exported PNG folders and intermediate chunk videos",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing resume.json and plan fresh",
    )
    parser.add_argument(
        "--force-fresh",
        action="store_true",
        help="Delete previous temp work dir and start from scratch",
    )
    parser.add_argument("--ffmpeg", type=str, default=None, help="Path to ffmpeg executable")
    parser.add_argument("--nunif-dir", type=str, default=None, help="Path to nunif repo directory")
    parser.add_argument("--list-presets", action="store_true", help="List available iw3 GUI presets and exit")
    parser.add_argument(
        "--show-settings",
        action="store_true",
        help="Parse and display the active iw3 GUI settings/preset and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        paths = discover_paths(nunif_dir=args.nunif_dir, ffmpeg_override=args.ffmpeg)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.list_presets:
        presets = list_presets(paths)
        if not presets:
            print(f"No presets found in {paths.presets_dir}")
        else:
            print(f"Presets in {paths.presets_dir}:")
            for p in presets:
                print(f"  {p}")
        return 0

    if args.show_settings:
        cfg_path = resolve_cfg_path(paths, args.preset)
        try:
            settings = load_iw3_settings(cfg_path, preset_name=args.preset)
        except Exception as exc:
            print(f"Error loading {cfg_path}: {exc}", file=sys.stderr)
            return 1
        print(format_settings_summary(settings))
        print(f"ffmpeg:   {paths.ffmpeg_exe or 'NOT FOUND'}")
        print(f"cfg:      {cfg_path}")
        for w in settings.warnings:
            print(f"WARNING:  {w}")
        for e in settings.errors:
            print(f"ERROR:    {e}", file=sys.stderr)
        return 1 if settings.errors else 0

    # Resolve input/output from CLI or fall back to GUI cfg defaults for convenience.
    cfg_path = resolve_cfg_path(paths, args.preset)
    input_path = args.input
    output_dir = args.output
    if not input_path or not output_dir:
        try:
            settings = load_iw3_settings(cfg_path, preset_name=args.preset)
            if not input_path and settings.io_defaults.input_path:
                input_path = settings.io_defaults.input_path
            if not output_dir and settings.io_defaults.output_path:
                output_dir = settings.io_defaults.output_path
        except Exception:
            pass

    if not input_path:
        parser.error("--input is required (no default found in iw3-gui.cfg)")
    if not output_dir:
        parser.error("--output is required (no default found in iw3-gui.cfg)")

    options = RunOptions(
        input_video=Path(input_path),
        output_dir=Path(output_dir),
        temp_dir=Path(args.temp_dir) if args.temp_dir else None,
        preset_name=args.preset,
        chunk_minutes=args.chunk_minutes,
        max_chunk_gb=args.max_chunk_gb,
        padding_sec=args.padding_sec,
        keep_temp=args.keep_temp,
        dry_run=args.dry_run,
        scan_scenes_on_dry_run=args.scan_scenes,
        resume=not args.no_resume,
        force_fresh=args.force_fresh,
        ffmpeg_override=args.ffmpeg,
        nunif_dir=args.nunif_dir,
        hide_window=False,
    )

    last_stage = {"text": ""}

    def _on_log(msg: str) -> None:
        print(msg, flush=True)

    def _on_stage(msg: str) -> None:
        if msg != last_stage["text"]:
            last_stage["text"] = msg
            print(f"\n==> {msg}", flush=True)

    runner = ChunkRunner(options, on_log=_on_log, on_stage=_on_stage)
    try:
        result = runner.run()
    except KeyboardInterrupt:
        runner.cancel()
        print("\nInterrupted by user. Progress saved to resume.json.", file=sys.stderr)
        return 130
    except InterruptedError:
        print("\nCancelled. Progress saved to resume.json.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    if result.dry_run:
        return 0 if result.ok else 1
    if result.output_path:
        print(f"\nDone: {result.output_path}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
