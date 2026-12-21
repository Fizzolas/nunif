"""Build and validate Pass 1 (--export) and Pass 2 (YAML import) iw3 CLI commands."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config_loader import (
    INPAINT_METHODS,
    PRESERVE_BORDER_METHODS,
    STEREO_FORMAT_FLAGS,
    ParsedIW3Settings,
)


def resolve_export_dir(export_output_root: str | Path, input_video: str | Path) -> Path:
    """Match iw3/utils.py export_video() folder naming (basename without extension, stripped)."""
    return Path(export_output_root) / Path(input_video).stem.strip()


def _merge_vf(base_vf: str, extra_vf: str | None) -> str:
    parts = [p for p in (base_vf.strip(), (extra_vf or "").strip()) if p]
    return ",".join(parts)


def build_pass1_args(
    settings: ParsedIW3Settings,
    input_video: str | Path,
    export_output_root: str | Path,
    start_time: str | None = None,
    end_time: str | None = None,
    scene_cache_file: str | Path | None = None,
    extra_vf: str | None = None,
) -> list[str]:
    """Build iw3.cli argv for Pass 1 (depth inference + --export).

    Deliberately excludes --convergence-mode, --edge-dilation, --method, inpaint, and encoder flags.
    """
    d = settings.depth_stage
    argv: list[str] = [
        "-i",
        str(input_video),
        "-o",
        str(export_output_root),
        "--export",
        "--yes",
        "--depth-model",
        d.depth_model,
    ]

    if start_time:
        argv += ["--start-time", start_time]
    if end_time:
        argv += ["--end-time", end_time]

    if d.resolution is not None and d.resolution_change_supported:
        argv += ["--resolution", str(d.resolution)]
    if d.limit_resolution and d.limit_resolution_supported:
        argv.append("--limit-resolution")
    if d.foreground_scale != 0:
        argv += ["--foreground-scale", str(d.foreground_scale)]
    if d.depth_aa and d.depth_aa_supported:
        argv.append("--depth-aa")
    if d.tta:
        argv.append("--tta")

    if d.ema_normalize:
        argv += [
            "--ema-normalize",
            "--ema-decay",
            str(d.ema_decay),
            "--ema-buffer",
            str(d.ema_buffer),
        ]

    if d.scene_detect:
        argv.append("--scene-detect")
        if scene_cache_file is not None:
            argv += ["--scene-cache-file", str(scene_cache_file)]
        elif not d.scene_detect_cache:
            argv.append("--disable-scene-cache")

    argv += ["--max-fps", str(d.max_fps)]

    merged_vf = _merge_vf(d.vf, extra_vf)
    if merged_vf:
        argv += ["--vf", merged_vf]

    if d.rotate == "left":
        argv.append("--rotate-left")
    elif d.rotate == "right":
        argv.append("--rotate-right")

    if d.max_output_height is not None:
        argv += ["--max-output-height", str(d.max_output_height)]

    if d.hwaccel:
        argv += ["--hwaccel", d.hwaccel]
        if not d.software_fallback:
            argv.append("--disable-software-fallback")

    argv += ["--pix-fmt", d.pix_fmt]
    argv += ["--colorspace", d.colorspace]

    argv += ["--gpu"] + [str(g) for g in d.gpu]
    argv += ["--batch-size", str(d.batch_size)]
    argv += ["--max-workers", str(d.max_workers)]

    if d.low_vram:
        argv.append("--low-vram")
    if not d.fp16 and d.resolution_change_supported:
        argv.append("--disable-amp")
    if not d.frame_offload:
        argv.append("--disable-frame-offload")
    if d.cuda_stream:
        argv.append("--cuda-stream")
    if d.compile:
        argv.append("--compile")

    return argv


def build_pass2_args(
    settings: ParsedIW3Settings,
    export_yaml: str | Path,
    chunk_output_video: str | Path,
) -> list[str]:
    """Build iw3.cli argv for Pass 2 (stereo synthesis, inpainting, and encoding from YAML).

    Deliberately excludes --export, --depth-model, --tta, --start-time, --end-time, --vf, --rotate-*,
    --hwaccel, and --max-fps so Pass 2 never loads the depth model or halves minibatch size.
    """
    s = settings.stereo_stage
    argv: list[str] = [
        "-i",
        str(export_yaml),
        "-o",
        str(chunk_output_video),
        "--yes",
        "--method",
        s.method,
        "--divergence",
        str(s.divergence),
        "--convergence",
        str(s.convergence),
        "--convergence-mode",
        s.convergence_mode,
        "--ipd-offset",
        str(s.ipd_offset),
        "--synthetic-view",
        s.synthetic_view,
        "--edge-dilation",
        *[str(v) for v in s.edge_dilation],
    ]

    if s.preserve_screen_border and s.method in PRESERVE_BORDER_METHODS:
        argv.append("--preserve-screen-border")

    if s.stereo_width is not None:
        argv += ["--stereo-width", str(s.stereo_width)]

    if s.method in INPAINT_METHODS:
        if s.inpaint_model:
            argv += ["--inpaint-model", s.inpaint_model]
        if s.inpaint_overlap_frames:
            argv += ["--inpaint-overlap-frames", *[str(v) for v in s.inpaint_overlap_frames]]
        argv += [
            "--mask-inner-dilation",
            str(s.mask_inner_dilation),
            "--mask-outer-dilation",
            str(s.mask_outer_dilation),
        ]
        if s.inpaint_max_width is not None:
            argv += ["--inpaint-max-width", str(s.inpaint_max_width)]

    fmt_flag = STEREO_FORMAT_FLAGS.get(s.stereo_format)
    if fmt_flag == "--anaglyph":
        argv += ["--anaglyph", s.anaglyph_method or "dubois"]
    elif fmt_flag is not None:
        argv.append(fmt_flag)

    if s.pad_mode:
        argv += ["--pad-mode", s.pad_mode]
    if s.pad is not None and ":" not in s.pad_mode:
        argv += ["--pad", str(s.pad)]

    if s.max_output_width is not None:
        argv += ["--max-output-width", str(s.max_output_width)]
    if s.max_output_height is not None:
        argv += ["--max-output-height", str(s.max_output_height)]
    if s.keep_aspect_ratio:
        argv.append("--keep-aspect-ratio")

    argv += [
        "--video-format",
        s.video_format,
        "--video-codec",
        s.video_codec,
        "--pix-fmt",
        s.pix_fmt,
        "--colorspace",
        s.colorspace,
    ]
    if s.crf is not None:
        argv += ["--crf", str(s.crf)]
    if s.video_bitrate is not None:
        argv += ["--video-bitrate", s.video_bitrate]
    if s.profile_level is not None:
        argv += ["--profile-level", s.profile_level]
    if s.preset is not None:
        argv += ["--preset", s.preset]
    if s.tune:
        argv += ["--tune", *s.tune]

    argv += ["--gpu"] + [str(g) for g in s.gpu]
    argv += ["--batch-size", str(s.batch_size)]
    argv += ["--max-workers", str(s.max_workers)]

    if not s.fp16:
        argv.append("--disable-amp")
    if s.compile:
        argv.append("--compile")

    return argv


class _NonExitingParserError(Exception):
    pass


def validate_iw3_args(argv: list[str]) -> list[str]:
    """Validate an iw3 CLI argv against the installed iw3.utils.create_parser().

    Returns a list of error strings (empty if valid).
    """
    from iw3.utils import create_parser

    parser = create_parser(required_true=True)

    def _error(msg: str) -> None:
        raise _NonExitingParserError(msg)

    parser.error = _error  # type: ignore[method-assign]
    try:
        parser.parse_args(argv)
    except _NonExitingParserError as exc:
        return [str(exc)]
    except SystemExit as exc:
        return [f"argparse exited with code {exc.code}"]
    return []


def compute_final_output_path(
    settings: ParsedIW3Settings,
    input_video: str | Path,
    output_dir: str | Path,
) -> Path:
    """Compute final stitched output path matching iw3.utils.make_output_filename()."""
    from iw3.utils import make_output_filename

    s = settings.stereo_stage
    d = settings.depth_stage
    ns = argparse.Namespace(
        vr180=s.stereo_format == "VR90",
        half_sbs=s.stereo_format == "Half SBS",
        tb=s.stereo_format == "Full TB",
        half_tb=s.stereo_format == "Half TB",
        cross_eyed=s.stereo_format == "Cross Eyed",
        rgbd=s.stereo_format == "RGB-D",
        half_rgbd=s.stereo_format == "Half RGB-D",
        anaglyph=s.anaglyph_method if s.stereo_format == "Anaglyph" else None,
        metadata="filename" if settings.io_defaults.metadata_filename else None,
        resolution=d.resolution,
        tta=d.tta,
        ema_normalize=d.ema_normalize,
        ema_decay=d.ema_decay,
        edge_dilation=s.edge_dilation[0] if len(s.edge_dilation) == 1 else s.edge_dilation,
        convergence_mode=s.convergence_mode,
        depth_model=d.depth_model,
        method=s.method,
        divergence=s.divergence,
        convergence=s.convergence,
        foreground_scale=d.foreground_scale,
        ipd_offset=s.ipd_offset,
        video_extension=f".{s.video_format}",
        format="png",
    )
    filename = make_output_filename(str(input_video), ns, video=True)
    return Path(output_dir) / filename
