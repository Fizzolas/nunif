"""Video probing, scene-aligned chunk planning, and disk-space estimation."""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av

from .config_loader import ParsedIW3Settings

# Empirical worst-case defaults measured in the Step 1 spike on noisy 1080p content (compress_level=1):
#   RGB PNG:   1.1498 bytes/px (rounded up to 1.25)
#   Depth PNG: 1.6505 bytes/px (16-bit grayscale, rounded up to 1.65)
DEFAULT_RGB_BYTES_PER_PX = 1.25
DEFAULT_DEPTH_BYTES_PER_PX = 1.65
DEFAULT_SAFETY_MARGIN = 1.20
DEFAULT_DISK_RESERVE_BYTES = 2 * 1024**3  # 2 GiB safety reserve
DEFAULT_ENCODED_BYTES_PER_SEC = 2_500_000  # ~20 Mbps rough ceiling for 1080p/Full SBS headroom


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    source_fps: Fraction
    effective_fps: Fraction
    duration_sec: float
    estimated_frames: int
    has_audio: bool
    audio_codecs: list[str]


@dataclass(frozen=True)
class ChunkSpec:
    index: int
    keep_start_pts: int | None
    keep_end_pts: int | None
    export_start_time: str | None
    export_end_time: str | None
    est_start_sec: float
    est_end_sec: float
    est_frames: int
    aligned_to_scene: bool


@dataclass(frozen=True)
class TempBudgetPlan:
    max_temp_gb: float
    target_chunk_minutes: float
    max_chunk_frames: int
    est_chunks: int
    bytes_per_frame: float
    min_feasible_gb: float
    temp_drive_free_bytes: int | None


@dataclass(frozen=True)
class DiskEstimate:
    chunk_export_bytes: int
    chunk_video_bytes: int
    all_chunks_video_bytes: int
    temp_peak_bytes: int
    final_output_bytes: int
    temp_drive_free_bytes: int
    output_drive_free_bytes: int
    same_drive: bool
    used_calibrated_bpf: bool
    temp_ok: bool
    output_ok: bool
    error_message: str | None = None


def format_hhmmss(total_seconds: int) -> str:
    sec = max(0, int(total_seconds))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_bytes(num_bytes: float) -> str:
    val = float(max(0.0, num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} TiB"


def probe_video(video_path: Path, max_fps: float) -> VideoInfo:
    from nunif.utils.video.metadata import VideoMetadata, convert_fps_fraction

    meta = VideoMetadata.from_file(str(video_path))
    source_fps = meta.get_fps()
    if source_fps is None or float(source_fps) <= 0:
        raise ValueError(f"Could not determine FPS for {video_path}")

    max_fps_frac = convert_fps_fraction(max_fps)
    if max_fps_frac is not None and float(source_fps) > float(max_fps_frac):
        effective_fps = max_fps_frac
    else:
        effective_fps = source_fps

    duration_sec = meta.guess_duration(to_int=False)
    if duration_sec <= 0:
        raise ValueError(f"Could not determine duration for {video_path}")

    est_frames = meta.guess_frames(fps=effective_fps)
    if not isinstance(est_frames, int) or est_frames <= 0:
        est_frames = max(1, math.ceil(duration_sec * float(effective_fps)))

    audio_codecs: list[str] = []
    with av.open(str(video_path), mode="r") as container:
        for stream in container.streams.audio:
            codec_name = stream.codec_context.name if stream.codec_context else "unknown"
            audio_codecs.append(codec_name)

    return VideoInfo(
        path=video_path,
        width=int(meta.width),
        height=int(meta.height),
        source_fps=source_fps,
        effective_fps=effective_fps,
        duration_sec=float(duration_sec),
        estimated_frames=int(est_frames),
        has_audio=len(audio_codecs) > 0,
        audio_codecs=audio_codecs,
    )


def plan_chunks(
    video_info: VideoInfo,
    scene_pts: set[int] | None,
    chunk_minutes: float = 15.0,
    padding_sec: float = 2.0,
    max_chunk_frames: int | None = None,
) -> list[ChunkSpec]:
    """Partition video into disjoint, contiguous PTS ranges snapped to scene boundaries."""
    if chunk_minutes <= 0:
        raise ValueError("chunk_minutes must be positive")
    if padding_sec < 0:
        raise ValueError("padding_sec must be non-negative")
    if max_chunk_frames is not None and max_chunk_frames < 2:
        raise ValueError("max_chunk_frames must be at least 2")

    fps = float(video_info.effective_fps)
    total_frames = max(1, video_info.estimated_frames)
    duration = video_info.duration_sec
    target_sec = chunk_minutes * 60.0

    # Short videos fit comfortably in a single chunk (still benefiting from two-pass VRAM separation).
    fits_single_cap = max_chunk_frames is None or total_frames <= max_chunk_frames
    if (duration <= target_sec * 1.15 and fits_single_cap) or total_frames <= 2:
        return [
            ChunkSpec(
                index=0,
                keep_start_pts=None,
                keep_end_pts=None,
                export_start_time=None,
                export_end_time=None,
                est_start_sec=0.0,
                est_end_sec=duration,
                est_frames=total_frames,
                aligned_to_scene=True,
            )
        ]

    sorted_cuts = sorted(p for p in (scene_pts or set()) if 0 < p < total_frames - 1)

    target_frames = max(2, int(round(target_sec * fps)))
    min_delta = max(1, int(round(0.7 * target_sec * fps)))
    max_delta = max(min_delta, int(round(1.3 * target_sec * fps)))
    tail_absorb_frames = int(round(0.25 * target_sec * fps))
    max_merged_frames = int(round(1.45 * target_sec * fps))

    if max_chunk_frames is not None:
        max_delta = max(2, min(max_delta, max_chunk_frames))
        min_delta = max(1, min(min_delta, max_delta))
        target_frames = max(1, min(target_frames, max_delta))
        max_merged_frames = max(2, min(max_merged_frames, max_chunk_frames))

    cut_specs: list[tuple[int, bool]] = []  # (end_pts, aligned_to_scene)
    cur_start = 0

    while True:
        remaining = total_frames - cur_start
        fits_rem_cap = max_chunk_frames is None or remaining <= max_chunk_frames
        if fits_rem_cap and remaining <= max_merged_frames and remaining <= target_frames + tail_absorb_frames:
            break
        if fits_rem_cap and remaining <= int(round(target_sec * 1.15 * fps)):
            break

        ideal_cut = cur_start + target_frames - 1
        win_lo = cur_start + min_delta - 1
        win_hi = min(total_frames - 2, cur_start + max_delta - 1)
        if win_lo >= total_frames - 1:
            if fits_rem_cap:
                break
            win_lo = cur_start

        # Candidates in [win_lo, win_hi] that stay within max_chunk_frames
        candidates = [s for s in sorted_cuts if win_lo <= s <= win_hi]
        chosen: int | None = None
        aligned = False
        if candidates:
            chosen = min(candidates, key=lambda s: abs(s - ideal_cut))
            aligned = True
        else:
            chosen = min(max(ideal_cut, win_lo), win_hi)
            aligned = False

        # Absorb tiny remainder into current chunk if within safe upper bound
        rem_after = total_frames - (chosen + 1)
        if fits_rem_cap and rem_after < tail_absorb_frames and (total_frames - cur_start) <= max_merged_frames:
            break

        cut_specs.append((chosen, aligned))
        cur_start = chosen + 1

    if not cut_specs:
        return [
            ChunkSpec(
                index=0,
                keep_start_pts=None,
                keep_end_pts=None,
                export_start_time=None,
                export_end_time=None,
                est_start_sec=0.0,
                est_end_sec=duration,
                est_frames=total_frames,
                aligned_to_scene=True,
            )
        ]

    chunks: list[ChunkSpec] = []
    num_chunks = len(cut_specs) + 1
    prev_end: int | None = None
    for idx in range(num_chunks):
        is_first = idx == 0
        is_last = idx == num_chunks - 1
        keep_start: int | None = None if is_first else (prev_end + 1 if prev_end is not None else 0)
        keep_end: int | None = None if is_last else cut_specs[idx][0]
        aligned = True if is_last else cut_specs[idx][1]

        est_start_pts = 0 if keep_start is None else keep_start
        est_end_pts = (total_frames - 1) if keep_end is None else keep_end
        est_start_sec = est_start_pts / fps
        est_end_sec = (est_end_pts + 1) / fps
        est_frames = max(1, est_end_pts - est_start_pts + 1)

        if is_first or keep_start is None:
            export_start_time: str | None = None
        else:
            # Integer seconds strictly required by iw3/scene_boundary_cache.py:is_within_range()
            s_sec = math.floor(max(0.0, est_start_sec - padding_sec))
            export_start_time = format_hhmmss(s_sec) if s_sec > 0 else None

        if is_last or keep_end is None:
            export_end_time: str | None = None
        else:
            # Add +1s headroom so B-frames and FPSFilter flush cover the full flap.
            e_sec = math.ceil(min(duration + 1.0, est_end_sec + padding_sec + 1.0))
            export_end_time = format_hhmmss(e_sec)

        chunks.append(
            ChunkSpec(
                index=idx,
                keep_start_pts=keep_start,
                keep_end_pts=keep_end,
                export_start_time=export_start_time,
                export_end_time=export_end_time,
                est_start_sec=est_start_sec,
                est_end_sec=est_end_sec,
                est_frames=est_frames,
                aligned_to_scene=aligned,
            )
        )
        prev_end = keep_end

    return chunks


def _effective_rgb_and_depth_pixels(video_info: VideoInfo, settings: ParsedIW3Settings) -> tuple[int, int]:
    d = settings.depth_stage
    w, h = video_info.width, video_info.height
    if d.rotate in {"left", "right"}:
        w, h = h, w
    if d.max_output_height is not None and h > d.max_output_height:
        scale = d.max_output_height / h
        h = (d.max_output_height // 2) * 2
        w = max(2, (int(w * scale) // 2) * 2)
    rgb_px = max(1, w * h)

    # Approximate depth map dimensions (rounded up to multiple of 14 as in VDA/DA).
    short_side = min(w, h)
    target_short = d.resolution or 512
    if d.limit_resolution:
        target_short = min(target_short, short_side)
    target_short = ((target_short + 13) // 14) * 14
    scale_d = target_short / max(short_side, 1)
    dw = max(14, ((int(w * scale_d) + 13) // 14) * 14)
    dh = max(14, ((int(h * scale_d) + 13) // 14) * 14)
    depth_px = max(1, dw * dh)
    return rgb_px, depth_px


def estimate_bytes_per_frame(
    video_info: VideoInfo,
    settings: ParsedIW3Settings,
    calibrated_bpf: float | None = None,
) -> tuple[float, bool]:
    if calibrated_bpf is not None and calibrated_bpf > 0:
        return calibrated_bpf, True
    rgb_px, depth_px = _effective_rgb_and_depth_pixels(video_info, settings)
    est = rgb_px * DEFAULT_RGB_BYTES_PER_PX + depth_px * DEFAULT_DEPTH_BYTES_PER_PX
    return est, False


def compute_temp_budget_plan(
    video_info: VideoInfo,
    settings: ParsedIW3Settings,
    max_temp_gb: float,
    padding_sec: float = 2.0,
    temp_dir: Path | None = None,
    calibrated_bpf: float | None = None,
) -> TempBudgetPlan:
    """Convert a per-chunk temp export GiB cap into target chunk minutes and hard frame cap."""
    if max_temp_gb <= 0:
        raise ValueError("Max temp export size must be greater than 0 GiB.")

    fps = float(video_info.effective_fps)
    bpf, _ = estimate_bytes_per_frame(video_info, settings, calibrated_bpf=calibrated_bpf)
    pad_frames = int(math.ceil((padding_sec * 2.0 + 6.0) * fps))
    min_chunk_frames = max(2, int(round(min(15.0, max(2.0, video_info.duration_sec / 2.0)) * fps)))
    min_feasible_gb = ((min_chunk_frames + pad_frames) * bpf * DEFAULT_SAFETY_MARGIN) / (1024**3)

    budget_bytes = max_temp_gb * (1024**3)
    max_frames_hard = int((budget_bytes / (bpf * DEFAULT_SAFETY_MARGIN)) - pad_frames)
    if max_frames_hard < min_chunk_frames:
        raise ValueError(
            f"Max temp size {max_temp_gb:.1f} GiB is too small for this video "
            f"({video_info.width}x{video_info.height} @ {fps:.2f} fps, ~{bpf / (1024**2):.2f} MiB/frame). "
            f"Minimum feasible budget (including overlap padding) is ~{min_feasible_gb:.1f} GiB."
        )

    # Keep 15% headroom below hard cap so chunks can snap forward to a nearby scene cut.
    target_frames = max(min_chunk_frames, int(round(max_frames_hard * 0.85)))
    target_chunk_minutes = target_frames / (fps * 60.0)
    est_chunks = len(
        plan_chunks(
            video_info,
            scene_pts=None,
            chunk_minutes=target_chunk_minutes,
            padding_sec=padding_sec,
            max_chunk_frames=max_frames_hard,
        )
    )
    temp_free: int | None = None
    if temp_dir is not None:
        try:
            temp_free = shutil.disk_usage(_existing_anchor(temp_dir)).free
        except Exception:
            temp_free = None

    return TempBudgetPlan(
        max_temp_gb=float(max_temp_gb),
        target_chunk_minutes=target_chunk_minutes,
        max_chunk_frames=max_frames_hard,
        est_chunks=est_chunks,
        bytes_per_frame=bpf,
        min_feasible_gb=min_feasible_gb,
        temp_drive_free_bytes=temp_free,
    )


def _same_volume(path_a: Path, path_b: Path) -> bool:
    try:
        return path_a.resolve().drive.lower() == path_b.resolve().drive.lower()
    except Exception:
        return False


def _existing_anchor(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def check_disk_space(
    video_info: VideoInfo,
    settings: ParsedIW3Settings,
    pending_chunks: list[ChunkSpec],
    all_chunks: list[ChunkSpec],
    temp_dir: Path,
    output_dir: Path,
    padding_sec: float = 2.0,
    calibrated_bpf: float | None = None,
    keep_temp: bool = False,
) -> DiskEstimate:
    bpf, used_cal = estimate_bytes_per_frame(video_info, settings, calibrated_bpf=calibrated_bpf)
    fps = float(video_info.effective_fps)
    # Include worst-case keyframe seek overshoot (~6s) + both flaps on each chunk.
    pad_frames = int(math.ceil((padding_sec * 2.0 + 6.0) * fps))

    max_pending_frames = max((c.est_frames for c in pending_chunks), default=0)
    if keep_temp:
        total_export_frames = sum(c.est_frames + pad_frames for c in pending_chunks)
        chunk_export_bytes = int(total_export_frames * bpf * DEFAULT_SAFETY_MARGIN)
    else:
        chunk_export_bytes = int((max_pending_frames + pad_frames) * bpf * DEFAULT_SAFETY_MARGIN)

    all_chunks_video_bytes = int(video_info.duration_sec * DEFAULT_ENCODED_BYTES_PER_SEC)
    chunk_video_bytes = int((max_pending_frames / max(fps, 1e-6)) * DEFAULT_ENCODED_BYTES_PER_SEC)
    final_output_bytes = int(all_chunks_video_bytes * 1.05)

    temp_anchor = _existing_anchor(temp_dir)
    out_anchor = _existing_anchor(output_dir)
    temp_free = shutil.disk_usage(temp_anchor).free
    out_free = shutil.disk_usage(out_anchor).free
    same_drive = _same_volume(temp_anchor, out_anchor)

    temp_peak_bytes = chunk_export_bytes + all_chunks_video_bytes + DEFAULT_DISK_RESERVE_BYTES
    if same_drive:
        required_temp = temp_peak_bytes + final_output_bytes
        required_out = required_temp
    else:
        required_temp = temp_peak_bytes
        required_out = final_output_bytes + DEFAULT_DISK_RESERVE_BYTES

    temp_ok = temp_free >= required_temp
    output_ok = out_free >= required_out

    err: str | None = None
    if not temp_ok or not output_ok:
        parts = []
        if not temp_ok:
            parts.append(
                f"Insufficient space on temp drive ({temp_anchor}): "
                f"need ~{format_bytes(required_temp)}, have {format_bytes(temp_free)} free. "
                "Try a smaller --chunk-minutes value or point --temp-dir to a drive with more free space."
            )
        if not output_ok and not same_drive:
            parts.append(
                f"Insufficient space on output drive ({out_anchor}): "
                f"need ~{format_bytes(required_out)}, have {format_bytes(out_free)} free."
            )
        err = " ".join(parts)

    return DiskEstimate(
        chunk_export_bytes=chunk_export_bytes,
        chunk_video_bytes=chunk_video_bytes,
        all_chunks_video_bytes=all_chunks_video_bytes,
        temp_peak_bytes=required_temp,
        final_output_bytes=final_output_bytes,
        temp_drive_free_bytes=temp_free,
        output_drive_free_bytes=out_free,
        same_drive=same_drive,
        used_calibrated_bpf=used_cal,
        temp_ok=temp_ok,
        output_ok=output_ok,
        error_message=err,
    )
