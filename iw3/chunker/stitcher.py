"""Verify chunk continuity and stitch video-only chunks with original audio using ffmpeg."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Callable

import av

from .state import ChunkRecord

LogCallback = Callable[[str], None]


def count_video_frames(video_path: Path, verify_first_frame: bool = False) -> int:
    with av.open(str(video_path), mode="r") as container:
        if len(container.streams.video) == 0:
            raise ValueError(f"No video stream in {video_path}")
        stream = container.streams.video[0]
        count = 0
        decoded_first = not verify_first_frame
        for packet in container.demux(stream):
            if packet.size == 0:
                if not decoded_first and any(True for _ in packet.decode()):
                    decoded_first = True
                continue
            count += 1
            if not decoded_first and any(True for _ in packet.decode()):
                decoded_first = True
        if verify_first_frame and count > 0 and not decoded_first:
            raise RuntimeError(f"Could not decode any video frame from {video_path}")
        return count


def verify_chunk_continuity(chunk_records: list[ChunkRecord]) -> list[str]:
    """Check that all chunk video files exist and cover contiguous PTS ranges."""
    issues: list[str] = []
    if not chunk_records:
        return ["No chunks to stitch."]

    prev_last: int | None = None
    for rec in chunk_records:
        vpath = Path(rec.chunk_video_path)
        if not vpath.is_file() or vpath.stat().st_size == 0:
            issues.append(f"Chunk {rec.index:04d} output video missing or empty: {vpath}")
        if rec.actual_first_pts is None or rec.actual_last_pts is None:
            issues.append(f"Chunk {rec.index:04d} missing actual PTS range metadata.")
            continue
        if prev_last is not None and rec.actual_first_pts != prev_last + 1:
            issues.append(
                f"PTS gap/overlap between chunk {rec.index - 1:04d} (last={prev_last}) "
                f"and chunk {rec.index:04d} (first={rec.actual_first_pts})."
            )
        prev_last = rec.actual_last_pts
    return issues


def _escape_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "'\\''")


def _fallback_audio_args(video_format: str) -> list[str]:
    if video_format == "webm":
        return ["-c:a", "libopus", "-b:a", "160k"]
    return ["-c:a", "aac", "-b:a", "192k"]


def _run_ffmpeg(
    cmd: list[str],
    log_cb: LogCallback | None,
    cancel_event: threading.Event | None,
) -> tuple[int, str]:
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    output_lines: list[str] = []
    assert proc.stdout is not None
    while True:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            return -1, "Cancelled"
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            continue
        stripped = line.strip()
        if stripped:
            output_lines.append(stripped)
            if log_cb is not None:
                log_cb(stripped)
    return proc.returncode, "\n".join(output_lines[-20:])


def build_stitch_command(
    ffmpeg_exe: str,
    concat_list_path: Path,
    source_video: Path,
    output_path: Path,
    video_format: str,
    audio_args: list[str] | None = None,
) -> list[str]:
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-stats",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "copy",
        *(audio_args if audio_args is not None else ["-c:a", "copy"]),
    ]
    if video_format == "mp4":
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(output_path))
    return cmd


def stitch_chunks(
    chunk_files: list[Path],
    source_video: Path,
    final_output: Path,
    concat_list_path: Path,
    ffmpeg_exe: str,
    video_format: str,
    has_audio: bool,
    expected_frames: int | None = None,
    log_cb: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    concat_list_path.parent.mkdir(parents=True, exist_ok=True)
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for cf in chunk_files:
            f.write(f"file '{_escape_concat_path(cf)}'\n")

    final_output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = final_output.parent / f"_tmp_{final_output.name}"
    if tmp_output.exists():
        tmp_output.unlink(missing_ok=True)

    cmd = build_stitch_command(
        ffmpeg_exe=ffmpeg_exe,
        concat_list_path=concat_list_path,
        source_video=source_video,
        output_path=tmp_output,
        video_format=video_format,
        audio_args=["-c:a", "copy"],
    )
    if log_cb:
        log_cb(f"[stitch] Running: {' '.join(cmd)}")
    rc, tail = _run_ffmpeg(cmd, log_cb=log_cb, cancel_event=cancel_event)

    if rc == -1 and cancel_event is not None and cancel_event.is_set():
        tmp_output.unlink(missing_ok=True)
        raise InterruptedError("Stitch cancelled by user.")

    if rc != 0 and has_audio:
        if log_cb:
            log_cb(
                f"[stitch] WARN: Stream-copying audio failed (exit {rc}). "
                f"Retrying with re-encoded audio for .{video_format}..."
            )
        tmp_output.unlink(missing_ok=True)
        audio_args = _fallback_audio_args(video_format)
        cmd_retry = build_stitch_command(
            ffmpeg_exe=ffmpeg_exe,
            concat_list_path=concat_list_path,
            source_video=source_video,
            output_path=tmp_output,
            video_format=video_format,
            audio_args=audio_args,
        )
        rc, tail = _run_ffmpeg(cmd_retry, log_cb=log_cb, cancel_event=cancel_event)

    if rc != 0:
        tmp_output.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg stitch failed (exit {rc}):\n{tail}")

    if not tmp_output.is_file() or tmp_output.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced an empty output file: {tmp_output}")

    # Verify the stitched container opens cleanly, decodes a frame, and matches expected frame count.
    if log_cb:
        log_cb("[stitch] Verifying stitched output...")
    try:
        actual_n = count_video_frames(tmp_output, verify_first_frame=True)
    except Exception:
        tmp_output.unlink(missing_ok=True)
        raise

    if actual_n == 0:
        tmp_output.unlink(missing_ok=True)
        raise RuntimeError("Stitched output contains no decodable video frames.")

    if expected_frames is not None and actual_n != expected_frames:
        if log_cb:
            log_cb(f"[stitch] WARN: Expected {expected_frames} frames, got {actual_n} frames in stitched output.")
    elif log_cb:
        log_cb(f"[stitch] Verified {actual_n} video frames.")

    os.replace(tmp_output, final_output)
    return final_output
