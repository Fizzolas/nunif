"""End-to-end chunked two-pass orchestrator with resume, cancellation, and disk checks."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .command_builder import (
    build_pass1_args,
    build_pass2_args,
    compute_final_output_path,
    resolve_export_dir,
    validate_iw3_args,
)
from .config_loader import format_settings_summary, load_iw3_settings
from .paths import discover_paths, resolve_cfg_path
from .planner import (
    ChunkSpec,
    check_disk_space,
    compute_temp_budget_plan,
    format_bytes,
    format_hhmmss,
    plan_chunks,
    probe_video,
)
from .scene_scanner import load_scene_pts_from_cache
from .state import STATE_VERSION, ChunkRecord, RunState, compute_plan_fingerprint
from .stitcher import (
    build_stitch_command,
    count_video_frames,
    stitch_chunks,
    verify_chunk_continuity,
)
from .trimmer import trim_exported_chunk

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[float], None]
StageCallback = Callable[[str], None]

_TQDM_PCT_RE = re.compile(r"(\d{1,3})%\|")


def default_work_dir(input_video: Path, temp_root: Path | None = None) -> Path:
    root = temp_root if temp_root is not None else (Path(__file__).resolve().parent / "temp")
    return root / f"_work_{input_video.stem.strip()}"


@dataclass
class RunOptions:
    input_video: Path
    output_dir: Path
    temp_dir: Path | None = None
    preset_name: str | None = None
    chunk_minutes: float = 15.0
    max_chunk_gb: float | None = None
    padding_sec: float = 2.0
    keep_temp: bool = False
    dry_run: bool = False
    scan_scenes_on_dry_run: bool = False
    resume: bool = True
    force_fresh: bool = False
    ffmpeg_override: str | None = None
    nunif_dir: str | None = None
    hide_window: bool = True


@dataclass
class RunResult:
    ok: bool
    dry_run: bool
    output_path: Path | None = None
    work_dir: Path | None = None
    chunks: list[ChunkSpec] | None = None
    errors: list[str] | None = None


def _spec_from_record(rec: ChunkRecord) -> ChunkSpec:
    return ChunkSpec(
        index=rec.index,
        keep_start_pts=rec.keep_start_pts,
        keep_end_pts=rec.keep_end_pts,
        export_start_time=rec.export_start_time,
        export_end_time=rec.export_end_time,
        est_start_sec=rec.est_start_sec,
        est_end_sec=rec.est_end_sec,
        est_frames=rec.est_frames,
        aligned_to_scene=rec.aligned_to_scene,
    )


class ChunkRunner:
    def __init__(
        self,
        options: RunOptions,
        on_log: LogCallback | None = None,
        on_progress: ProgressCallback | None = None,
        on_stage: StageCallback | None = None,
    ):
        self.options = options
        self._on_log = on_log or (lambda _m: None)
        self._on_progress = on_progress or (lambda _p: None)
        self._on_stage = on_stage or (lambda _s: None)
        self._cancel_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen | None = None

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            except Exception:
                pass

    def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise InterruptedError("Cancelled by user.")

    def _log(self, msg: str) -> None:
        self._on_log(msg)

    def _stage(self, msg: str) -> None:
        self._on_stage(msg)

    def _run_subprocess(
        self,
        cmd: list[str],
        cwd: Path,
        label: str,
        pct_start: float = 0.0,
        pct_end: float = 100.0,
    ) -> None:
        self._check_cancelled()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        creationflags = subprocess.CREATE_NO_WINDOW if (os.name == "nt" and self.options.hide_window) else 0

        self._log(f"[{label}] {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=creationflags,
        )
        with self._proc_lock:
            self._active_proc = proc

        tail_lines: list[str] = []
        last_pct_sent = -1
        try:
            assert proc.stdout is not None
            buf = b""
            while True:
                if self._cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise InterruptedError(f"{label} cancelled by user.")
                chunk = proc.stdout.read(256)
                if not chunk:
                    break
                buf += chunk
                while True:
                    idx_r = buf.find(b"\r")
                    idx_n = buf.find(b"\n")
                    if idx_r == -1 and idx_n == -1:
                        break
                    if idx_r == -1:
                        sep = idx_n
                    elif idx_n == -1:
                        sep = idx_r
                    else:
                        sep = min(idx_r, idx_n)
                    line_bytes = buf[:sep]
                    buf = buf[sep + 1 :]
                    text = line_bytes.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    m = _TQDM_PCT_RE.search(text)
                    if m:
                        local_pct = min(100, max(0, int(m.group(1))))
                        overall = pct_start + (pct_end - pct_start) * (local_pct / 100.0)
                        if local_pct != last_pct_sent and (local_pct % 5 == 0 or local_pct == 100):
                            last_pct_sent = local_pct
                            self._on_progress(overall)
                    else:
                        self._log(text)
                        tail_lines.append(text)
                        if len(tail_lines) > 30:
                            tail_lines.pop(0)

            if buf:
                text = buf.decode("utf-8", errors="replace").strip()
                if text:
                    self._log(text)
                    tail_lines.append(text)

            rc = proc.wait()
        finally:
            with self._proc_lock:
                self._active_proc = None

        self._check_cancelled()
        if rc != 0:
            tail = "\n".join(tail_lines[-15:])
            raise RuntimeError(f"{label} failed (exit code {rc}):\n{tail}")
        self._on_progress(pct_end)

    def run(self) -> RunResult:
        opts = self.options
        input_video = opts.input_video.resolve()
        output_dir = opts.output_dir.resolve()
        work_dir = opts.temp_dir.resolve() if opts.temp_dir else default_work_dir(input_video)

        if not input_video.is_file():
            raise FileNotFoundError(f"Input movie not found: {input_video}")

        self._stage("Loading iw3 settings...")
        paths = discover_paths(nunif_dir=opts.nunif_dir, ffmpeg_override=opts.ffmpeg_override)
        cfg_path = resolve_cfg_path(paths, opts.preset_name)
        settings = load_iw3_settings(cfg_path, preset_name=opts.preset_name)

        self._log(format_settings_summary(settings))
        self._log(f"Config file: {cfg_path}")
        for w in settings.warnings:
            self._log(f"WARNING: {w}")
        if settings.errors:
            for e in settings.errors:
                self._log(f"ERROR: {e}")
            return RunResult(ok=False, dry_run=opts.dry_run, work_dir=work_dir, errors=settings.errors)

        if not paths.ffmpeg_exe:
            msg = (
                "ffmpeg.exe not found on PATH, original PATH, or common Windows locations. "
                "Install ffmpeg or pass --ffmpeg <path>."
            )
            self._log(f"ERROR: {msg}")
            return RunResult(ok=False, dry_run=opts.dry_run, work_dir=work_dir, errors=[msg])
        self._log(f"ffmpeg: {paths.ffmpeg_exe}")

        self._stage("Probing input video...")
        video_info = probe_video(input_video, max_fps=settings.depth_stage.max_fps)
        self._log(
            f"Input: {input_video.name} | {video_info.width}x{video_info.height} | "
            f"src={float(video_info.source_fps):.3f} fps -> eff={float(video_info.effective_fps):.3f} fps | "
            f"dur={format_hhmmss(int(round(video_info.duration_sec)))} ({video_info.estimated_frames} est frames) | "
            f"audio={', '.join(video_info.audio_codecs) if video_info.has_audio else 'none'}"
        )

        effective_chunk_minutes = opts.chunk_minutes
        max_chunk_frames: int | None = None
        if opts.max_chunk_gb is not None:
            budget = compute_temp_budget_plan(
                video_info=video_info,
                settings=settings,
                max_temp_gb=opts.max_chunk_gb,
                padding_sec=opts.padding_sec,
                temp_dir=work_dir,
            )
            effective_chunk_minutes = budget.target_chunk_minutes
            max_chunk_frames = budget.max_chunk_frames
            self._log(
                f"Temp budget: {budget.max_temp_gb:.1f} GiB/chunk -> "
                f"target ~{effective_chunk_minutes:.1f} min/chunk "
                f"(cap {max_chunk_frames} frames, est {budget.bytes_per_frame / (1024**2):.2f} MiB/frame)"
            )

        # Validate generated command flags against the installed iw3 parser.
        final_output = compute_final_output_path(settings, input_video, output_dir)
        sample_p1_root = work_dir / "exports" / "chunk_0000"
        sample_p1_yml = resolve_export_dir(sample_p1_root, input_video) / "iw3_export.yml"
        sample_chunk_out = work_dir / "chunks" / f"chunk_0000.{settings.stereo_stage.video_format}"
        scene_cache_path = work_dir / "scene_cache.json"

        tmpl_p1 = build_pass1_args(
            settings,
            input_video=input_video,
            export_output_root=sample_p1_root,
            start_time=None,
            end_time=None,
            scene_cache_file=scene_cache_path if settings.depth_stage.scene_detect else None,
        )
        tmpl_p2 = build_pass2_args(settings, export_yaml=sample_p1_yml, chunk_output_video=sample_chunk_out)

        p1_errs = validate_iw3_args(tmpl_p1)
        p2_errs = validate_iw3_args(tmpl_p2)
        if p1_errs or p2_errs:
            errs = [f"Pass 1 flag error: {e}" for e in p1_errs] + [f"Pass 2 flag error: {e}" for e in p2_errs]
            for e in errs:
                self._log(f"ERROR: {e}")
            return RunResult(ok=False, dry_run=opts.dry_run, work_dir=work_dir, errors=errs)

        # Dry-run mode
        if opts.dry_run:
            self._stage("Dry run: planning chunks...")
            scene_pts: set[int] | None = None
            if opts.scan_scenes_on_dry_run:
                work_dir.mkdir(parents=True, exist_ok=True)
                self._run_scene_scan(
                    paths.python_exe, paths.nunif_dir, paths.ffmpeg_exe, settings, input_video, scene_cache_path
                )
                scene_pts = load_scene_pts_from_cache(scene_cache_path)
            else:
                scene_pts = load_scene_pts_from_cache(scene_cache_path)
                if scene_pts is None and settings.depth_stage.scene_detect_cache:
                    try:
                        from iw3 import scene_boundary_cache as SceneBoundaryCache

                        scene_pts = SceneBoundaryCache.try_load_cache(
                            str(input_video),
                            max_fps=settings.depth_stage.max_fps,
                            start_time=None,
                            end_time=None,
                        )
                    except Exception:
                        scene_pts = None

            specs = plan_chunks(
                video_info,
                scene_pts=scene_pts,
                chunk_minutes=effective_chunk_minutes,
                padding_sec=opts.padding_sec,
                max_chunk_frames=max_chunk_frames,
            )
            disk = check_disk_space(
                video_info=video_info,
                settings=settings,
                pending_chunks=specs,
                all_chunks=specs,
                temp_dir=work_dir,
                output_dir=output_dir,
                padding_sec=opts.padding_sec,
                keep_temp=opts.keep_temp,
            )
            self._log_plan(specs, scene_pts is not None, disk, final_output, work_dir)

            first = specs[0]
            p1_ex = build_pass1_args(
                settings,
                input_video=input_video,
                export_output_root=work_dir / "exports" / f"chunk_{first.index:04d}",
                start_time=first.export_start_time,
                end_time=first.export_end_time,
                scene_cache_file=scene_cache_path if settings.depth_stage.scene_detect else None,
            )
            p2_ex = build_pass2_args(settings, export_yaml=sample_p1_yml, chunk_output_video=sample_chunk_out)
            stitch_ex = build_stitch_command(
                ffmpeg_exe=paths.ffmpeg_exe,
                concat_list_path=work_dir / "concat_list.txt",
                source_video=input_video,
                output_path=final_output,
                video_format=settings.stereo_stage.video_format,
            )
            self._log("\nSample Pass 1 command:")
            self._log(f"  {paths.python_exe} -m iw3.chunker.iw3_export_runner {' '.join(p1_ex)}")
            self._log("\nSample Pass 2 command:")
            self._log(f"  {paths.python_exe} -m iw3.cli {' '.join(p2_ex)}")
            self._log("\nStitch command:")
            self._log(f"  {' '.join(stitch_ex)}")
            if disk.error_message:
                self._log(f"\nDISK CHECK WARNING: {disk.error_message}")
            return RunResult(
                ok=disk.temp_ok and disk.output_ok,
                dry_run=True,
                output_path=final_output,
                work_dir=work_dir,
                chunks=specs,
                errors=[disk.error_message] if disk.error_message else None,
            )

        # Full execution mode
        if opts.force_fresh and work_dir.exists():
            self._log(f"Removing existing temp work directory: {work_dir}")
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "exports").mkdir(parents=True, exist_ok=True)
        (work_dir / "chunks").mkdir(parents=True, exist_ok=True)

        state_path = work_dir / "resume.json"
        fingerprint = compute_plan_fingerprint(
            input_video=input_video,
            cfg_raw_values=settings.raw_values,
            chunk_minutes=opts.chunk_minutes,
            padding_sec=opts.padding_sec,
            max_chunk_gb=opts.max_chunk_gb,
        )

        state: RunState | None = None
        if opts.resume and state_path.is_file():
            loaded = RunState.load(state_path)
            if loaded.plan_fingerprint != fingerprint:
                raise RuntimeError(
                    f"Existing resume state at {state_path} does not match the current movie or iw3 settings. "
                    "Use --force-fresh to discard it or choose a different --temp-dir."
                )
            state = loaded
            done_cnt = sum(1 for c in state.chunks if c.status == "done")
            self._log(f"Resuming previous run from {state_path} ({done_cnt}/{len(state.chunks)} chunks done).")

        if state is None:
            state = RunState(
                version=STATE_VERSION,
                plan_fingerprint=fingerprint,
                input_video=str(input_video),
                output_file=str(final_output),
                preset_name=opts.preset_name,
                cfg_path=str(cfg_path),
                chunk_minutes=effective_chunk_minutes,
                max_chunk_gb=opts.max_chunk_gb,
                padding_sec=opts.padding_sec,
                scene_cache_file=str(scene_cache_path),
            )
            state.save(state_path)

        # Global AutoCrop analysis (iw3 export_video has # TODO: AutoCrop)
        if settings.depth_stage.autocrop and not state.autocrop_done:
            self._stage("Running global AutoCrop analysis...")
            crop_json = work_dir / "autocrop.json"
            self._run_autocrop_scan(paths.python_exe, paths.nunif_dir, settings, input_video, crop_json)
            with open(crop_json, "r", encoding="utf-8") as f:
                crop_data = json.load(f)
            crop = crop_data.get("crop")
            if isinstance(crop, list) and len(crop) == 4:
                state.autocrop_filter = f"crop=x={crop[0]}:y={crop[1]}:w={crop[2]}:h={crop[3]}"
                self._log(f"Global AutoCrop filter: {state.autocrop_filter}")
            else:
                state.autocrop_filter = None
                self._log("Global AutoCrop detected no crop.")
            state.autocrop_done = True
            state.save(state_path)

        # Global TransNetV2 scene boundary scan (single pass, reused by chunk planner + all Pass 1 chunks)
        if not state.scene_scan_done or not scene_cache_path.is_file():
            self._stage("Scanning scene boundaries...")
            self._run_scene_scan(
                paths.python_exe,
                paths.nunif_dir,
                paths.ffmpeg_exe,
                settings,
                input_video,
                scene_cache_path,
            )
            state.scene_scan_done = True
            state.save(state_path)

        scene_pts = load_scene_pts_from_cache(scene_cache_path) or set()

        # Plan chunks once and persist in resume.json
        if not state.chunks:
            specs = plan_chunks(
                video_info,
                scene_pts=scene_pts,
                chunk_minutes=effective_chunk_minutes,
                padding_sec=opts.padding_sec,
                max_chunk_frames=max_chunk_frames,
            )
            for sp in specs:
                chunk_vid = work_dir / "chunks" / f"chunk_{sp.index:04d}.{settings.stereo_stage.video_format}"
                state.chunks.append(
                    ChunkRecord(
                        index=sp.index,
                        keep_start_pts=sp.keep_start_pts,
                        keep_end_pts=sp.keep_end_pts,
                        export_start_time=sp.export_start_time,
                        export_end_time=sp.export_end_time,
                        est_start_sec=sp.est_start_sec,
                        est_end_sec=sp.est_end_sec,
                        est_frames=sp.est_frames,
                        aligned_to_scene=sp.aligned_to_scene,
                        chunk_video_path=str(chunk_vid),
                    )
                )
            state.save(state_path)

        all_specs = [_spec_from_record(r) for r in state.chunks]
        disk_init = check_disk_space(
            video_info=video_info,
            settings=settings,
            pending_chunks=[_spec_from_record(r) for r in state.chunks if r.status != "done"],
            all_chunks=all_specs,
            temp_dir=work_dir,
            output_dir=output_dir,
            padding_sec=opts.padding_sec,
            keep_temp=opts.keep_temp,
        )
        self._log_plan(all_specs, True, disk_init, final_output, work_dir)
        if disk_init.error_message:
            raise RuntimeError(disk_init.error_message)

        num_chunks = len(state.chunks)
        calibrated_bpf: float | None = next(
            (r.bytes_per_frame for r in state.chunks if r.bytes_per_frame and r.bytes_per_frame > 0),
            None,
        )

        # Render chunks (weight: 5%..95% progress bar)
        for rec in state.chunks:
            self._check_cancelled()
            if rec.status == "done":
                if Path(rec.chunk_video_path).is_file() and Path(rec.chunk_video_path).stat().st_size > 0:
                    continue
                self._log(f"[chunk {rec.index:04d}] Output missing; resetting chunk to pending.")
                rec.status = "pending"
                state.save(state_path)

            pending_specs = [_spec_from_record(r) for r in state.chunks if r.status != "done"]
            disk_chk = check_disk_space(
                video_info=video_info,
                settings=settings,
                pending_chunks=pending_specs,
                all_chunks=all_specs,
                temp_dir=work_dir,
                output_dir=output_dir,
                padding_sec=opts.padding_sec,
                calibrated_bpf=calibrated_bpf,
                keep_temp=opts.keep_temp,
            )
            if not disk_chk.temp_ok or not disk_chk.output_ok:
                raise RuntimeError(disk_chk.error_message or "Insufficient disk space.")

            chunk_base_pct = 5.0 + 90.0 * (rec.index / num_chunks)
            chunk_span_pct = 90.0 / num_chunks
            p1_end_pct = chunk_base_pct + chunk_span_pct * 0.55
            p2_end_pct = chunk_base_pct + chunk_span_pct

            export_root = work_dir / "exports" / f"chunk_{rec.index:04d}"
            export_dir = resolve_export_dir(export_root, input_video)
            export_yml = export_dir / "iw3_export.yml"
            chunk_video = Path(rec.chunk_video_path)

            if rec.status == "pending":
                self._stage(f"Chunk {rec.index + 1}/{num_chunks}: Pass 1 (Depth Export)")
                if export_root.exists():
                    shutil.rmtree(export_root, ignore_errors=True)
                export_root.mkdir(parents=True, exist_ok=True)
                p1_args = build_pass1_args(
                    settings,
                    input_video=input_video,
                    export_output_root=export_root,
                    start_time=rec.export_start_time,
                    end_time=rec.export_end_time,
                    scene_cache_file=scene_cache_path if settings.depth_stage.scene_detect else None,
                    extra_vf=state.autocrop_filter,
                )
                self._run_subprocess(
                    [str(paths.python_exe), "-m", "iw3.chunker.iw3_export_runner", *p1_args],
                    cwd=paths.nunif_dir,
                    label=f"chunk {rec.index:04d} pass1",
                    pct_start=chunk_base_pct,
                    pct_end=p1_end_pct,
                )
                rec.status = "pass1_done"
                state.save(state_path)

            if rec.status == "pass1_done":
                self._stage(f"Chunk {rec.index + 1}/{num_chunks}: Trimming padding frames")
                trim_res = trim_exported_chunk(
                    export_dir=export_dir,
                    keep_start_pts=rec.keep_start_pts,
                    keep_end_pts=rec.keep_end_pts,
                )
                total_exported = trim_res.kept_count + trim_res.trimmed_count
                if total_exported > 0:
                    rec.bytes_per_frame = trim_res.export_bytes_before_trim / total_exported
                    if calibrated_bpf is None:
                        calibrated_bpf = rec.bytes_per_frame
                rec.actual_first_pts = trim_res.first_pts
                rec.actual_last_pts = trim_res.last_pts
                rec.actual_frames = trim_res.kept_count
                rec.status = "trimmed"
                state.save(state_path)
                self._log(
                    f"[chunk {rec.index:04d} trim] kept={trim_res.kept_count}, "
                    f"trimmed={trim_res.trimmed_count}, pts={trim_res.first_pts}..{trim_res.last_pts}, "
                    f"gaps={trim_res.gap_count}, "
                    f"size={(rec.bytes_per_frame or 0) / 1024:.1f} KiB/frame"
                )
                if trim_res.gap_count > 0:
                    self._log(
                        f"[chunk {rec.index:04d} trim] WARN: Detected {trim_res.gap_count} PTS gap(s) "
                        "(source video may be VFR)."
                    )

            if rec.status == "trimmed":
                self._stage(f"Chunk {rec.index + 1}/{num_chunks}: Pass 2 (Stereo & Encode)")
                chunk_video.parent.mkdir(parents=True, exist_ok=True)
                p2_args = build_pass2_args(
                    settings,
                    export_yaml=export_yml,
                    chunk_output_video=chunk_video,
                )
                self._run_subprocess(
                    [str(paths.python_exe), "-m", "iw3.cli", *p2_args],
                    cwd=paths.nunif_dir,
                    label=f"chunk {rec.index:04d} pass2",
                    pct_start=p1_end_pct,
                    pct_end=p2_end_pct,
                )
                actual_vid_frames = count_video_frames(chunk_video)
                if rec.actual_frames is not None and actual_vid_frames != rec.actual_frames:
                    raise RuntimeError(
                        f"Chunk {rec.index:04d} frame count mismatch after Pass 2: "
                        f"expected {rec.actual_frames}, got {actual_vid_frames}."
                    )
                rec.status = "done"
                state.save(state_path)
                if not opts.keep_temp and export_root.exists():
                    shutil.rmtree(export_root, ignore_errors=True)
                    self._log(f"[chunk {rec.index:04d}] Deleted temp export PNGs.")

        # Verify continuity & stitch
        self._stage("Verifying chunk continuity and stitching...")
        issues = verify_chunk_continuity(state.chunks)
        if issues:
            raise RuntimeError("Chunk continuity check failed:\n" + "\n".join(issues))

        chunk_files = [Path(r.chunk_video_path) for r in state.chunks]
        expected_total = sum(r.actual_frames for r in state.chunks if r.actual_frames is not None)
        stitch_chunks(
            chunk_files=chunk_files,
            source_video=input_video,
            final_output=final_output,
            concat_list_path=work_dir / "concat_list.txt",
            ffmpeg_exe=paths.ffmpeg_exe,
            video_format=settings.stereo_stage.video_format,
            has_audio=video_info.has_audio,
            expected_frames=expected_total if expected_total > 0 else None,
            log_cb=self._log,
            cancel_event=self._cancel_event,
        )

        state.completed = True
        state.save(state_path)
        self._on_progress(100.0)

        if not opts.keep_temp:
            self._log(f"Cleaning up temp work directory: {work_dir}")
            shutil.rmtree(work_dir, ignore_errors=True)

        self._stage("Finished")
        self._log(f"Final output: {final_output}")
        return RunResult(
            ok=True,
            dry_run=False,
            output_path=final_output,
            work_dir=work_dir,
            chunks=all_specs,
        )

    def _run_scene_scan(
        self,
        python_exe: Path,
        nunif_dir: Path,
        ffmpeg_exe: str,
        settings,
        input_video: Path,
        out_cache: Path,
    ) -> None:
        d = settings.depth_stage
        cmd = [
            str(python_exe),
            "-m",
            "iw3.chunker.scene_scanner",
            "scene",
            "-i",
            str(input_video),
            "--output-cache",
            str(out_cache),
            "--max-fps",
            str(d.max_fps),
            "--gpu",
            str(d.gpu[0]),
            "--fallback-ffmpeg",
            ffmpeg_exe,
        ]
        if d.hwaccel:
            cmd += ["--hwaccel", d.hwaccel]
        if not d.software_fallback:
            cmd.append("--disable-software-fallback")
        if not d.scene_detect_cache:
            cmd.append("--no-cache")
        self._run_subprocess(cmd, cwd=nunif_dir, label="scene_scan", pct_start=0.0, pct_end=5.0)

    def _run_autocrop_scan(
        self,
        python_exe: Path,
        nunif_dir: Path,
        settings,
        input_video: Path,
        out_json: Path,
    ) -> None:
        d = settings.depth_stage
        cmd = [
            str(python_exe),
            "-m",
            "iw3.chunker.scene_scanner",
            "autocrop",
            "-i",
            str(input_video),
            "--output-json",
            str(out_json),
            "--mode",
            str(d.autocrop),
            "--gpu",
            str(d.gpu[0]),
            "--batch-size",
            str(d.batch_size),
        ]
        if d.vf:
            cmd += ["--vf", d.vf]
        if d.hwaccel:
            cmd += ["--hwaccel", d.hwaccel]
        if not d.software_fallback:
            cmd.append("--disable-software-fallback")
        self._run_subprocess(cmd, cwd=nunif_dir, label="autocrop_scan", pct_start=0.0, pct_end=2.0)

    def _log_plan(
        self,
        specs: list[ChunkSpec],
        has_scene_cuts: bool,
        disk,
        final_output: Path,
        work_dir: Path,
    ) -> None:
        self._log(f"\nPlan: {len(specs)} chunk(s) (scene cuts loaded: {'yes' if has_scene_cuts else 'no'})")
        self._log(f"Work dir:     {work_dir}")
        self._log(f"Final output: {final_output}")
        for c in specs:
            k_start = "start" if c.keep_start_pts is None else str(c.keep_start_pts)
            k_end = "end" if c.keep_end_pts is None else str(c.keep_end_pts)
            e_start = c.export_start_time or "start"
            e_end = c.export_end_time or "end"
            snap = "scene" if c.aligned_to_scene else "fallback"
            self._log(
                f"  Chunk {c.index:04d}: keep PTS {k_start}..{k_end} "
                f"({c.est_frames} est frames, {c.est_start_sec / 60:.2f}m..{c.est_end_sec / 60:.2f}m, {snap}) "
                f"| export {e_start}..{e_end}"
            )
        cal_note = "calibrated from completed chunk" if disk.used_calibrated_bpf else "worst-case noisy PNG estimate"
        self._log(f"\nDisk estimate ({cal_note}):")
        self._log(f"  Peak chunk export PNGs:  {format_bytes(disk.chunk_export_bytes)}")
        self._log(f"  All chunks video est:    {format_bytes(disk.all_chunks_video_bytes)}")
        self._log(
            f"  Temp drive free / req:   "
            f"{format_bytes(disk.temp_drive_free_bytes)} / {format_bytes(disk.temp_peak_bytes)}"
        )
        if not disk.same_drive:
            self._log(
                f"  Output drive free / req: "
                f"{format_bytes(disk.output_drive_free_bytes)} / {format_bytes(disk.final_output_bytes)}"
            )
