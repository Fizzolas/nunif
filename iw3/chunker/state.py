"""Atomic JSON resume state for iw3-chunker."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

STATE_VERSION = 1
ChunkStatus = Literal["pending", "pass1_done", "trimmed", "done"]


@dataclass
class ChunkRecord:
    index: int
    keep_start_pts: int | None
    keep_end_pts: int | None
    export_start_time: str | None
    export_end_time: str | None
    est_start_sec: float
    est_end_sec: float
    est_frames: int
    aligned_to_scene: bool
    status: ChunkStatus = "pending"
    chunk_video_path: str = ""
    actual_first_pts: int | None = None
    actual_last_pts: int | None = None
    actual_frames: int | None = None
    bytes_per_frame: float | None = None


@dataclass
class RunState:
    version: int
    plan_fingerprint: str
    input_video: str
    output_file: str
    preset_name: str | None
    cfg_path: str
    chunk_minutes: float
    padding_sec: float
    scene_cache_file: str = ""
    max_chunk_gb: float | None = None
    autocrop_filter: str | None = None
    autocrop_done: bool = False
    scene_scan_done: bool = False
    completed: bool = False
    chunks: list[ChunkRecord] = field(default_factory=list)

    def save(self, state_path: Path) -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        os.replace(tmp_path, state_path)

    @classmethod
    def load(cls, state_path: Path) -> "RunState":
        with open(state_path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = json.load(f)
        chunks = [ChunkRecord(**c) for c in raw.get("chunks", [])]
        return cls(
            version=int(raw.get("version", STATE_VERSION)),
            plan_fingerprint=str(raw["plan_fingerprint"]),
            input_video=str(raw["input_video"]),
            output_file=str(raw["output_file"]),
            preset_name=raw.get("preset_name"),
            cfg_path=str(raw.get("cfg_path", "")),
            chunk_minutes=float(raw.get("chunk_minutes", 15.0)),
            padding_sec=float(raw.get("padding_sec", 2.0)),
            scene_cache_file=str(raw.get("scene_cache_file", "")),
            max_chunk_gb=float(raw["max_chunk_gb"]) if raw.get("max_chunk_gb") is not None else None,
            autocrop_filter=raw.get("autocrop_filter"),
            autocrop_done=bool(raw.get("autocrop_done", False)),
            scene_scan_done=bool(raw.get("scene_scan_done", False)),
            completed=bool(raw.get("completed", False)),
            chunks=chunks,
        )


def compute_plan_fingerprint(
    input_video: Path,
    cfg_raw_values: dict[str, Any],
    chunk_minutes: float,
    padding_sec: float,
    max_chunk_gb: float | None = None,
) -> str:
    stat = input_video.stat()
    # Ignore GUI-only transient keys so moving a window or picking a preset name doesn't break resume.
    ignored = {"txt_input", "txt_output", "cbo_app_preset", "cbo_language", "txt_autocrop_test"}
    relevant_cfg = {k: v for k, v in sorted(cfg_raw_values.items()) if k not in ignored}
    payload = {
        "input_path": str(input_video.resolve()),
        "size": stat.st_size,
        "mtime": int(stat.st_mtime),
        "chunk_minutes": round(float(chunk_minutes), 4),
        "max_chunk_gb": round(float(max_chunk_gb), 4) if max_chunk_gb is not None else None,
        "padding_sec": round(float(padding_sec), 4),
        "cfg": relevant_cfg,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
