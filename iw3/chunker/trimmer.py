"""Frame-exact trimming on exported RGB/depth PNGs and iw3_export.yml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrimResult:
    kept_count: int
    trimmed_count: int
    first_pts: int
    last_pts: int
    export_bytes_before_trim: int
    export_bytes_after_trim: int
    gap_count: int


def _list_pts_pngs(directory: Path) -> dict[int, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Export directory missing: {directory}")
    mapping: dict[int, Path] = {}
    for entry in directory.iterdir():
        if not entry.is_file() or entry.suffix.lower() != ".png":
            continue
        try:
            pts = int(entry.stem, 10)
        except ValueError as exc:
            raise ValueError(f"Non-numeric exported PNG filename: {entry.name}") from exc
        mapping[pts] = entry
    return mapping


def _dir_bytes(directory: Path) -> int:
    total = 0
    if not directory.is_dir():
        return 0
    for entry in directory.iterdir():
        if entry.is_file():
            total += entry.stat().st_size
    return total


def trim_exported_chunk(
    export_dir: Path,
    keep_start_pts: int | None,
    keep_end_pts: int | None,
) -> TrimResult:
    """Trim padding frames from exported rgb/ and depth/ folders and prepare YAML for video-only Pass 2.

    Also deletes audio.m4a and clears audio_file in iw3_export.yml because iw3's ExportConfig
    defaults audio_file to 'audio.m4a' whenever the file exists on disk.
    """
    yml_path = export_dir / "iw3_export.yml"
    if not yml_path.is_file():
        raise FileNotFoundError(f"Export YAML not found: {yml_path}")

    with open(yml_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    if not isinstance(config_data, dict):
        raise ValueError(f"Invalid YAML contents in {yml_path}")

    rgb_rel = config_data.get("rgb_dir") or "rgb"
    depth_rel = config_data.get("depth_dir") or "depth"
    rgb_dir = Path(rgb_rel) if os.path.isabs(rgb_rel) else export_dir / rgb_rel
    depth_dir = Path(depth_rel) if os.path.isabs(depth_rel) else export_dir / depth_rel

    rgb_map = _list_pts_pngs(rgb_dir)
    depth_map = _list_pts_pngs(depth_dir)

    if not rgb_map:
        raise ValueError(f"No exported RGB PNGs found in {rgb_dir}")
    if set(rgb_map.keys()) != set(depth_map.keys()):
        rgb_only = len(set(rgb_map.keys()) - set(depth_map.keys()))
        depth_only = len(set(depth_map.keys()) - set(rgb_map.keys()))
        raise ValueError(
            f"RGB/depth PTS mismatch in {export_dir}: "
            f"rgb={len(rgb_map)}, depth={len(depth_map)}, "
            f"rgb_only={rgb_only}, depth_only={depth_only}"
        )

    all_pts = sorted(rgb_map.keys())
    min_pts, max_pts = all_pts[0], all_pts[-1]
    if keep_start_pts is not None and min_pts > keep_start_pts:
        raise ValueError(
            f"Exported chunk missing leading frames: min_pts={min_pts} > keep_start_pts={keep_start_pts}. "
            "Increase padding or check seek accuracy."
        )
    if keep_end_pts is not None and max_pts < keep_end_pts:
        raise ValueError(
            f"Exported chunk missing trailing frames: max_pts={max_pts} < keep_end_pts={keep_end_pts}. "
            "Increase padding or check end_time."
        )

    bytes_before = _dir_bytes(rgb_dir) + _dir_bytes(depth_dir)

    kept_pts: list[int] = []
    trimmed_count = 0
    for pts in all_pts:
        too_early = keep_start_pts is not None and pts < keep_start_pts
        too_late = keep_end_pts is not None and pts > keep_end_pts
        if too_early or too_late:
            rgb_map[pts].unlink(missing_ok=True)
            depth_map[pts].unlink(missing_ok=True)
            trimmed_count += 1
        else:
            kept_pts.append(pts)

    if not kept_pts:
        raise ValueError(
            f"Trimming left zero frames in {export_dir} "
            f"(available={min_pts}..{max_pts}, keep={keep_start_pts}..{keep_end_pts})"
        )

    # Remove audio.m4a so Pass 2 produces a clean video-only chunk (original audio is muxed at stitch time).
    audio_rel = config_data.get("audio_file")
    candidates = [export_dir / "audio.m4a"]
    if audio_rel:
        candidates.append(Path(audio_rel) if os.path.isabs(audio_rel) else export_dir / audio_rel)
    for audio_path in candidates:
        if audio_path.is_file():
            audio_path.unlink(missing_ok=True)

    config_data["audio_file"] = None
    kept_set_str = {str(pts).zfill(8) for pts in kept_pts}
    user_data = config_data.get("user_data")
    if isinstance(user_data, dict):
        raw_sb = user_data.get("scene_boundary")
        if isinstance(raw_sb, str) and raw_sb.strip():
            filtered = [tok for tok in raw_sb.split(",") if tok.strip() in kept_set_str]
            user_data["scene_boundary"] = ",".join(filtered)

    tmp_yml = yml_path.with_suffix(".yml.tmp")
    with open(tmp_yml, "w", encoding="utf-8") as f:
        yaml.dump(config_data, f, encoding="utf-8", default_flow_style=False, sort_keys=False)
    os.replace(tmp_yml, yml_path)

    bytes_after = _dir_bytes(rgb_dir) + _dir_bytes(depth_dir)
    first_pts, last_pts = kept_pts[0], kept_pts[-1]
    gap_count = (last_pts - first_pts + 1) - len(kept_pts)

    return TrimResult(
        kept_count=len(kept_pts),
        trimmed_count=trimmed_count,
        first_pts=first_pts,
        last_pts=last_pts,
        export_bytes_before_trim=bytes_before,
        export_bytes_after_trim=bytes_after,
        gap_count=gap_count,
    )
