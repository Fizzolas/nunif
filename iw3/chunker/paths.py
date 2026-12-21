"""Path discovery for nunif install, iw3 config/presets, Python, and ffmpeg."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NunifPaths:
    root_dir: Path
    nunif_dir: Path
    chunker_dir: Path
    default_temp_root: Path
    python_exe: Path
    pythonw_exe: Path
    config_dir: Path
    default_cfg_path: Path
    presets_dir: Path
    ffmpeg_exe: str | None


def _resolve_nunif_dir(explicit_nunif_dir: str | None) -> tuple[Path, Path]:
    if explicit_nunif_dir:
        nunif_dir = Path(explicit_nunif_dir).expanduser().resolve()
        if not (nunif_dir / "iw3").is_dir():
            raise FileNotFoundError(f"iw3 package not found under {nunif_dir}")
        root_dir = nunif_dir.parent if nunif_dir.name == "nunif" else nunif_dir
        return root_dir, nunif_dir

    chunker_dir = Path(__file__).resolve().parent
    cand_nunif = chunker_dir.parent.parent
    if (cand_nunif / "iw3").is_dir():
        root_dir = cand_nunif.parent if cand_nunif.name == "nunif" else cand_nunif
        return root_dir, cand_nunif

    pkg_parent = chunker_dir.parent
    candidate_sub = pkg_parent / "nunif"
    if (candidate_sub / "iw3").is_dir():
        return pkg_parent, candidate_sub
    if (pkg_parent / "iw3").is_dir():
        return pkg_parent, pkg_parent
    raise FileNotFoundError(
        f"Could not locate nunif repository relative to {chunker_dir}. Pass --nunif-dir explicitly."
    )


def _resolve_python_executables(root_dir: Path) -> tuple[Path, Path]:
    bundled_py = root_dir / "python" / "python.exe"
    bundled_pyw = root_dir / "python" / "pythonw.exe"
    if bundled_py.is_file():
        return bundled_py, bundled_pyw if bundled_pyw.is_file() else bundled_py

    cur = Path(sys.executable).resolve()
    if cur.name.lower() == "pythonw.exe":
        py_sibling = cur.with_name("python.exe")
        return (py_sibling if py_sibling.is_file() else cur), cur
    pyw_sibling = cur.with_name("pythonw.exe")
    return cur, (pyw_sibling if pyw_sibling.is_file() else cur)


def _resolve_config_dir(nunif_dir: Path) -> Path:
    nunif_home = os.getenv("NUNIF_HOME")
    if nunif_home:
        return Path(os.path.normpath(os.path.join(os.path.expanduser(nunif_home), "iw3")))
    return Path(os.path.normpath(os.path.join(str(nunif_dir), "tmp")))


def find_ffmpeg(ffmpeg_override: str | None = None) -> str | None:
    if ffmpeg_override:
        p = Path(ffmpeg_override).expanduser()
        if p.is_file():
            return str(p.resolve())
        found = shutil.which(ffmpeg_override)
        return found

    found = shutil.which("ffmpeg")
    if found:
        return found

    orig_path = os.getenv("IW3_CHUNKER_ORIG_PATH")
    if orig_path:
        found = shutil.which("ffmpeg", path=orig_path)
        if found:
            return found

    candidates = [
        Path(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"),
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links\ffmpeg.exe")),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe"),
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def discover_paths(
    nunif_dir: str | None = None,
    ffmpeg_override: str | None = None,
) -> NunifPaths:
    root_dir, resolved_nunif_dir = _resolve_nunif_dir(nunif_dir)
    chunker_dir = Path(__file__).resolve().parent
    python_exe, pythonw_exe = _resolve_python_executables(root_dir)
    config_dir = _resolve_config_dir(resolved_nunif_dir)
    return NunifPaths(
        root_dir=root_dir,
        nunif_dir=resolved_nunif_dir,
        chunker_dir=chunker_dir,
        default_temp_root=chunker_dir / "temp",
        python_exe=python_exe,
        pythonw_exe=pythonw_exe,
        config_dir=config_dir,
        default_cfg_path=config_dir / "iw3-gui.cfg",
        presets_dir=config_dir / "presets",
        ffmpeg_exe=find_ffmpeg(ffmpeg_override),
    )


def list_presets(paths: NunifPaths) -> list[str]:
    if not paths.presets_dir.is_dir():
        return []
    names: list[str] = []
    for entry in paths.presets_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() == ".cfg":
            names.append(entry.stem)
    return sorted(names, key=str.lower)


def resolve_cfg_path(paths: NunifPaths, preset_name: str | None) -> Path:
    if not preset_name:
        return paths.default_cfg_path
    clean = preset_name[:-4] if preset_name.lower().endswith(".cfg") else preset_name
    return paths.presets_dir / f"{clean}.cfg"
