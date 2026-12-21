"""Entry point for iw3-chunker (GUI by default, CLI with --cli or CLI flags)."""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_sys_path() -> None:
    nunif_dir = Path(__file__).resolve().parent.parent.parent
    if (nunif_dir / "iw3").is_dir():
        nunif_str = str(nunif_dir)
        if nunif_str not in sys.path:
            sys.path.insert(0, nunif_str)


_CLI_TRIGGER_FLAGS = {
    "--cli",
    "-i",
    "--input",
    "--dry-run",
    "--list-presets",
    "--show-settings",
    "-h",
    "--help",
}


def main() -> None:
    _bootstrap_sys_path()
    argv = sys.argv[1:]
    if any(arg in _CLI_TRIGGER_FLAGS for arg in argv):
        if "--cli" in argv:
            argv = [a for a in argv if a != "--cli"]
        from iw3.chunker.cli import main as cli_main

        raise SystemExit(cli_main(argv))
    else:
        from iw3.chunker.gui import main as gui_main

        gui_main()


if __name__ == "__main__":
    main()
