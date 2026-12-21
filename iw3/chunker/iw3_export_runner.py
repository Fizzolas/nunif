"""Pass 1 (--export) wrapper invoking iw3.cli with the runtime FPSFilter patch applied."""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_paths() -> None:
    nunif_dir = Path(__file__).resolve().parent.parent.parent
    if (nunif_dir / "iw3").is_dir() and str(nunif_dir) not in sys.path:
        sys.path.insert(0, str(nunif_dir))


def main() -> None:
    _bootstrap_paths()
    from iw3.chunker.fps_patch import install_fps_filter_patch
    from nunif.utils.video import pyav_init_cuda_primary_context

    pyav_init_cuda_primary_context()
    install_fps_filter_patch()

    from iw3.cli import main as iw3_cli_main

    iw3_cli_main()


if __name__ == "__main__":
    main()
