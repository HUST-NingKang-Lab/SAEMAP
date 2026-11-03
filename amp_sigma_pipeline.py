"""Backward-compatible entry point. Use the spear CLI or spear_pipeline.py instead."""

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from spear.pipeline import main

if __name__ == "__main__":
    print(
        "amp_sigma_pipeline.py is kept only for compatibility. Use spear or spear_pipeline.py.",
        file=sys.stderr,
    )
    main()
