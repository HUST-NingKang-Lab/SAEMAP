"""Compatibility wrapper. Prefer: spear from-pdb ... after pip install."""

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from spear.predict_structures import *  # noqa: F403
from spear.predict_structures import main

if __name__ == "__main__":
    main()
