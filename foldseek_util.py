"""Compatibility wrapper. Prefer: from spear.foldseek_util import get_struc_seq."""

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from spear.foldseek_util import *  # noqa: F403
from spear.foldseek_util import extract_plddt, get_struc_seq
