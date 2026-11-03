"""Backward-compatible entry point. Use spear_pipeline.py instead."""

import sys

from spear_pipeline import main

if __name__ == "__main__":
    print(
        "amp_sigma_pipeline.py is kept only for compatibility. Use spear_pipeline.py.",
        file=sys.stderr,
    )
    main()
