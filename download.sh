#!/usr/bin/env bash
set -euo pipefail

echo "=== SPEAR dependency installer ==="

if [[ -f pyproject.toml ]]; then
  echo "[1/2] Installing the spear package"
  pip install -e .
elif [[ -f requirements.txt ]]; then
  echo "[1/2] Installing Python packages from requirements.txt"
  pip install -r requirements.txt
else
  echo "pyproject.toml and requirements.txt not found" >&2
  exit 1
fi

echo "[2/2] Installing Foldseek with conda"
conda install -c conda-forge -c bioconda foldseek -y

if command -v foldseek >/dev/null 2>&1; then
  echo "Foldseek: $(command -v foldseek)"
  foldseek version || true
fi

echo "Sequence prediction requires local ESM2, ESMFold, and SaProt weight directories."
echo "Foldseek is auto-detected from PATH, FOLDSEEK_BIN, or CONDA_PREFIX."
echo "=== Done ==="
