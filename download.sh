#!/usr/bin/env bash
set -euo pipefail

echo "=== SPEAR dependency installer ==="

if [[ -f requirements.txt ]]; then
  echo "[1/2] Installing Python packages from requirements.txt"
  pip install -r requirements.txt
else
  echo "requirements.txt not found" >&2
  exit 1
fi

echo "[2/2] Installing Foldseek with conda"
conda install -c conda-forge -c bioconda foldseek -y

if command -v foldseek >/dev/null 2>&1; then
  echo "Foldseek: $(command -v foldseek)"
  foldseek version || true
fi

echo "Default Hugging Face model ids used by SPEAR:"
echo "  ESMFold: facebook/esmfold_v1"
echo "  ESM2:    facebook/esm2_t33_650M_UR50D"
echo "  SaProt:  westlake-repl/SaProt_650M_AF2"
echo "Pass local directories to --esmfold-model / --esm-model / --saprot-model if the models are already downloaded."
echo "=== Done ==="
