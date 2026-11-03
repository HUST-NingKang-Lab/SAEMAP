#!/usr/bin/env bash
set -euo pipefail

# Example commands. Replace local weight paths for your environment.
# Foldseek is auto-detected from PATH, CONDA_PREFIX, or FOLDSEEK_BIN.

spear predict test.fasta \
  --esm-model /path/to/esm2_650M \
  --esmfold-model /path/to/ESMFold \
  --saprot-model /path/to/SaProt \
  -o scores.csv

# Compatibility wrappers still work:
# python spear_pipeline.py run --input test.fasta --output outputs/predictions.csv
# spear from-pdb path/to/structures --esm-model /path/to/esm2_650M --saprot-model /path/to/SaProt
# spear from-table path/to/foldseek_structure_seqs.csv --esm-model /path/to/esm2_650M --saprot-model /path/to/SaProt
