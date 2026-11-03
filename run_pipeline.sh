#!/usr/bin/env bash
set -euo pipefail

# Example commands. Replace paths for your environment.
# Foldseek is auto-detected from PATH, CONDA_PREFIX, or FOLDSEEK_BIN.

python spear_pipeline.py run \
  --input test.fasta \
  --training-csv all_peptide_structure_seqs_for_training.csv \
  --model-dir outputs/model \
  --work-dir outputs \
  --output outputs/predictions.csv

python predict_from_structures.py \
  --pdb-dir path/to/structures \
  --training-csv all_peptide_structure_seqs_for_training.csv \
  --model-dir outputs/model \
  --output outputs/predictions_from_pdb.csv

python predict_from_structure_table.py \
  --structure-table path/to/foldseek_structure_seqs.csv \
  --training-csv all_peptide_structure_seqs_for_training.csv \
  --model-dir outputs/model \
  --output outputs/predictions_from_structure_table.csv
