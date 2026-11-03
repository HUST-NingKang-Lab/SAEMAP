# SPEAR

**SPEAR** scores peptides with ESM2 sequence embeddings and SaProt structure embeddings. A peptide is positive only when **both classifier scores are greater than 0.5**. **SPEAR_score** is the mean of those two scores.

The default command **trains** RandomForest and HistGradientBoosting from the bundled table `src/spear/data/all_peptide_structure_seqs_for_training.csv`, writes `*.joblib` to `~/.cache/spear/model`, then **predicts**. Later runs reuse those classifiers.

## Install

```bash
conda install -c conda-forge -c bioconda foldseek
pip install git+https://github.com/HUST-NingKang-Lab/SPEAR.git
```

`pip` does not include ESM2, ESMFold, SaProt, or Foldseek. Provide local weight directories; Foldseek is taken from `PATH`, `FOLDSEEK_BIN`, or `CONDA_PREFIX`.

## Predict

```bash
spear predict peptides.fasta \
  --esm-model /path/to/esm2_650M \
  --esmfold-model /path/to/ESMFold \
  --saprot-model /path/to/SaProt \
  -o scores.csv
```

The first run trains, then scores. Retrain with `--force-recompute`. Output columns: `RandomForest`, `HistGradientBoosting`, `SPEAR_score`, `SPEAR_positive`.

```python
from spear import predict_sequences

df = predict_sequences(
    "peptides.fasta",
    esm_model="/path/to/esm2_650M",
    esmfold_model="/path/to/ESMFold",
    saprot_model="/path/to/SaProt",
)
```

See `spear --help` for `spear train`, `spear from-pdb`, and `spear from-table`.

## Paper

[bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2025.11.13.688364v1)

## Contact

Zixin Kang, [29590kang@gmail.com](mailto:29590kang@gmail.com)
