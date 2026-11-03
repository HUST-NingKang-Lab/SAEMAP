# SPEAR

**SPEAR** (**S**equence-structure **P**eptide **E**mbedding-guided **A**ntimicrobial **R**andom-forest predictor) scores peptides with ESM2 sequence embeddings and SaProt structure embeddings. A peptide is positive only when **both classifier scores are greater than 0.5**. **SPEAR_score** is the mean of those two scores.

## Install

```bash
conda install -c conda-forge -c bioconda foldseek
pip install git+https://github.com/HUST-NingKang-Lab/SPEAR.git
```

`pip` does not include ESM2, ESMFold, SaProt, or Foldseek. Provide local weight directories for the three models; Foldseek is taken from `PATH`, `FOLDSEEK_BIN`, or `CONDA_PREFIX`.

## Predict

```bash
spear predict peptides.fasta \
  --esm-model /path/to/esm2_650M \
  --esmfold-model /path/to/ESMFold \
  --saprot-model /path/to/SaProt \
  -o scores.csv
```

The output table includes `RandomForest`, `HistGradientBoosting`, `SPEAR_score`, and `SPEAR_positive`.

Classifiers are read from `--model-dir` (default `~/.cache/spear/model`). If that folder has no `.joblib` files, add `--training-csv` once.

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
