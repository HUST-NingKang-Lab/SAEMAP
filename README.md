# SPEAR

**SPEAR** (**S**equence-structure **P**eptide **E**mbedding-guided **A**ntimicrobial **R**andom-forest predictor) is a structure-aware machine-learning framework for antimicrobial peptide (AMP) prediction.

SPEAR combines complementary representations of a peptide:

- **Sequence embedding:** ESM2 encodes the amino-acid sequence.
- **Structure embedding:** ESMFold predicts a structure when no experimental structure is available; Foldseek converts the structure into a 3Di sequence; SaProt embeds the paired amino-acid/3Di representation.
- **AMP prediction:** the concatenated embedding is scored by a random forest and a histogram gradient-boosting classifier.

A peptide is reported as a SPEAR hit only when **both classifier scores are greater than 0.5**. The **SPEAR score** is the mean of the two scores.

```mermaid
flowchart LR
    A["Protein sequence"] --> B["ESM2 embedding"]
    A --> C["ESMFold structure prediction"]
    C --> D["Foldseek 3Di sequence"]
    D --> E["SaProt combined sequence"]
    E --> F["SaProt embedding"]
    B --> G["Concatenated representation"]
    F --> G
    G --> H["Random forest score"]
    G --> I["HistGradientBoosting score"]
    H --> J["SPEAR hit if both > 0.5"]
    I --> J
    H --> K["SPEAR score = mean"]
    I --> K
```

SPEAR can start from raw protein sequences, an existing PDB/CIF structure folder, or a Foldseek/SaProt structure-sequence table.

## Quick start

```bash
git clone https://github.com/HUST-NingKang-Lab/SPEAR.git
cd SPEAR

conda create -n SPEAR python=3.10 -y
conda activate SPEAR
conda install -c conda-forge -c bioconda foldseek -y
pip install -r requirements.txt

# Optional: one-line installer
# bash download.sh
```

If classifiers already exist in `--model-dir`, prediction does not retrain:

```bash
python spear_pipeline.py run \
  --input test.fasta \
  --model-dir outputs/model \
  --output outputs/predictions.csv
```

If classifiers are missing, add `--training-csv all_peptide_structure_seqs_for_training.csv` (or your own training table) once. Later runs reuse the saved `.joblib` files.

Model arguments accept local directories or Hugging Face ids. Defaults are:

| Role | Default |
|---|---|
| ESMFold | `facebook/esmfold_v1` |
| ESM2 | `facebook/esm2_t33_650M_UR50D` |
| SaProt | `westlake-repl/SaProt_650M_AF2` |

Foldseek is taken from `--foldseek-bin`, `$FOLDSEEK_BIN`, `$CONDA_PREFIX/bin/foldseek`, or `PATH`. Pass the executable file, not the Conda environment directory.

For CUDA, install a PyTorch build that matches the driver before `pip install -r requirements.txt`. An already compatible PyTorch install is left in place.

## Repository contents

| File | Purpose |
|---|---|
| `spear_pipeline.py` | End-to-end folding, embedding, training, and prediction |
| `predict_from_structures.py` | Prediction from an existing PDB/CIF folder |
| `predict_from_structure_table.py` | Prediction from an existing Foldseek/SaProt CSV |
| `embed_protein_sequences.py` | ESM-compatible sequence embedding |
| `foldseek_util.py` | PDB/CIF to Foldseek 3Di and SaProt combined-sequence conversion |
| `download.sh` | Install Python packages and Foldseek |
| `test.fasta` | Four-sequence smoke-test input |
| `requirements.txt` | Python dependencies |

`amp_sigma_pipeline.py` is a compatibility wrapper around `spear_pipeline.py`.

## Input formats

### Protein sequences

FASTA is accepted directly. CSV input may use:

- Sequence: `sequence`, `seq`, or `protein_seq`
- Identifier: `id`, `seq_name`, `name`, `value`, or `Peptide_ID`

If no identifier column is present, SPEAR generates `seq_1`, `seq_2`, and so on.

### Foldseek/SaProt structure-sequence tables

Accepted schemas:

```text
id,seq,combined_seq
```

```text
seq_name,protein_seq,structure_seq
```

```text
seq,combined_seq,value
```

`combined_seq` or `structure_seq` must interleave amino-acid tokens with lower-case Foldseek 3Di tokens, for example:

```text
EdQpSpTcSpDpYvEnKvEvKvLvNvEvRvLvAvKv
```

### Training table

| Column | Description |
|---|---|
| `seq` | Amino-acid sequence |
| `combined_seq` | SaProt-compatible amino-acid/3Di sequence |
| `value` | Identifier; values beginning with `AMP` are positive, all others are negative |

## Usage

Commands below assume the `SPEAR` Conda environment is active.

### 1. End-to-end prediction from protein sequences

```bash
python spear_pipeline.py run \
  --input candidate_peptides.fasta \
  --training-csv all_peptide_structure_seqs_for_training.csv \
  --model-dir outputs/model \
  --work-dir outputs \
  --output outputs/predictions.csv
```

To keep peptides that fail the consensus filter, add `--keep-all`. To change the cutoff, use `--threshold 0.5`.

Intermediate structures, structure sequences, embeddings, and trained classifiers are cached under `--work-dir` / `--model-dir`.

### 2. Prediction from an existing structure folder

ESMFold is skipped.

```bash
python predict_from_structures.py \
  --pdb-dir /path/to/structures \
  --model-dir outputs/model \
  --output outputs/predictions_from_structures.csv
```

Supported extensions are `.pdb` and `.cif`. Chain `A` is the default (`--chain` to change).

### 3. Prediction from an existing structure-sequence table

Structure prediction and Foldseek are skipped.

```bash
python predict_from_structure_table.py \
  --structure-table candidates.csv \
  --model-dir outputs/model \
  --output outputs/predictions_from_structure_table.csv
```

For non-standard column names:

```bash
python predict_from_structure_table.py \
  --structure-table candidates.csv \
  --id-col peptide_id \
  --seq-col amino_acid_sequence \
  --combined-col aa_3di_sequence \
  --model-dir outputs/model \
  --output outputs/predictions.csv
```

### 4. Sequence embeddings only

```bash
python embed_protein_sequences.py \
  --sequence GIGKFLHSAKKFGKAFVGEIMNS \
  --sequence-id peptide_1 \
  --output-npy outputs/peptide_1_embedding.npy
```

```bash
python embed_protein_sequences.py \
  --input candidate_peptides.fasta \
  --output-npy outputs/protein_embeddings.npy \
  --metadata-csv outputs/protein_embedding_metadata.csv
```

### 5. Train and predict separately

```bash
python spear_pipeline.py train \
  --training-csv all_peptide_structure_seqs_for_training.csv \
  --model-dir outputs/model
```

```bash
python spear_pipeline.py predict \
  --structure-csv outputs/structure_sequences.csv \
  --model-dir outputs/model \
  --output outputs/predictions.csv
```

`train` and `predict` do not require ESMFold or Foldseek.

## Prediction output

| Column | Description |
|---|---|
| `id` | Sequence identifier |
| `seq` | Amino-acid sequence |
| `combined_seq` | SaProt-compatible amino-acid/3Di sequence |
| `RandomForest` | Random-forest AMP probability |
| `HistGradientBoosting` | Histogram gradient-boosting AMP probability |
| `SPEAR_score` | Mean of the available classifier scores |
| `SPEAR_positive` | `True` when every classifier score is greater than `--threshold` |
| `mean_score` | Alias of `SPEAR_score`, kept for compatibility |

By default only `SPEAR_positive` rows are written, sorted by `SPEAR_score` descending. Use `--keep-all` to write the full table.

## Large-scale inference

Embedding is batched with `--embed-batch-size` or `--batch-size`. Reduce the batch size if CUDA runs out of memory.

Prediction concatenates embeddings in host memory. For millions of sequences, split the input and merge the prediction CSVs afterward.

## Reproducibility notes

- Default random seed is `0` (`--seed`).
- The random forest uses 1,000 estimators and `random_state=42`.
- Default maximum token length is `128` (`--max-len`). Sequences longer than this are truncated, with a warning.
- Training embeddings are cached as `training_features.npy` in the model directory.
- Use `--force-recompute` after changing embedding models or training data.

## Related study

SPEAR was developed for structure-aware AMP discovery in metagenomes. The associated study is available as a [bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2025.11.13.688364v1).

## Maintainers

| Name | Email | Affiliation |
|---|---|---|
| **Zixin Kang** | [29590kang@gmail.com](mailto:29590kang@gmail.com) | Graduate Student, School of Life Science and Technology, HUST |
| **Haohong Zhang** | [haohongzh@gmail.com](mailto:haohongzh@gmail.com) | PhD Student, School of Life Science and Technology, HUST |
| **Kang Ning** | [ningkang@hust.edu.cn](mailto:ningkang@hust.edu.cn) | Professor, School of Life Science and Technology, HUST |

## Contact

For questions and bug reports, please open a GitHub issue in this repository.
