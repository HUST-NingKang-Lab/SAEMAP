import argparse
from pathlib import Path

import pandas as pd

from .pipeline import (
    DEFAULT_ESM_MODEL,
    DEFAULT_SAPROT_MODEL,
    PipelineConfig,
    _add_score_args,
    _first_existing,
    _first_existing_or_none,
    _safe_id,
    ensure_trained_classifiers,
    predict,
    resolve_model_dir,
    seed_everything,
)


def normalize_structure_table(
    input_csv: str,
    normalized_csv: str,
    id_col: str | None = None,
    seq_col: str | None = None,
    combined_col: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    resolved_seq_col = seq_col or _first_existing(df, ["seq", "sequence", "protein_seq"])
    resolved_combined_col = combined_col or _first_existing(df, ["combined_seq", "structure_seq", "saprot_seq"])
    resolved_id_col = id_col or _first_existing_or_none(df, ["id", "seq_name", "name", "value", "Peptide_ID"])

    out = pd.DataFrame()
    if resolved_id_col is None:
        out["id"] = [f"seq_{idx + 1}" for idx in range(len(df))]
    else:
        out["id"] = df[resolved_id_col].astype(str).map(_safe_id)
    out["seq"] = df[resolved_seq_col].astype(str).str.upper()
    out["combined_seq"] = df[resolved_combined_col].astype(str)

    if "foldseek_seq" in df.columns:
        out["foldseek_seq"] = df["foldseek_seq"].astype(str)

    output_path = Path(normalized_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


def predict_from_table(
    structure_table: str,
    esm_model: str,
    saprot_model: str,
    model_dir: str | None = None,
    output: str = "scores.csv",
    training_csv: str | None = None,
    normalized_csv: str = "outputs/normalized_structure_table.csv",
    id_col: str | None = None,
    seq_col: str | None = None,
    combined_col: str | None = None,
    embed_device: str = "cuda:0",
    max_len: int = 128,
    embed_batch_size: int = 64,
    seed: int = 0,
    threshold: float = 0.5,
    keep_all: bool = False,
    force_recompute: bool = False,
) -> pd.DataFrame:
    config = PipelineConfig(
        esmfold_model="",
        esm_model=esm_model,
        saprot_model=saprot_model,
        foldseek_bin="",
        embed_device=embed_device,
        max_len=max_len,
        embed_batch_size=embed_batch_size,
        seed=seed,
        threshold=threshold,
        keep_all=keep_all,
    )
    seed_everything(config.seed)
    model_path = resolve_model_dir(model_dir)
    normalize_structure_table(
        structure_table,
        normalized_csv,
        id_col=id_col,
        seq_col=seq_col,
        combined_col=combined_col,
    )
    ensure_trained_classifiers(model_path, config, training_csv, force_recompute)
    return predict(normalized_csv, model_path, output, config)


def run(args: argparse.Namespace) -> None:
    config = PipelineConfig(
        esmfold_model="",
        esm_model=args.esm_model,
        saprot_model=args.saprot_model,
        foldseek_bin="",
        embed_device=args.embed_device,
        max_len=args.max_len,
        embed_batch_size=args.embed_batch_size,
        seed=args.seed,
        threshold=args.threshold,
        keep_all=args.keep_all,
    )
    seed_everything(config.seed)

    normalize_structure_table(
        args.structure_table,
        args.normalized_csv,
        id_col=args.id_col,
        seq_col=args.seq_col,
        combined_col=args.combined_col,
    )
    ensure_trained_classifiers(args.model_dir, config, args.training_csv, args.force_recompute)
    predict(args.normalized_csv, args.model_dir, args.output, config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict AMP scores from an existing Foldseek/SaProt structure-sequence CSV."
    )
    parser.add_argument("--structure-table", required=True, help="CSV containing seq and combined_seq columns.")
    parser.add_argument("--esm-model", default=DEFAULT_ESM_MODEL, help="Local path or HF id for ESM2.")
    parser.add_argument("--saprot-model", default=DEFAULT_SAPROT_MODEL, help="Local path or HF id for SaProt.")
    parser.add_argument("--model-dir", default="outputs/model", help="Folder containing or storing classifiers.")
    parser.add_argument("--training-csv", default=None, help="Optional training CSV if classifiers do not exist.")
    parser.add_argument("--normalized-csv", default="outputs/normalized_structure_table.csv")
    parser.add_argument("--output", default="outputs/predictions_from_structure_table.csv")
    parser.add_argument("--id-col", default=None)
    parser.add_argument("--seq-col", default=None)
    parser.add_argument("--combined-col", default=None)
    parser.add_argument("--embed-device", default="cuda:0")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--embed-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-recompute", action="store_true")
    _add_score_args(parser)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
