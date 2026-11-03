from __future__ import annotations

import argparse

from .pipeline import (
    DEFAULT_MODEL_DIR,
    DEFAULT_THRESHOLD,
    PipelineConfig,
    _add_score_args,
    predict_sequences,
    require_local_model,
    resolve_model_dir,
    train,
)
from .predict_structures import predict_from_pdb
from .predict_table import predict_from_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spear",
        description=(
            "SPEAR predicts antimicrobial peptides from protein sequences. "
            "ESMFold builds a structure, Foldseek makes a 3Di sequence, "
            "ESM2 and SaProt embeddings are concatenated, and two classifiers "
            "must both score above 0.5. SPEAR_score is the mean of those scores."
        ),
        epilog=(
            "Sequence prediction requires local ESM2, ESMFold, and SaProt weights. "
            "pip does not install those weights or Foldseek. "
            "Foldseek is auto-detected from PATH, FOLDSEEK_BIN, or CONDA_PREFIX. "
            "Classifiers default to ~/.cache/spear/model; pass --training-csv once "
            "if RandomForest.joblib and HistGradientBoosting.joblib are missing. "
            "Legacy scripts such as python spear_pipeline.py remain available."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict AMP scores from a FASTA or sequence CSV.",
        description=(
            "Main SPEAR path: sequences -> ESMFold -> Foldseek 3Di -> "
            "ESM2+SaProt embeddings -> RandomForest and HistGradientBoosting. "
            "A peptide is SPEAR-positive only when both classifier scores are "
            "greater than --threshold. Output columns: RandomForest, "
            "HistGradientBoosting, SPEAR_score, SPEAR_positive."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    predict_parser.add_argument("input", help="FASTA or CSV of protein sequences.")
    _add_required_weight_args(predict_parser, include_esmfold=True)
    _add_shared_runtime_args(predict_parser, include_fold=True)
    predict_parser.add_argument("--id-col", default=None, help="CSV id column.")
    predict_parser.add_argument("--seq-col", default=None, help="CSV sequence column.")
    predict_parser.set_defaults(func=_cmd_predict)

    train_parser = subparsers.add_parser(
        "train",
        help="Train classifiers from a structure-sequence CSV.",
        description=(
            "Train RandomForest and HistGradientBoosting from a CSV with "
            "seq, combined_seq, and value columns. Values beginning with AMP "
            "are positives. Writes *.joblib into --model-dir."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    train_parser.add_argument(
        "--training-csv",
        required=True,
        help="CSV with seq, combined_seq, and value columns.",
    )
    _add_required_weight_args(train_parser, include_esmfold=False)
    _add_shared_runtime_args(train_parser, include_fold=False, include_output=False, include_training=False)
    train_parser.set_defaults(func=_cmd_train)

    pdb_parser = subparsers.add_parser(
        "from-pdb",
        help="Predict from an existing PDB/CIF folder.",
        description="Skip ESMFold and run Foldseek + embedding + scoring on existing structures.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    pdb_parser.add_argument("pdb_dir", help="Folder containing .pdb or .cif files.")
    _add_required_weight_args(pdb_parser, include_esmfold=False)
    _add_shared_runtime_args(pdb_parser, include_fold=True, include_esmfold=False)
    pdb_parser.add_argument(
        "--structure-csv",
        default="outputs/structure_sequences_from_pdb.csv",
        help="Where to write the extracted Foldseek/SaProt table.",
    )
    pdb_parser.set_defaults(func=_cmd_from_pdb)

    table_parser = subparsers.add_parser(
        "from-table",
        help="Predict from an existing Foldseek/SaProt CSV.",
        description=(
            "Skip ESMFold and Foldseek. The table must include an amino-acid "
            "sequence column and a SaProt combined_seq / structure_seq column."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    table_parser.add_argument("structure_table", help="CSV with seq and combined_seq columns.")
    _add_required_weight_args(table_parser, include_esmfold=False)
    _add_shared_runtime_args(table_parser, include_fold=False)
    table_parser.add_argument("--id-col", default=None)
    table_parser.add_argument("--seq-col", default=None)
    table_parser.add_argument("--combined-col", default=None)
    table_parser.add_argument(
        "--normalized-csv",
        default="outputs/normalized_structure_table.csv",
    )
    table_parser.set_defaults(func=_cmd_from_table)

    return parser


def _add_required_weight_args(parser: argparse.ArgumentParser, *, include_esmfold: bool) -> None:
    parser.add_argument(
        "--esm-model",
        required=True,
        help="Local directory for ESM2 weights. Hugging Face ids are not accepted here.",
    )
    if include_esmfold:
        parser.add_argument(
            "--esmfold-model",
            required=True,
            help="Local directory for ESMFold weights. Hugging Face ids are not accepted here.",
        )
    parser.add_argument(
        "--saprot-model",
        required=True,
        help="Local directory for SaProt weights. Hugging Face ids are not accepted here.",
    )


def _add_shared_runtime_args(
    parser: argparse.ArgumentParser,
    *,
    include_fold: bool,
    include_esmfold: bool = True,
    include_output: bool = True,
    include_training: bool = True,
) -> None:
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help="Folder with RandomForest.joblib and HistGradientBoosting.joblib.",
    )
    if include_training:
        parser.add_argument(
            "--training-csv",
            default=None,
            help="Train classifiers once when --model-dir has no *.joblib files.",
        )
    if include_output:
        parser.add_argument("-o", "--output", default="scores.csv", help="Output score table.")
    parser.add_argument("--embed-device", default="cuda:0")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--embed-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-recompute", action="store_true")
    _add_score_args(parser)
    if include_fold:
        if include_esmfold:
            parser.add_argument("--work-dir", default="outputs", help="Folder for intermediate structures.")
            parser.add_argument("--fold-device", default="cuda:0")
            parser.add_argument("--fold-batch-size", type=int, default=8)
        parser.add_argument(
            "--foldseek-bin",
            default=None,
            help="Foldseek executable. Auto-detected from PATH, FOLDSEEK_BIN, or CONDA_PREFIX.",
        )
        parser.add_argument("--chain", default="A")


def _cmd_predict(args: argparse.Namespace) -> None:
    predict_sequences(
        args.input,
        esm_model=args.esm_model,
        esmfold_model=args.esmfold_model,
        saprot_model=args.saprot_model,
        model_dir=args.model_dir,
        output=args.output,
        training_csv=args.training_csv,
        work_dir=args.work_dir,
        foldseek_bin=args.foldseek_bin,
        id_col=args.id_col,
        seq_col=args.seq_col,
        fold_device=args.fold_device,
        embed_device=args.embed_device,
        max_len=args.max_len,
        fold_batch_size=args.fold_batch_size,
        embed_batch_size=args.embed_batch_size,
        chain=args.chain,
        seed=args.seed,
        threshold=args.threshold,
        keep_all=args.keep_all,
        force_recompute=args.force_recompute,
    )


def _cmd_train(args: argparse.Namespace) -> None:
    esm_model = require_local_model(args.esm_model, "ESM2")
    saprot_model = require_local_model(args.saprot_model, "SaProt")
    config = PipelineConfig(
        esmfold_model="",
        esm_model=esm_model,
        saprot_model=saprot_model,
        foldseek_bin="",
        embed_device=args.embed_device,
        max_len=args.max_len,
        embed_batch_size=args.embed_batch_size,
        seed=args.seed,
        threshold=DEFAULT_THRESHOLD,
    )
    train(args.training_csv, resolve_model_dir(args.model_dir), config, args.force_recompute)


def _cmd_from_pdb(args: argparse.Namespace) -> None:
    predict_from_pdb(
        args.pdb_dir,
        esm_model=require_local_model(args.esm_model, "ESM2"),
        saprot_model=require_local_model(args.saprot_model, "SaProt"),
        model_dir=args.model_dir,
        output=args.output,
        training_csv=args.training_csv,
        structure_csv=args.structure_csv,
        foldseek_bin=args.foldseek_bin,
        embed_device=args.embed_device,
        max_len=args.max_len,
        embed_batch_size=args.embed_batch_size,
        chain=args.chain,
        seed=args.seed,
        threshold=args.threshold,
        keep_all=args.keep_all,
        force_recompute=args.force_recompute,
    )


def _cmd_from_table(args: argparse.Namespace) -> None:
    predict_from_table(
        args.structure_table,
        esm_model=require_local_model(args.esm_model, "ESM2"),
        saprot_model=require_local_model(args.saprot_model, "SaProt"),
        model_dir=args.model_dir,
        output=args.output,
        training_csv=args.training_csv,
        normalized_csv=args.normalized_csv,
        id_col=args.id_col,
        seq_col=args.seq_col,
        combined_col=args.combined_col,
        embed_device=args.embed_device,
        max_len=args.max_len,
        embed_batch_size=args.embed_batch_size,
        seed=args.seed,
        threshold=args.threshold,
        keep_all=args.keep_all,
        force_recompute=args.force_recompute,
    )


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
