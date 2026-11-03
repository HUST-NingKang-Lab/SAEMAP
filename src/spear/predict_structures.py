import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .foldseek_util import get_struc_seq
from .pipeline import (
    DEFAULT_ESM_MODEL,
    DEFAULT_SAPROT_MODEL,
    PipelineConfig,
    _add_score_args,
    _safe_id,
    ensure_trained_classifiers,
    predict,
    resolve_foldseek_bin,
    resolve_model_dir,
    seed_everything,
)


def extract_structure_folder(
    pdb_dir: str,
    output_csv: str,
    config: PipelineConfig,
) -> pd.DataFrame:
    pdb_path = Path(pdb_dir)
    if not pdb_path.exists():
        raise FileNotFoundError(f"Structure folder not found: {pdb_dir}")

    structure_files = sorted(
        path for path in pdb_path.iterdir() if path.suffix.lower() in {".pdb", ".cif"}
    )
    if not structure_files:
        raise ValueError(f"No .pdb or .cif files found in {pdb_dir}")

    records = []
    error_records = []
    for idx, structure_file in enumerate(tqdm(structure_files, desc="Foldseek 3Di")):
        seq_id = _safe_id(structure_file.stem)
        try:
            parsed = get_struc_seq(
                config.foldseek_bin,
                str(structure_file),
                chains=[config.chain],
                process_id=idx,
                plddt_mask=False,
            )
            if config.chain not in parsed:
                raise ValueError(
                    f"Chain {config.chain!r} not found. Available chains: {sorted(parsed)}"
                )
            aa_seq, foldseek_seq, combined_seq = parsed[config.chain]
            records.append(
                {
                    "id": seq_id,
                    "seq": aa_seq,
                    "foldseek_seq": foldseek_seq,
                    "combined_seq": combined_seq,
                    "structure_file": str(structure_file),
                }
            )
        except Exception as exc:
            error_records.append({"id": seq_id, "structure_file": str(structure_file), "error": str(exc)})

    if not records:
        raise RuntimeError("No structure sequences were extracted successfully.")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    structure_df = pd.DataFrame(records)
    structure_df.to_csv(output_path, index=False)

    if error_records:
        error_path = output_path.with_name(f"{output_path.stem}_errors.csv")
        pd.DataFrame(error_records).to_csv(error_path, index=False)
        print(f"Saved {len(error_records)} failed structures to {error_path}")

    return structure_df


def predict_from_pdb(
    pdb_dir: str,
    esm_model: str,
    saprot_model: str,
    model_dir: str | None = None,
    output: str = "scores.csv",
    training_csv: str | None = None,
    structure_csv: str = "outputs/structure_sequences_from_pdb.csv",
    foldseek_bin: str | None = None,
    embed_device: str = "cuda:0",
    max_len: int = 128,
    embed_batch_size: int = 64,
    chain: str = "A",
    seed: int = 0,
    threshold: float = 0.5,
    keep_all: bool = False,
    force_recompute: bool = False,
) -> pd.DataFrame:
    config = PipelineConfig(
        esmfold_model="",
        esm_model=esm_model,
        saprot_model=saprot_model,
        foldseek_bin=resolve_foldseek_bin(foldseek_bin),
        embed_device=embed_device,
        max_len=max_len,
        embed_batch_size=embed_batch_size,
        chain=chain,
        seed=seed,
        threshold=threshold,
        keep_all=keep_all,
    )
    seed_everything(config.seed)
    model_path = resolve_model_dir(model_dir)
    extract_structure_folder(pdb_dir, structure_csv, config)
    ensure_trained_classifiers(model_path, config, training_csv, force_recompute)
    return predict(structure_csv, model_path, output, config)


def run(args: argparse.Namespace) -> None:
    config = PipelineConfig(
        esmfold_model="",
        esm_model=args.esm_model,
        saprot_model=args.saprot_model,
        foldseek_bin=resolve_foldseek_bin(args.foldseek_bin),
        embed_device=args.embed_device,
        max_len=args.max_len,
        embed_batch_size=args.embed_batch_size,
        chain=args.chain,
        seed=args.seed,
        threshold=args.threshold,
        keep_all=args.keep_all,
    )
    seed_everything(config.seed)

    extract_structure_folder(args.pdb_dir, args.structure_csv, config)
    ensure_trained_classifiers(args.model_dir, config, args.training_csv, args.force_recompute)
    predict(args.structure_csv, args.model_dir, args.output, config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict AMP scores directly from an existing folder of PDB/CIF structures."
    )
    parser.add_argument("--pdb-dir", required=True, help="Folder containing .pdb or .cif files.")
    parser.add_argument(
        "--foldseek-bin",
        default=None,
        help="Path to the foldseek executable. Auto-detected from FOLDSEEK_BIN, PATH, or CONDA_PREFIX.",
    )
    parser.add_argument("--esm-model", default=DEFAULT_ESM_MODEL, help="Local path or HF id for ESM2.")
    parser.add_argument("--saprot-model", default=DEFAULT_SAPROT_MODEL, help="Local path or HF id for SaProt.")
    parser.add_argument("--model-dir", default="outputs/model", help="Folder containing or storing classifiers.")
    parser.add_argument("--training-csv", default=None, help="Optional training CSV if classifiers do not exist.")
    parser.add_argument("--structure-csv", default="outputs/structure_sequences_from_pdb.csv")
    parser.add_argument("--output", default="outputs/predictions_from_pdb.csv")
    parser.add_argument("--embed-device", default="cuda:0")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--embed-batch-size", type=int, default=64)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-recompute", action="store_true")
    _add_score_args(parser)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
