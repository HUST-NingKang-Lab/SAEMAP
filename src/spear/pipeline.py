import argparse
import json
import os
import random
import shutil
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import EsmForProteinFolding, EsmModel, EsmTokenizer

from .foldseek_util import get_struc_seq

DEFAULT_ESMFOLD_MODEL = "facebook/esmfold_v1"
DEFAULT_ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
DEFAULT_SAPROT_MODEL = "westlake-repl/SaProt_650M_AF2"
DEFAULT_THRESHOLD = 0.5
DEFAULT_MODEL_DIR = Path.home() / ".cache" / "spear" / "model"
TRAINING_CSV_NAME = "all_peptide_structure_seqs_for_training.csv"


@dataclass
class PipelineConfig:
    esmfold_model: str
    esm_model: str
    saprot_model: str
    foldseek_bin: str
    fold_device: str = "cuda:0"
    embed_device: str = "cuda:0"
    max_len: int = 128
    fold_batch_size: int = 8
    embed_batch_size: int = 64
    chain: str = "A"
    seed: int = 0
    threshold: float = DEFAULT_THRESHOLD
    keep_all: bool = False


class SeqDataset(Dataset):
    def __init__(self, seqs: list[str], tokenizer: EsmTokenizer, max_len: int):
        self.seqs = seqs
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        toks = self.tokenizer(
            self.seqs[idx],
            truncation=True,
            padding="max_length",
            return_tensors="pt",
            max_length=self.max_len,
        )
        return {
            "input_ids": toks["input_ids"].squeeze(0),
            "attention_mask": toks["attention_mask"].squeeze(0),
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def has_trained_classifiers(model_dir: str | Path) -> bool:
    return any(Path(model_dir).glob("*.joblib"))


def resolve_model_dir(model_dir: str | Path | None = None) -> str:
    path = Path(model_dir).expanduser() if model_dir else DEFAULT_MODEL_DIR
    return str(path)


def default_training_csv() -> str:
    packaged = Path(__file__).resolve().parent / "data" / TRAINING_CSV_NAME
    if packaged.is_file():
        return str(packaged)
    repo_root = Path(__file__).resolve().parents[2]
    for candidate in (repo_root / "data" / TRAINING_CSV_NAME, repo_root / TRAINING_CSV_NAME):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"Bundled training table {TRAINING_CSV_NAME} was not found. "
        "Reinstall spear-amp or pass --training-csv."
    )


def resolve_training_csv(training_csv: str | Path | None = None) -> str:
    if training_csv:
        path = Path(training_csv).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Training CSV not found: {training_csv}")
        return str(path)
    return default_training_csv()


def require_local_model(path: str | Path | None, label: str) -> str:
    if path is None or not str(path).strip():
        raise FileNotFoundError(
            f"{label} weights are required. Pass a local directory, "
            "not a Hugging Face model id."
        )
    resolved = Path(path).expanduser()
    if not resolved.exists():
        raise FileNotFoundError(
            f"{label} weights not found at {path}. "
            "Sequence prediction requires local ESM2, ESMFold, and SaProt directories."
        )
    return str(resolved.resolve())


def resolve_foldseek_bin(explicit: str | None = None) -> str:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("FOLDSEEK_BIN")
    if env:
        candidates.append(Path(env))
    conda = os.environ.get("CONDA_PREFIX")
    if conda:
        candidates.extend(
            [
                Path(conda) / "bin" / "foldseek",
                Path(conda) / "Library" / "bin" / "foldseek.exe",
            ]
        )
    which = shutil.which("foldseek")
    if which:
        candidates.append(Path(which))

    for path in candidates:
        if path.is_file():
            return str(path)
        if path.is_dir():
            for name in ("foldseek", "foldseek.exe"):
                inner = path / name
                if inner.is_file():
                    return str(inner)

    raise FileNotFoundError(
        "Foldseek executable not found. Install it with "
        "`conda install -c conda-forge -c bioconda foldseek`, then pass --foldseek-bin "
        "or set FOLDSEEK_BIN to the executable file."
    )


def score_predictions(
    pred_df: pd.DataFrame,
    score_cols: list[str],
    threshold: float = DEFAULT_THRESHOLD,
    keep_all: bool = False,
) -> pd.DataFrame:
    """Mark consensus positives and compute the SPEAR score.

    A peptide is SPEAR-positive only when every available classifier score is
    strictly greater than ``threshold``. ``SPEAR_score`` is the mean of those
    classifier scores.
    """
    if not score_cols:
        raise ValueError("No trained classifiers (*.joblib) were found in the model directory.")

    out = pred_df.copy()
    out["SPEAR_score"] = out[score_cols].mean(axis=1)
    out["mean_score"] = out["SPEAR_score"]
    out["SPEAR_positive"] = (out[score_cols] > threshold).all(axis=1)
    out = out.sort_values(
        ["SPEAR_positive", "SPEAR_score"],
        ascending=[False, False],
        kind="mergesort",
    )
    n_pos = int(out["SPEAR_positive"].sum())
    print(
        f"{n_pos}/{len(out)} peptides passed the SPEAR consensus "
        f"(all classifier scores > {threshold})."
    )
    if not keep_all:
        out = out.loc[out["SPEAR_positive"]]
    return out.reset_index(drop=True)


def read_sequences(input_path: str, id_col: str | None, seq_col: str | None) -> pd.DataFrame:
    path = Path(input_path)
    if path.suffix.lower() in {".fa", ".faa", ".fasta"}:
        from Bio import SeqIO

        records = [(record.id, str(record.seq)) for record in SeqIO.parse(str(path), "fasta")]
        out = pd.DataFrame(records, columns=["id", "sequence"])
    else:
        df = pd.read_csv(path)
        resolved_id_col = id_col or _first_existing_or_none(df, ["id", "seq_name", "name", "value", "Peptide_ID"])
        resolved_seq_col = seq_col or _first_existing(df, ["sequence", "seq", "protein_seq"])
        if resolved_id_col is None:
            out = df[[resolved_seq_col]].copy()
            out.insert(0, "id", [f"seq_{idx + 1}" for idx in range(len(out))])
            out.columns = ["id", "sequence"]
        else:
            out = df[[resolved_id_col, resolved_seq_col]].copy()
            out.columns = ["id", "sequence"]

    out["id"] = out["id"].astype(str).map(_safe_id)
    out["sequence"] = out["sequence"].astype(str).str.upper()
    n_before = len(out)
    out = out.drop_duplicates(subset=["sequence"]).reset_index(drop=True)
    n_dropped = n_before - len(out)
    if n_dropped:
        print(f"Dropped {n_dropped} duplicate sequences; kept {len(out)} unique peptides.")
    return out


def fold_sequences(
    seq_df: pd.DataFrame,
    output_dir: str,
    config: PipelineConfig,
) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model = EsmForProteinFolding.from_pretrained(config.esmfold_model)
    tokenizer = EsmTokenizer.from_pretrained(config.esmfold_model)
    model.to(config.fold_device)
    model.eval()

    pdb_paths: list[Path] = []
    rows = list(seq_df[["sequence", "id"]].itertuples(index=False, name=None))
    for start in tqdm(range(0, len(rows), config.fold_batch_size), desc="Folding"):
        batch = rows[start : start + config.fold_batch_size]
        batch_seqs = [seq for seq, _ in batch]
        batch_ids = [_safe_id(seq_id) for _, seq_id in batch]
        batch_paths = [output_path / f"{seq_id}.pdb" for seq_id in batch_ids]
        pdb_paths.extend(batch_paths)
        if all(path.exists() for path in batch_paths):
            continue

        inputs = tokenizer(
            batch_seqs,
            return_tensors="pt",
            add_special_tokens=False,
            padding=True,
            truncation=True,
        )
        inputs = {key: value.to(config.fold_device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        outputs = {key: value.to("cpu").detach() for key, value in outputs.items()}
        for pdb, path in zip(model.output_to_pdb(outputs), batch_paths):
            path.write_text(pdb)
        _empty_cuda_cache()

    return pdb_paths


def extract_structure_sequences(
    seq_df: pd.DataFrame,
    pdb_dir: str,
    output_csv: str,
    config: PipelineConfig,
) -> pd.DataFrame:
    records = []
    error_records = []
    for idx, row in tqdm(seq_df.iterrows(), total=len(seq_df), desc="Foldseek 3Di"):
        seq_id = _safe_id(row["id"])
        pdb_path = Path(pdb_dir) / f"{seq_id}.pdb"
        try:
            parsed = get_struc_seq(
                config.foldseek_bin,
                str(pdb_path),
                chains=[config.chain],
                process_id=idx,
                plddt_mask=False,
            )[config.chain]
            aa_seq, foldseek_seq, combined_seq = parsed
            records.append(
                {
                    "id": seq_id,
                    "seq": aa_seq,
                    "foldseek_seq": foldseek_seq,
                    "combined_seq": combined_seq,
                }
            )
        except Exception as exc:
            error_records.append({"id": seq_id, "pdb": str(pdb_path), "error": str(exc)})

    if not records:
        raise RuntimeError("No structure sequences were extracted successfully.")

    out_df = pd.DataFrame(records)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    if error_records:
        error_path = output_path.with_name(f"{output_path.stem}_errors.csv")
        pd.DataFrame(error_records).to_csv(error_path, index=False)
        print(f"Saved {len(error_records)} failed Foldseek conversions to {error_path}")
    return out_df


def train(
    training_csv: str,
    model_dir: str,
    config: PipelineConfig,
    force_recompute: bool = False,
) -> None:
    seed_everything(config.seed)
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    training = pd.read_csv(training_csv)
    required = {"seq", "combined_seq", "value"}
    missing = required - set(training.columns)
    if missing:
        raise ValueError(f"Training CSV missing columns: {sorted(missing)}")

    training["label"] = training["value"].astype(str).map(lambda x: 1 if x.startswith("AMP") else 0)
    features = _get_or_make_training_features(training, model_path, config, force_recompute)

    classifiers = {
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42, max_iter=100),
        "RandomForest": RandomForestClassifier(n_estimators=1000, random_state=42, n_jobs=-1),
    }
    labels = training["label"].to_numpy()
    for name, clf in classifiers.items():
        clf.fit(features, labels)
        joblib.dump(clf, model_path / f"{name}.joblib")

    (model_path / "config.json").write_text(json.dumps(asdict(config), indent=2))


def ensure_trained_classifiers(
    model_dir: str,
    config: PipelineConfig,
    training_csv: str | None,
    force_recompute: bool = False,
) -> None:
    if has_trained_classifiers(model_dir) and not force_recompute:
        print(f"Using existing classifiers in {model_dir}")
        return
    training_path = resolve_training_csv(training_csv)
    print(f"Training classifiers from {training_path}")
    train(training_path, model_dir, config, force_recompute=force_recompute)


def predict(
    structure_csv: str,
    model_dir: str,
    output_csv: str,
    config: PipelineConfig,
    threshold: float | None = None,
    keep_all: bool | None = None,
) -> pd.DataFrame:
    seqs = pd.read_csv(structure_csv)
    required = {"id", "seq", "combined_seq"}
    missing = required - set(seqs.columns)
    if missing:
        raise ValueError(f"Inference CSV missing columns: {sorted(missing)}")

    threshold = config.threshold if threshold is None else threshold
    keep_all = config.keep_all if keep_all is None else keep_all
    _warn_long_sequences(seqs["seq"].astype(str).tolist(), config.max_len, "query")

    esm_embeds = embed_sequences(seqs["seq"].tolist(), config.esm_model, config)
    saprot_embeds = embed_sequences(seqs["combined_seq"].tolist(), config.saprot_model, config)
    features = np.concatenate([esm_embeds, saprot_embeds], axis=1)

    pred_df = seqs[["id", "seq", "combined_seq"]].copy()
    score_cols = []
    for clf_path in sorted(Path(model_dir).glob("*.joblib")):
        clf = joblib.load(clf_path)
        col = clf_path.stem
        pred_df[col] = clf.predict_proba(features)[:, 1]
        score_cols.append(col)
    pred_df = score_predictions(pred_df, score_cols, threshold=threshold, keep_all=keep_all)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(output_csv, index=False)
    print(f"Saved {len(pred_df)} prediction rows to {output_csv}")
    return pred_df


def predict_sequences(
    input_path: str | Path,
    *,
    esm_model: str,
    esmfold_model: str,
    saprot_model: str,
    model_dir: str | Path | None = None,
    output: str | Path | None = None,
    training_csv: str | Path | None = None,
    work_dir: str | Path = "outputs",
    foldseek_bin: str | None = None,
    id_col: str | None = None,
    seq_col: str | None = None,
    fold_device: str = "cuda:0",
    embed_device: str = "cuda:0",
    max_len: int = 128,
    fold_batch_size: int = 8,
    embed_batch_size: int = 64,
    chain: str = "A",
    seed: int = 0,
    threshold: float = DEFAULT_THRESHOLD,
    keep_all: bool = False,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Predict AMP scores from protein sequences.

    ESM2, ESMFold, and SaProt must be local directories. Foldseek is
    auto-detected from PATH, FOLDSEEK_BIN, or CONDA_PREFIX.
    """
    esm_model = require_local_model(esm_model, "ESM2")
    esmfold_model = require_local_model(esmfold_model, "ESMFold")
    saprot_model = require_local_model(saprot_model, "SaProt")
    model_path = resolve_model_dir(model_dir)
    work_path = Path(work_dir)
    output_csv = str(output) if output else str(work_path / "scores.csv")
    config = PipelineConfig(
        esmfold_model=esmfold_model,
        esm_model=esm_model,
        saprot_model=saprot_model,
        foldseek_bin=resolve_foldseek_bin(foldseek_bin),
        fold_device=fold_device,
        embed_device=embed_device,
        max_len=max_len,
        fold_batch_size=fold_batch_size,
        embed_batch_size=embed_batch_size,
        chain=chain,
        seed=seed,
        threshold=threshold,
        keep_all=keep_all,
    )
    seed_everything(config.seed)
    seq_df = read_sequences(str(input_path), id_col, seq_col)
    _warn_long_sequences(seq_df["sequence"].tolist(), config.max_len, "query")
    pdb_dir = work_path / "structures"
    structure_csv = work_path / "structure_sequences.csv"
    fold_sequences(seq_df, str(pdb_dir), config)
    extract_structure_sequences(seq_df, str(pdb_dir), str(structure_csv), config)
    ensure_trained_classifiers(
        model_path,
        config,
        resolve_training_csv(training_csv),
        force_recompute,
    )
    return predict(str(structure_csv), model_path, output_csv, config)


def run_all(args: argparse.Namespace) -> None:
    config = _config_from_args(args)
    config.foldseek_bin = resolve_foldseek_bin(config.foldseek_bin or None)
    seed_everything(config.seed)
    seq_df = read_sequences(args.input, args.id_col, args.seq_col)
    _warn_long_sequences(seq_df["sequence"].tolist(), config.max_len, "query")
    work_dir = Path(args.work_dir)
    pdb_dir = work_dir / "structures"
    structure_csv = work_dir / "structure_sequences.csv"
    model_dir = Path(args.model_dir) if args.model_dir else work_dir / "model"
    output_csv = Path(args.output)

    fold_sequences(seq_df, str(pdb_dir), config)
    extract_structure_sequences(seq_df, str(pdb_dir), str(structure_csv), config)
    ensure_trained_classifiers(
        str(model_dir),
        config,
        resolve_training_csv(getattr(args, "training_csv", None)),
        args.force_recompute,
    )
    predict(str(structure_csv), str(model_dir), str(output_csv), config)


def embed_sequences(seqs: list[str], model_name: str, config: PipelineConfig) -> np.ndarray:
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    embedder = EsmModel.from_pretrained(model_name, output_hidden_states=True)
    dataset = SeqDataset(seqs, tokenizer, config.max_len)
    dataloader = DataLoader(
        dataset,
        batch_size=config.embed_batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=0,
    )

    reps = []
    embedder.to(config.embed_device)
    embedder.eval()
    use_cuda_autocast = config.embed_device.startswith("cuda")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Embedding {Path(model_name).name}"):
            input_ids = batch["input_ids"].to(config.embed_device)
            attention_mask = batch["attention_mask"].to(config.embed_device)
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_cuda_autocast
                else nullcontext()
            )
            with autocast_context:
                hidden = embedder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            reps.append(_mean_pool_without_special_tokens(hidden, attention_mask).cpu())

    embedder.to("cpu")
    _empty_cuda_cache()
    return torch.cat(reps, dim=0).numpy()


def _get_or_make_training_features(
    training: pd.DataFrame,
    model_path: Path,
    config: PipelineConfig,
    force_recompute: bool,
) -> np.ndarray:
    feature_path = model_path / "training_features.npy"
    if feature_path.exists() and not force_recompute:
        return np.load(feature_path)

    _warn_long_sequences(training["seq"].astype(str).tolist(), config.max_len, "training")
    esm_embeds = embed_sequences(training["seq"].tolist(), config.esm_model, config)
    saprot_embeds = embed_sequences(training["combined_seq"].tolist(), config.saprot_model, config)
    features = np.concatenate([esm_embeds, saprot_embeds], axis=1)
    np.save(feature_path, features)
    return features


def _mean_pool_without_special_tokens(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.clone()
    mask[:, 0] = 0
    seq_len = attention_mask.sum(dim=1) - 1
    for i in range(mask.size(0)):
        if seq_len[i] >= 0:
            mask[i, seq_len[i]] = 0
    mask = mask.unsqueeze(-1).float()
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (hidden * mask).sum(dim=1) / denom


def _warn_long_sequences(seqs: Iterable[str], max_len: int, label: str) -> None:
    n_long = sum(1 for seq in seqs if len(seq) > max_len)
    if n_long:
        print(
            f"Warning: {n_long} {label} sequences exceed --max-len {max_len} "
            "and will be truncated during embedding."
        )


def _first_existing(df: pd.DataFrame, candidates: Iterable[str]) -> str:
    value = _first_existing_or_none(df, candidates)
    if value is None:
        raise ValueError(f"Could not find any of these columns: {list(candidates)}")
    return value


def _first_existing_or_none(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def _safe_id(value: object) -> str:
    return str(value).replace("|", "__").replace("/", "_").replace("\\", "_").strip()


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        esmfold_model=getattr(args, "esmfold_model", DEFAULT_ESMFOLD_MODEL),
        esm_model=getattr(args, "esm_model", DEFAULT_ESM_MODEL),
        saprot_model=getattr(args, "saprot_model", DEFAULT_SAPROT_MODEL),
        foldseek_bin=getattr(args, "foldseek_bin", "") or "",
        fold_device=getattr(args, "fold_device", "cuda:0"),
        embed_device=getattr(args, "embed_device", "cuda:0"),
        max_len=args.max_len,
        fold_batch_size=getattr(args, "fold_batch_size", 8),
        embed_batch_size=getattr(args, "embed_batch_size", 64),
        chain=getattr(args, "chain", "A"),
        seed=args.seed,
        threshold=getattr(args, "threshold", DEFAULT_THRESHOLD),
        keep_all=getattr(args, "keep_all", False),
    )


def _run_train(args: argparse.Namespace) -> None:
    train(
        resolve_training_csv(getattr(args, "training_csv", None)),
        args.model_dir,
        _config_from_args(args),
        args.force_recompute,
    )


def _run_predict(args: argparse.Namespace) -> None:
    predict(args.structure_csv, args.model_dir, args.output, _config_from_args(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SPEAR sequence-to-structure-to-embedding AMP prediction pipeline."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Fold, extract 3Di, train if needed, and predict.")
    _add_embed_args(run_parser)
    _add_fold_args(run_parser)
    _add_score_args(run_parser)
    run_parser.add_argument("--input", required=True, help="Input FASTA/CSV containing protein sequences.")
    run_parser.add_argument(
        "--training-csv",
        default=None,
        help="Training table used to fit classifiers before prediction. Defaults to the bundled SPEAR training CSV.",
    )
    run_parser.add_argument("--model-dir", default=None, help="Classifier folder. Defaults to <work-dir>/model.")
    run_parser.add_argument("--output", default="outputs/predictions.csv")
    run_parser.add_argument("--work-dir", default="outputs")
    run_parser.add_argument("--id-col", default=None)
    run_parser.add_argument("--seq-col", default=None)
    run_parser.add_argument("--force-recompute", action="store_true")
    run_parser.set_defaults(func=run_all)

    train_parser = subparsers.add_parser("train", help="Train classifiers from an existing structure-sequence CSV.")
    _add_embed_args(train_parser)
    train_parser.add_argument(
        "--training-csv",
        default=None,
        help="Training table. Defaults to the bundled SPEAR training CSV.",
    )
    train_parser.add_argument("--model-dir", default="outputs/model")
    train_parser.add_argument("--force-recompute", action="store_true")
    train_parser.set_defaults(func=_run_train)

    pred_parser = subparsers.add_parser("predict", help="Predict from an existing CSV with id, seq, combined_seq.")
    _add_embed_args(pred_parser)
    _add_score_args(pred_parser)
    pred_parser.add_argument("--structure-csv", required=True)
    pred_parser.add_argument("--model-dir", default="outputs/model")
    pred_parser.add_argument("--output", default="outputs/predictions.csv")
    pred_parser.set_defaults(func=_run_predict)

    return parser


def _add_embed_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--esm-model",
        default=DEFAULT_ESM_MODEL,
        help=f"Local path or HF id for ESM2. Default: {DEFAULT_ESM_MODEL}",
    )
    parser.add_argument(
        "--saprot-model",
        default=DEFAULT_SAPROT_MODEL,
        help=f"Local path or HF id for SaProt. Default: {DEFAULT_SAPROT_MODEL}",
    )
    parser.add_argument("--embed-device", default="cuda:0")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--embed-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)


def _add_fold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--esmfold-model",
        default=DEFAULT_ESMFOLD_MODEL,
        help=f"Local path or HF id for ESMFold. Default: {DEFAULT_ESMFOLD_MODEL}",
    )
    parser.add_argument(
        "--foldseek-bin",
        default=None,
        help="Path to the foldseek executable. Auto-detected from FOLDSEEK_BIN, PATH, or CONDA_PREFIX.",
    )
    parser.add_argument("--fold-device", default="cuda:0")
    parser.add_argument("--fold-batch-size", type=int, default=8)
    parser.add_argument("--chain", default="A")


def _add_score_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="A peptide is SPEAR-positive only when every classifier score is greater than this value.",
    )
    parser.add_argument(
        "--keep-all",
        action="store_true",
        help="Write every peptide. By default only consensus-positive peptides are written.",
    )


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
