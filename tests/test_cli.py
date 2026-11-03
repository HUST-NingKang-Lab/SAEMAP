import unittest
from pathlib import Path
from unittest.mock import patch

from spear import predict_sequences
from spear.cli import build_parser
from spear.pipeline import DEFAULT_MODEL_DIR, default_training_csv, require_local_model


class CliBindingTests(unittest.TestCase):
    def test_top_level_help_lists_main_commands(self) -> None:
        parser = build_parser()
        text = parser.format_help()
        self.assertIn("predict", text)
        self.assertIn("train", text)
        self.assertIn("from-pdb", text)
        self.assertIn("from-table", text)

    def test_predict_requires_three_local_weight_paths(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["predict", "peptides.fasta"])

    def test_predict_binds_required_paths_and_default_model_dir(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "predict",
                "peptides.fasta",
                "--esm-model",
                "/path/to/esm2_650M",
                "--esmfold-model",
                "/path/to/ESMFold",
                "--saprot-model",
                "/path/to/SaProt",
                "-o",
                "scores.csv",
            ]
        )
        self.assertEqual(args.input, "peptides.fasta")
        self.assertEqual(args.esm_model, "/path/to/esm2_650M")
        self.assertEqual(args.esmfold_model, "/path/to/ESMFold")
        self.assertEqual(args.saprot_model, "/path/to/SaProt")
        self.assertEqual(args.output, "scores.csv")
        self.assertEqual(args.model_dir, str(DEFAULT_MODEL_DIR))
        self.assertEqual(Path(args.model_dir).name, "model")
        self.assertEqual(Path(args.model_dir).parent.name, "spear")
        self.assertEqual(args.training_csv, default_training_csv())
        self.assertTrue(Path(args.training_csv).is_file())

    def test_bundled_training_table_has_required_columns(self) -> None:
        import pandas as pd

        table = Path(default_training_csv())
        self.assertTrue(table.is_file())
        header = pd.read_csv(table, nrows=0)
        self.assertTrue({"seq", "combined_seq", "value"}.issubset(header.columns))

    def test_secondary_commands_require_local_embed_weights(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["train"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["from-pdb", "structures"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["from-table", "table.csv"])


class LocalWeightTests(unittest.TestCase):
    def test_missing_local_weight_path_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            require_local_model("/no/such/esm2", "ESM2")

    def test_hugging_face_id_is_rejected(self) -> None:
        with self.assertRaises(FileNotFoundError):
            require_local_model("facebook/esm2_t33_650M_UR50D", "ESM2")

    def test_predict_sequences_checks_weights_before_folding(self) -> None:
        with self.assertRaises(FileNotFoundError):
            predict_sequences(
                "peptides.fasta",
                esm_model="/no/such/esm2",
                esmfold_model="/no/such/esmfold",
                saprot_model="/no/such/saprot",
            )

    def test_predict_sequences_is_exported(self) -> None:
        self.assertTrue(callable(predict_sequences))

    def test_foldseek_is_not_required_until_weights_exist(self) -> None:
        with patch("spear.pipeline.resolve_foldseek_bin") as foldseek:
            with self.assertRaises(FileNotFoundError):
                predict_sequences(
                    "peptides.fasta",
                    esm_model="/no/such/esm2",
                    esmfold_model="/no/such/esmfold",
                    saprot_model="/no/such/saprot",
                )
            foldseek.assert_not_called()


if __name__ == "__main__":
    unittest.main()
