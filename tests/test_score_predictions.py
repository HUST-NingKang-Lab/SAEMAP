import unittest

import pandas as pd

from spear.pipeline import score_predictions


class ScorePredictionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.score_cols = ["RandomForest", "HistGradientBoosting"]
        self.df = pd.DataFrame(
            {
                "id": ["both_high", "rf_only", "hgb_only", "both_low"],
                "RandomForest": [0.9, 0.9, 0.4, 0.4],
                "HistGradientBoosting": [0.8, 0.4, 0.9, 0.2],
            }
        )

    def test_positive_requires_both_scores_above_threshold(self) -> None:
        out = score_predictions(self.df, self.score_cols, threshold=0.5, keep_all=True)
        by_id = out.set_index("id")
        self.assertTrue(bool(by_id.loc["both_high", "SPEAR_positive"]))
        self.assertFalse(bool(by_id.loc["rf_only", "SPEAR_positive"]))
        self.assertFalse(bool(by_id.loc["hgb_only", "SPEAR_positive"]))
        self.assertFalse(bool(by_id.loc["both_low", "SPEAR_positive"]))

    def test_spear_score_is_mean_of_classifier_scores(self) -> None:
        out = score_predictions(self.df, self.score_cols, keep_all=True)
        row = out.set_index("id").loc["both_high"]
        self.assertAlmostEqual(float(row["SPEAR_score"]), 0.85)
        self.assertAlmostEqual(float(row["mean_score"]), float(row["SPEAR_score"]))

    def test_default_keeps_only_consensus_positives(self) -> None:
        out = score_predictions(self.df, self.score_cols, keep_all=False)
        self.assertEqual(out["id"].tolist(), ["both_high"])
        self.assertTrue(bool(out.loc[0, "SPEAR_positive"]))

    def test_missing_classifiers_raise(self) -> None:
        with self.assertRaises(ValueError):
            score_predictions(self.df, [], keep_all=True)


if __name__ == "__main__":
    unittest.main()
