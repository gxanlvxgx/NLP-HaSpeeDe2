import os
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from paired_bootstrap import (
    align_prediction_frame,
    bootstrap_macro_f1,
    format_latex_summary,
)


class PairedBootstrapTests(unittest.TestCase):
    def test_align_prediction_frame_reorders_by_id_and_checks_gold(self):
        frame = pd.DataFrame({
            "id": ["b", "a"],
            "hs": [1, 0],
            "pred_hs": [1, 1],
        })

        predictions = align_prediction_frame(
            frame,
            expected_ids=["a", "b"],
            expected_gold=np.array([0, 1], dtype=np.int8),
            task="hs",
            source="predictions.tsv",
        )

        np.testing.assert_array_equal(predictions, [1, 1])

    def test_align_prediction_frame_rejects_mismatched_gold(self):
        frame = pd.DataFrame({
            "id": ["a", "b"],
            "hs": [1, 0],
            "pred_hs": [1, 0],
        })

        with self.assertRaisesRegex(ValueError, "gold hs labels do not match by ID"):
            align_prediction_frame(
                frame,
                expected_ids=["a", "b"],
                expected_gold=np.array([0, 1], dtype=np.int8),
                task="hs",
                source="predictions.tsv",
            )

    def test_bootstrap_macro_f1_averages_seed_scores_per_shared_sample(self):
        y_true = np.array([0, 0, 1, 1], dtype=np.int8)
        predictions = [
            np.array([0, 0, 1, 1], dtype=np.int8),
            np.array([1, 0, 1, 0], dtype=np.int8),
        ]
        samples = np.array([[0, 1, 2, 3], [0, 0, 2, 2]])

        scores = bootstrap_macro_f1(y_true, predictions, samples)

        expected = []
        for indices in samples:
            per_seed = [
                f1_score(
                    y_true[indices],
                    values[indices],
                    labels=[0, 1],
                    average="macro",
                    zero_division=0,
                )
                for values in predictions
            ]
            expected.append(np.mean(per_seed))
        np.testing.assert_allclose(scores, expected)

    def test_latex_summary_keeps_tasks_separate_and_reports_bootstrap_delta(self):
        summary = pd.DataFrame([
            {
                "task": "hs",
                "split": "test_tw",
                "model_a": "umberto_st",
                "model_b": "umberto_mtl",
                "model_a_macro_f1": 0.81,
                "model_b_macro_f1": 0.80,
                "observed_delta_macro_f1": 0.01,
                "bootstrap_mean_delta_macro_f1": 0.009,
            },
            {
                "task": "stereotype",
                "split": "test_news",
                "model_a": "svm",
                "model_b": "qwen_14b_zero_shot",
                "model_a_macro_f1": 0.70,
                "model_b_macro_f1": 0.71,
                "observed_delta_macro_f1": -0.01,
                "bootstrap_mean_delta_macro_f1": -0.011,
            },
        ])

        latex = format_latex_summary(summary)

        self.assertEqual(latex.count(r"\begin{table*}"), 2)
        self.assertIn("for Hate Speech", latex)
        self.assertIn("for Stereotype", latex)
        self.assertNotIn("Task A", latex)
        self.assertNotIn("Task B", latex)
        self.assertIn("0.0090", latex)
        self.assertIn("-0.0110", latex)


if __name__ == "__main__":
    unittest.main()
