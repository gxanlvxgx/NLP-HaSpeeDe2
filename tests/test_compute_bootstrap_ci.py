import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from compute_bootstrap_ci import calculate_intervals, format_latex_intervals


def make_summary_row(task="hs", split="test_tw"):
    return {
        "split": split,
        "task": task,
        "comparison": "Model A vs Model B",
        "model_a": "model_a",
        "model_b": "model_b",
        "seed": 42,
        "observed_delta_macro_f1": 0.1,
    }


class BootstrapConfidenceIntervalTests(unittest.TestCase):
    def test_calculates_linear_percentile_bounds_from_all_replicates(self):
        samples = pd.DataFrame({
            "split": ["test_tw"] * 2_000,
            "task": ["hs"] * 2_000,
            "comparison": ["Model A vs Model B"] * 2_000,
            "replicate": np.arange(2_000),
            "delta_macro_f1": np.linspace(-1, 1, 2_000),
        })
        summary = pd.DataFrame([make_summary_row()])

        result = calculate_intervals(samples, summary).iloc[0]

        self.assertAlmostEqual(result["ci95_lower"], -0.95, places=3)
        self.assertAlmostEqual(result["ci95_upper"], 0.95, places=3)
        self.assertEqual(result["interval_type"], "individual_unadjusted_percentile")

    def test_rejects_missing_bootstrap_replicates(self):
        samples = pd.DataFrame({
            "split": ["test_tw"] * 1_999,
            "task": ["hs"] * 1_999,
            "comparison": ["Model A vs Model B"] * 1_999,
            "replicate": np.arange(1_999),
            "delta_macro_f1": np.linspace(-1, 1, 1_999),
        })

        with self.assertRaisesRegex(ValueError, "exactly 2000 unique replicates"):
            calculate_intervals(samples, pd.DataFrame([make_summary_row()]))

    def test_latex_tables_separate_tasks_and_mark_intervals_uncorrected(self):
        rows = [
            {
                **make_summary_row(task="hs", split="test_tw"),
                "ci95_lower": -0.1,
                "ci95_upper": 0.2,
            },
            {
                **make_summary_row(task="stereotype", split="test_news"),
                "ci95_lower": -0.2,
                "ci95_upper": 0.1,
            },
        ]

        latex = format_latex_intervals(pd.DataFrame(rows))

        self.assertEqual(latex.count(r"\begin{table*}"), 2)
        self.assertIn("Individual unadjusted 95\\% percentile", latex)
        self.assertIn("for Hate Speech", latex)
        self.assertIn("for Stereotype", latex)
        self.assertNotIn("Task A:", latex)
        self.assertNotIn("Task B:", latex)


if __name__ == "__main__":
    unittest.main()
