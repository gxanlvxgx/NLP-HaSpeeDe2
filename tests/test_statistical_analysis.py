import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from statistical_analysis import RESULT_COLUMNS, format_latex_report


def make_report_row(analysis, task, split):
    row = {column: None for column in RESULT_COLUMNS}
    row.update({
        "analysis": analysis,
        "split": split,
        "task": task,
        "comparison": "Model A vs Model B",
        "model": "model_a",
        "model_a": "model_a",
        "model_b": "model_b",
        "seed_42": 0.7,
        "seed_123": 0.8,
        "seed_999": 0.75,
        "macro_f1_mean": 0.75,
        "macro_f1_std": 0.05,
        "best_seed": 123,
        "best_score": 0.8,
        "model_a_macro_f1": 0.8,
        "model_b_macro_f1": 0.7,
        "observed_delta_macro_f1": 0.1,
        "bootstrap_mean_delta_macro_f1": 0.1,
        "ci95_lower": 0.05,
        "ci95_upper": 0.15,
        "discordant_a_only_correct": 20,
        "discordant_b_only_correct": 10,
        "exact_p_value": 0.01,
        "edwards_p_value": 0.012,
        "holm_adjusted_p_value": 0.04,
        "holm_reject_at_005": True,
    })
    return row


class ConsolidatedStatisticalAnalysisTests(unittest.TestCase):
    def test_latex_report_contains_b1_ci_and_holm_tables_for_both_tasks(self):
        rows = [
            make_report_row("B1_multiseed_macro_f1", "hs", "validation"),
            make_report_row("B2_B5_paired_comparison", "hs", "test_tw"),
            make_report_row("B1_multiseed_macro_f1", "stereotype", "validation"),
            make_report_row("B2_B5_paired_comparison", "stereotype", "test_news"),
        ]

        latex = format_latex_report(pd.DataFrame(rows))

        self.assertEqual(latex.count(r"\begin{table*}"), 6)
        self.assertIn("Multi-seed Macro-F1 results for Hate Speech", latex)
        self.assertIn("individual unadjusted 95\\%", latex)
        self.assertIn("Holm correction for Stereotype", latex)
        self.assertNotIn("Task A:", latex)
        self.assertNotIn("Task B:", latex)
        self.assertIn("+0.0500", latex)


if __name__ == "__main__":
    unittest.main()
