import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from apply_holm_correction import apply_holm_correction, format_latex_results


class HolmCorrectionTests(unittest.TestCase):
    def test_corrects_entire_family_and_preserves_raw_p_values(self):
        results = pd.DataFrame({
            "split": ["test_tw"] * 4,
            "task": ["hs"] * 4,
            "comparison": ["A vs B", "A vs C", "A vs D", "A vs E"],
            "exact_p_value": [0.001, 0.01, 0.03, 0.04],
            "discordant_a_only_correct": [6, 5, 4, 3],
            "discordant_b_only_correct": [0, 0, 0, 0],
        })

        corrected = apply_holm_correction(results)

        self.assertEqual(corrected["exact_p_value"].tolist(), [0.001, 0.01, 0.03, 0.04])
        self.assertEqual(
            corrected["holm_adjusted_p_value"].round(3).tolist(),
            [0.004, 0.03, 0.06, 0.06],
        )
        self.assertEqual(corrected["holm_reject_at_005"].tolist(), [True, True, False, False])

    def test_rejects_duplicate_comparison_tests(self):
        results = pd.DataFrame({
            "split": ["test_tw", "test_tw"],
            "task": ["hs", "hs"],
            "comparison": ["A vs B", "A vs B"],
            "exact_p_value": [0.01, 0.02],
        })

        with self.assertRaisesRegex(ValueError, "duplicate comparison tests"):
            apply_holm_correction(results)

    def test_latex_has_separate_task_tables_and_reports_adjusted_p_values(self):
        rows = []
        for task in ("hs", "stereotype"):
            for split in ("test_tw", "test_news"):
                rows.append({
                    "task": task,
                    "split": split,
                    "comparison": "Model A vs Model B",
                    "discordant_a_only_correct": 10,
                    "discordant_b_only_correct": 5,
                    "exact_p_value": 0.01,
                    "holm_adjusted_p_value": 0.04,
                    "holm_reject_at_005": True,
                })

        latex = format_latex_results(pd.DataFrame(rows))

        self.assertEqual(latex.count(r"\begin{table*}"), 2)
        self.assertEqual(
            latex.count(r"\begin{tabular}{lp{4.9cm}rrrrc}"),
            2,
        )
        self.assertIn("1.000e-02", latex)
        self.assertIn("4.000e-02", latex)
        self.assertEqual(latex.count("& Yes \\\\"), 4)


if __name__ == "__main__":
    unittest.main()
