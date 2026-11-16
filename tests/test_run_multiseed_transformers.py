import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from run_multiseed_transformers import summarize_runs


class SummarizeRunsTests(unittest.TestCase):
    def test_calculates_mean_and_sample_standard_deviation_per_task(self):
        runs = {
            "seed_1": {
                "hs": {"macro_f1": 0.7},
                "stereotype": {"macro_f1": 0.6},
                "combined_macro_f1": 0.65,
            },
            "seed_2": {
                "hs": {"macro_f1": 0.8},
                "stereotype": {"macro_f1": 0.8},
                "combined_macro_f1": 0.8,
            },
        }

        summary = summarize_runs(runs)

        self.assertAlmostEqual(summary["task_a_hs"]["mean"], 0.75)
        self.assertAlmostEqual(summary["task_a_hs"]["std"], 0.0707106781)
        self.assertAlmostEqual(summary["task_b_st"]["mean"], 0.7)
        self.assertAlmostEqual(summary["combined"]["mean"], 0.725)

    def test_requires_multiple_runs_for_sample_standard_deviation(self):
        with self.assertRaises(ValueError):
            summarize_runs({
                "seed_1": {
                    "hs": {"macro_f1": 0.7},
                    "stereotype": {"macro_f1": 0.6},
                    "combined_macro_f1": 0.65,
                }
            })


if __name__ == "__main__":
    unittest.main()
