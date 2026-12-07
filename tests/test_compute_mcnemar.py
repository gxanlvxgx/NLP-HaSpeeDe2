import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from compute_mcnemar import mcnemar_test


class McNemarTests(unittest.TestCase):
    def test_exact_and_edwards_p_values_for_discordant_pairs(self):
        y_true = np.array([1] * 6 + [0] * 4)
        predictions_a = np.array([1] * 6 + [0] * 4)
        predictions_b = np.array([0] * 6 + [0] * 4)

        result = mcnemar_test(y_true, predictions_a, predictions_b)

        self.assertEqual(result["discordant_a_only_correct"], 6)
        self.assertEqual(result["discordant_b_only_correct"], 0)
        self.assertEqual(result["exact_p_value"], 0.03125)
        self.assertGreater(result["edwards_p_value"], 0)

    def test_no_discordant_predictions_return_p_value_one(self):
        y_true = np.array([0, 1, 0, 1])
        predictions = np.array([0, 1, 1, 0])

        result = mcnemar_test(y_true, predictions, predictions)

        self.assertEqual(result["n_discordant"], 0)
        self.assertEqual(result["exact_p_value"], 1.0)
        self.assertEqual(result["edwards_p_value"], 1.0)

    def test_rejects_mismatched_array_lengths(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            mcnemar_test([0, 1], [0], [1, 0])


if __name__ == "__main__":
    unittest.main()
