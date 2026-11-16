import os
import sys
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import baseline_svm


class FakePipeline:
    def __init__(self, c_value):
        self.c_value = c_value

    def fit(self, features, labels):
        return self

    def predict(self, features):
        if self.c_value == 0.1:
            return [0, 1]
        return [1, 0]


class SvmTuningTests(unittest.TestCase):
    def test_selects_c_using_training_cross_validation_not_validation_score(self):
        train = pd.DataFrame({"text": ["a", "b", "c", "d"]})
        train_labels = pd.Series([0, 1, 0, 1])
        validation = pd.DataFrame({"text": ["e", "f"]})
        validation_labels = pd.Series([0, 1])

        with ExitStack() as stack:
            stack.enter_context(patch.object(baseline_svm, "create_pipeline", side_effect=FakePipeline))
            stack.enter_context(
                patch.object(
                    baseline_svm,
                    "cross_val_score",
                    side_effect=lambda pipeline, *args, **kwargs: (
                        [0.6, 0.7] if pipeline.c_value == 0.1 else [0.8, 0.8]
                    ),
                )
            )
            stack.enter_context(patch.object(baseline_svm, "print_metrics_summary"))
            result = baseline_svm.tune_and_evaluate_task(
                task_name="Task A",
                target_col="hs",
                df_train=train.assign(hs=train_labels),
                df_val=validation.assign(hs=validation_labels),
                c_candidates=[0.1, 1.0],
            )

        self.assertEqual(result["best_c"], 1.0)
        self.assertAlmostEqual(result["cv_mean_macro_f1"], 0.8)
        self.assertAlmostEqual(result["best_metrics"]["macro_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
