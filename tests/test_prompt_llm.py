import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from prompt_llm import InferenceResponseError, parse_ollama_response
import prompt_llm


class ParseOllamaResponseTests(unittest.TestCase):
    def test_parses_valid_standard_response(self):
        parsed = parse_ollama_response({
            "message": {"content": '{"hs": 1, "stereotype": 0}'}
        })

        self.assertEqual(parsed, {"hs": 1, "stereotype": 0, "reasoning": ""})

    def test_parses_valid_cot_response(self):
        parsed = parse_ollama_response({
            "message": {"content": '{"reasoning": "Motivo", "hs": 0, "stereotype": 1}'}
        })

        self.assertEqual(parsed, {"hs": 0, "stereotype": 1, "reasoning": "Motivo"})

    def test_rejects_missing_label_instead_of_defaulting_to_zero(self):
        with self.assertRaises(InferenceResponseError):
            parse_ollama_response({"message": {"content": '{"hs": 0}'}})

    def test_rejects_non_binary_or_non_integer_labels(self):
        for content in (
            '{"hs": 2, "stereotype": 0}',
            '{"hs": true, "stereotype": 0}',
            '{"hs": "1", "stereotype": 0}',
        ):
            with self.subTest(content=content):
                with self.assertRaises(InferenceResponseError):
                    parse_ollama_response({"message": {"content": content}})

    def test_rejects_malformed_response_content(self):
        with self.assertRaises(InferenceResponseError):
            parse_ollama_response({"message": {"content": "not json"}})


class LlmEvaluationFailureTests(unittest.TestCase):
    def test_failed_inference_is_logged_and_excluded_from_metrics(self):
        with tempfile.TemporaryDirectory() as output_dir:
            source_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "data", "processed", "val_split.tsv")
            )
            full_validation = pd.read_csv(source_path, sep="\t")
            selected_ids = []
            for column in ("hs", "stereotype"):
                for label in (0, 1):
                    sample_id = int(full_validation.loc[full_validation[column] == label, "id"].iloc[0])
                    if sample_id not in selected_ids:
                        selected_ids.append(sample_id)
            failed_id = int(full_validation.loc[~full_validation["id"].isin(selected_ids), "id"].iloc[0])
            selected_ids.append(failed_id)
            validation = (
                full_validation[full_validation["id"].isin(selected_ids)]
                .set_index("id")
                .loc[selected_ids]
                .reset_index()
            )

            processed_dir = os.path.join(output_dir, "processed")
            os.makedirs(processed_dir)
            validation.to_csv(os.path.join(processed_dir, "val_split.tsv"), sep="\t", index=False)
            successful_predictions = [
                {
                    "hs": int(row["hs"]),
                    "stereotype": int(row["stereotype"]),
                    "reasoning": "",
                }
                for _, row in validation.iloc[:-1].iterrows()
            ]
            responses = successful_predictions + [InferenceResponseError("invalid response")]
            predictions_dir = os.path.join(output_dir, "predictions")
            metrics_dir = os.path.join(output_dir, "metrics")
            with ExitStack() as stack:
                stack.enter_context(patch.object(prompt_llm, "PROCESSED_DIR", processed_dir))
                stack.enter_context(patch.object(prompt_llm, "PREDICTIONS_DIR", predictions_dir))
                stack.enter_context(patch.object(prompt_llm, "RESULTS_DIR", metrics_dir))
                stack.enter_context(patch.object(prompt_llm, "query_ollama", side_effect=responses))
                stack.enter_context(patch.object(prompt_llm, "print_metrics_summary"))
                stack.enter_context(patch.object(prompt_llm, "tqdm", side_effect=lambda rows, **kwargs: rows))
                prompt_llm.run_llm_evaluation(limit=len(validation))

            prediction_path = os.path.join(predictions_dir, "llm_zero_shot_llama3.1_8b.tsv")
            metrics_path = os.path.join(metrics_dir, "llm_zero_shot_llama3.1_8b_val.json")
            predictions = pd.read_csv(prediction_path, sep="\t")
            with open(metrics_path, encoding="utf-8") as metrics_file:
                metrics = json.load(metrics_file)

        self.assertEqual(metrics["evaluation_status"], "partial")
        self.assertEqual(metrics["evaluated_count"], len(validation) - 1)
        self.assertEqual(metrics["failed_count"], 1)
        self.assertEqual(metrics["failed_sample_ids"], [failed_id])
        self.assertTrue(pd.isna(predictions.loc[predictions["id"] == failed_id, "pred_hs"]).all())
        self.assertIn(
            "invalid response",
            predictions.loc[predictions["id"] == failed_id, "inference_error"].iloc[0],
        )


if __name__ == "__main__":
    unittest.main()
