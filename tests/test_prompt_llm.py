"""Offline regression tests for the frozen V3 inference protocol."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prompt_llm as llm


def response(content, **overrides):
    return {"done": True, "done_reason": "stop", "message": {"content": content}, **overrides}


class ParseOllamaResponseTests(unittest.TestCase):
    def test_valid_standard_response(self):
        for mode in ("zero_shot", "few_shot"):
            self.assertEqual(llm.parse_ollama_response(response('{"hs":1,"stereotype":0}'), mode),
                             {"hs": 1, "stereotype": 0, "reasoning": ""})

    def test_valid_cot(self):
        self.assertEqual(llm.parse_ollama_response(response('{"reasoning":"Motivo","hs":0,"stereotype":1}'), "cot"),
                         {"hs": 0, "stereotype": 1, "reasoning": "Motivo"})

    def test_rejects_bad_json_and_labels(self):
        for content in ('{"hs":0}', '{"hs":2,"stereotype":0}', '{"hs":true,"stereotype":0}',
                        '{"hs":"1","stereotype":0}', 'not json', '{"hs":0,"hs":1,"stereotype":0}',
                        '{"hs":1,"stereotype":0,"reasoning":"extra"}'):
            with self.subTest(content=content), self.assertRaises(llm.InferenceResponseError):
                llm.parse_ollama_response(response(content), "zero_shot")

    def test_rejects_missing_or_blank_cot_rationale(self):
        for content in ('{"hs":1,"stereotype":0}', '{"hs":1,"stereotype":0,"reasoning":"  "}'):
            with self.subTest(content=content), self.assertRaises(llm.InferenceResponseError):
                llm.parse_ollama_response(response(content), "cot")

    def test_rejects_incomplete_generation(self):
        for overrides in ({"done": False}, {"done_reason": "length"}):
            with self.subTest(overrides=overrides), self.assertRaises(llm.InferenceResponseError):
                llm.parse_ollama_response(response('{"hs":1,"stereotype":0}', **overrides), "zero_shot")

    def test_infrastructure_error_is_distinct(self):
        with self.assertRaises(llm.InfrastructureError):
            llm.parse_ollama_response({"error": "server unavailable"}, "zero_shot")


class InferenceTests(unittest.TestCase):
    fallback = {"hs": 0, "stereotype": 0}

    def infer(self):
        return llm.infer_sample(None, [], "mock:latest", "zero_shot", 1, 3, self.fallback)

    def test_retry_then_success(self):
        pred = {"hs": 1, "stereotype": 0, "reasoning": ""}
        with patch.object(llm, "query_ollama", side_effect=[llm.InferenceResponseError("bad JSON"), pred]):
            result = self.infer()
        self.assertTrue(result["valid"])
        self.assertFalse(result["fallback_used"])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual([a["outcome"] for a in result["attempt_telemetry"]], ["model_output_error", "valid"])

    def test_output_errors_use_fallback_after_three_attempts(self):
        with patch.object(llm, "query_ollama", side_effect=llm.InferenceResponseError("bad JSON")) as query:
            result = self.infer()
        self.assertEqual(query.call_count, 3)
        self.assertFalse(result["valid"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual({k: result[k] for k in self.fallback}, self.fallback)
        self.assertEqual(result["attempts"], 3)

    def test_transport_failure_aborts_without_fallback(self):
        with patch.object(llm, "query_ollama", side_effect=requests.ConnectionError("offline")), patch.object(llm.time, "sleep"):
            with self.assertRaises(llm.InfrastructureError):
                self.infer()

    def test_mixed_failures_abort_without_fallback(self):
        errors = [requests.ConnectionError("offline"), llm.InferenceResponseError("bad"), llm.InferenceResponseError("bad")]
        with patch.object(llm, "query_ollama", side_effect=errors), patch.object(llm.time, "sleep"):
            with self.assertRaises(llm.InfrastructureError):
                self.infer()


class EvaluationTests(unittest.TestCase):
    def test_full_metrics_include_fallback_and_resume_uses_journal(self):
        # Synthetic independent train and validation sets; no GPU, real data or Ollama needed.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed, predictions, metrics = (root / x for x in ("processed", "predictions", "metrics"))
            processed.mkdir()
            pd.DataFrame([("tr1", "train one", 0, 0), ("tr2", "train two", 0, 0),
                          ("tr3", "train three", 1, 1)], columns=["id", "text", "hs", "stereotype"]).to_csv(processed / "train_split.tsv", sep="\t", index=False)
            pd.DataFrame([("a", "eval one", 0, 0), ("b", "eval two", 1, 1)],
                         columns=["id", "text", "hs", "stereotype"]).to_csv(processed / "val_split.tsv", sep="\t", index=False)
            good = {"hs": 0, "stereotype": 0, "reasoning": ""}
            bad = llm.InferenceResponseError("bad JSON")
            with patch.multiple(llm, PROCESSED_DIR=processed, PREDICTIONS_DIR=predictions, RESULTS_DIR=metrics), \
                    patch.object(llm, "get_model_metadata", return_value={"name": "mock:latest", "digest": "mock-digest"}), \
                    patch.object(llm, "query_ollama", side_effect=[good, bad, bad, bad]) as query, \
                    patch.object(llm, "print_metrics_summary"):
                result = llm.run_llm_evaluation("zero_shot", "mock:latest")
                self.assertEqual(query.call_count, 4)
                resumed = llm.run_llm_evaluation("zero_shot", "mock:latest")
                self.assertEqual(query.call_count, 4)
            self.assertEqual(result, resumed)
            self.assertEqual(result["evaluated_count"], 2)
            self.assertEqual(result["valid_count"], 1)
            self.assertEqual(result["failed_sample_ids"], ["b"])
            self.assertEqual(result["evaluation_status"], "complete_with_fallback")
            self.assertEqual(result["retry_count"], 2)
            self.assertAlmostEqual(result["hs"]["macro_f1"], f1_score([0,1], [0,0], labels=[0,1], average="macro"))
            self.assertAlmostEqual(result["valid_only_metrics"]["hs"]["macro_f1"], 0.5)
            stem = "llm_zero_shot_mock_latest_val_v3"
            frame = pd.read_csv(predictions / f"{stem}.tsv", sep="\t")
            self.assertEqual(frame["pred_hs"].tolist(), [0,0])
            self.assertEqual(frame["fallback_used"].tolist(), [False, True])
            self.assertEqual(len((predictions / f"{stem}.jsonl").read_text().splitlines()), 2)
            self.assertEqual(json.loads((metrics / f"{stem}.json").read_text()), result)


if __name__ == "__main__":
    unittest.main()
