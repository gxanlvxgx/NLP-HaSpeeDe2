"""
Experiment 3 & 3-Plus: Large Language Model In-Context Learning for HaSpeeDe-2.
Evaluates Zero-Shot, Balanced Few-Shot, and Chain-of-Thought (CoT) Prompting.
Enforces structured JSON output and strict zero data leakage.
"""

import os
import json
import argparse
import time
import requests
import pandas as pd
import numpy as np
from tqdm import tqdm

from evaluate import compute_official_metrics, print_metrics_summary

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results/metrics"
PREDICTIONS_DIR = "results/predictions"
OLLAMA_API_URL = "http://localhost:11434/api/chat"

SYSTEM_PROMPT_STANDARD = """You are an expert computational linguist specializing in Italian social media analysis and hate speech detection.
Your task is to classify Italian tweets according to the official EVALITA 2020 HaSpeeDe-2 guidelines for two distinct binary tasks:

Task A - Hate Speech (hs):
- Label 1: The text contains hate speech, violent language, insults, harassment, or incitement to hatred against protected groups or individuals based on nationality, ethnicity, religion, or gender.
- Label 0: The text does NOT contain hate speech.

Task B - Stereotype (stereotype):
- Label 1: The text promotes, expresses, or perpetuates generic stereotypes, prejudices, or oversimplified preconceptions about social groups (even without vulgar insults).
- Label 0: The text does NOT contain stereotypes.

Output format requirement:
You MUST reply with ONLY a valid JSON object containing exactly two integer keys:
{"hs": <0 or 1>, "stereotype": <0 or 1>}
Do not include any explanation, markdown formatting, or preamble."""

SYSTEM_PROMPT_COT = """You are an expert computational linguist specializing in Italian social media analysis and hate speech detection.
Your task is to classify Italian tweets according to official EVALITA 2020 HaSpeeDe-2 guidelines for two distinct binary tasks:

Task A - Hate Speech (hs):
- Label 1: The text contains hate speech, violent insults, harassment, or incitement to hatred against protected groups or individuals (nationality, ethnicity, religion, gender).
- Label 0: The text does NOT contain hate speech (harsh political criticism, irony without slurs, or disagreement are NOT hate speech).

Task B - Stereotype (stereotype):
- Label 1: The text promotes or perpetuates generic stereotypes, prejudices, or oversimplified generalizations about social groups.
- Label 0: The text does NOT contain stereotypes.

Evaluation Protocol:
Before deciding the labels, provide a brief, one-sentence linguistic reasoning identifying whether an insult, target, or generalization is present.
Output format requirement:
You MUST reply with ONLY a valid JSON object matching this schema:
{"reasoning": "<concise explanation in Italian>", "hs": <0 or 1>, "stereotype": <0 or 1>}"""


COT_EXAMPLES = [
    {
        "text": "Al Sud più poveri italiani che stranieri vanno alla #Caritas ma la priorità sono sempre gli altri",
        "reasoning": "Il testo esprime una critica sociale/politica sulla distribuzione degli aiuti ma non contiene insulti violenti o incitamento all'odio contro minoranze, né generalizzazioni offensive sistematiche.",
        "hs": 0,
        "stereotype": 0
    },
    {
        "text": "#dallavostraparte ma la <PERSON_1> quanto guadagna al mese per difendere sempre e comunque chi non ha voglia di lavorare?",
        "reasoning": "La frase attribuisce la caratteristica di 'non aver voglia di lavorare' a un'intera categoria di persone (immigrati/richiedenti asilo sottintesi dal contesto del programma), configurando uno stereotipo, ma senza odio esplicito.",
        "hs": 0,
        "stereotype": 1
    },
    {
        "text": "@user @user Bravo Matteo bisogna parlare chiaro! Stop islamici assassini cacciateli tutti via!",
        "reasoning": "L'espressione associa direttamente l'intera comunità islamica al terrorismo ('islamici assassini') e incita alla cacciata forzata, integrando chiaramente odio religioso e incitamento all'ostilità.",
        "hs": 1,
        "stereotype": 0
    },
    {
        "text": "@user Evidentemente chi semina raccoglie, desta stupore che gli stupratori siano sempre e solo delle solite risorse boldriniane delinquenti nate",
        "reasoning": "Il testo veicola sia uno stereotipo etnico-sociale (l'associazione generalizzata tra migranti e reati sessuali) sia odio esplicito e denigratorio verso la categoria ('delinquenti nate').",
        "hs": 1,
        "stereotype": 1
    }
]


class InferenceResponseError(RuntimeError):
    """Raised when Ollama returns a response that cannot be used for evaluation."""


def parse_ollama_response(response_json: dict) -> dict:
    if not isinstance(response_json, dict):
        raise InferenceResponseError("Ollama response must be a JSON object")

    message = response_json.get("message")
    if not isinstance(message, dict):
        raise InferenceResponseError("Ollama response is missing its message object")

    raw_content = message.get("content")
    if not isinstance(raw_content, str):
        raise InferenceResponseError("Ollama response is missing message content")

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise InferenceResponseError("Ollama message content is not valid JSON") from exc

    if not isinstance(parsed, dict):
        raise InferenceResponseError("Ollama message content must be a JSON object")

    labels = {}
    for key in ("hs", "stereotype"):
        value = parsed.get(key)
        if type(value) is not int or value not in (0, 1):
            raise InferenceResponseError(f"Ollama response must contain integer label '{key}' (0 or 1)")
        labels[key] = value

    reasoning = parsed.get("reasoning", "")
    if not isinstance(reasoning, str):
        raise InferenceResponseError("Ollama reasoning must be a string")

    return {**labels, "reasoning": reasoning}


def select_balanced_few_shot_examples(train_path: str, seed: int = 42) -> list:
    """Selects 4 balanced few-shot examples from train set to avoid leakage."""
    df_train = pd.read_csv(train_path, sep="\t")
    examples = []
    for hs_val in [0, 1]:
        for st_val in [0, 1]:
            subset = df_train[(df_train["hs"] == hs_val) & (df_train["stereotype"] == st_val)]
            if len(subset) > 0:
                sampled = subset.sample(n=1, random_state=seed).iloc[0]
                examples.append({
                    "text": str(sampled["text"]).strip(),
                    "hs": int(hs_val),
                    "stereotype": int(st_val)
                })
    return examples


def query_ollama(messages: list, model: str = "llama3.1:8b", timeout: int = 60) -> dict:
    """Sends a chat completion request to the local Ollama instance with JSON format enforcement."""
    payload = {
        "model": model,
        "messages": messages,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 42
        }
    }

    response = requests.post(OLLAMA_API_URL, json=payload, timeout=timeout)
    response.raise_for_status()
    try:
        res_json = response.json()
    except ValueError as exc:
        raise InferenceResponseError("Ollama returned an invalid JSON response") from exc
    return parse_ollama_response(res_json)


def build_prompt_messages(tweet_text: str, mode: str, few_shot_examples: list = None) -> list:
    """Constructs prompt message history based on mode: zero_shot, few_shot, or cot."""
    if mode == "cot":
        messages = [{"role": "system", "content": SYSTEM_PROMPT_COT}]
        for ex in COT_EXAMPLES:
            messages.append({"role": "user", "content": f"Tweet: \"{ex['text']}\""})
            messages.append({
                "role": "assistant",
                "content": json.dumps({"reasoning": ex["reasoning"], "hs": ex["hs"], "stereotype": ex["stereotype"]}, ensure_ascii=False)
            })
        messages.append({"role": "user", "content": f"Tweet: \"{tweet_text}\""})
        return messages

    # Standard modes (zero_shot or few_shot)
    messages = [{"role": "system", "content": SYSTEM_PROMPT_STANDARD}]
    if mode == "few_shot" and few_shot_examples:
        for ex in few_shot_examples:
            messages.append({"role": "user", "content": f"Tweet: \"{ex['text']}\""})
            messages.append({"role": "assistant", "content": json.dumps({"hs": ex["hs"], "stereotype": ex["stereotype"]})})

    messages.append({"role": "user", "content": f"Tweet: \"{tweet_text}\""})
    return messages


def run_llm_evaluation(mode: str = "zero_shot", model_name: str = "llama3.1:8b", limit: int = None):
    print(f"\n{'=' * 65}")
    print(f"RUNNING LLM EVALUATION: {model_name.upper()} | MODE: {mode.upper()}")
    print(f"{'=' * 65}")

    val_path = os.path.join(PROCESSED_DIR, "val_split.tsv")
    train_path = os.path.join(PROCESSED_DIR, "train_split.tsv")

    df_val = pd.read_csv(val_path, sep="\t")
    if limit is not None and limit > 0:
        print(f"[*] Limiting evaluation to first {limit} samples (dry run)...")
        df_val = df_val.head(limit).copy()

    few_shot_examples = None
    if mode == "few_shot":
        few_shot_examples = select_balanced_few_shot_examples(train_path)

    hs_preds, st_preds, reasons, inference_errors = [], [], [], []
    latencies = []
    error_count = 0

    print(f"[*] Starting inference on {len(df_val)} samples...")
    start_total_time = time.time()

    for _, row in tqdm(df_val.iterrows(), total=len(df_val), desc=f"Inference ({mode})"):
        text = str(row["text"]).strip()
        messages = build_prompt_messages(text, mode=mode, few_shot_examples=few_shot_examples)

        t0 = time.time()
        try:
            pred = query_ollama(messages, model=model_name)
        except (requests.RequestException, InferenceResponseError) as exc:
            error_count += 1
            hs_preds.append(None)
            st_preds.append(None)
            reasons.append("")
            inference_errors.append(f"{type(exc).__name__}: {exc}")
        else:
            hs_preds.append(pred["hs"])
            st_preds.append(pred["stereotype"])
            reasons.append(pred["reasoning"])
            inference_errors.append("")
        latencies.append(time.time() - t0)

    total_time = time.time() - start_total_time
    avg_latency = float(np.mean(latencies)) if latencies else 0.0

    print(
        f"\n[+] Inference finished in {total_time:.2f}s "
        f"(Avg latency: {avg_latency:.3f}s/sample, Errors: {error_count})"
    )

    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    df_val["pred_hs"] = pd.array(hs_preds, dtype="Int64")
    df_val["pred_stereotype"] = pd.array(st_preds, dtype="Int64")
    df_val["inference_error"] = inference_errors
    if mode == "cot":
        df_val["reasoning"] = reasons

    preds_out = os.path.join(PREDICTIONS_DIR, f"llm_{mode}_{model_name.replace(':', '_')}.tsv")
    df_val.to_csv(preds_out, sep="\t", index=False)
    print(f"[+] Predictions saved to: {preds_out}")

    valid_rows = df_val["inference_error"].eq("")
    evaluated_count = int(valid_rows.sum())
    if evaluated_count:
        metrics_hs = compute_official_metrics(
            df_val.loc[valid_rows, "hs"].values,
            df_val.loc[valid_rows, "pred_hs"].astype(int).values,
            task_name=f"LLM {mode} - Task A (Hate Speech)",
        )
        metrics_st = compute_official_metrics(
            df_val.loc[valid_rows, "stereotype"].values,
            df_val.loc[valid_rows, "pred_stereotype"].astype(int).values,
            task_name=f"LLM {mode} - Task B (Stereotype)",
        )
        print_metrics_summary(metrics_hs)
        print_metrics_summary(metrics_st)
        combined_macro_f1 = float((metrics_hs["macro_f1"] + metrics_st["macro_f1"]) / 2.0)
    else:
        metrics_hs = None
        metrics_st = None
        combined_macro_f1 = None
        print("[!] No successful predictions; metrics were not calculated.")

    # Save metrics JSON
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary = {
        "model": model_name,
        "mode": mode,
        "num_samples": len(df_val),
        "evaluated_count": evaluated_count,
        "failed_count": error_count,
        "failed_sample_ids": df_val.loc[~valid_rows, "id"].tolist(),
        "evaluation_status": (
            "failed" if evaluated_count == 0 else
            "partial" if error_count else
            "complete"
        ),
        "total_inference_time_sec": float(total_time),
        "avg_latency_per_sample_sec": avg_latency,
        "error_count": error_count,
        "hs": metrics_hs,
        "stereotype": metrics_st,
        "combined_macro_f1": combined_macro_f1,
    }
    metrics_out = os.path.join(RESULTS_DIR, f"llm_{mode}_{model_name.replace(':', '_')}_val.json")
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"[+] Official metrics summary saved to: {metrics_out}")


def main():
    parser = argparse.ArgumentParser(description="LLM In-Context Learning for HaSpeeDe-2")
    parser.add_argument("--mode", type=str, default="zero_shot", choices=["zero_shot", "few_shot", "cot"],
                        help="Prompting strategy: zero_shot, few_shot, or cot")
    parser.add_argument("--model", type=str, default="llama3.1:8b", help="Ollama model tag")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for dry-run testing")
    args = parser.parse_args()

    run_llm_evaluation(mode=args.mode, model_name=args.model, limit=args.limit)


if __name__ == "__main__":
    main()