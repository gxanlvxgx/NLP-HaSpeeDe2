"""
Official Held-Out Test Set Evaluation & Domain Shift Analysis for HaSpeeDe-2.
Evaluates the 3 champion methodologies on:
  1. In-Domain Test Set: Twitter (1,263 tweets)
  2. Out-of-Domain Test Set: News Headlines (500 samples)
Computes official Macro-F1, per-class metrics, and Domain Shift degradation deltas.
"""

import os
import json
import argparse
import time
import requests
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluate import compute_official_metrics
from baseline_svm import create_pipeline
from train_multitask import MultiTaskTransformer, MultiTaskDataset
from prompt_llm import build_prompt_messages, select_balanced_few_shot_examples, query_ollama

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results/metrics"
CHECKPOINTS_DIR = "checkpoints"


def load_test_sets():
    """Loads preprocessed in-domain and out-of-domain held-out test sets."""
    tw_path = os.path.join(PROCESSED_DIR, "test_tw.tsv")
    news_path = os.path.join(PROCESSED_DIR, "test_news.tsv")

    if not os.path.exists(tw_path) or not os.path.exists(news_path):
        raise FileNotFoundError("Held-out test sets not found in data/processed/. Run prepare_data.py first.")

    df_tw = pd.read_csv(tw_path, sep="\t")
    df_news = pd.read_csv(news_path, sep="\t")

    for df in [df_tw, df_news]:
        df["text"] = df["text"].fillna("").astype(str).str.strip()
        df["hs"] = df["hs"].astype(int)
        df["stereotype"] = df["stereotype"].astype(int)

    return df_tw, df_news


def evaluate_baseline_svm(df_train, df_tw, df_news):
    """Trains optimal Linear SVM (C=0.1) on train_split and evaluates on both test sets."""
    print(f"\n{'=' * 65}")
    print("[1/3] EVALUATING BASELINE STATISTICAL MODEL (Linear SVM, C=0.1)")
    print(f"{'=' * 65}")

    X_train = df_train["text"].values
    results = {}

    for domain_name, df_test in [("Twitter (In-Domain)", df_tw), ("News (Out-Domain)", df_news)]:
        X_test = df_test["text"].values
        domain_key = "twitter" if "Twitter" in domain_name else "news"
        results[domain_key] = {}

        # Task A: Hate Speech
        pipe_hs = create_pipeline(c_value=0.1)
        pipe_hs.fit(X_train, df_train["hs"].values)
        preds_hs = pipe_hs.predict(X_test)
        metrics_hs = compute_official_metrics(df_test["hs"].values, preds_hs, task_name=f"SVM HS - {domain_name}")

        # Task B: Stereotype
        pipe_st = create_pipeline(c_value=0.1)
        pipe_st.fit(X_train, df_train["stereotype"].values)
        preds_st = pipe_st.predict(X_test)
        metrics_st = compute_official_metrics(df_test["stereotype"].values, preds_st, task_name=f"SVM ST - {domain_name}")

        results[domain_key]["hs"] = metrics_hs
        results[domain_key]["stereotype"] = metrics_st
        results[domain_key]["combined_f1"] = (metrics_hs["macro_f1"] + metrics_st["macro_f1"]) / 2.0

        print(f"[{domain_name}] Task A (HS) F1: {metrics_hs['macro_f1']:.4f} | Task B (ST) F1: {metrics_st['macro_f1']:.4f} | Mean: {results[domain_key]['combined_f1']:.4f}")

    return results


def evaluate_transformer_multitask(df_tw, df_news):
    """Loads best UmBERTo Multi-Task checkpoint and evaluates on both test sets."""
    print(f"\n{'=' * 65}")
    print("[2/3] EVALUATING CHAMPION TRANSFORMER (UmBERTo Multi-Task MTL)")
    print(f"{'=' * 65}")

    model_name = "Musixmatch/umberto-commoncrawl-cased-v1"
    ckpt_path = os.path.join(CHECKPOINTS_DIR, "multitask_umberto-commoncrawl-cased-v1_best.pt")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint {ckpt_path} not found. Please train UmBERTo Multi-Task first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = MultiTaskTransformer(model_name).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    results = {}

    for domain_name, df_test in [("Twitter (In-Domain)", df_tw), ("News (Out-Domain)", df_news)]:
        domain_key = "twitter" if "Twitter" in domain_name else "news"
        results[domain_key] = {}

        test_dataset = MultiTaskDataset(
            df_test["text"].values, df_test["hs"].values, df_test["stereotype"].values, tokenizer
        )
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        all_hs_preds, all_st_preds = [], []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                token_type_ids = batch.get("token_type_ids")
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(device)

                logits_hs, logits_st = model(input_ids, attention_mask, token_type_ids)
                preds_hs = torch.argmax(logits_hs, dim=1).cpu().numpy()
                preds_st = torch.argmax(logits_st, dim=1).cpu().numpy()

                all_hs_preds.extend(preds_hs)
                all_st_preds.extend(preds_st)

        metrics_hs = compute_official_metrics(df_test["hs"].values, all_hs_preds, task_name=f"UmBERTo HS - {domain_name}")
        metrics_st = compute_official_metrics(df_test["stereotype"].values, all_st_preds, task_name=f"UmBERTo ST - {domain_name}")

        results[domain_key]["hs"] = metrics_hs
        results[domain_key]["stereotype"] = metrics_st
        results[domain_key]["combined_f1"] = (metrics_hs["macro_f1"] + metrics_st["macro_f1"]) / 2.0

        print(f"[{domain_name}] Task A (HS) F1: {metrics_hs['macro_f1']:.4f} | Task B (ST) F1: {metrics_st['macro_f1']:.4f} | Mean: {results[domain_key]['combined_f1']:.4f}")

    return results


def evaluate_llm_few_shot(df_train, df_tw, df_news, model_name: str = "llama3.1:8b"):
    """Evaluates Llama-3.1-8B Few-Shot (k=4) on both held-out test sets via Ollama."""
    print(f"\n{'=' * 65}")
    print(f"[3/3] EVALUATING GENERATIVE LLM (Llama-3.1-8B Few-Shot, k=4)")
    print(f"{'=' * 65}")

    train_path = os.path.join(PROCESSED_DIR, "train_split.tsv")
    few_shot_examples = select_balanced_few_shot_examples(train_path)

    results = {}

    for domain_name, df_test in [("Twitter (In-Domain)", df_tw), ("News (Out-Domain)", df_news)]:
        domain_key = "twitter" if "Twitter" in domain_name else "news"
        results[domain_key] = {}

        hs_preds, st_preds = [], []
        print(f"[*] Running inference on {domain_name} ({len(df_test)} samples)...")

        for _, row in tqdm(df_test.iterrows(), total=len(df_test), desc=f"Llama Few-Shot [{domain_key}]"):
            text = str(row["text"]).strip()
            messages = build_prompt_messages(text, mode="few_shot", few_shot_examples=few_shot_examples)
            pred = query_ollama(messages, model=model_name)
            hs_preds.append(pred["hs"])
            st_preds.append(pred["stereotype"])

        metrics_hs = compute_official_metrics(df_test["hs"].values, hs_preds, task_name=f"Llama HS - {domain_name}")
        metrics_st = compute_official_metrics(df_test["stereotype"].values, st_preds, task_name=f"Llama ST - {domain_name}")

        results[domain_key]["hs"] = metrics_hs
        results[domain_key]["stereotype"] = metrics_st
        results[domain_key]["combined_f1"] = (metrics_hs["macro_f1"] + metrics_st["macro_f1"]) / 2.0

        print(f"[{domain_name}] Task A (HS) F1: {metrics_hs['macro_f1']:.4f} | Task B (ST) F1: {metrics_st['macro_f1']:.4f} | Mean: {results[domain_key]['combined_f1']:.4f}")

    return results


def print_master_benchmark_table(summary: dict):
    """Prints a publication-style comparative ASCII table with Domain Shift Deltas."""
    print("\n" + "=" * 88)
    print("           OFFICIAL EVALITA 2020 HASPEEDE-2 HELD-OUT BENCHMARK RESULTS")
    print("=" * 88)
    header = f"{'Methodology / Model':<30} | {'Test TW (HS)':<12} | {'News (HS)':<10} | {'Shift HS':<10} | {'Test TW (ST)':<12} | {'News (ST)':<10} | {'Shift ST':<10}"
    print(header)
    print("-" * 88)

    for model_label, key in [
        ("Baseline (TF-IDF + Linear SVM)", "svm"),
        ("UmBERTo Multi-Task (RoBERTa)", "umberto_mtl"),
        ("Llama-3.1-8B (Few-Shot k=4)", "llama_few_shot")
    ]:
        if key not in summary:
            continue
        m_tw = summary[key]["twitter"]
        m_news = summary[key]["news"]

        f1_tw_hs = m_tw["hs"]["macro_f1"]
        f1_news_hs = m_news["hs"]["macro_f1"]
        delta_hs = f1_news_hs - f1_tw_hs

        f1_tw_st = m_tw["stereotype"]["macro_f1"]
        f1_news_st = m_news["stereotype"]["macro_f1"]
        delta_st = f1_news_st - f1_tw_st

        print(
            f"{model_label:<30} | "
            f"{f1_tw_hs:<12.4f} | {f1_news_hs:<10.4f} | {delta_hs:<+10.4f} | "
            f"{f1_tw_st:<12.4f} | {f1_news_st:<10.4f} | {delta_st:<+10.4f}"
        )
    print("=" * 88)


def main():
    parser = argparse.ArgumentParser(description="Run Official Held-Out Test Evaluation")
    parser.add_argument("--skip_llm", action="store_true", help="Skip LLM evaluation to evaluate SVM and Transformer immediately")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_train = pd.read_csv(os.path.join(PROCESSED_DIR, "train_split.tsv"), sep="\t")
    df_tw, df_news = load_test_sets()

    print(f"[*] Loaded Test Sets: Twitter={len(df_tw)} samples | News={len(df_news)} samples")

    summary = {}

    # 1. Baseline SVM
    summary["svm"] = evaluate_baseline_svm(df_train, df_tw, df_news)

    # 2. UmBERTo MTL
    summary["umberto_mtl"] = evaluate_transformer_multitask(df_tw, df_news)

    # 3. LLM Few-Shot (Unless skipped)
    if not args.skip_llm:
        summary["llama_few_shot"] = evaluate_llm_few_shot(df_train, df_tw, df_news)

    print_master_benchmark_table(summary)

    out_file = os.path.join(RESULTS_DIR, "heldout_benchmark_summary.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"\n[+] Full held-out benchmark results saved to: {out_file}")


if __name__ == "__main__":
    main()