"""
Official Held-Out Test Set Evaluation & Domain Shift Analysis for HaSpeeDe-2.
Evaluates:
  1. Baseline (Linear SVM, C=0.1)
  2. UmBERTo Multi-Task (RoBERTa, Cased)
  3. DBMDZ Multi-Task (BERT, Uncased)
  4. Llama-3.1-8B (Few-Shot k=4 - loaded from cache)
Across In-Domain (Twitter, 1263 samples) and Out-of-Domain (News, 500 samples).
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
from transformers import AutoTokenizer

from evaluate import compute_official_metrics
from baseline_svm import create_pipeline
from train_multitask import MultiTaskTransformer, MultiTaskDataset

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results/metrics"
CHECKPOINTS_DIR = "checkpoints"


def load_test_sets():
    df_tw = pd.read_csv(os.path.join(PROCESSED_DIR, "test_tw.tsv"), sep="\t")
    df_news = pd.read_csv(os.path.join(PROCESSED_DIR, "test_news.tsv"), sep="\t")
    for df in [df_tw, df_news]:
        df["text"] = df["text"].fillna("").astype(str).str.strip()
        df["hs"] = df["hs"].astype(int)
        df["stereotype"] = df["stereotype"].astype(int)
    return df_tw, df_news


def evaluate_baseline_svm(df_train, df_tw, df_news):
    print(f"\n{'=' * 65}")
    print("[1/3] EVALUATING BASELINE (Linear SVM, C=0.1)")
    print(f"{'=' * 65}")
    X_train = df_train["text"].values
    results = {}

    for domain_name, df_test in [("Twitter (In-Domain)", df_tw), ("News (Out-Domain)", df_news)]:
        X_test = df_test["text"].values
        domain_key = "twitter" if "Twitter" in domain_name else "news"
        results[domain_key] = {}

        pipe_hs = create_pipeline(c_value=0.1)
        pipe_hs.fit(X_train, df_train["hs"].values)
        preds_hs = pipe_hs.predict(X_test)
        metrics_hs = compute_official_metrics(df_test["hs"].values, preds_hs, task_name=f"SVM HS - {domain_name}")

        pipe_st = create_pipeline(c_value=0.1)
        pipe_st.fit(X_train, df_train["stereotype"].values)
        preds_st = pipe_st.predict(X_test)
        metrics_st = compute_official_metrics(df_test["stereotype"].values, preds_st, task_name=f"SVM ST - {domain_name}")

        results[domain_key]["hs"] = metrics_hs
        results[domain_key]["stereotype"] = metrics_st
        results[domain_key]["combined_f1"] = (metrics_hs["macro_f1"] + metrics_st["macro_f1"]) / 2.0
        print(f"[{domain_name}] HS F1: {metrics_hs['macro_f1']:.4f} | ST F1: {metrics_st['macro_f1']:.4f} | Mean: {results[domain_key]['combined_f1']:.4f}")

    return results


def evaluate_single_transformer_mtl(model_name: str, ckpt_filename: str, label_name: str, df_tw, df_news):
    print(f"\n{'=' * 65}")
    print(f"EVALUATING TRANSFORMER: {label_name.upper()}")
    print(f"{'=' * 65}")

    ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_filename)
    if not os.path.exists(ckpt_path):
        print(f"[!] Warning: Checkpoint {ckpt_path} not found. Skipping.")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
                all_hs_preds.extend(torch.argmax(logits_hs, dim=1).cpu().numpy())
                all_st_preds.extend(torch.argmax(logits_st, dim=1).cpu().numpy())

        metrics_hs = compute_official_metrics(df_test["hs"].values, all_hs_preds, task_name=f"{label_name} HS - {domain_name}")
        metrics_st = compute_official_metrics(df_test["stereotype"].values, all_st_preds, task_name=f"{label_name} ST - {domain_name}")

        results[domain_key]["hs"] = metrics_hs
        results[domain_key]["stereotype"] = metrics_st
        results[domain_key]["combined_f1"] = (metrics_hs["macro_f1"] + metrics_st["macro_f1"]) / 2.0
        print(f"[{domain_name}] HS F1: {metrics_hs['macro_f1']:.4f} | ST F1: {metrics_st['macro_f1']:.4f} | Mean: {results[domain_key]['combined_f1']:.4f}")

    return results


def print_master_benchmark_table(summary: dict):
    print("\n" + "=" * 94)
    print("           OFFICIAL EVALITA 2020 HASPEEDE-2 HELD-OUT BENCHMARK RESULTS")
    print("=" * 94)
    header = f"{'Methodology / Model':<32} | {'Test TW (HS)':<12} | {'News (HS)':<10} | {'Shift HS':<10} | {'Test TW (ST)':<12} | {'News (ST)':<10} | {'Shift ST':<10}"
    print(header)
    print("-" * 94)

    for model_label, key in [
        ("Baseline (TF-IDF + Linear SVM)", "svm"),
        ("UmBERTo Multi-Task (Cased)", "umberto_mtl"),
        ("DBMDZ Multi-Task (Uncased)", "dbmdz_uncased_mtl"),
        ("Llama-3.1-8B (Few-Shot k=4)", "llama_few_shot")
    ]:
        if key not in summary or summary[key] is None:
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
            f"{model_label:<32} | "
            f"{f1_tw_hs:<12.4f} | {f1_news_hs:<10.4f} | {delta_hs:<+10.4f} | "
            f"{f1_tw_st:<12.4f} | {f1_news_st:<10.4f} | {delta_st:<+10.4f}"
        )
    print("=" * 94)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_train = pd.read_csv(os.path.join(PROCESSED_DIR, "train_split.tsv"), sep="\t")
    df_tw, df_news = load_test_sets()

    summary = {}
    summary_path = os.path.join(RESULTS_DIR, "heldout_benchmark_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            old_data = json.load(f)
            if "llama_few_shot" in old_data:
                summary["llama_few_shot"] = old_data["llama_few_shot"]

    # 1. Baseline SVM
    summary["svm"] = evaluate_baseline_svm(df_train, df_tw, df_news)

    # 2. UmBERTo MTL (Cased)
    summary["umberto_mtl"] = evaluate_single_transformer_mtl(
        model_name="Musixmatch/umberto-commoncrawl-cased-v1",
        ckpt_filename="multitask_umberto-commoncrawl-cased-v1_best.pt",
        label_name="UmBERTo Multi-Task (Cased)",
        df_tw=df_tw,
        df_news=df_news
    )

    # 3. DBMDZ MTL (Uncased)
    summary["dbmdz_uncased_mtl"] = evaluate_single_transformer_mtl(
        model_name="dbmdz/bert-base-italian-xxl-uncased",
        ckpt_filename="multitask_bert-base-italian-xxl-uncased_best.pt",
        label_name="DBMDZ Multi-Task (Uncased)",
        df_tw=df_tw,
        df_news=df_news
    )

    print_master_benchmark_table(summary)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"\n[+] Master held-out benchmark updated and saved to: {summary_path}")


if __name__ == "__main__":
    main()