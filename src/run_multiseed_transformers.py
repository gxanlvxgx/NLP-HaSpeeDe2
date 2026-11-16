"""
Multi-Seed Robustness Evaluation for Supervised Transformers (HaSpeeDe-2).
Evaluates UmBERTo Multi-Task across 3 random seeds: [42, 123, 999].
Computes Sample Mean +/- Standard Deviation for Task A and Task B.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch

from train_multitask import train_multitask

RESULTS_DIR = "results/metrics"
SEEDS = [42, 123, 999]


def run_transformer_multiseed(model_name: str = "Musixmatch/umberto-commoncrawl-cased-v1"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model_slug = model_name.split("/")[-1]

    print("\n" + "=" * 70)
    print(f"OFFICIAL MULTI-SEED EVALUATION: {model_name}")
    print(f"Random Seeds: {SEEDS} | Epochs: 4 | Batch Size: 32")
    print("=" * 70)

    per_seed_data = {}
    f1_hs_list = []
    f1_st_list = []
    combined_list = []

    for seed in SEEDS:
        print(f"\n[*] Training and Evaluating SEED {seed}...")
        train_multitask(
            model_name=model_name,
            epochs=4,
            batch_size=32,
            learning_rate=2e-5,
            seed=seed,
            do_preprocess=False
        )

        metrics_file = os.path.join(RESULTS_DIR, f"multitask_{model_slug}_val.json")
        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        hs_f1 = metrics["hs"]["macro_f1"]
        st_f1 = metrics["stereotype"]["macro_f1"]
        comb_f1 = metrics["combined_macro_f1"]

        f1_hs_list.append(hs_f1)
        f1_st_list.append(st_f1)
        combined_list.append(comb_f1)

        per_seed_data[f"seed_{seed}"] = {
            "hs_macro_f1": hs_f1,
            "stereotype_macro_f1": st_f1,
            "combined_macro_f1": comb_f1,
            "epoch_selected": metrics["epoch"]
        }
        print(f"  -> Seed {seed:<4} -> HS F1: {hs_f1:.4f} | ST F1: {st_f1:.4f} | Mean: {comb_f1:.4f}")

    stats_summary = {
        "model": model_name,
        "seeds": SEEDS,
        "runs": per_seed_data,
        "task_a_hs": {
            "mean": float(np.mean(f1_hs_list)),
            "std": float(np.std(f1_hs_list, ddof=1)),
            "min": float(np.min(f1_hs_list)),
            "max": float(np.max(f1_hs_list)),
            "scores": f1_hs_list
        },
        "task_b_st": {
            "mean": float(np.mean(f1_st_list)),
            "std": float(np.std(f1_st_list, ddof=1)),
            "min": float(np.min(f1_st_list)),
            "max": float(np.max(f1_st_list)),
            "scores": f1_st_list
        },
        "combined": {
            "mean": float(np.mean(combined_list)),
            "std": float(np.std(combined_list, ddof=1)),
            "scores": combined_list
        }
    }

    print("\n" + "=" * 70)
    print("                 FINAL MULTI-SEED STATISTICAL REPORT")
    print("=" * 70)
    print(f"Task A (Hate Speech): {stats_summary['task_a_hs']['mean']:.4f} +/- {stats_summary['task_a_hs']['std']:.4f}")
    print(f"Task B (Stereotype):  {stats_summary['task_b_st']['mean']:.4f} +/- {stats_summary['task_b_st']['std']:.4f}")
    print(f"Combined Macro-F1:    {stats_summary['combined']['mean']:.4f} +/- {stats_summary['combined']['std']:.4f}")
    print("=" * 70)

    out_file = os.path.join(RESULTS_DIR, f"multiseed_{model_slug}_summary.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, indent=4)
    print(f"[+] Multi-seed results saved to: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Musixmatch/umberto-commoncrawl-cased-v1")
    args = parser.parse_args()
    run_transformer_multiseed(model_name=args.model)