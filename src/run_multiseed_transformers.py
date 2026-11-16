"""
Multi-Seed Robustness Evaluation for Supervised Transformers (HaSpeeDe-2).
Evaluates UmBERTo Multi-Task across 3 random seeds: [42, 123, 999].
Computes Sample Mean +/- Standard Deviation for Task A and Task B.
"""

import os
import json
import argparse
import numpy as np

from train_multitask import train_multitask

RESULTS_DIR = "results/metrics"
SEEDS = [42, 123, 999]


def summarize_runs(runs: dict) -> dict:
    if len(runs) < 2:
        raise ValueError("At least two seed runs are required to calculate sample standard deviation")

    hs_scores = [run["hs"]["macro_f1"] for run in runs.values()]
    st_scores = [run["stereotype"]["macro_f1"] for run in runs.values()]
    combined_scores = [run["combined_macro_f1"] for run in runs.values()]

    def summarize(scores):
        return {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores, ddof=1)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
            "scores": scores,
        }

    return {
        "task_a_hs": summarize(hs_scores),
        "task_b_st": summarize(st_scores),
        "combined": summarize(combined_scores),
    }


def run_transformer_multiseed(model_name: str = "Musixmatch/umberto-commoncrawl-cased-v1"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model_slug = model_name.split("/")[-1]

    print("\n" + "=" * 70)
    print(f"OFFICIAL MULTI-SEED EVALUATION: {model_name}")
    print(f"Random Seeds: {SEEDS} | Epochs: 4 | Batch Size: 32")
    print("=" * 70)

    per_seed_data = {}

    for seed in SEEDS:
        print(f"\n[*] Training and Evaluating SEED {seed}...")
        metrics = train_multitask(
            model_name=model_name,
            epochs=4,
            batch_size=32,
            learning_rate=2e-5,
            seed=seed,
            do_preprocess=False,
            run_id=f"seed_{seed}",
        )

        per_seed_data[f"seed_{seed}"] = {
            **metrics,
            "epoch_selected": metrics["epoch"],
        }
        print(
            f"  -> Seed {seed:<4} -> HS F1: {metrics['hs']['macro_f1']:.4f} | "
            f"ST F1: {metrics['stereotype']['macro_f1']:.4f} | "
            f"Mean: {metrics['combined_macro_f1']:.4f}"
        )

    aggregate = summarize_runs(per_seed_data)
    stats_summary = {
        "model": model_name,
        "seeds": SEEDS,
        "runs": per_seed_data,
        **aggregate,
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