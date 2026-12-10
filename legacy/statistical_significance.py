"""
Statistical Significance Testing via McNemar's Test for HaSpeeDe-2.
Evaluates paired classification differences across model families:
  1. Llama-3.1-8B CoT vs. Llama-3.1-8B Few-Shot
  2. Qwen-2.5-7B Few-Shot vs. Llama-3.1-8B Few-Shot
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

PROCESSED_DIR = "data/processed"
PREDICTIONS_DIR = "results/predictions"
RESULTS_DIR = "results/metrics"


def mcnemar_test(y_true, preds_a, preds_b):
    y_true = np.asarray(y_true)
    preds_a = np.asarray(preds_a)
    preds_b = np.asarray(preds_b)

    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)

    b = int(np.sum(correct_a & (~correct_b)))  # A wins
    c = int(np.sum((~correct_a) & correct_b))  # B wins
    total_discordant = b + c

    if total_discordant == 0:
        return {"b": b, "c": c, "stat": 0.0, "p_value": 1.0, "significant": False}

    if total_discordant < 25:
        p_val = float(binomtest(b, n=total_discordant, p=0.5).pvalue)
        stat = float(b)
    else:
        stat = float((abs(b - c) - 1.0) ** 2 / total_discordant)
        p_val = float(chi2.sf(stat, df=1))

    return {
        "model_a_exclusive_correct": b,
        "model_b_exclusive_correct": c,
        "total_discordant": total_discordant,
        "statistic": stat,
        "p_value": p_val,
        "is_significant_005": bool(p_val < 0.05),
        "is_significant_001": bool(p_val < 0.001)
    }


def run_comparative_significance():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    val_path = os.path.join(PROCESSED_DIR, "val_split.tsv")
    df_val = pd.read_csv(val_path, sep="\t")

    y_true_hs = df_val["hs"].values
    y_true_st = df_val["stereotype"].values

    print("\n" + "=" * 78)
    print("        MCNEMAR'S STATISTICAL SIGNIFICANCE TESTING ON VALIDATION SET")
    print("=" * 78)
    header = f"{'Comparison Pair':<40} | {'Task':<6} | {'A wins':<7} | {'B wins':<7} | {'p-value':<10} | {'Signif. (p<0.01)'}"
    print(header)
    print("-" * 78)

    test_pairs = [
        ("Llama CoT vs. Llama Few-Shot", "llm_cot_llama3.1_8b.tsv", "llm_few_shot_llama3.1_8b.tsv"),
        ("Qwen Few-Shot vs. Llama Few-Shot", "llm_few_shot_qwen2.5_7b.tsv", "llm_few_shot_llama3.1_8b.tsv"),
    ]

    significance_records = {}

    for label, file_a, file_b in test_pairs:
        path_a = os.path.join(PREDICTIONS_DIR, file_a)
        path_b = os.path.join(PREDICTIONS_DIR, file_b)

        if not os.path.exists(path_a) or not os.path.exists(path_b):
            print(f"[!] Warning: Missing prediction file '{file_a}' or '{file_b}'. Skipping.")
            continue

        df_a = pd.read_csv(path_a, sep="\t")
        df_b = pd.read_csv(path_b, sep="\t")

        res_hs = mcnemar_test(y_true_hs, df_a["pred_hs"], df_b["pred_hs"])
        sig_hs = "*** (p < 0.001)" if res_hs["is_significant_001"] else ("* (p < 0.05)" if res_hs["is_significant_005"] else "n.s.")
        print(f"{label:<40} | {'HS':<6} | {res_hs['model_a_exclusive_correct']:<7} | {res_hs['model_b_exclusive_correct']:<7} | {res_hs['p_value']:<10.4e} | {sig_hs}")

        res_st = mcnemar_test(y_true_st, df_a["pred_stereotype"], df_b["pred_stereotype"])
        sig_st = "*** (p < 0.001)" if res_st["is_significant_001"] else ("* (p < 0.05)" if res_st["is_significant_005"] else "n.s.")
        print(f"{label:<40} | {'ST':<6} | {res_st['model_a_exclusive_correct']:<7} | {res_st['model_b_exclusive_correct']:<7} | {res_st['p_value']:<10.4e} | {sig_st}")

        significance_records[label] = {
            "task_a_hs": res_hs,
            "task_b_st": res_st
        }

    print("=" * 78)
    out_file = os.path.join(RESULTS_DIR, "significance_testing_summary.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(significance_records, f, indent=4)
    print(f"\n[+] Significance test summary saved to: {out_file}")


if __name__ == "__main__":
    run_comparative_significance()
    