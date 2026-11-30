"""
Dataset Integrity, Overlap Audit, and Checkpoint Inventory for HaSpeeDe-2.
Read-only audit script (Intervento A): verifies duplicates, cross-split leakage,
training majority classes, exact 4 balanced few-shot examples, and saved checkpoints.
"""

import os
import json
import pandas as pd

PROCESSED_DIR = "data/processed"
CHECKPOINTS_DIR = "checkpoints"
RESULTS_DIR = "results/metrics"


def main():
    splits = {
        "train": pd.read_csv(os.path.join(PROCESSED_DIR, "train_split.tsv"), sep="\t"),
        "val": pd.read_csv(os.path.join(PROCESSED_DIR, "val_split.tsv"), sep="\t"),
        "test_tw": pd.read_csv(os.path.join(PROCESSED_DIR, "test_tw.tsv"), sep="\t"),
        "test_news": pd.read_csv(os.path.join(PROCESSED_DIR, "test_news.tsv"), sep="\t"),
    }

    audit_report = {"splits": {}, "overlaps": {}, "few_shot_examples_seed42": [], "checkpoints": []}

    print("=" * 72)
    print("1. SPLIT SUMMARY, CLASS BALANCE & INTERNAL DUPLICATES")
    print("=" * 72)
    for name, df in splits.items():
        df["text_clean"] = df["text"].fillna("").astype(str).str.strip()
        df["text_lower"] = df["text_clean"].str.lower()
        dup_exact = int(df.duplicated(subset=["text_clean"]).sum())
        dup_lower = int(df.duplicated(subset=["text_lower"]).sum())
        dup_id = int(df.duplicated(subset=["id"]).sum())
        hs_pos_rate = float(df["hs"].mean())
        st_pos_rate = float(df["stereotype"].mean())

        audit_report["splits"][name] = {
            "num_samples": len(df),
            "dup_text_exact": dup_exact,
            "dup_text_lower": dup_lower,
            "dup_id": dup_id,
            "hs_positive_rate": round(hs_pos_rate, 4),
            "stereotype_positive_rate": round(st_pos_rate, 4),
        }
        print(
            f"{name:<10} | N={len(df):<5} | dup_exact={dup_exact:<3} | dup_lower={dup_lower:<3} | "
            f"dup_id={dup_id:<3} | hs=1: {hs_pos_rate*100:.2f}% | st=1: {st_pos_rate*100:.2f}%"
        )

    # Confirm majority class in train split
    df_tr = splits["train"]
    maj_hs = int(df_tr["hs"].mode()[0])
    maj_st = int(df_tr["stereotype"].mode()[0])
    audit_report["train_majority_class"] = {"hs": maj_hs, "stereotype": maj_st}
    print(f"\n[*] Train Majority Classes -> hs={maj_hs}, stereotype={maj_st}")

    print("\n" + "=" * 72)
    print("2. CROSS-SPLIT OVERLAPS (EXACT TEXT, LOWERCASE TEXT, AND ID)")
    print("=" * 72)
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            df1, df2 = splits[n1], splits[n2]

            ov_exact = len(set(df1["text_clean"]) & set(df2["text_clean"]))
            ov_lower = len(set(df1["text_lower"]) & set(df2["text_lower"]))
            ov_id = len(set(df1["id"].astype(str)) & set(df2["id"].astype(str)))

            pair_key = f"{n1}_vs_{n2}"
            audit_report["overlaps"][pair_key] = {
                "exact_text": ov_exact,
                "lowercase_text": ov_lower,
                "id": ov_id,
            }
            print(f"{n1:<10} <-> {n2:<10} | exact_text={ov_exact:<3} | lower_text={ov_lower:<3} | id={ov_id:<3}")

    print("\n" + "=" * 72)
    print("3. EXACT 4 BALANCED EXAMPLES FROM TRAIN_SPLIT (seed=42)")
    print("=" * 72)
    for hs_val in [0, 1]:
        for st_val in [0, 1]:
            subset = df_tr[(df_tr["hs"] == hs_val) & (df_tr["stereotype"] == st_val)]
            row = subset.sample(n=1, random_state=42).iloc[0]
            ex = {
                "id": str(row["id"]),
                "hs": int(hs_val),
                "stereotype": int(st_val),
                "text": str(row["text"]).strip(),
            }
            audit_report["few_shot_examples_seed42"].append(ex)
            print(f"[HS={hs_val}, ST={st_val}] ID={ex['id']}\n  TEXT: {repr(ex['text'])}")

    print("\n" + "=" * 72)
    print("4. SAVED CHECKPOINTS INVENTORY")
    print("=" * 72)
    if os.path.exists(CHECKPOINTS_DIR):
        entries = sorted(os.listdir(CHECKPOINTS_DIR))
        audit_report["checkpoints"] = entries
        for entry in entries:
            full_path = os.path.join(CHECKPOINTS_DIR, entry)
            kind = "DIR " if os.path.isdir(full_path) else "FILE"
            print(f"  [{kind}] {entry}")
    else:
        print("  [!] No checkpoints directory found.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(RESULTS_DIR, "dataset_audit_report.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=4, ensure_ascii=False)
    print(f"\n[+] Audit report saved to: {out_file}")


if __name__ == "__main__":
    main()