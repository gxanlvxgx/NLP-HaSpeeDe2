"""Prepare HaSpeeDe-2 for reproducible, stratified experiments.

Preserve official test sets and remove normalized text overlap from the
original development set before splitting. This does not rule out all
forms of leakage (e.g. near duplicates or pretraining contamination).
"""

import csv
import json
import os
from itertools import combinations
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
DATASET_ID = "evalitahf/hatespeech_detection"
DATASET_REVISION = os.environ.get("HASPEEDE_DATASET_REVISION")
RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results/metrics")
LABELS = ["hs", "stereotype"]


def normalize_text(text):
    """Comparison key only: ignore case and whitespace differences."""
    return " ".join(text.casefold().split())


def standardize(df):
    df = df.copy()
    if "full_text" in df.columns and "text" not in df.columns:
        df = df.rename(columns={"full_text": "text"})
    required = {"id", "text", *LABELS}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")
    if df[["id", "text", *LABELS]].isna().any().any():
        raise ValueError("Missing ID, text or gold label; inspect source dataset.")
    # Do not strip or lowercase the actual text, including official tests.
    df["text"] = df["text"].astype(str)
    for label in LABELS:
        values = pd.to_numeric(df[label], errors="raise")
        if not values.isin([0, 1]).all():
            raise ValueError(f"Non-binary labels in {label}")
        df[label] = values.astype(int)
    if df["id"].duplicated().any():
        raise ValueError("Duplicate IDs within source split; inspect source dataset.")
    return df.reset_index(drop=True)


def summarize(df):
    keys = df["text"].map(normalize_text)
    return {
        "n": len(df),
        "duplicate_exact_rows": int(df["text"].duplicated().sum()),
        "duplicate_normalized_rows": int(keys.duplicated().sum()),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "empty_normalized_texts": int(keys.eq("").sum()),
        "hs_positive_pct": float(df["hs"].mean() * 100),
        "stereotype_positive_pct": float(df["stereotype"].mean() * 100),
        "joint_counts": {
            f"{int(h)}_{int(s)}": int(n)
            for (h, s), n in df.groupby(LABELS).size().items()
        },
    }


def clean_development(dev, test_tw, test_news):
    """Remove conflicts conservatively; keep one row per consistent text."""
    work = dev.assign(_text_key=dev["text"].map(normalize_text))
    test_keys = set(test_tw["text"].map(normalize_text)) | set(
        test_news["text"].map(normalize_text)
    )
    test_ids = set(test_tw["id"].astype(str)) | set(test_news["id"].astype(str))
    removed = []
    counts = {}

    def exclude(mask, reason):
        nonlocal work
        dropped = work.loc[mask].copy()
        dropped["removal_reason"] = reason
        removed.append(dropped)
        counts[reason] = len(dropped)
        work = work.loc[~mask].copy()

    # Detect conflicting annotations on the full original development set.
    label_counts = work.groupby("_text_key")[LABELS].nunique()
    conflicting_keys = set(label_counts.index[label_counts.gt(1).any(axis=1)])
    conflicts = work.loc[work["_text_key"].isin(conflicting_keys)].copy()

    # Removal counts are mutually exclusive, in the following order.
    exclude(work["_text_key"].eq(""), "empty_text")
    exclude(work["_text_key"].isin(test_keys), "official_test_text_overlap")
    exclude(work["id"].astype(str).isin(test_ids), "official_test_id_overlap")
    exclude(work["_text_key"].isin(conflicting_keys), "conflicting_gold_labels")
    exclude(work["_text_key"].duplicated(keep="first"), "consistent_duplicate")

    cleaned = work.drop(columns="_text_key").reset_index(drop=True)
    removed_rows = pd.concat(removed, ignore_index=True)
    if len(dev) != len(cleaned) + len(removed_rows):
        raise RuntimeError("Removal accounting mismatch.")
    return cleaned, removed_rows, conflicts, counts


def audit_splits(splits):
    text_sets = {k: set(v["text"].map(normalize_text)) for k, v in splits.items()}
    id_sets = {k: set(v["id"].astype(str)) for k, v in splits.items()}
    report = {}
    for a, b in combinations(splits, 2):
        text_overlap = len(text_sets[a] & text_sets[b])
        id_overlap = len(id_sets[a] & id_sets[b])
        report[f"{a}__{b}"] = {"normalized_text": text_overlap, "id": id_overlap}
        # Official test-to-test overlap is reported, never modified.
        if {a, b} != {"test_tw", "test_news"} and (text_overlap or id_overlap):
            raise RuntimeError(f"Cross-split overlap detected: {a} / {b}")
    for name in ("train", "val"):
        if len(text_sets[name]) != len(splits[name]):
            raise RuntimeError(f"Internal normalized text duplicates in {name}")
        if len(id_sets[name]) != len(splits[name]):
            raise RuntimeError(f"Internal duplicate IDs in {name}")
    return report


def fetch_and_prepare_haspeede2():
    for folder in (RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading {DATASET_ID} ...")
    kwargs = {"revision": DATASET_REVISION} if DATASET_REVISION else {}
    hf_dataset = load_dataset(DATASET_ID, **kwargs)
    dev = standardize(hf_dataset["dev"].to_pandas())
    test_tw = standardize(hf_dataset["test_tweets"].to_pandas())
    test_news = standardize(hf_dataset["test_news"].to_pandas())
    raw_splits = {"dev": dev, "test_tw": test_tw, "test_news": test_news}
    for name, df in [("train_raw", dev), ("test_tw_raw", test_tw), ("test_news_raw", test_news)]:
        df.to_csv(RAW_DATA_DIR / f"{name}.tsv", sep="\t", index=False, quoting=csv.QUOTE_NONNUMERIC)

    clean, removed, conflicts, counts = clean_development(dev, test_tw, test_news)
    strata = clean["hs"].astype(str) + "_" + clean["stereotype"].astype(str)
    train, val = train_test_split(
        clean, test_size=0.20, random_state=RANDOM_SEED,
        stratify=strata, shuffle=True,
    )
    splits = {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
              "test_tw": test_tw, "test_news": test_news}
    overlaps = audit_splits(splits)
    if len(train) + len(val) != len(clean):
        raise RuntimeError("Split size mismatch.")
    if set(train["id"]) | set(val["id"]) != set(clean["id"]):
        raise RuntimeError("Development IDs lost during split.")

    # All integrity checks passed before exporting new processed splits.
    names = {"train": "train_split.tsv", "val": "val_split.tsv",
             "test_tw": "test_tw.tsv", "test_news": "test_news.tsv"}
    for name, df in splits.items():
        df.to_csv(PROCESSED_DATA_DIR / names[name], sep="\t", index=False,
                  quoting=csv.QUOTE_NONNUMERIC)
    removed.to_csv(RAW_DATA_DIR / "removed_dev_rows.tsv", sep="\t", index=False,
                   quoting=csv.QUOTE_NONNUMERIC)
    conflicts.to_csv(RAW_DATA_DIR / "conflicting_duplicates.tsv", sep="\t", index=False,
                     quoting=csv.QUOTE_NONNUMERIC)

    report = {
        "dataset": DATASET_ID, "requested_revision": DATASET_REVISION,
        "source_fingerprints": {k: getattr(v, "_fingerprint", None) for k, v in hf_dataset.items()},
        "seed": RANDOM_SEED, "validation_fraction": 0.20,
        "normalization": "casefold and collapse whitespace; comparison only",
        "raw_splits": {k: summarize(v) for k, v in raw_splits.items()},
        "conflicting_text_groups": int(conflicts["_text_key"].nunique()),
        "removed_by_reason": counts, "total_removed": len(removed),
        "clean_dev_n": len(clean),
        "splits": {k: summarize(v) for k, v in splits.items()},
        "cross_split_overlaps": overlaps,
        "train_majority_classes": {k: int(train[k].mode().iloc[0]) for k in LABELS},
        "official_tests_preserved": True,
    }
    report_path = RESULTS_DIR / "dataset_preparation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nREMOVED DEVELOPMENT ROWS (mutually exclusive reasons)")
    for reason, count in counts.items():
        print(f"  {reason}: {count}")
    print(f"  TOTAL: {len(removed)} / {len(dev)}")
    print("\nFINAL SPLITS")
    for name, df in splits.items():
        s = report["splits"][name]
        print(f"{name:10} | N={len(df):5} | dup_normalized={s['duplicate_normalized_rows']} "
              f"| hs=1: {s['hs_positive_pct']:.2f}% | st=1: {s['stereotype_positive_pct']:.2f}%")
    print("\nCROSS-SPLIT OVERLAPS")
    for pair, info in overlaps.items():
        print(f"{pair:24} | text={info['normalized_text']} | id={info['id']}")
    print("\n[+] No detected normalized text or ID overlaps involving train/val.")
    print("[+] Official test sets preserved.")
    print(f"[+] Report saved to {report_path}")


if __name__ == "__main__":
    fetch_and_prepare_haspeede2()
