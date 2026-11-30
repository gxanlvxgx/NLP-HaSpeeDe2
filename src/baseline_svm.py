"""
Experiment 1: Statistical Baseline for EVALITA 2020 HaSpeeDe-2.
Pipeline: TF-IDF (Word 1-2 & Char 2-5 n-grams) + Linear Support Vector Machine (LinearSVC).
Selects regularisation parameter C by cross-validation on training data, then evaluates
once on the validation split using official Macro-F1.
"""

import os
import json
import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from evaluate import compute_official_metrics, print_metrics_summary

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results/metrics"
PREDICTIONS_DIR = "results/predictions"
CHECKPOINTS_DIR = "checkpoints"


def load_dataset_splits():
    """Loads preprocessed stratified train and validation splits."""
    train_path = os.path.join(PROCESSED_DIR, "train_split.tsv")
    val_path = os.path.join(PROCESSED_DIR, "val_split.tsv")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(
            "Preprocessed splits not found. Please run 'python src/prepare_data.py' first."
        )

    df_train = pd.read_csv(train_path, sep="\t")
    df_val = pd.read_csv(val_path, sep="\t")

    df_train["text"] = df_train["text"].fillna("").astype(str)
    df_val["text"] = df_val["text"].fillna("").astype(str)

    return df_train, df_val


def create_pipeline(c_value: float) -> Pipeline:
    """
    Constructs the feature extraction and classification pipeline.
    Combines word n-grams (1-2) with character n-grams (2-5).
    """
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        analyzer="word",
        min_df=3,
        sublinear_tf=True
    )
    char_vectorizer = TfidfVectorizer(
        ngram_range=(2, 5),
        analyzer="char",
        min_df=5,
        sublinear_tf=True
    )

    feature_union = FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_vectorizer),
            ("char_tfidf", char_vectorizer),
        ]
    )

    classifier = LinearSVC(
        C=c_value,
        class_weight="balanced",
        random_state=42,
        max_iter=5000,
        dual="auto"
    )

    return Pipeline([
        ("features", feature_union),
        ("clf", classifier),
    ])


def tune_and_evaluate_task(task_name: str, target_col: str, df_train: pd.DataFrame, df_val: pd.DataFrame, c_candidates: list):
    """
    Selects C by stratified cross-validation on training data and evaluates the winner on validation.
    """
    print(f"\n=======================================================")
    print(f"  OPTIMIZING & EVALUATING: {task_name.upper()}")
    print(f"=======================================================")

    # Bypassa il bug di pyarrow convertendo a numpy array standard
    X_train = np.array(df_train["text"].astype(str).tolist(), dtype=object)
    y_train = np.array(df_train[target_col].tolist(), dtype=int)
    X_val = np.array(df_val["text"].astype(str).tolist(), dtype=object)
    y_val = np.array(df_val[target_col].tolist(), dtype=int)

    best_c = None
    if not c_candidates:
        raise ValueError("At least one C candidate is required")

    class_counts = np.bincount(np.asarray(y_train, dtype=int))
    n_splits = min(5, int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("At least two training examples per class are required for cross-validation")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    best_cv_macro_f1 = -1.0
    best_cv_std = 0.0

    for c in c_candidates:
        pipeline = create_pipeline(c_value=c)
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
        )
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores, ddof=1)) if len(cv_scores) > 1 else 0.0

        print(f"  -> C={c:<5} | Train CV Macro-F1: {cv_mean:.4f} +/- {cv_std:.4f}")

        if cv_mean > best_cv_macro_f1:
            best_cv_macro_f1 = cv_mean
            best_cv_std = cv_std
            best_c = c

    best_pipeline = create_pipeline(c_value=best_c)
    best_pipeline.fit(X_train, y_train)
    val_preds = best_pipeline.predict(X_val)
    best_metrics = compute_official_metrics(y_val, val_preds, task_name=f"{task_name} (C={best_c})")

    print(
        f"\n[+] Best C selected for {task_name}: {best_c} "
        f"(Train CV Macro-F1: {best_cv_macro_f1:.4f} +/- {best_cv_std:.4f})"
    )
    print_metrics_summary(best_metrics)

    return {
        "best_c": best_c,
        "cv_mean_macro_f1": best_cv_macro_f1,
        "cv_std_macro_f1": best_cv_std,
        "best_metrics": best_metrics,
        "pipeline": best_pipeline,
    }


def main():
    parser = argparse.ArgumentParser(description="TF-IDF + Linear SVM Baseline")
    parser.add_argument("--c_values", nargs="+", type=float, default=[0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
                        help="List of C regularization values to sweep")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_train, df_val = load_dataset_splits()

    print(f"Train samples: {len(df_train)} | Validation samples: {len(df_val)}")

    # 1. Task A: Hate Speech Detection
    res_a = tune_and_evaluate_task(
        task_name="Task A - Hate Speech",
        target_col="hs",
        df_train=df_train,
        df_val=df_val,
        c_candidates=args.c_values
    )

    # 2. Task B: Stereotype Detection
    res_b = tune_and_evaluate_task(
        task_name="Task B - Stereotype",
        target_col="stereotype",
        df_train=df_train,
        df_val=df_val,
        c_candidates=args.c_values
    )

    # Save trained pipelines for held-out evaluation
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    joblib.dump(
        res_a["pipeline"],
        os.path.join(CHECKPOINTS_DIR, "baseline_svm_hs.joblib")
    )

    joblib.dump(
        res_b["pipeline"],
        os.path.join(CHECKPOINTS_DIR, "baseline_svm_stereotype.joblib")
    )

    print("[+] SVM pipelines successfully saved.")

    # Export per-sample predictions TSV with IDs and Gold Labels (crucial for Error Analysis!)
    X_val_safe = np.array(df_val["text"].astype(str).tolist(), dtype=object)
    predictions = df_val[["id", "text", "hs", "stereotype"]].copy()
    predictions["pred_hs"] = res_a["pipeline"].predict(X_val_safe)
    predictions["pred_stereotype"] = res_b["pipeline"].predict(X_val_safe)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    predictions_file = os.path.join(PREDICTIONS_DIR, "baseline_svm_val.tsv")
    predictions.to_csv(predictions_file, sep="\t", index=False)
    print(f"[+] Predictions successfully exported to: {predictions_file}")

    # Save summary results to JSON for benchmarking and report figures
    summary = {
        "model": "TF-IDF (word 1-2 + char 2-5) + LinearSVC",
        "task_a_hs": {
            "best_c": res_a["best_c"],
            "cv_mean_macro_f1": res_a["cv_mean_macro_f1"],
            "cv_std_macro_f1": res_a["cv_std_macro_f1"],
            "metrics": res_a["best_metrics"],
        },
        "task_b_stereotype": {
            "best_c": res_b["best_c"],
            "cv_mean_macro_f1": res_b["cv_mean_macro_f1"],
            "cv_std_macro_f1": res_b["cv_std_macro_f1"],
            "metrics": res_b["best_metrics"],
        }
    }

    out_file = os.path.join(RESULTS_DIR, "baseline_svm_val.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print(f"\n[+] Validation results successfully saved to: {out_file}")


if __name__ == "__main__":
    main()