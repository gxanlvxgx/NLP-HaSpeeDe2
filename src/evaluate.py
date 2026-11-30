
"""
Evaluation Utilities for HaSpeeDe-2 Benchmark (EVALITA 2020).

Computes binary Macro-F1 (primary metric), accuracy,
per-class F1, precision, recall, support, and confusion matrices.
"""

from typing import Dict, Any, Sequence

import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    accuracy_score,
)


LABELS = [0, 1]


def compute_official_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    task_name: str = "Task"
) -> Dict[str, Any]:
    """
    Computes Macro-F1 along with secondary classification metrics.

    Validates inputs to ensure consistent binary classification
    evaluation across statistical, Transformer, and LLM models.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Input integrity checks
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "Gold labels and predictions must be one-dimensional."
        )

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError(
            "Gold labels and predictions must not be empty."
        )

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: {len(y_true)} gold labels "
            f"and {len(y_pred)} predictions."
        )

    if not np.isin(y_true, LABELS).all():
        raise ValueError(
            "Gold labels must contain only binary values (0 or 1)."
        )

    if not np.isin(y_pred, LABELS).all():
        raise ValueError(
            "Predictions must contain only binary values (0 or 1)."
        )

    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    # Primary evaluation metric
    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        labels=LABELS,
        zero_division=0
    )

    # Secondary evaluation metrics
    acc = accuracy_score(y_true, y_pred)

    prec, rec, f1s, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average=None,
            labels=LABELS,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    report = {
        "task": task_name,
        "macro_f1": float(macro_f1),
        "accuracy": float(acc),

        "class_0": {
            "precision": float(prec[0]),
            "recall": float(rec[0]),
            "f1": float(f1s[0]),
            "support": int(support[0]),
        },

        "class_1": {
            "precision": float(prec[1]),
            "recall": float(rec[1]),
            "f1": float(f1s[1]),
            "support": int(support[1]),
        },

        "confusion_matrix": cm.tolist(),
    }

    return report


def print_metrics_summary(report: Dict[str, Any]):
    """
    Prints a formatted summary of classification metrics.
    """

    print(f"\n{'=' * 45}")
    print(f"EVALUATION RESULTS: {report['task']}")
    print(f"{'=' * 45}")

    print(f"OFFICIAL MACRO-F1: {report['macro_f1']:.4f}")
    print(f"Accuracy:          {report['accuracy']:.4f}")

    print("-" * 45)

    for label, name in [(0, "Negative"), (1, "Positive")]:

        metrics = report[f"class_{label}"]

        print(
            f"Class {label} ({name}) -> "
            f"F1: {metrics['f1']:.4f} | "
            f"P: {metrics['precision']:.4f} | "
            f"R: {metrics['recall']:.4f} "
            f"(N={metrics['support']})"
        )

    print("-" * 45)
    print("Confusion Matrix [TN, FP / FN, TP]:")

    cm = np.asarray(report["confusion_matrix"])

    print(f"  [TN={cm[0, 0]:<5} FP={cm[0, 1]:<5}]")
    print(f"  [FN={cm[1, 0]:<5} TP={cm[1, 1]:<5}]")

    print(f"{'=' * 45}\n")
