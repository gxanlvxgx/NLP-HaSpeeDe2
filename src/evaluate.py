"""
Official Evaluation Utilities for HaSpeeDe-2 Benchmark (EVALITA 2020).
Computes Macro-F1 (primary metric), per-class F1, Precision, Recall, and Confusion Matrices.
"""

from typing import Dict, Any, Sequence
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix, accuracy_score


def compute_official_metrics(y_true: Sequence[int], y_pred: Sequence[int], task_name: str = "Task") -> Dict[str, Any]:
    """
    Computes official Macro-F1 along with secondary classification metrics.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1s, support = precision_recall_fscore_support(y_true, y_pred, average=None, labels=[0, 1])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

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
    print(f"Class 0 (Negative) -> F1: {report['class_0']['f1']:.4f} | P: {report['class_0']['precision']:.4f} | R: {report['class_0']['recall']:.4f} (N={report['class_0']['support']})")
    print(f"Class 1 (Positive) -> F1: {report['class_1']['f1']:.4f} | P: {report['class_1']['precision']:.4f} | R: {report['class_1']['recall']:.4f} (N={report['class_1']['support']})")
    print("-" * 45)
    print("Confusion Matrix [TN, FP / FN, TP]:")
    cm = np.array(report["confusion_matrix"])
    print(f"  [TN={cm[0,0]:<5} FP={cm[0,1]:<5}]")
    print(f"  [FN={cm[1,0]:<5} TP={cm[1,1]:<5}]")
    print(f"{'=' * 45}\n")