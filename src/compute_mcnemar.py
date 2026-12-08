"""Compare paired model correctness with exact McNemar and Edwards tests."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from paired_bootstrap import COMPARISONS, MODELS, align_prediction_frame


TASKS = ("hs", "stereotype")
SPLITS = ("test_tw", "test_news")
SPLIT_LABELS = {
    "test_tw": "Test Twitter (in-domain)",
    "test_news": "Test News (cross-domain)",
}
TASK_LABELS = {
    "hs": ("Task A: Hate Speech", "tab:mcnemar_hs"),
    "stereotype": ("Task B: Stereotype", "tab:mcnemar_stereotype"),
}


def _binary_values(values, description):
    numeric = pd.to_numeric(pd.Series(values), errors="raise")
    if numeric.isna().any() or not numeric.isin((0, 1)).all():
        raise ValueError(f"{description} must contain only binary 0/1 values")
    return numeric.to_numpy(dtype=np.int8)


def mcnemar_test(y_true, predictions_a, predictions_b):
    """Return exact two-sided and Edwards-corrected McNemar statistics."""
    y_true = np.asarray(y_true)
    predictions_a = np.asarray(predictions_a)
    predictions_b = np.asarray(predictions_b)
    if not (len(y_true) == len(predictions_a) == len(predictions_b)):
        raise ValueError("Gold labels and both prediction arrays must have equal lengths")
    if len(y_true) == 0:
        raise ValueError("McNemar test requires at least one sample")

    correct_a = predictions_a == y_true
    correct_b = predictions_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    discordant = b + c

    if discordant == 0:
        exact_p = 1.0
        edwards_statistic = 0.0
        edwards_p = 1.0
    else:
        exact_p = float(binomtest(b, n=discordant, p=0.5, alternative="two-sided").pvalue)
        edwards_statistic = float(max(abs(b - c) - 1, 0) ** 2 / discordant)
        edwards_p = float(chi2.sf(edwards_statistic, df=1))

    return {
        "discordant_a_only_correct": b,
        "discordant_b_only_correct": c,
        "n_discordant": discordant,
        "n_samples": len(y_true),
        "correctness_delta_a_minus_b": float((b - c) / len(y_true)),
        "exact_p_value": exact_p,
        "edwards_statistic": edwards_statistic,
        "edwards_p_value": edwards_p,
    }


def _load_frame(path):
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    return pd.read_csv(path, sep="\t", dtype={"id": "string"})


def _read_model_predictions(predictions_dir, model, split, task, ids, gold):
    seed = 42 if model.seeds else None
    path = predictions_dir / model.filename(split, task, seed)
    frame = _load_frame(path)
    predictions = align_prediction_frame(frame, ids, gold, task, str(path))
    return predictions, str(path)


def run_mcnemar(predictions_dir, output_dir):
    results = []

    for split in SPLITS:
        for task in TASKS:
            reference_path = predictions_dir / MODELS["svm"].filename(split, task)
            reference = _load_frame(reference_path)
            if reference["id"].isna().any() or reference["id"].duplicated().any():
                raise ValueError(f"{reference_path} has missing or duplicate IDs")
            ids = reference["id"].tolist()
            gold = _binary_values(reference[task], f"{reference_path} gold {task}")
            _binary_values(reference[f"pred_{task}"], f"{reference_path} predictions {task}")

            model_predictions = {}
            model_sources = {}
            for model in MODELS.values():
                model_predictions[model.key], model_sources[model.key] = _read_model_predictions(
                    predictions_dir,
                    model,
                    split,
                    task,
                    ids,
                    gold,
                )

            for model_a_key, model_b_key in COMPARISONS:
                model_a = MODELS[model_a_key]
                model_b = MODELS[model_b_key]
                outcome = mcnemar_test(
                    gold,
                    model_predictions[model_a_key],
                    model_predictions[model_b_key],
                )
                results.append({
                    "split": split,
                    "task": task,
                    "comparison": f"{model_a.label} vs {model_b.label}",
                    "model_a": model_a_key,
                    "model_b": model_b_key,
                    "model_a_prediction_file": model_sources[model_a_key],
                    "model_b_prediction_file": model_sources[model_b_key],
                    "seed_reference": 42 if model_a.seeds or model_b.seeds else "",
                    **outcome,
                })

    result_frame = pd.DataFrame(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "mcnemar_results.csv"
    latex_path = output_dir / "mcnemar_results.tex"
    result_frame.to_csv(csv_path, index=False)
    latex_path.write_text(format_latex_results(result_frame), encoding="utf-8")
    return csv_path, latex_path


def format_latex_results(results):
    tables = []
    for task, (task_label, table_label) in TASK_LABELS.items():
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lp{5.4cm}rrrr}",
            r"\toprule",
            r"\textbf{Split} & \textbf{Comparison} & "
            r"\textbf{$b$} & \textbf{$c$} & "
            r"\textbf{Exact $p$} & \textbf{Edwards $p$} \\",
            r"\midrule",
        ]
        task_rows = results[results["task"] == task]
        for split_index, (split, split_label) in enumerate(SPLIT_LABELS.items()):
            split_rows = task_rows[task_rows["split"] == split]
            lines.extend([
                f"\\multicolumn{{6}}{{l}}{{\\textit{{{split_label}}}}} \\\\",
                r"\midrule",
            ])
            for _, row in split_rows.iterrows():
                lines.append(
                    f" & {row['comparison']} "
                    f"& {int(row['discordant_a_only_correct'])} "
                    f"& {int(row['discordant_b_only_correct'])} "
                    f"& {row['exact_p_value']:.3e} "
                    f"& {row['edwards_p_value']:.3e} \\\\"
                )
            if split_index < len(SPLIT_LABELS) - 1:
                lines.append(r"\midrule")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{Exact two-sided McNemar test for {task_label}; "
            r"$b$ counts cases only A classifies correctly and $c$ cases only B. "
            r"Edwards continuity-corrected p-values are shown for comparison. "
            r"Values are unadjusted; Holm correction is a separate step.}",
            f"\\label{{{table_label}}}",
            r"\end{table*}",
        ])
        tables.append("\n".join(lines))
    return "% McNemar paired correctness tests - HaSpeeDe-2\n\n" + "\n\n".join(tables) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("results/predictions"),
        help="Directory containing the final prediction TSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/tables"),
        help="Directory for the McNemar CSV and LaTeX tables.",
    )
    args = parser.parse_args()

    csv_path, latex_path = run_mcnemar(args.predictions_dir, args.output_dir)
    print(f"McNemar results: {csv_path}")
    print(f"LaTeX tables: {latex_path}")


if __name__ == "__main__":
    main()
