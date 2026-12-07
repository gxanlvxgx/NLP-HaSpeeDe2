"""Paired bootstrap comparisons for the final HaSpeeDe-2 predictions."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ITERATIONS = 2_000
RANDOM_SEED = 42
SEEDS = (42, 123, 999)
TASKS = ("hs", "stereotype")
SPLITS = ("test_tw", "test_news")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    filename_template: str
    seeds: tuple = ()

    @property
    def is_transformer(self):
        return bool(self.seeds)

    def filename(self, split, task, seed=None):
        return self.filename_template.format(
            split=split,
            task=task,
            seed=seed,
        )


MODELS = {
    "umberto_st": ModelSpec(
        "umberto_st",
        "UmBERTo Single-Task",
        "umberto-commoncrawl-cased-v1_{task}_seed_{seed}_{split}.tsv",
        SEEDS,
    ),
    "umberto_mtl": ModelSpec(
        "umberto_mtl",
        "UmBERTo Multi-Task",
        "multitask_umberto-commoncrawl-cased-v1_seed_{seed}_{split}.tsv",
        SEEDS,
    ),
    "umberto_mtl_preprocessed": ModelSpec(
        "umberto_mtl_preprocessed",
        "UmBERTo Multi-Task preprocessed",
        "multitask_umberto-commoncrawl-cased-v1_preprocessed_seed_{seed}_{split}.tsv",
        SEEDS,
    ),
    "qwen_7b_zero_shot": ModelSpec(
        "qwen_7b_zero_shot",
        "Qwen 7B Zero-shot",
        "llm_zero_shot_qwen2.5_7b_{split}_v3.tsv",
    ),
    "qwen_14b_zero_shot": ModelSpec(
        "qwen_14b_zero_shot",
        "Qwen 14B Zero-shot",
        "llm_zero_shot_qwen2.5_14b-instruct-q4_K_M_{split}_v3.tsv",
    ),
    "minerva_zero_shot": ModelSpec(
        "minerva_zero_shot",
        "Minerva 7B Zero-shot",
        "llm_zero_shot_minerva_7b-q4_K_M-native_{split}_v3.tsv",
    ),
    "minerva_cot": ModelSpec(
        "minerva_cot",
        "Minerva 7B CoT",
        "llm_cot_minerva_7b-q4_K_M-native_{split}_v3.tsv",
    ),
    "svm": ModelSpec(
        "svm",
        "SVM",
        "baseline_svm_{split}.tsv",
    ),
}

COMPARISONS = (
    ("umberto_st", "umberto_mtl"),
    ("umberto_st", "umberto_mtl_preprocessed"),
    ("qwen_7b_zero_shot", "qwen_14b_zero_shot"),
    ("minerva_zero_shot", "minerva_cot"),
    ("umberto_st", "qwen_14b_zero_shot"),
    ("svm", "qwen_14b_zero_shot"),
)

COMPARISON_LABELS = {
    ("umberto_st", "umberto_mtl"): "UmBERTo ST vs MTL",
    ("umberto_st", "umberto_mtl_preprocessed"): "UmBERTo ST vs MTL prep.",
    ("qwen_7b_zero_shot", "qwen_14b_zero_shot"): "Qwen 7B vs 14B (zero-shot)",
    ("minerva_zero_shot", "minerva_cot"): "Minerva zero-shot vs CoT",
    ("umberto_st", "qwen_14b_zero_shot"): "UmBERTo ST vs Qwen 14B",
    ("svm", "qwen_14b_zero_shot"): "SVM vs Qwen 14B",
}


def _binary_values(values, description):
    numeric = pd.to_numeric(pd.Series(values), errors="raise")
    if numeric.isna().any() or not numeric.isin((0, 1)).all():
        raise ValueError(f"{description} must contain only binary 0/1 values")
    return numeric.to_numpy(dtype=np.int8)


def align_prediction_frame(frame, expected_ids, expected_gold, task, source):
    """Validate a prediction TSV and return predictions in reference ID order."""
    required = {"id", task, f"pred_{task}"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError(f"{source} has missing or duplicate IDs")

    indexed = frame.set_index("id")
    if len(indexed.index) != len(expected_ids) or set(indexed.index) != set(expected_ids):
        raise ValueError(f"{source} IDs do not match the reference test split")
    aligned = indexed.loc[expected_ids]
    gold = _binary_values(aligned[task], f"{source} gold {task}")
    if not np.array_equal(gold, expected_gold):
        raise ValueError(f"{source} gold {task} labels do not match by ID")
    return _binary_values(aligned[f"pred_{task}"], f"{source} predictions {task}")


def bootstrap_macro_f1(y_true, predictions_by_seed, sample_indices):
    """Return each replicate's Macro-F1, averaging run scores across seeds."""
    scores = np.empty((len(predictions_by_seed), len(sample_indices)), dtype=np.float64)
    for seed_index, predictions in enumerate(predictions_by_seed):
        for replicate, indices in enumerate(sample_indices):
            scores[seed_index, replicate] = f1_score(
                y_true[indices],
                predictions[indices],
                labels=[0, 1],
                average="macro",
                zero_division=0,
            )
    return scores.mean(axis=0)


def format_latex_summary(summary):
    task_tables = []
    split_labels = {
        "test_tw": "Test Twitter (in-domain)",
        "test_news": "Test News (cross-domain)",
    }
    task_labels = {
        "hs": ("Task A: Hate Speech", "tab:paired_bootstrap_hs"),
        "stereotype": ("Task B: Stereotype", "tab:paired_bootstrap_stereotype"),
    }

    for task, (task_label, table_label) in task_labels.items():
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"\textbf{Split} & \textbf{Comparison} & "
            r"\textbf{$F_{1,A}$} & \textbf{$F_{1,B}$} & "
            r"\textbf{$\Delta_{\mathrm{obs}}$} & "
            r"\textbf{$\overline{\Delta}_{\mathrm{boot}}$} \\",
            r"\midrule",
        ]
        task_rows = summary[summary["task"] == task]
        for split_index, (split, split_label) in enumerate(split_labels.items()):
            split_rows = task_rows[task_rows["split"] == split]
            lines.extend([
                f"\\multicolumn{{6}}{{l}}{{\\textit{{{split_label}}}}} \\\\",
                r"\midrule",
            ])
            for _, row in split_rows.iterrows():
                comparison = COMPARISON_LABELS[(row["model_a"], row["model_b"])]
                lines.append(
                    f" & {comparison} & {row['model_a_macro_f1']:.4f} "
                    f"& {row['model_b_macro_f1']:.4f} "
                    f"& {row['observed_delta_macro_f1']:+.4f} "
                    f"& {row['bootstrap_mean_delta_macro_f1']:+.4f} \\\\"
                )
            if split_index < len(split_labels) - 1:
                lines.append(r"\midrule")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{Paired bootstrap Macro-F1 results for {task_label}. "
            r"Positive differences favor model A.}",
            f"\\label{{{table_label}}}",
            r"\end{table*}",
        ])
        task_tables.append("\n".join(lines))
    return "% Paired bootstrap results - HaSpeeDe-2\n\n" + "\n\n".join(task_tables) + "\n"


def write_latex_summary(summary, output_dir):
    output_path = output_dir / "paired_bootstrap_summary.tex"
    output_path.write_text(format_latex_summary(summary), encoding="utf-8")
    return output_path


def _read_frame(path):
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    return pd.read_csv(path, sep="\t", dtype={"id": "string"})


def _load_model_predictions(predictions_dir, model, split, task, expected_ids, expected_gold):
    seeds = model.seeds or (None,)
    predictions = []
    for seed in seeds:
        path = predictions_dir / model.filename(split, task, seed)
        frame = _read_frame(path)
        predictions.append(
            align_prediction_frame(
                frame,
                expected_ids,
                expected_gold,
                task,
                str(path),
            )
        )
    return predictions


def run_bootstrap(predictions_dir, output_dir, iterations=ITERATIONS, seed=RANDOM_SEED):
    if iterations != ITERATIONS:
        raise ValueError(f"B2 requires exactly {ITERATIONS} bootstrap iterations")
    if seed != RANDOM_SEED:
        raise ValueError(f"B2 requires the fixed random seed {RANDOM_SEED}")

    rng = np.random.default_rng(seed)
    summary_rows = []
    sample_rows = []

    for split in SPLITS:
        for task in TASKS:
            reference_path = predictions_dir / MODELS["svm"].filename(split, task)
            reference = _read_frame(reference_path)
            if reference["id"].isna().any() or reference["id"].duplicated().any():
                raise ValueError(f"{reference_path} has missing or duplicate IDs")
            reference_ids = reference["id"].tolist()
            y_true = _binary_values(reference[task], f"{reference_path} gold {task}")
            _binary_values(reference[f"pred_{task}"], f"{reference_path} predictions {task}")
            sample_indices = rng.integers(
                0,
                len(y_true),
                size=(iterations, len(y_true)),
                dtype=np.int64,
            )

            model_predictions = {}
            model_bootstrap_scores = {}
            for model in MODELS.values():
                model_predictions[model.key] = _load_model_predictions(
                    predictions_dir,
                    model,
                    split,
                    task,
                    reference_ids,
                    y_true,
                )
                model_bootstrap_scores[model.key] = bootstrap_macro_f1(
                    y_true,
                    model_predictions[model.key],
                    sample_indices,
                )

            observed_scores = {
                model.key: float(
                    np.mean([
                        f1_score(
                            y_true,
                            predictions,
                            labels=[0, 1],
                            average="macro",
                            zero_division=0,
                        )
                        for predictions in model_predictions[model.key]
                    ])
                )
                for model in MODELS.values()
            }

            for model_a_key, model_b_key in COMPARISONS:
                model_a = MODELS[model_a_key]
                model_b = MODELS[model_b_key]
                deltas = (
                    model_bootstrap_scores[model_a_key]
                    - model_bootstrap_scores[model_b_key]
                )
                comparison = f"{model_a.label} vs {model_b.label}"
                summary_rows.append({
                    "split": split,
                    "task": task,
                    "comparison": comparison,
                    "model_a": model_a_key,
                    "model_b": model_b_key,
                    "n_samples": len(y_true),
                    "iterations": iterations,
                    "seed": seed,
                    "model_a_macro_f1": observed_scores[model_a_key],
                    "model_b_macro_f1": observed_scores[model_b_key],
                    "observed_delta_macro_f1": (
                        observed_scores[model_a_key] - observed_scores[model_b_key]
                    ),
                    "bootstrap_mean_delta_macro_f1": float(deltas.mean()),
                })
                sample_rows.extend(
                    {
                        "split": split,
                        "task": task,
                        "comparison": comparison,
                        "replicate": replicate,
                        "delta_macro_f1": float(delta),
                    }
                    for replicate, delta in enumerate(deltas)
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "paired_bootstrap_summary.csv"
    samples_path = output_dir / "paired_bootstrap_samples.csv"
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame(sample_rows).to_csv(samples_path, index=False)
    latex_path = write_latex_summary(summary, output_dir)
    return summary_path, samples_path, latex_path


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
        help="Directory for the new bootstrap CSV outputs.",
    )
    args = parser.parse_args()

    summary_path, samples_path, latex_path = run_bootstrap(
        args.predictions_dir,
        args.output_dir,
    )
    print(f"Bootstrap summary: {summary_path}")
    print(f"Bootstrap replicate differences: {samples_path}")
    print(f"LaTeX tables: {latex_path}")


if __name__ == "__main__":
    main()
