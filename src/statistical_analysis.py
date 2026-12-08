"""Aggregate the completed B1-B5 analyses into one CSV and LaTeX report."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compute_multiseed_metrics import CONFIG_NAMES, extract_task_records
from paired_bootstrap import COMPARISONS, MODELS, SPLITS, TASKS


PAIR_KEYS = ["split", "task", "model_a", "model_b"]
SPLIT_LABELS = {
    "validation": "Validation",
    "test_tw": "Test Twitter (in-domain)",
    "test_news": "Test News (cross-domain)",
}
SPLIT_REVERSE = {
    "Validation": "validation",
    "Test Twitter (In-Domain)": "test_tw",
    "Test News (Cross-Domain)": "test_news",
}
TASK_LABELS = {
    "hs": ("Task A: Hate Speech", "tab:statistical_hs"),
    "stereotype": ("Task B: Stereotype", "tab:statistical_stereotype"),
}
RESULT_COLUMNS = [
    "analysis",
    "split",
    "task",
    "comparison",
    "model",
    "model_a",
    "model_b",
    "seed_42",
    "seed_123",
    "seed_999",
    "macro_f1_mean",
    "macro_f1_std",
    "best_seed",
    "best_score",
    "model_a_macro_f1",
    "model_b_macro_f1",
    "observed_delta_macro_f1",
    "bootstrap_mean_delta_macro_f1",
    "ci95_lower",
    "ci95_upper",
    "bootstrap_seed",
    "seed_reference",
    "n_samples",
    "discordant_a_only_correct",
    "discordant_b_only_correct",
    "n_discordant",
    "correctness_delta_a_minus_b",
    "exact_p_value",
    "edwards_p_value",
    "holm_adjusted_p_value",
    "holm_reject_at_005",
    "holm_alpha",
    "holm_family_size",
]


def _read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required B1 metrics file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_multiseed_rows(metrics_dir):
    validation = _read_json(metrics_dir / "multiseed_transformers_summary.json")
    heldout = _read_json(metrics_dir / "supervised_heldout_multiseed_summary.json")
    rows = []

    for task in TASKS:
        records = extract_task_records(validation, heldout, task)
        for item in records.to_dict(orient="records"):
            if item["split"] not in SPLIT_REVERSE:
                raise ValueError(f"Unexpected B1 split label: {item['split']}")
            row = {column: None for column in RESULT_COLUMNS}
            config_id = item["config_id"]
            row.update({
                "analysis": "B1_multiseed_macro_f1",
                "split": SPLIT_REVERSE[item["split"]],
                "task": task,
                "comparison": item["model_config"],
                "model": config_id,
                "seed_42": item["seed_42"],
                "seed_123": item["seed_123"],
                "seed_999": item["seed_999"],
                "macro_f1_mean": item["mean"],
                "macro_f1_std": item["std"],
                "best_seed": item["best_seed"],
                "best_score": item["best_score"],
            })
            rows.append(row)

    expected_count = len(CONFIG_NAMES) * len(SPLIT_LABELS) * len(TASKS)
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} B1 records, found {len(rows)}")
    return rows


def _validate_pair_groups(frame, name):
    if frame.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{name} contains duplicate comparison rows")
    expected = {
        (split, task, model_a, model_b)
        for split in SPLITS
        for task in TASKS
        for model_a, model_b in COMPARISONS
    }
    actual = set(map(tuple, frame[PAIR_KEYS].to_numpy()))
    if actual != expected:
        raise ValueError(f"{name} does not contain the complete set of 24 B2-B5 comparisons")


def build_pairwise_rows(tables_dir):
    source_files = {
        "bootstrap": "paired_bootstrap_summary.csv",
        "ci": "paired_bootstrap_ci.csv",
        "mcnemar": "mcnemar_results.csv",
        "holm": "holm_correction_results.csv",
    }
    frames = {}
    for name, filename in source_files.items():
        path = tables_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required {name} results not found: {path}")
        frames[name] = pd.read_csv(path)
        _validate_pair_groups(frames[name], name)

    bootstrap_columns = [
        "comparison",
        "model_a_macro_f1",
        "model_b_macro_f1",
        "n_samples",
        "seed",
        "observed_delta_macro_f1",
        "bootstrap_mean_delta_macro_f1",
    ]
    pairwise = frames["bootstrap"][PAIR_KEYS + bootstrap_columns].copy()
    join_specs = {
        "ci": ["comparison", "ci95_lower", "ci95_upper"],
        "mcnemar": [
            "comparison",
            "n_samples",
            "discordant_a_only_correct",
            "discordant_b_only_correct",
            "n_discordant",
            "correctness_delta_a_minus_b",
            "exact_p_value",
            "edwards_p_value",
            "seed_reference",
        ],
        "holm": [
            "comparison",
            "exact_p_value",
            "holm_adjusted_p_value",
            "holm_reject_at_005",
            "holm_alpha",
            "holm_family_size",
        ],
    }
    for name, columns in join_specs.items():
        right = frames[name][PAIR_KEYS + columns].copy()
        right = right.rename(columns={
            column: f"{column}_{name}" for column in columns
        })
        pairwise = pairwise.merge(
            right,
            on=PAIR_KEYS,
            validate="one_to_one",
        )
        if not pairwise["comparison"].equals(pairwise[f"comparison_{name}"]):
            raise ValueError(f"Comparison labels differ between B2 and {name}")

    for name in ("mcnemar", "holm"):
        if not np.allclose(
            pairwise["exact_p_value_mcnemar"],
            pairwise["exact_p_value_holm"],
            rtol=0,
            atol=1e-14,
        ):
            raise ValueError("B4 and B5 exact p-values do not match")
    if not np.array_equal(
        pairwise["n_samples"].astype(int),
        pairwise["n_samples_mcnemar"].astype(int),
    ):
        raise ValueError("B2 and B4 test sample counts do not match")

    rows = []
    for item in pairwise.to_dict(orient="records"):
        row = {column: None for column in RESULT_COLUMNS}
        row.update({
            "analysis": "B2_B5_paired_comparison",
            "split": item["split"],
            "task": item["task"],
            "comparison": item["comparison"],
            "model_a": item["model_a"],
            "model_b": item["model_b"],
            "model_a_macro_f1": item["model_a_macro_f1"],
            "model_b_macro_f1": item["model_b_macro_f1"],
            "observed_delta_macro_f1": item["observed_delta_macro_f1"],
            "bootstrap_mean_delta_macro_f1": item["bootstrap_mean_delta_macro_f1"],
            "ci95_lower": item["ci95_lower_ci"],
            "ci95_upper": item["ci95_upper_ci"],
            "bootstrap_seed": item["seed"],
            "seed_reference": item["seed_reference_mcnemar"],
            "n_samples": item["n_samples"],
            "discordant_a_only_correct": item["discordant_a_only_correct_mcnemar"],
            "discordant_b_only_correct": item["discordant_b_only_correct_mcnemar"],
            "n_discordant": item["n_discordant_mcnemar"],
            "correctness_delta_a_minus_b": item["correctness_delta_a_minus_b_mcnemar"],
            "exact_p_value": item["exact_p_value_mcnemar"],
            "edwards_p_value": item["edwards_p_value_mcnemar"],
            "holm_adjusted_p_value": item["holm_adjusted_p_value_holm"],
            "holm_reject_at_005": item["holm_reject_at_005_holm"],
            "holm_alpha": item["holm_alpha_holm"],
            "holm_family_size": item["holm_family_size_holm"],
        })
        rows.append(row)
    return rows


def _latex_escape(text):
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def _multiseed_table(results, task):
    task_label, table_label = TASK_LABELS[task]
    rows = results[
        (results["analysis"] == "B1_multiseed_macro_f1")
        & (results["task"] == task)
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llcccll}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Configuration} & "
        r"\textbf{Seed 42} & \textbf{Seed 123} & \textbf{Seed 999} & "
        r"\textbf{Mean $\pm$ SD} & \textbf{Best seed} \\",
        r"\midrule",
    ]
    for split_index, (split, split_label) in enumerate(SPLIT_LABELS.items()):
        split_rows = rows[rows["split"] == split]
        lines.extend([
            f"\\multicolumn{{7}}{{l}}{{\\textit{{{split_label}}}}} \\\\",
            r"\midrule",
        ])
        for _, row in split_rows.iterrows():
            mean_std = f"{row['macro_f1_mean']:.4f} $\\pm$ {row['macro_f1_std']:.4f}"
            best_seed = f"{int(row['best_seed'])} ({row['best_score']:.4f})"
            lines.append(
                f" & {_latex_escape(row['comparison'])} "
                f"& {row['seed_42']:.4f} & {row['seed_123']:.4f} "
                f"& {row['seed_999']:.4f} & {mean_std} "
                f"& {best_seed} \\\\"
            )
        if split_index < len(SPLIT_LABELS) - 1:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{Multi-seed Macro-F1 results for {task_label}. "
        r"SD is the sample standard deviation across seeds.}",
        f"\\label{{{table_label}}}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def _macro_f1_ci_table(results, task):
    task_label, table_label = TASK_LABELS[task]
    rows = results[
        (results["analysis"] == "B2_B5_paired_comparison")
        & (results["task"] == task)
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lp{4.5cm}rrrrr}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Comparison} & "
        r"\textbf{$F_{1,A}$} & \textbf{$F_{1,B}$} & "
        r"\textbf{$\Delta_{\mathrm{obs}}$} & \textbf{CI lower} & \textbf{CI upper} \\",
        r"\midrule",
    ]
    for split_index, (split, split_label) in enumerate(
        (("test_tw", SPLIT_LABELS["test_tw"]), ("test_news", SPLIT_LABELS["test_news"]))
    ):
        split_rows = rows[rows["split"] == split]
        lines.extend([
            f"\\multicolumn{{7}}{{l}}{{\\textit{{{split_label}}}}} \\\\",
            r"\midrule",
        ])
        for _, row in split_rows.iterrows():
            lines.append(
                f" & {_latex_escape(row['comparison'])} "
                f"& {row['model_a_macro_f1']:.4f} & {row['model_b_macro_f1']:.4f} "
                f"& {row['observed_delta_macro_f1']:+.4f} "
                f"& {row['ci95_lower']:+.4f} & {row['ci95_upper']:+.4f} \\\\"
            )
        if split_index < 1:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{Paired Macro-F1 comparisons and individual unadjusted 95\\% "
        f"bootstrap intervals for {task_label}; differences are A minus B.}}",
        f"\\label{{{table_label}_ci}}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def _mcnemar_holm_table(results, task):
    task_label, table_label = TASK_LABELS[task]
    rows = results[
        (results["analysis"] == "B2_B5_paired_comparison")
        & (results["task"] == task)
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lp{4.0cm}rrrrrc}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Comparison} & \textbf{$b$} & "
        r"\textbf{$c$} & \textbf{Exact $p$} & \textbf{Edwards $p$} & "
        r"\textbf{Holm $p$} & \textbf{Reject?} \\",
        r"\midrule",
    ]
    for split_index, (split, split_label) in enumerate(
        (("test_tw", SPLIT_LABELS["test_tw"]), ("test_news", SPLIT_LABELS["test_news"]))
    ):
        split_rows = rows[rows["split"] == split]
        lines.extend([
            f"\\multicolumn{{8}}{{l}}{{\\textit{{{split_label}}}}} \\\\",
            r"\midrule",
        ])
        for _, row in split_rows.iterrows():
            decision = "Yes" if row["holm_reject_at_005"] else "No"
            lines.append(
                f" & {_latex_escape(row['comparison'])} "
                f"& {int(row['discordant_a_only_correct'])} "
                f"& {int(row['discordant_b_only_correct'])} "
                f"& {row['exact_p_value']:.3e} "
                f"& {row['edwards_p_value']:.3e} "
                f"& {row['holm_adjusted_p_value']:.3e} "
                f"& {decision} \\\\"
            )
        if split_index < 1:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{McNemar correctness tests and Holm correction for {task_label}. "
        r"Holm was applied to the family of 24 exact p-values ($\alpha=0.05$).}",
        f"\\label{{{table_label}_mcnemar}}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def format_latex_report(results):
    tables = []
    for task in TASKS:
        tables.extend([
            _multiseed_table(results, task),
            _macro_f1_ci_table(results, task),
            _mcnemar_holm_table(results, task),
        ])
    return "% Consolidated statistical results - HaSpeeDe-2\n\n" + "\n\n".join(tables) + "\n"


def build_statistical_results(metrics_dir, tables_dir):
    rows = build_multiseed_rows(metrics_dir)
    rows.extend(build_pairwise_rows(tables_dir))
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()

    results = build_statistical_results(args.metrics_dir, args.tables_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "statistical_results.csv"
    latex_path = args.output_dir / "statistical_results.tex"
    results.to_csv(csv_path, index=False)
    latex_path.write_text(format_latex_report(results), encoding="utf-8")
    print(f"Consolidated statistical CSV: {csv_path} ({len(results)} rows)")
    print(f"LaTeX tables: {latex_path}")


if __name__ == "__main__":
    main()
