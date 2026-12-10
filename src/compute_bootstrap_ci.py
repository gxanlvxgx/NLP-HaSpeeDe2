"""Compute individual percentile confidence intervals from paired bootstrap samples."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ITERATIONS = 2_000
GROUP_COLUMNS = ["split", "task", "comparison"]
SPLIT_LABELS = {
    "test_tw": "Test Twitter",
    "test_news": "Test News",
}
TASK_LABELS = {
    "hs": ("Hate Speech", "tab:paired_bootstrap_ci_hs"),
    "stereotype": ("Stereotype", "tab:paired_bootstrap_ci_stereotype"),
}


def calculate_intervals(samples, bootstrap_summary):
    """Calculate uncorrected 95% percentile intervals for every bootstrap group."""
    required_samples = set(GROUP_COLUMNS + ["replicate", "delta_macro_f1"])
    required_summary = set(GROUP_COLUMNS + ["model_a", "model_b", "observed_delta_macro_f1", "seed"])
    missing_samples = required_samples.difference(samples.columns)
    missing_summary = required_summary.difference(bootstrap_summary.columns)
    if missing_samples:
        raise ValueError(f"Bootstrap samples missing columns: {sorted(missing_samples)}")
    if missing_summary:
        raise ValueError(f"Bootstrap summary missing columns: {sorted(missing_summary)}")
    if bootstrap_summary.duplicated(GROUP_COLUMNS).any():
        raise ValueError("Bootstrap summary contains duplicate comparison groups")

    sample_keys = set(map(tuple, samples[GROUP_COLUMNS].drop_duplicates().to_numpy()))
    summary_keys = set(map(tuple, bootstrap_summary[GROUP_COLUMNS].to_numpy()))
    if sample_keys != summary_keys:
        raise ValueError("Bootstrap sample groups do not match the B2 summary")

    intervals = []
    expected_replicates = set(range(ITERATIONS))
    for key, group in samples.groupby(GROUP_COLUMNS, sort=False):
        if len(group) != ITERATIONS or set(group["replicate"]) != expected_replicates:
            raise ValueError(
                f"Expected exactly {ITERATIONS} unique replicates for group {key}"
            )
        values = pd.to_numeric(group["delta_macro_f1"], errors="raise").to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite bootstrap differences in group {key}")
        lower, upper = np.percentile(values, [2.5, 97.5])
        intervals.append({
            **dict(zip(GROUP_COLUMNS, key)),
            "ci95_lower": float(lower),
            "ci95_upper": float(upper),
        })

    interval_frame = pd.DataFrame(intervals)
    result = bootstrap_summary.merge(
        interval_frame,
        on=GROUP_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    result["iterations"] = ITERATIONS
    result["interval_type"] = "individual_unadjusted_percentile"
    return result[
        GROUP_COLUMNS
        + [
            "model_a",
            "model_b",
            "seed",
            "iterations",
            "observed_delta_macro_f1",
            "ci95_lower",
            "ci95_upper",
            "interval_type",
        ]
    ]


def format_latex_intervals(intervals):
    tables = []
    for task, (task_label, table_label) in TASK_LABELS.items():
        lines = [
            r"\begin{table*}[H]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lp{5.4cm}rrr}",
            r"\toprule",
            r"\textbf{Split} & \textbf{Comparison} & "
            r"\textbf{$\Delta_{\mathrm{obs}}$} & "
            r"\textbf{95\% CI lower} & \textbf{95\% CI upper} \\",
            r"\midrule",
        ]
        task_rows = intervals[intervals["task"] == task]
        for split_index, (split, split_label) in enumerate(SPLIT_LABELS.items()):
            split_rows = task_rows[task_rows["split"] == split]
            lines.extend([
                f"\\multicolumn{{5}}{{l}}{{\\textit{{{split_label}}}}} \\\\",
                r"\midrule",
            ])
            for _, row in split_rows.iterrows():
                lines.append(
                    f" & {row['comparison']} "
                    f"& {row['observed_delta_macro_f1']:+.4f} "
                    f"& {row['ci95_lower']:+.4f} "
                    f"& {row['ci95_upper']:+.4f} \\\\"
                )
            if split_index < len(SPLIT_LABELS) - 1:
                lines.append(r"\midrule")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{Individual unadjusted 95\\% percentile bootstrap "
            f"confidence intervals for {task_label} from {ITERATIONS:,} paired resamples.}}",
            f"\\label{{{table_label}}}",
            r"\end{table*}",
        ])
        tables.append("\n".join(lines))
    return "% Paired bootstrap confidence intervals - HaSpeeDe-2\n\n" + "\n\n".join(tables) + "\n"


def write_outputs(samples_path, summary_path, output_dir):
    samples = pd.read_csv(samples_path)
    bootstrap_summary = pd.read_csv(summary_path)
    intervals = calculate_intervals(samples, bootstrap_summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "paired_bootstrap_ci.csv"
    latex_path = output_dir / "paired_bootstrap_ci.tex"
    intervals.to_csv(csv_path, index=False)
    latex_path.write_text(format_latex_intervals(intervals), encoding="utf-8")
    return csv_path, latex_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path("results/tables/paired_bootstrap_samples.csv"),
        help="B2 file containing all paired bootstrap differences.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/tables/paired_bootstrap_summary.csv"),
        help="B2 summary used to retain observed differences and labels.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/tables"),
        help="Directory for the new CI tables.",
    )
    args = parser.parse_args()

    csv_path, latex_path = write_outputs(args.samples, args.summary, args.output_dir)
    print(f"Bootstrap confidence intervals: {csv_path}")
    print(f"LaTeX tables: {latex_path}")


if __name__ == "__main__":
    main()
