"""Apply Holm-Bonferroni correction to the exact McNemar p-values."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from paired_bootstrap import COMPARISONS, MODELS


ALPHA = 0.05
GROUP_COLUMNS = ["split", "task", "comparison"]
SPLITS = {
    "test_tw": "Test Twitter (in-domain)",
    "test_news": "Test News (cross-domain)",
}
TASKS = {
    "hs": ("Task A: Hate Speech", "tab:holm_mcnemar_hs"),
    "stereotype": ("Task B: Stereotype", "tab:holm_mcnemar_stereotype"),
}
EXPECTED_GROUPS = {
    (split, task, f"{MODELS[model_a].label} vs {MODELS[model_b].label}")
    for split in SPLITS
    for task in TASKS
    for model_a, model_b in COMPARISONS
}


def apply_holm_correction(results, alpha=ALPHA):
    """Adjust the primary exact p-values as one family of hypotheses."""
    required = set(GROUP_COLUMNS + ["exact_p_value"])
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"McNemar results missing columns: {sorted(missing)}")
    if results.duplicated(GROUP_COLUMNS).any():
        raise ValueError("McNemar results contain duplicate comparison tests")

    p_values = pd.to_numeric(results["exact_p_value"], errors="raise").to_numpy()
    if not np.isfinite(p_values).all() or ((p_values < 0) | (p_values > 1)).any():
        raise ValueError("Exact McNemar p-values must be finite values between 0 and 1")

    rejected, adjusted_p_values, _, _ = multipletests(
        p_values,
        alpha=alpha,
        method="holm",
    )
    corrected = results.copy()
    corrected["holm_adjusted_p_value"] = adjusted_p_values
    corrected["holm_reject_at_005"] = rejected
    corrected["holm_alpha"] = alpha
    corrected["holm_family_size"] = len(p_values)
    return corrected


def format_latex_results(results):
    tables = []
    for task, (task_label, table_label) in TASKS.items():
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lp{4.9cm}rrrc}",
            r"\toprule",
            r"\textbf{Split} & \textbf{Comparison} & "
            r"\textbf{$b$} & \textbf{$c$} & "
            r"\textbf{Exact $p$} & \textbf{Holm $p$} & "
            r"\textbf{Reject $H_0$?} \\",
            r"\midrule",
        ]
        task_rows = results[results["task"] == task]
        for split_index, (split, split_label) in enumerate(SPLITS.items()):
            split_rows = task_rows[task_rows["split"] == split]
            lines.extend([
                f"\\multicolumn{{7}}{{l}}{{\\textit{{{split_label}}}}} \\\\",
                r"\midrule",
            ])
            for _, row in split_rows.iterrows():
                decision = "Yes" if row["holm_reject_at_005"] else "No"
                lines.append(
                    f" & {row['comparison']} "
                    f"& {int(row['discordant_a_only_correct'])} "
                    f"& {int(row['discordant_b_only_correct'])} "
                    f"& {row['exact_p_value']:.3e} "
                    f"& {row['holm_adjusted_p_value']:.3e} "
                    f"& {decision} \\\\"
                )
            if split_index < len(SPLITS) - 1:
                lines.append(r"\midrule")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{Holm-Bonferroni correction for {task_label}. "
            r"Adjusted p-values use all 24 exact two-sided McNemar tests as one family "
            r"($\alpha=0.05$); $b$ and $c$ are discordant correctness counts.}",
            f"\\label{{{table_label}}}",
            r"\end{table*}",
        ])
        tables.append("\n".join(lines))
    return "% Holm-Bonferroni corrected McNemar results - HaSpeeDe-2\n\n" + "\n\n".join(tables) + "\n"


def write_outputs(input_path, output_dir):
    results = pd.read_csv(input_path)
    actual_groups = set(map(tuple, results[GROUP_COLUMNS].to_numpy()))
    if len(results) != len(EXPECTED_GROUPS) or actual_groups != EXPECTED_GROUPS:
        raise ValueError(
            f"Expected exactly {len(EXPECTED_GROUPS)} unique B4 tests; "
            f"found {len(results)} rows"
        )

    corrected = apply_holm_correction(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "holm_correction_results.csv"
    latex_path = output_dir / "holm_correction_results.tex"
    corrected.to_csv(csv_path, index=False)
    latex_path.write_text(format_latex_results(corrected), encoding="utf-8")
    return csv_path, latex_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/tables/mcnemar_results.csv"),
        help="B4 results with unadjusted exact McNemar p-values.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/tables"),
        help="Directory for the Holm-corrected CSV and LaTeX tables.",
    )
    args = parser.parse_args()

    csv_path, latex_path = write_outputs(args.input, args.output_dir)
    print(f"Holm-corrected results: {csv_path}")
    print(f"LaTeX tables: {latex_path}")


if __name__ == "__main__":
    main()
