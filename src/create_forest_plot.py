"""Generare forest plot degli intervalli bootstrap al 95%."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

SPLIT_ORDER = (
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)
TASK_ORDER = (
    ("hs", "Hate Speech"),
    ("stereotype", "Stereotype"),
)


def main():
    ci_path = TABLES_DIR / "paired_bootstrap_ci.csv"
    data = pd.read_csv(ci_path)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 12),
        sharex=True,
        squeeze=False,
    )
    for split_index, (split_key, split_name) in enumerate(SPLIT_ORDER):
        for task_index, (task_key, task_name) in enumerate(TASK_ORDER):
            ax = axes[task_index, split_index]
            subset = data[
                (data["split"] == split_key)
                & (data["task"] == task_key)
            ].copy()
            subset = subset.iloc[::-1].reset_index(drop=True)

            y = list(range(len(subset)))
            ax.axvline(0.0, color="#7f7f7f", linewidth=1.0, linestyle="--")
            ax.errorbar(
                subset["observed_delta_macro_f1"],
                y,
                xerr=[
                    subset["observed_delta_macro_f1"] - subset["ci95_lower"],
                    subset["ci95_upper"] - subset["observed_delta_macro_f1"],
                ],
                fmt="o",
                markersize=4,
                color="#1f77b4",
                ecolor="#1f77b4",
                elinewidth=1.3,
                capsize=3,
                zorder=3,
            )

            ax.set_yticks(y)
            ax.set_yticklabels(subset["comparison"])
            ax.set_title(f"{split_name} - {task_name}")
            ax.set_xlabel("Delta Macro-F1 (A - B)")
            ax.grid(axis="x", alpha=0.25)
            ax.set_axisbelow(True)

    fig.suptitle("Forest plot bootstrap: intervalli individuali al 95%", y=0.995)
    plt.tight_layout()

    png_path = FIGURES_DIR / "bootstrap_forest_plot.png"
    pdf_path = FIGURES_DIR / "bootstrap_forest_plot.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    csv_path = TABLES_DIR / "bootstrap_forest_plot.csv"
    export_data = data[
        [
            "split",
            "task",
            "comparison",
            "model_a",
            "model_b",
            "observed_delta_macro_f1",
            "ci95_lower",
            "ci95_upper",
        ]
    ].copy()
    export_data["split"] = export_data["split"].map({
        "test_tw": "Test Twitter",
        "test_news": "Test News",
    })
    export_data["task"] = export_data["task"].map({
        "hs": "Hate Speech",
        "stereotype": "Stereotype",
    })
    export_data.to_csv(csv_path, index=False)

    tex_path = TABLES_DIR / "bootstrap_forest_plot.tex"
    tex_lines = [
        "% Forest plot bootstrap - intervalli individuali al 95%",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Task} & \textbf{Confronto} & "
        r"\textbf{Delta (A-B)} & \textbf{CI 95\% lower} & "
        r"\textbf{CI 95\% upper} \\",
        r"\midrule",
    ]
    for _, row in data.iterrows():
        tex_lines.append(
            f"{'Test Twitter' if row['split'] == 'test_tw' else 'Test News'} "
            f"& {'Hate Speech' if row['task'] == 'hs' else 'Stereotype'} "
            f"& {row['comparison']} "
            f"& {row['observed_delta_macro_f1']:+.4f} "
            f"& {row['ci95_lower']:+.4f} "
            f"& {row['ci95_upper']:+.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Intervalli bootstrap individuali al 95\% per Hate Speech e Stereotype; linea di riferimento allo zero.}",
        r"\label{tab:bootstrap_forest_plot}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {png_path}\n - {pdf_path}\n - {csv_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
