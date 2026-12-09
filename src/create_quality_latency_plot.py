"""Generare scatter plot Macro-F1 vs latenza per i modelli LLM."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

MODE_MARKERS = {
    "Zero-shot": "o",
    "Few-shot": "s",
    "CoT": "^",
}
MODEL_COLORS = {
    "Qwen 7B": "#1f77b4",
    "Qwen 14B": "#ff7f0e",
    "Minerva 7B": "#2ca02c",
    "Velvet 14B": "#d62728",
}
SPLIT_MARKERS = {
    "Validation": "o",
    "Test Twitter": "s",
    "Test News": "^",
}


def load_quality(mode, model, split, task):
    path = TABLES_DIR / "llm_prompting_comparison.csv"
    frame = pd.read_csv(path)
    matches = frame[
        (frame["model"] == model)
        & (frame["split"] == split)
        & (frame["task"] == task)
    ]
    if matches.empty:
        raise ValueError(f"Missing quality row: {model} {mode} {split} {task}")
    row = matches.iloc[0]
    column = {
        "Zero-shot": "zero_shot",
        "Few-shot": "few_shot",
        "CoT": "cot",
    }[mode]
    return float(row[column])


def main():
    efficiency = pd.read_csv(TABLES_DIR / "llm_efficiency.csv")
    rows = []
    for _, row in efficiency.iterrows():
        for task in ("Hate Speech", "Stereotype"):
            score = load_quality(
                row["mode"],
                row["model"],
                row["split"],
                task,
            )
            rows.append({
                "model": row["model"],
                "mode": row["mode"],
                "split": row["split"],
                "task": task,
                "macro_f1": score,
                "latency": float(row["latency_sec_per_sample"]),
                "valid_rate": float(row["valid_rate"]),
                "fallback_rate": float(row["fallback_rate"]),
            })
    plot_frame = pd.DataFrame(rows)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "quality_latency.csv"
    plot_frame.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, task in zip(axes, ("Hate Speech", "Stereotype")):
        task_frame = plot_frame[plot_frame["task"] == task]
        for model_name in plot_frame["model"].unique():
            model_frame = task_frame[task_frame["model"] == model_name]
            ax.scatter(
                model_frame["latency"],
                model_frame["macro_f1"],
                color=MODEL_COLORS[model_name],
                s=55,
                alpha=0.8,
                label=model_name,
            )

            for _, row in model_frame.iterrows():
                ax.scatter(
                    row["latency"],
                    row["macro_f1"],
                    marker=MODE_MARKERS[row["mode"]],
                    facecolors="none",
                    edgecolors=MODEL_COLORS[row["model"]],
                    s=110,
                    linewidths=1.2,
                )

        ax.set_xscale("log")
        ax.set_xlabel("Latenza media (s/campione, log)")
        ax.set_ylabel("Macro-F1")
        ax.set_title(task)
        ax.grid(alpha=0.25)

    handles = []
    labels = []
    for model_name, color in MODEL_COLORS.items():
        handle = plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=color,
            markeredgecolor=color,
            label=model_name,
        )
        handles.append(handle)
        labels.append(model_name)
    for mode_name, marker in MODE_MARKERS.items():
        handle = plt.Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="",
            markerfacecolor="white",
            markeredgecolor="#333333",
            label=mode_name,
        )
        handles.append(handle)
        labels.append(mode_name)

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=7,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.suptitle("Qualità Macro-F1 vs latenza LLM")
    plt.tight_layout(rect=(0, 0.06, 1, 1))

    png_path = FIGURES_DIR / "quality_vs_latency.png"
    pdf_path = FIGURES_DIR / "quality_vs_latency.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    tex_path = TABLES_DIR / "quality_latency.tex"
    tex_lines = [
        "% Scatter plot qualità vs latenza",
        r"\begin{figure*}[t]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{results/figures/quality_vs_latency.pdf}",
        r"\caption{Macro-F1 e latenza media degli LLM per Hate Speech e Stereotype, modello, strategia e split.}",
        r"\label{fig:quality_latency}",
        r"\end{figure*}",
        "",
    ]
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {png_path}\n - {pdf_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
