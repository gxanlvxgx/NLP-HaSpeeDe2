"""Generare una heatmap Macro-F1 per i modelli sui quattro test ufficiali."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

SPLIT_TASK_COLUMNS = (
    ("Test Twitter", "Hate Speech"),
    ("Test Twitter", "Stereotype"),
    ("Test News", "Hate Speech"),
    ("Test News", "Stereotype"),
)


def load_json(path):
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def mean(values):
    return sum(values) / len(values)


def main():
    heldout = load_json(METRICS_DIR / "supervised_heldout_multiseed_summary.json")
    transformer_configs = {
        "UmBERTo ST": "umberto-commoncrawl-cased-v1_st",
        "UmBERTo MTL": "umberto-commoncrawl-cased-v1_mtl",
        "UmBERTo MTL prep": "umberto-commoncrawl-cased-v1_mtl_preprocessed",
        "BERT cased ST": "bert-base-italian-xxl-cased_st",
        "BERT cased MTL": "bert-base-italian-xxl-cased_mtl",
        "BERT uncased ST": "bert-base-italian-xxl-uncased_st",
        "BERT uncased MTL": "bert-base-italian-xxl-uncased_mtl",
    }
    llm_models = {
        "Qwen 7B": "qwen2.5_7b",
        "Qwen 14B": "qwen2.5_14b-instruct-q4_K_M",
        "Minerva 7B": "minerva_7b-q4_K_M-native",
        "Velvet 14B": "Almawave_Velvet_14b-q4_K_M",
    }
    llm_modes = (
        ("Zero-shot", "zero_shot"),
        ("Few-shot", "few_shot"),
        ("CoT", "cot"),
    )

    matrix = {}

    svm = heldout["splits"]
    matrix["SVM"] = {
        ("Test Twitter", "Hate Speech"): float(svm["test_tw"]["svm"]["hs"]["macro_f1"]),
        ("Test Twitter", "Stereotype"): float(svm["test_tw"]["svm"]["stereotype"]["macro_f1"]),
        ("Test News", "Hate Speech"): float(svm["test_news"]["svm"]["hs"]["macro_f1"]),
        ("Test News", "Stereotype"): float(svm["test_news"]["svm"]["stereotype"]["macro_f1"]),
    }

    task_keys = {
        "Hate Speech": "hs",
        "Stereotype": "stereotype",
    }
    split_keys = {
        "Test Twitter": "test_tw",
        "Test News": "test_news",
    }
    for display_name, config_key in transformer_configs.items():
        values = {}
        for split_name, split_key in split_keys.items():
            config = heldout["splits"][split_key]["configurations"][config_key]
            for task_name, task_key in task_keys.items():
                seed_scores = [
                    float(config["runs"][f"seed_{seed}"][task_key]["macro_f1"])
                    for seed in (42, 123, 999)
                ]
                values[(split_name, task_name)] = mean(seed_scores)
        matrix[display_name] = values

    for model_name, slug in llm_models.items():
        for mode_name, mode_key in llm_modes:
            values = {}
            for split_name, split_key in split_keys.items():
                report_path = METRICS_DIR / f"llm_{mode_key}_{slug}_{split_key}_v3.json"
                report = load_json(report_path)
                values[("Test Twitter" if split_key == "test_tw" else "Test News", "Hate Speech")] = float(report["hs"]["macro_f1"])
                values[("Test Twitter" if split_key == "test_tw" else "Test News", "Stereotype")] = float(report["stereotype"]["macro_f1"])
            matrix[f"{model_name} {mode_name}"] = values

    columns = [
        "Test Twitter - Hate Speech",
        "Test Twitter - Stereotype",
        "Test News - Hate Speech",
        "Test News - Stereotype",
    ]
    column_keys = SPLIT_TASK_COLUMNS
    frame = pd.DataFrame(
        {
            column: [matrix[model][key] for model in matrix]
            for column, key in zip(columns, column_keys)
        },
        index=list(matrix.keys()),
    )
    frame.index.name = "Model"

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "macro_f1_heatmap.csv"
    frame.to_csv(csv_path)

    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(11, 12))
    sns.heatmap(
        frame,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0.30,
        vmax=0.85,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Macro-F1"},
        ax=ax,
    )
    ax.set_title("Macro-F1 sui quattro test ufficiali")
    ax.set_xlabel("Split e task")
    ax.set_ylabel("Modello")
    plt.tight_layout()

    png_path = FIGURES_DIR / "macro_f1_heatmap.png"
    pdf_path = FIGURES_DIR / "macro_f1_heatmap.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[+] Creati:\n - {csv_path}\n - {png_path}\n - {pdf_path}")


if __name__ == "__main__":
    main()
