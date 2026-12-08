"""Compute multi-seed metrics (Mean, Std ddof=1, Seed 42/123/999, Best Seed)
separately for Task A (Hate Speech) and Task B (Stereotype).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

METRICS_DIR = Path("results/metrics")
TABLES_DIR = Path("results/tables")

CONFIG_NAMES = {
    "umberto-commoncrawl-cased-v1_st": "UmBERTo (Single-Task)",
    "bert-base-italian-xxl-cased_st": "BERT cased (Single-Task)",
    "bert-base-italian-xxl-uncased_st": "BERT uncased (Single-Task)",
    "umberto-commoncrawl-cased-v1_mtl": "UmBERTo (Multi-Task)",
    "bert-base-italian-xxl-cased_mtl": "BERT cased (Multi-Task)",
    "bert-base-italian-xxl-uncased_mtl": "BERT uncased (Multi-Task)",
    "umberto-commoncrawl-cased-v1_mtl_preprocessed": "UmBERTo (Multi-Task + prep)",
}

SEEDS = [42, 123, 999]


def load_summaries():
    val_path = METRICS_DIR / "multiseed_transformers_summary.json"
    heldout_path = METRICS_DIR / "supervised_heldout_multiseed_summary.json"
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open(heldout_path, "r", encoding="utf-8") as f:
        heldout_data = json.load(f)
    return val_data, heldout_data
def extract_task_records(val_data, heldout_data, task_key):
    splits = {
        "Validation": val_data["configurations"],
        "Test Twitter (In-Domain)": heldout_data["splits"]["test_tw"]["configurations"],
        "Test News (Cross-Domain)": heldout_data["splits"]["test_news"]["configurations"],
    }
    records = []
    for split_label, configs in splits.items():
        for cfg_id, display_name in CONFIG_NAMES.items():
            if cfg_id not in configs:
                continue
            cfg = configs[cfg_id]
            runs = cfg.get("runs", {})
            seed_scores = {s: runs.get(f"seed_{s}", {}).get(task_key, {}).get("macro_f1") for s in SEEDS}
            scores_list = [seed_scores[s] for s in SEEDS if seed_scores[s] is not None]
            mean_val = float(np.mean(scores_list)) if scores_list else 0.0
            std_val = float(np.std(scores_list, ddof=1)) if len(scores_list) > 1 else 0.0
            best_seed = max(seed_scores.keys(), key=lambda s: seed_scores[s])
            records.append({
                "split": split_label,
                "config_id": cfg_id,
                "model_config": display_name,
                "seed_42": seed_scores[42],
                "seed_123": seed_scores[123],
                "seed_999": seed_scores[999],
                "mean": mean_val,
                "std": std_val,
                "best_seed": best_seed,
                "best_score": seed_scores[best_seed],
            })
    return pd.DataFrame(records)

def format_markdown_table(df, task_title):
    md = [f"### {task_title}\n"]
    md.append("| Split | Modello / Configurazione | Seed 42 | Seed 123 | Seed 999 | Media ± Std | Best Seed (Score) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for split in df["split"].unique():
        sub = df[df["split"] == split]
        max_mean = sub["mean"].max()
        for _, row in sub.iterrows():
            mean_str = f"{row['mean']:.4f} ± {row['std']:.4f}"
            if row["mean"] == max_mean:
                mean_str = f"**{mean_str}**"
            best_str = f"Seed {row['best_seed']} ({row['best_score']:.4f})"
            md.append(f"| {row['split']} | {row['model_config']} | {row['seed_42']:.4f} | {row['seed_123']:.4f} | {row['seed_999']:.4f} | {mean_str} | {best_str} |")
    return "\n".join(md)


def format_latex_table(df, task_title, label):
    tex = [r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{tabular}{llccccc}", r"\toprule",
           r"\textbf{Split} & \textbf{Configurazione} & \textbf{Seed 42} & \textbf{Seed 123} & \textbf{Seed 999} & \textbf{Media $\pm$ Std} & \textbf{Best Seed (Score)} \\",
           r"\midrule"]
    splits = df["split"].unique()
    for s_idx, split in enumerate(splits):
        sub = df[df["split"] == split]
        max_mean = sub["mean"].max()
        tex.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{split}}}}} \\\\")
        tex.append(r"\midrule")
        for _, row in sub.iterrows():
            mean_str = f"{row['mean']:.4f} $\\pm$ {row['std']:.4f}"
            if row["mean"] == max_mean:
                mean_str = f"\\textbf{{{mean_str}}}"
            best_str = f"Seed {row['best_seed']} ({row['best_score']:.4f})"
            model_escaped = row['model_config'].replace("_", r"\_").replace("&", r"\&")
            tex.append(f" & {model_escaped} & {row['seed_42']:.4f} & {row['seed_123']:.4f} & {row['seed_999']:.4f} & {mean_str} & {best_str} \\\\")
        if s_idx < len(splits) - 1:
            tex.append(r"\midrule")
    tex.extend([r"\bottomrule", r"\end{tabular}", f"\\caption{{Dettaglio multi-seed (Macro-F1) per {task_title}.}}", f"\\label{{{label}}}", r"\end{table*}"])
    return "\n".join(tex)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    val_data, heldout_data = load_summaries()
    df_task_a = extract_task_records(val_data, heldout_data, "hs")
    df_task_b = extract_task_records(val_data, heldout_data, "stereotype")

    md_content = "# Analisi Multi-Seed Transformer - HaSpeeDe-2\n\n"
    md_content += format_markdown_table(df_task_a, "Task A: Hate Speech (Macro-F1)")
    md_content += "\n\n---\n\n"
    md_content += format_markdown_table(df_task_b, "Task B: Stereotipo (Macro-F1)") + "\n"

    md_path = TABLES_DIR / "multiseed_analysis.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    tex_content = "% Analisi Multi-Seed Transformer - HaSpeeDe-2\n\n"
    tex_content += format_latex_table(df_task_a, "Task A: Hate Speech", "tab:multiseed_task_a")
    tex_content += "\n\n"
    tex_content += format_latex_table(df_task_b, "Task B: Stereotipo", "tab:multiseed_task_b") + "\n"

    tex_path = TABLES_DIR / "multiseed_analysis.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    print(f"[+] Output salvati con successo in:\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()

