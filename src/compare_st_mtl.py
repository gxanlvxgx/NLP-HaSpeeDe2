"""Confrontare Single-Task e Multi-Task sui Transformer."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
TABLES_DIR = ROOT / "results" / "tables"

MODELS = (
    ("UmBERTo", "umberto-commoncrawl-cased-v1"),
    ("BERT cased", "bert-base-italian-xxl-cased"),
    ("BERT uncased", "bert-base-italian-xxl-uncased"),
)
SPLITS = (
    ("validation", "Validation"),
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)
TASKS = (
    ("hs", "Hate Speech"),
    ("stereotype", "Stereotype"),
)
SEEDS = (42, 123, 999)


def mean(values):
    return sum(values) / len(values)


def sample_std(values):
    avg = mean(values)
    return (sum((value - avg) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def load_scores(config_source, config_key, task_key):
    config = config_source[config_key]
    return [
        float(config["runs"][f"seed_{seed}"][task_key]["macro_f1"])
        for seed in SEEDS
    ]


def main():
    val_path = METRICS_DIR / "multiseed_transformers_summary.json"
    heldout_path = METRICS_DIR / "supervised_heldout_multiseed_summary.json"
    with val_path.open("r", encoding="utf-8") as source:
        val_data = json.load(source)
    with heldout_path.open("r", encoding="utf-8") as source:
        heldout_data = json.load(source)

    sources = {
        "validation": val_data["configurations"],
        "test_tw": heldout_data["splits"]["test_tw"]["configurations"],
        "test_news": heldout_data["splits"]["test_news"]["configurations"],
    }

    rows = []
    for model_name, model_key in MODELS:
        for split_key, split_name in SPLITS:
            configs = sources[split_key]
            for task_key, task_name in TASKS:
                st_scores = load_scores(configs, f"{model_key}_st", task_key)
                mtl_scores = load_scores(configs, f"{model_key}_mtl", task_key)
                st_mean = mean(st_scores)
                mtl_mean = mean(mtl_scores)
                rows.append({
                    "model": model_name,
                    "split": split_name,
                    "task": task_name,
                    "st_mean": st_mean,
                    "st_std": sample_std(st_scores),
                    "mtl_mean": mtl_mean,
                    "mtl_std": sample_std(mtl_scores),
                    "delta_mtl_minus_st": mtl_mean - st_mean,
                    "seed_42_st": st_scores[0],
                    "seed_123_st": st_scores[1],
                    "seed_999_st": st_scores[2],
                    "seed_42_mtl": mtl_scores[0],
                    "seed_123_mtl": mtl_scores[1],
                    "seed_999_mtl": mtl_scores[2],
                })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "st_vs_mtl.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "st_vs_mtl.md"
    md_lines = [
        "# C6 - Single-Task vs Multi-Task Learning",
        "",
        "| Modello | Split | Task | ST Media ± Std | MTL Media ± Std | Delta MTL - ST |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['model']} | {row['split']} | {row['task']} "
            f"| {row['st_mean']:.4f} ± {row['st_std']:.4f} "
            f"| {row['mtl_mean']:.4f} ± {row['mtl_std']:.4f} "
            f"| {row['delta_mtl_minus_st']:+.4f} |"
        )
    md_lines.extend([
        "",
        "Nota: ogni valore è la media su seed 42, 123 e 999; Std usa ddof=1.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "st_vs_mtl.tex"
    tex_lines = [
        "% C6 - Single-Task vs Multi-Task Learning",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"\textbf{Modello} & \textbf{Split} & \textbf{Task} & "
        r"\textbf{ST med. $\pm$ Std} & \textbf{MTL med. $\pm$ Std} & "
        r"\textbf{$\Delta$ MTL-ST} \\",
        r"\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['model']} & {row['split']} & {row['task']} "
            f"& {row['st_mean']:.4f} $\\pm$ {row['st_std']:.4f} "
            f"& {row['mtl_mean']:.4f} $\\pm$ {row['mtl_std']:.4f} "
            f"& {row['delta_mtl_minus_st']:+.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Confronto Single-Task e Multi-Task per Hate Speech e Stereotype sui Transformer (Macro-F1 media su tre seed).}",
        r"\label{tab:st_vs_mtl}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
