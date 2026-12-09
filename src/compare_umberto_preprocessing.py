"""Confrontare UmBERTo MTL raw e preprocessed."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
TABLES_DIR = ROOT / "results" / "tables"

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


def load_scores(configs, config_key, task_key):
    config = configs[config_key]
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
    for split_key, split_name in SPLITS:
        configs = sources[split_key]
        for task_key, task_name in TASKS:
            raw_scores = load_scores(
                configs, "umberto-commoncrawl-cased-v1_mtl", task_key
            )
            prep_scores = load_scores(
                configs,
                "umberto-commoncrawl-cased-v1_mtl_preprocessed",
                task_key,
            )
            raw_mean = mean(raw_scores)
            prep_mean = mean(prep_scores)
            rows.append({
                "split": split_name,
                "task": task_name,
                "raw_mean": raw_mean,
                "raw_std": sample_std(raw_scores),
                "prep_mean": prep_mean,
                "prep_std": sample_std(prep_scores),
                "delta_preprocessed_minus_raw": prep_mean - raw_mean,
                "seed_42_raw": raw_scores[0],
                "seed_123_raw": raw_scores[1],
                "seed_999_raw": raw_scores[2],
                "seed_42_preprocessed": prep_scores[0],
                "seed_123_preprocessed": prep_scores[1],
                "seed_999_preprocessed": prep_scores[2],
            })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "umberto_mtl_preprocessing.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "umberto_mtl_preprocessing.md"
    md_lines = [
        "# C7 - UmBERTo MTL: raw vs preprocessing",
        "",
        "| Split | Task | Raw Media ± Std | Preprocessed Media ± Std | "
        "Delta Preprocessed - Raw |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['split']} | {row['task']} "
            f"| {row['raw_mean']:.4f} ± {row['raw_std']:.4f} "
            f"| {row['prep_mean']:.4f} ± {row['prep_std']:.4f} "
            f"| {row['delta_preprocessed_minus_raw']:+.4f} |"
        )
    md_lines.extend([
        "",
        "Nota: il preprocessing applicato normalizza URL, mention, hashtag, ripetizioni "
        "letterali/punteggiatura e spaziatura. Ogni risultato è media su seed 42, 123 e 999.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "umberto_mtl_preprocessing.tex"
    tex_lines = [
        "% C7 - UmBERTo MTL: raw vs preprocessing",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Task} & "
        r"\textbf{Raw (media $\pm$ std)} & "
        r"\textbf{Preprocessed (media $\pm$ std)} & "
        r"\textbf{Delta prep-raw} \\",
        r"\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['split']} & {row['task']} "
            f"& {row['raw_mean']:.4f} $\\pm$ {row['raw_std']:.4f} "
            f"& {row['prep_mean']:.4f} $\\pm$ {row['prep_std']:.4f} "
            f"& {row['delta_preprocessed_minus_raw']:+.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Ablation del preprocessing per UmBERTo Multi-Task su Hate Speech e Stereotype (Macro-F1 media su tre seed).}",
        r"\label{tab:umberto_mtl_preprocessing}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
