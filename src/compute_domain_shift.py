"""Calcolare il domain shift News - Twitter per Transformer e LLM."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
TABLES_DIR = ROOT / "results" / "tables"

TRANSFORMER_CONFIGS = (
    ("UmBERTo ST", "umberto-commoncrawl-cased-v1_st"),
    ("UmBERTo MTL", "umberto-commoncrawl-cased-v1_mtl"),
    ("UmBERTo MTL prep", "umberto-commoncrawl-cased-v1_mtl_preprocessed"),
    ("BERT cased ST", "bert-base-italian-xxl-cased_st"),
    ("BERT cased MTL", "bert-base-italian-xxl-cased_mtl"),
    ("BERT uncased ST", "bert-base-italian-xxl-uncased_st"),
    ("BERT uncased MTL", "bert-base-italian-xxl-uncased_mtl"),
)
LLM_MODELS = (
    ("Qwen 7B", "qwen2.5_7b"),
    ("Qwen 14B", "qwen2.5_14b-instruct-q4_K_M"),
    ("Minerva 7B", "minerva_7b-q4_K_M-native"),
    ("Velvet 14B", "Almawave_Velvet_14b-q4_K_M"),
)
MODES = (
    ("zero_shot", "Zero-shot"),
    ("few_shot", "Few-shot"),
    ("cot", "CoT"),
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


def transformer_scores(config_source, config_key, task_key):
    config = config_source[config_key]
    return [
        float(config["runs"][f"seed_{seed}"][task_key]["macro_f1"])
        for seed in SEEDS
    ]


def llm_score(mode, model_slug, split, task):
    path = METRICS_DIR / f"llm_{mode}_{model_slug}_{split}_v3.json"
    with path.open("r", encoding="utf-8") as source:
        report = json.load(source)
    return float(report[task]["macro_f1"])


def main():
    heldout_path = METRICS_DIR / "supervised_heldout_multiseed_summary.json"
    with heldout_path.open("r", encoding="utf-8") as source:
        heldout = json.load(source)

    tw_configs = heldout["splits"]["test_tw"]["configurations"]
    news_configs = heldout["splits"]["test_news"]["configurations"]
    rows = []

    for model_name, config_key in TRANSFORMER_CONFIGS:
        for task_key, task_name in TASKS:
            tw_scores = transformer_scores(tw_configs, config_key, task_key)
            news_scores = transformer_scores(news_configs, config_key, task_key)
            tw_mean = mean(tw_scores)
            news_mean = mean(news_scores)
            rows.append({
                "family": "Transformer",
                "model": model_name,
                "mode": "-",
                "task": task_name,
                "twitter_mean": tw_mean,
                "news_mean": news_mean,
                "domain_shift_news_minus_twitter": news_mean - tw_mean,
                "seed_std_twitter": sample_std(tw_scores),
                "seed_std_news": sample_std(news_scores),
            })

    for model_name, model_slug in LLM_MODELS:
        for mode_key, mode_name in MODES:
            for task_key, task_name in TASKS:
                tw_score = llm_score(mode_key, model_slug, "test_tw", task_key)
                news_score = llm_score(mode_key, model_slug, "test_news", task_key)
                rows.append({
                    "family": "LLM",
                    "model": model_name,
                    "mode": mode_name,
                    "task": task_name,
                    "twitter_mean": tw_score,
                    "news_mean": news_score,
                    "domain_shift_news_minus_twitter": news_score - tw_score,
                    "seed_std_twitter": None,
                    "seed_std_news": None,
                })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "domain_shift.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "domain_shift.md"
    md_lines = [
        "# C8 - Domain Shift: News - Twitter",
        "",
        "| Famiglia | Modello | Strategia | Task | Twitter | News | Delta News - Twitter |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in rows:
        mode = row["mode"]
        md_lines.append(
            f"| {row['family']} | {row['model']} | {mode} | {row['task']} "
            f"| {row['twitter_mean']:.4f} | {row['news_mean']:.4f} "
            f"| {row['domain_shift_news_minus_twitter']:+.4f} |"
        )
    md_lines.extend([
        "",
        "Nota: il domain shift è definito come Macro-F1 News meno Macro-F1 Twitter.",
        "Per i Transformer i valori sono medie su seed 42, 123 e 999.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "domain_shift.tex"
    tex_lines = [
        "% C8 - Domain Shift: News - Twitter",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{llllrrr}",
        r"\toprule",
        r"\textbf{Famiglia} & \textbf{Modello} & \textbf{Strategia} & \textbf{Task} & "
        r"\textbf{Twitter} & \textbf{News} & \textbf{Delta News - Twitter} \\",
        r"\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['family']} & {row['model']} & {row['mode']} & {row['task']} "
            f"& {row['twitter_mean']:.4f} & {row['news_mean']:.4f} "
            f"& {row['domain_shift_news_minus_twitter']:+.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Domain shift News--Twitter per Hate Speech e Stereotype, per Transformer e LLM (Macro-F1).}",
        r"\label{tab:domain_shift}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
