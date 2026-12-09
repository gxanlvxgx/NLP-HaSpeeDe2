"""Confrontare modelli generalisti e Italian-specialized a parita di classe."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
TABLES_DIR = ROOT / "results" / "tables"

MODE_NAMES = {
    "zero_shot": "Zero-shot",
    "few_shot": "Few-shot",
    "cot": "CoT",
}
SPLIT_NAMES = {
    "val": "Validation",
    "test_tw": "Test Twitter",
    "test_news": "Test News",
}
TASK_NAMES = {
    "hs": "Hate Speech",
    "stereotype": "Stereotype",
}

PAIRS = (
    ("7B", "Qwen 7B", "Minerva 7B"),
    ("14B", "Qwen 14B", "Velvet 14B"),
)


def metric_path(mode, split, model):
    if model == "Qwen 7B":
        return METRICS_DIR / f"llm_{mode}_qwen2.5_7b_{split}_v3.json"
    if model == "Qwen 14B":
        return METRICS_DIR / f"llm_{mode}_qwen2.5_14b-instruct-q4_K_M_{split}_v3.json"
    if model == "Minerva 7B":
        return METRICS_DIR / f"llm_{mode}_minerva_7b-q4_K_M-native_{split}_v3.json"
    return METRICS_DIR / f"llm_{mode}_Almawave_Velvet_14b-q4_K_M_{split}_v3.json"


def load_macro_f1(mode, split, model, task):
    path = metric_path(mode, split, model)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as source:
        report = json.load(source)
    return float(report[task]["macro_f1"])


def main():
    rows = []
    for mode, mode_name in MODE_NAMES.items():
        for split, split_name in SPLIT_NAMES.items():
            for task, task_name in TASK_NAMES.items():
                for size, general, italian in PAIRS:
                    general_score = load_macro_f1(mode, split, general, task)
                    italian_score = load_macro_f1(mode, split, italian, task)
                    rows.append({
                        "size": size,
                        "mode": mode_name,
                        "split": split_name,
                        "task": task_name,
                        "general_model": general,
                        "italian_model": italian,
                        "general_score": general_score,
                        "italian_score": italian_score,
                        "delta_italian_minus_general": italian_score - general_score,
                    })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "language_specialization.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "language_specialization.md"
    md_lines = [
        "# C4 - Language Specialization",
        "",
        "| Dimensione | Strategia | Split | Task | Modello generalista | Modello italiano | "
        "Generale | Italiano | Delta italiano - generale |",
        "| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['size']} | {row['mode']} | {row['split']} | {row['task']} "
            f"| {row['general_model']} | {row['italian_model']} "
            f"| {row['general_score']:.4f} | {row['italian_score']:.4f} "
            f"| {row['delta_italian_minus_general']:+.4f} |"
        )
    md_lines.extend([
        "",
        "Nota: Macro-F1 per Hate Speech e Stereotype. Generalista e italiano "
        "sono confrontati nella stessa dimensione, strategia di prompting e split.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "language_specialization.tex"
    tex_lines = [
        "% C4 - Language Specialization",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llllllrrr}",
        r"\toprule",
        r"\textbf{Dimensione} & \textbf{Strategia} & \textbf{Split} & "
        r"\textbf{Task} & \textbf{Mod. generalista} & \textbf{Mod. italiano} & "
        r"\textbf{Gen.} & \textbf{Italia.} & "
        r"\textbf{$\Delta$ ital.-gen.} \\",
        r"\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['size']} & {row['mode']} & {row['split']} & {row['task']} "
            f"& {row['general_model']} & {row['italian_model']} "
            f"& {row['general_score']:.4f} & {row['italian_score']:.4f} "
            f"& {row['delta_italian_minus_general']:+.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Confronto tra modelli generalisti e italiani per Hate Speech e Stereotype, a parità di dimensione, prompting e split (Macro-F1).}",
        r"\label{tab:language_specialization}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
