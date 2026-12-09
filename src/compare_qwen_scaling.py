"""Confrontare Qwen 7B e 14B a parita di prompting."""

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


def metric_path(mode, model, split):
    if model == "7b":
        return METRICS_DIR / f"llm_{mode}_qwen2.5_7b_{split}_v3.json"
    return METRICS_DIR / f"llm_{mode}_qwen2.5_14b-instruct-q4_K_M_{split}_v3.json"


def load_macro_f1(mode, model, split, task):
    path = metric_path(mode, model, split)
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
                qwen_7b = load_macro_f1(mode, "7b", split, task)
                qwen_14b = load_macro_f1(mode, "14b", split, task)
                rows.append({
                    "mode": mode_name,
                    "split": split_name,
                    "task": task_name,
                    "qwen_7b": qwen_7b,
                    "qwen_14b": qwen_14b,
                    "delta_14_minus_7": qwen_14b - qwen_7b,
                })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "qwen_scaling.csv"
    fieldnames = [
        "mode", "split", "task", "qwen_7b", "qwen_14b",
        "delta_14_minus_7",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "qwen_scaling.md"
    md_lines = [
        "# C3 - Scaling Qwen 7B vs 14B",
        "",
        "| Strategia | Split | Task | Qwen 7B | Qwen 14B | Delta 14B - 7B |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['mode']} | {row['split']} | {row['task']} "
            f"| {row['qwen_7b']:.4f} | {row['qwen_14b']:.4f} "
            f"| {row['delta_14_minus_7']:+.4f} |"
        )
    md_lines.extend([
        "",
        "Nota: le colonne riportano Macro-F1. Il confronto mantiene uguale la strategia "
        "di prompting e usa la configurazione locale disponibile per ciascun modello.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "qwen_scaling.tex"
    tex_lines = [
        "% C3 - Scaling Qwen 7B vs 14B",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"\textbf{Strategia} & \textbf{Split} & \textbf{Task} & "
        r"\textbf{Qwen 7B} & \textbf{Qwen 14B} & \textbf{Delta 14B - 7B} \\",
        r"\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['mode']} & {row['split']} & {row['task']} "
            f"& {row['qwen_7b']:.4f} & {row['qwen_14b']:.4f} "
            f"& {row['delta_14_minus_7']:+.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Confronto Qwen 7B vs 14B per Hate Speech e Stereotype a parità di strategia di prompting (Macro-F1).}",
        r"\label{tab:qwen_scaling}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
