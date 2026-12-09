"""Confrontare Zero-shot, Few-shot e CoT per ciascun modello LLM."""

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
MODELS = (
    ("qwen7", "Qwen 7B", "llm_{mode}_qwen2.5_7b_{split}_v3.json"),
    ("qwen14", "Qwen 14B", "llm_{mode}_qwen2.5_14b-instruct-q4_K_M_{split}_v3.json"),
    ("minerva7", "Minerva 7B", "llm_{mode}_minerva_7b-q4_K_M-native_{split}_v3.json"),
    ("velvet14", "Velvet 14B", "llm_{mode}_Almawave_Velvet_14b-q4_K_M_{split}_v3.json"),
)


def load_macro_f1(model_pattern, mode, split, task):
    path = METRICS_DIR / model_pattern.format(mode=mode, split=split)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as source:
        report = json.load(source)
    return float(report[task]["macro_f1"])


def main():
    rows = []
    for model_key, model_name, pattern in MODELS:
        for split, split_name in SPLIT_NAMES.items():
            for task, task_name in TASK_NAMES.items():
                scores = {
                    mode: load_macro_f1(pattern, mode, split, task)
                    for mode in MODE_NAMES
                }
                rows.append({
                    "model_key": model_key,
                    "model": model_name,
                    "split": split_name,
                    "task": task_name,
                    "zero_shot": scores["zero_shot"],
                    "few_shot": scores["few_shot"],
                    "cot": scores["cot"],
                    "delta_few_minus_zero": scores["few_shot"] - scores["zero_shot"],
                    "delta_cot_minus_zero": scores["cot"] - scores["zero_shot"],
                    "delta_cot_minus_few": scores["cot"] - scores["few_shot"],
                })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "llm_prompting_comparison.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "llm_prompting_comparison.md"
    md_lines = [
        "# C5 - Zero-shot vs Few-shot vs CoT",
        "",
        "| Modello | Split | Task | Zero-shot | Few-shot | CoT | "
        "Few-shot - ZS | CoT - ZS | CoT - Few-shot |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['model']} | {row['split']} | {row['task']} "
            f"| {row['zero_shot']:.4f} | {row['few_shot']:.4f} | {row['cot']:.4f} "
            f"| {row['delta_few_minus_zero']:+.4f} "
            f"| {row['delta_cot_minus_zero']:+.4f} "
            f"| {row['delta_cot_minus_few']:+.4f} |"
        )
    md_lines.extend([
        "",
        "Nota: tutti i valori sono Macro-F1. ZS = Zero-shot. I delta descrivono variazioni "
        "nella stessa run e nello stesso modello/split/task; non sono stati eseguiti test statistici.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "llm_prompting_comparison.tex"
    tex_lines = [
        "% C5 - Zero-shot vs Few-shot vs CoT",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
    ]
    tex_lines.extend([
        r"\textbf{Modello} & \textbf{Split} & "
        r"\textbf{ZS HS} & \textbf{ZS ST} & "
        r"\textbf{FS HS} & \textbf{FS ST} & "
        r"\textbf{CoT HS} & \textbf{CoT ST} \\",
        r"\midrule",
    ])
    for model_key, model_name, _ in MODELS:
        model_rows = [row for row in rows if row["model_key"] == model_key]
        for split_name in SPLIT_NAMES.values():
            split_rows = {row["task"]: row for row in model_rows if row["split"] == split_name}
            hs = split_rows["Hate Speech"]
            st = split_rows["Stereotype"]
            tex_lines.append(
                f"{model_name} & {split_name} "
                f"& {hs['zero_shot']:.4f} & {st['zero_shot']:.4f} "
                f"& {hs['few_shot']:.4f} & {st['few_shot']:.4f} "
                f"& {hs['cot']:.4f} & {st['cot']:.4f} \\\\"
            )
        tex_lines.append(r"\midrule")
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Macro-F1 dei modelli LLM in Zero-shot, Few-shot e CoT per Hate Speech e Stereotype.}",
        r"\label{tab:llm_prompting_comparison}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
