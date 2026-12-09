"""Analizzare latenza, throughput e affidabilità dei report LLM."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
TABLES_DIR = ROOT / "results" / "tables"

MODES = (
    ("zero_shot", "Zero-shot"),
    ("few_shot", "Few-shot"),
    ("cot", "CoT"),
)
SPLITS = (
    ("val", "Validation"),
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)
MODELS = (
    ("qwen7", "Qwen 7B", "qwen2.5_7b"),
    ("qwen14", "Qwen 14B", "qwen2.5_14b-instruct-q4_K_M"),
    ("minerva7", "Minerva 7B", "minerva_7b-q4_K_M-native"),
    ("velvet14", "Velvet 14B", "Almawave_Velvet_14b-q4_K_M"),
)


def main():
    rows = []
    for model_key, model_name, model_slug in MODELS:
        for mode_key, mode_name in MODES:
            for split_key, split_name in SPLITS:
                path = METRICS_DIR / f"llm_{mode_key}_{model_slug}_{split_key}_v3.json"
                with path.open("r", encoding="utf-8") as source:
                    report = json.load(source)

                attempts = report["telemetry"]["all_recorded_attempts"]
                rows.append({
                    "model_key": model_key,
                    "model": model_name,
                    "mode": mode_name,
                    "split": split_name,
                    "samples": report["num_samples"],
                    "valid_count": report["valid_count"],
                    "failed_count": report["failed_count"],
                    "valid_rate": report["valid_rate"],
                    "fallback_rate": report["fallback_rate"],
                    "retry_count": report["retry_count"],
                    "retried_samples": report["retried_samples"],
                    "latency_sec_per_sample": report["avg_latency_per_sample_sec"],
                    "tokens_per_sec": attempts["decode_tokens_per_sec"],
                    "length_terminated_attempts": attempts["length_terminated_attempts"],
                    "context_warnings": attempts["context_budget_warnings"],
                    "context_unknown": attempts["context_budget_unknown"],
                })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "llm_efficiency.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "llm_efficiency.md"
    md_lines = [
        "# C9 - Latenza, throughput e affidabilità LLM",
        "",
        "| Modello | Strategia | Split | Campioni | Latenza s/campione | Token/s | "
        "Validità | Fallback | Retry | Length stop | Context warning |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | "
        ":---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['model']} | {row['mode']} | {row['split']} | {row['samples']} "
            f"| {row['latency_sec_per_sample']:.4f} | {row['tokens_per_sec']:.2f} "
            f"| {row['valid_rate']:.2%} | {row['fallback_rate']:.2%} "
            f"| {row['retry_count']} | {row['length_terminated_attempts']} "
            f"| {row['context_warnings']} |"
        )
    md_lines.extend([
        "",
        "Nota: la validità esclude le righe completate con fallback. Token/s indica il "
        "decode throughput registrato da Ollama; latenza è secondi medi per campione.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "llm_efficiency.tex"
    tex_lines = [
        "% C9 - Latenza, throughput e affidabilità LLM",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrrrr}",
        r"\toprule",
        r"\textbf{Modello} & \textbf{Strategia} & \textbf{Split} & "
        r"\textbf{Camp.} & \textbf{Lat. s/camp.} & \textbf{Tok/s} & "
        r"\textbf{Validità} & \textbf{Fallback} & \textbf{Retry} & "
        r"\textbf{Length stop} & \textbf{Ctx warn.} \\",
        r"\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['model']} & {row['mode']} & {row['split']} "
            f"& {row['samples']} "
            f"& {row['latency_sec_per_sample']:.4f} "
            f"& {row['tokens_per_sec']:.2f} "
            f"& {row['valid_rate'] * 100:.2f}\\% "
            f"& {row['fallback_rate'] * 100:.2f}\\% "
            f"& {row['retry_count']} "
            f"& {row['length_terminated_attempts']} "
            f"& {row['context_warnings']} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Efficienza e affidabilità delle run LLM su 36 report, incluse numerosità e segnalazioni di contesto.}",
        r"\label{tab:llm_efficiency}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
