"""Creare le tabelle comparative definitive per la relazione."""

import csv
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"


def read_csv(name):
    return pd.read_csv(TABLES_DIR / name)


def format_float(value):
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.4f}"


def latex_escape(value):
    return (
        str(value)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def write_csv(name, frame):
    path = TABLES_DIR / name
    frame.to_csv(path, index=False)
    return path


def main():
    all_results = read_csv("all_results.csv")
    holm = read_csv("holm_correction_results.csv")
    efficiency = read_csv("llm_efficiency.csv")

    main_rows = []
    families = (
        ("SVM", "TF-IDF + LinearSVC", "-", "SVM", "TF-IDF + LinearSVC"),
        ("Transformer HS", "UmBERTo (MTL prep)", "-", "Transformer", "UmBERTo (MTL prep)"),
        ("Transformer ST", "UmBERTo (ST)", "-", "Transformer", "UmBERTo (ST)"),
        ("LLM", "Qwen 14B", "Zero-shot", "LLM", "Qwen 14B (Zero-shot)"),
    )
    splits = ("Validation", "Test Twitter", "Test News")
    task_labels = ("Hate Speech", "Stereotype")

    for family, model, mode, family_name, configuration in families:
        for split in splits:
            for task in task_labels:
                subset = all_results[
                    (all_results["family"] == family_name)
                    & (all_results["model"] == model)
                    & (all_results["mode"].fillna("-") == mode)
                    & (all_results["split"] == split)
                    & (all_results["task"] == task)
                ]
                if subset.empty:
                    continue
                row = subset.iloc[0]
                main_rows.append({
                    "family": family_name,
                    "configuration": configuration,
                    "split": split,
                    "task": task,
                    "macro_f1": float(row["macro_f1"]),
                    "std": float(row["std"]),
                })

    main_table = pd.DataFrame(main_rows)
    main_path = write_csv("definitive_main_results.csv", main_table)

    statistical_rows = []
    split_labels = {
        "test_tw": "Test Twitter",
        "test_news": "Test News",
    }
    task_labels = {
        "hs": "Hate Speech",
        "stereotype": "Stereotype",
    }
    significant = holm[holm["holm_reject_at_005"] == True]
    for _, row in significant.iterrows():
        statistical_rows.append({
            "split": split_labels[row["split"]],
            "task": task_labels[row["task"]],
            "comparison": row["comparison"],
            "exact_p": float(row["exact_p_value"]),
            "holm_adjusted_p": float(row["holm_adjusted_p_value"]),
            "holm_reject": True,
        })
    statistical_table = pd.DataFrame(statistical_rows)
    stat_path = write_csv("definitive_statistical_results.csv", statistical_table)

    literature_rows = [
        {
            "source": "EVALITA 2020 HaSpeeDe-2",
            "type": "Official benchmark",
            "task": "Hate Speech",
            "protocol": "Twitter / News",
            "reference": "TheNorth_2 0.8088 / CHILab_1 0.7744",
            "comparability": "Direct for task/split, supervised SOTA",
        },
        {
            "source": "EVALITA 2020 HaSpeeDe-2",
            "type": "Official benchmark",
            "task": "Stereotype",
            "protocol": "Twitter / News",
            "reference": "TheNorth_1 0.7719 / CHILab_1 0.7203",
            "comparability": "Direct for task/split, supervised SOTA",
        },
        {
            "source": "Magnini et al. 2025",
            "type": "Post-2020 LLM",
            "task": "Hate Speech",
            "protocol": "Adapted combined dataset, ZS/FS",
            "reference": "LLM 0.7777 vs supervised 0.8088",
            "comparability": "Qualitative only; protocol/dataset differ",
        },
        {
            "source": "Ghorbanpour et al. 2025",
            "type": "Post-2020 LLM",
            "task": "Hate Speech",
            "protocol": "Real-world subset and functional tests",
            "reference": "Prompting 0.7900; encoder 0.7971",
            "comparability": "Qualitative only; custom test extraction",
        },
        {
            "source": "Grotti 2024",
            "type": "Post-2020 context",
            "task": "Toxicity",
            "protocol": "HaSpeeDe 2018 Facebook",
            "reference": "BERT-ita 0.849",
            "comparability": "Indirect; different edition/platform",
        },
    ]
    literature_table = pd.DataFrame(literature_rows)
    literature_path = write_csv("definitive_literature_results.csv", literature_table)

    efficiency_rows = []
    for model, group in efficiency.groupby("model"):
        efficiency_rows.append({
            "model": model,
            "mean_latency_s": float(group["latency_sec_per_sample"].mean()),
            "mean_tokens_per_s": float(group["tokens_per_sec"].mean()),
            "min_valid_rate": float(group["valid_rate"].min()),
            "max_fallback_rate": float(group["fallback_rate"].max()),
            "total_retries": int(group["retry_count"].sum()),
            "total_length_stops": int(group["length_terminated_attempts"].sum()),
        })
    efficiency_table = pd.DataFrame(efficiency_rows)
    efficiency_path = write_csv("definitive_efficiency_results.csv", efficiency_table)

    md_lines = [
        "# Tabelle comparative definitive",
        "",
        "## Risultati principali",
        "",
        "| Famiglia | Configurazione | Split | Task | Macro-F1 | Std |",
        "| :--- | :--- | :--- | :--- | :---: | :---: |",
    ]
    for _, row in main_table.iterrows():
        md_lines.append(
            f"| {row['family']} | {row['configuration']} | {row['split']} "
            f"| {row['task']} | {row['macro_f1']:.4f} | {format_float(row['std'])} |"
        )

    md_lines.extend([
        "",
        "## Risultati Holm-Bonferroni significativi",
        "",
        "| Split | Task | Confronto | p esatto | p Holm |",
        "| :--- | :--- | :--- | :---: | :---: |",
    ])
    for _, row in statistical_table.iterrows():
        md_lines.append(
            f"| {row['split']} | {row['task']} | {row['comparison']} "
            f"| {row['exact_p']:.3e} | {row['holm_adjusted_p']:.3e} |"
        )

    md_lines.extend([
        "",
        "## Letteratura e confrontabilità",
        "",
        "| Fonte | Tipo | Task | Protocollo | Riferimento | Comparabilità |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for _, row in literature_table.iterrows():
        md_lines.append(
            f"| {row['source']} | {row['type']} | {row['task']} "
            f"| {row['protocol']} | {row['reference']} | {row['comparability']} |"
        )

    md_lines.extend([
        "",
        "## Efficienza aggregata LLM",
        "",
        "| Modello | Latenza media s/campione | Token/s medi | Validità minima | "
        "Fallback massimo | Retry totali | Length stop totali |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, row in efficiency_table.iterrows():
        md_lines.append(
            f"| {row['model']} | {row['mean_latency_s']:.4f} "
            f"| {row['mean_tokens_per_s']:.2f} "
            f"| {row['min_valid_rate']:.2%} "
            f"| {row['max_fallback_rate']:.2%} "
            f"| {int(row['total_retries'])} "
            f"| {int(row['total_length_stops'])} |"
        )

    md_path = TABLES_DIR / "definitive_comparisons.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = []

    def begin_table(columns, headers):
        return [
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            rf"\begin{{tabular}}{{{columns}}}",
            r"\toprule",
            " & ".join(rf"\textbf{{{header}}}" for header in headers) + r" \\",
            r"\midrule",
        ]

    tex_lines.extend([
        "% Tabelle comparative definitive",
        *begin_table(
            "lllrrr",
            ("Famiglia", "Configurazione", "Split", "Task", "Macro-F1", "Std"),
        ),
    ])
    for _, row in main_table.iterrows():
        tex_lines.append(
            " & ".join(latex_escape(value) for value in (
                row["family"],
                row["configuration"],
                row["split"],
                row["task"],
                f"{row['macro_f1']:.4f}",
                format_float(row["std"]),
            )) + r" \\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Macro-F1 per Hate Speech e Stereotype. Std è la deviazione standard campionaria sui seed; n/a indica una run singola.}",
        r"\label{tab:definitive_main_results}",
        r"\end{table*}",
        "",
    ])

    tex_lines.extend(begin_table(
        "lllp{6.5cm}rr",
        ("Split", "Task", "Confronto", "p esatto", "p Holm", "Rifiuta H0"),
    ))
    for _, row in statistical_table.iterrows():
        tex_lines.append(
            f"{latex_escape(row['split'])} & {latex_escape(row['task'])} "
            f"& {latex_escape(row['comparison'])} "
            f"& {row['exact_p']:.3e} & {row['holm_adjusted_p']:.3e} "
            f"& {'Sì' if row['holm_reject'] else 'No'} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Confronti significativi dopo correzione di Holm sui test di McNemar per Hate Speech e Stereotype.}",
        r"\label{tab:definitive_statistical_results}",
        r"\end{table*}",
        "",
    ])

    tex_lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{p{2.1cm}p{1.7cm}p{1.5cm}p{2.4cm}p{3.3cm}p{4.0cm}}",
        r"\toprule",
        r"\textbf{Fonte} & \textbf{Tipo} & \textbf{Task} & "
        r"\textbf{Protocollo} & \textbf{Riferimento} & \textbf{Comparabilità} \\",
        r"\midrule",
    ])
    for _, row in literature_table.iterrows():
        tex_lines.append(
            " & ".join(latex_escape(row[column]) for column in (
                "source", "type", "task", "protocol", "reference", "comparability"
            )) + r" \\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Riferimenti di letteratura e limiti di confrontabilità per Hate Speech e Stereotype.}",
        r"\label{tab:definitive_literature_results}",
        r"\end{table*}",
        "",
    ])

    tex_lines.extend(begin_table(
        "lrrrrrr",
        ("Modello", "Latenza media (s/campione)", "Token/s medi",
         "Validità minima", "Fallback massimo", "Retry totali",
         "Length stop totali"),
    ))
    for _, row in efficiency_table.iterrows():
        tex_lines.append(
            f"{latex_escape(row['model'])} & {row['mean_latency_s']:.4f} "
            f"& {row['mean_tokens_per_s']:.2f} "
            f"& {row['min_valid_rate'] * 100:.2f}\\% "
            f"& {row['max_fallback_rate'] * 100:.2f}\\% & {int(row['total_retries'])} "
            f"& {int(row['total_length_stops'])} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Efficienza e affidabilità aggregate dei modelli LLM.}",
        r"\label{tab:definitive_efficiency_results}",
        r"\end{table*}",
        "",
    ])
    tex_path = TABLES_DIR / "definitive_comparisons.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print("[+] Tabelle definitive create:")
    print(f" - {main_path}")
    print(f" - {stat_path}")
    print(f" - {literature_path}")
    print(f" - {efficiency_path}")
    print(f" - {md_path}")
    print(f" - {tex_path}")


if __name__ == "__main__":
    main()
