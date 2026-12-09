"""Aggregare i risultati SVM, Transformer e LLM in un'unica tabella."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
TABLES_DIR = ROOT / "results" / "tables"

TASKS = (
    ("hs", "Hate Speech"),
    ("stereotype", "Stereotype"),
)
SPLITS = (
    ("validation", "Validation"),
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)
LLM_SPLITS = (
    ("val", "Validation"),
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)
TRANSFORMER_NAMES = {
    "umberto-commoncrawl-cased-v1_st": "UmBERTo (ST)",
    "bert-base-italian-xxl-cased_st": "BERT cased (ST)",
    "bert-base-italian-xxl-uncased_st": "BERT uncased (ST)",
    "umberto-commoncrawl-cased-v1_mtl": "UmBERTo (MTL)",
    "bert-base-italian-xxl-cased_mtl": "BERT cased (MTL)",
    "bert-base-italian-xxl-uncased_mtl": "BERT uncased (MTL)",
    "umberto-commoncrawl-cased-v1_mtl_preprocessed": "UmBERTo (MTL prep)",
}
LLM_MODELS = (
    ("Qwen 7B", "qwen2.5_7b"),
    ("Qwen 14B", "qwen2.5_14b-instruct-q4_K_M"),
    ("Minerva 7B", "minerva_7b-q4_K_M-native"),
    ("Velvet 14B", "Almawave_Velvet_14b-q4_K_M"),
)
LLM_MODES = (
    ("zero_shot", "Zero-shot"),
    ("few_shot", "Few-shot"),
    ("cot", "CoT"),
)


def load_json(path):
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def mean(values):
    return sum(values) / len(values)


def sample_std(values):
    avg = mean(values)
    return (sum((value - avg) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def add_row(rows, family, model, mode, split, task, score, std=None, seeds=""):
    rows.append({
        "family": family,
        "model": model,
        "mode": mode,
        "split": split,
        "task": task,
        "macro_f1": score,
        "std": std,
        "seeds": seeds,
    })


def main():
    rows = []

    svm_val = load_json(METRICS_DIR / "baseline_svm_val.json")
    svm_validation_scores = {
        "Hate Speech": float(svm_val["task_a_hs"]["metrics"]["macro_f1"]),
        "Stereotype": float(svm_val["task_b_stereotype"]["metrics"]["macro_f1"]),
    }
    svm_validation_scores["Combined"] = mean(list(svm_validation_scores.values()))
    for task, score in svm_validation_scores.items():
        add_row(rows, "SVM", "TF-IDF + LinearSVC", "-", "Validation", task, score)

    heldout = load_json(METRICS_DIR / "supervised_heldout_multiseed_summary.json")
    for split_key, split_name in (("test_tw", "Test Twitter"), ("test_news", "Test News")):
        svm_report = heldout["splits"][split_key]["svm"]
        add_row(rows, "SVM", "TF-IDF + LinearSVC", "-", split_name,
                "Hate Speech", float(svm_report["hs"]["macro_f1"]))
        add_row(rows, "SVM", "TF-IDF + LinearSVC", "-", split_name,
                "Stereotype", float(svm_report["stereotype"]["macro_f1"]))
        add_row(rows, "SVM", "TF-IDF + LinearSVC", "-", split_name,
                "Combined", float(svm_report["combined_macro_f1"]))

    val_transformers = load_json(METRICS_DIR / "multiseed_transformers_summary.json")
    for config_key, display_name in TRANSFORMER_NAMES.items():
        config = val_transformers["configurations"][config_key]
        task_a = config["task_a_hs"]
        task_b = config["task_b_st"]
        combined = config["combined"]
        add_row(rows, "Transformer", display_name, "-", "Validation",
                "Hate Speech", float(task_a["mean"]), float(task_a["std"]), "42,123,999")
        add_row(rows, "Transformer", display_name, "-", "Validation",
                "Stereotype", float(task_b["mean"]), float(task_b["std"]), "42,123,999")
        add_row(rows, "Transformer", display_name, "-", "Validation",
                "Combined", float(combined["mean"]), float(combined["std"]), "42,123,999")

    for split_key, split_name in (("test_tw", "Test Twitter"), ("test_news", "Test News")):
        configs = heldout["splits"][split_key]["configurations"]
        for config_key, display_name in TRANSFORMER_NAMES.items():
            config = configs[config_key]
            for task_key, task_name in TASKS:
                seed_scores = [
                    float(config["runs"][f"seed_{seed}"][task_key]["macro_f1"])
                    for seed in (42, 123, 999)
                ]
                add_row(rows, "Transformer", display_name, "-", split_name, task_name,
                        mean(seed_scores), sample_std(seed_scores), "42,123,999")

            combined_scores = [
                float(config["runs"][f"seed_{seed}"]["combined_macro_f1"])
                for seed in (42, 123, 999)
            ]
            add_row(rows, "Transformer", display_name, "-", split_name, "Combined",
                    mean(combined_scores), sample_std(combined_scores), "42,123,999")

    for model_name, slug in LLM_MODELS:
        for mode_key, mode_name in LLM_MODES:
            for split_key, split_name in LLM_SPLITS:
                report_path = METRICS_DIR / f"llm_{mode_key}_{slug}_{split_key}_v3.json"
                report = load_json(report_path)
                add_row(rows, "LLM", model_name, mode_name, split_name,
                        "Hate Speech", float(report["hs"]["macro_f1"]))
                add_row(rows, "LLM", model_name, mode_name, split_name,
                        "Stereotype", float(report["stereotype"]["macro_f1"]))
                add_row(rows, "LLM", model_name, mode_name, split_name,
                        "Combined", float(report["combined_macro_f1"]))

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "all_results.csv"
    fieldnames = ["family", "model", "mode", "split", "task", "macro_f1", "std", "seeds"]
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else
                     ("" if value is None else value)
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "all_results.md"
    md_lines = [
        "# Aggregazione complessiva dei risultati",
        "",
        f"Totale righe: {len(rows)}.",
        "",
        "| Famiglia | Modello | Strategia | Split | Task | Macro-F1 | Std | Seed |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |",
        "Nota: Std è la deviazione standard campionaria sui seed; `n/a` indica una run singola. "
        "`Combined` è la media dei punteggi di Hate Speech e Stereotype.",
        "",
    ]
    for row in rows:
        std = f"{row['std']:.4f}" if row["std"] is not None else "n/a"
        md_lines.append(
            f"| {row['family']} | {row['model']} | {row['mode']} | {row['split']} "
            f"| {row['task']} | {row['macro_f1']:.4f} "
            f"| {std} "
            f"| {row['seeds'] or '-'} |"
        )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "all_results.tex"
    tex_lines = [
        "% Aggregazione complessiva dei risultati",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"\textbf{Famiglia} & \textbf{Modello} & \textbf{Split} & "
        r"\textbf{Task} & \textbf{Macro-F1} & \textbf{Std} & \textbf{Seed} \\",
        r"\midrule",
    ]
    for row in rows:
        std = f"{row['std']:.4f}" if row["std"] is not None else "--"
        tex_lines.append(
            f"{row['family']} & {row['model']} & {row['split']} & {row['task']} "
            f"& {row['macro_f1']:.4f} & {std} "
            f"& {row['seeds'] or '-'} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Macro-F1 per Hate Speech, Stereotype e Combined nei sistemi SVM, Transformer e LLM. Std è la deviazione standard campionaria sui seed; i trattini indicano run singole. Combined è la media dei punteggi dei due task.}",
        r"\label{tab:all_results}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Generate {len(rows)} aggregate rows:")
    print(f" - {csv_path}")
    print(f" - {md_path}")
    print(f" - {tex_path}")


if __name__ == "__main__":
    main()
