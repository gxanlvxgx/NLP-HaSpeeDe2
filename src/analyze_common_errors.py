"""Allineare errori comuni tra UmBERTo ST seed 42 e Qwen 14B zero-shot."""

import csv
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = Path(
    r"C:\Users\kevin\Downloads\NLP-Project-final-results\resultsfinal\predictions"
)
TABLES_DIR = ROOT / "results" / "tables"

TASKS = (
    ("hs", "Hate Speech"),
    ("stereotype", "Stereotype"),
)
SPLITS = (
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)

TRANSFORMER_TEMPLATE = {
    "hs": "umberto-commoncrawl-cased-v1_hs_seed_42_{split}.tsv",
    "stereotype": "umberto-commoncrawl-cased-v1_stereotype_seed_42_{split}.tsv",
}
LLM_TEMPLATE = "llm_zero_shot_qwen2.5_14b-instruct-q4_K_M_{split}_v3.tsv"


def load_aligned(filename, task, reference_ids=None, reference_gold=None):
    path = PREDICTIONS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, sep="\t", dtype={"id": "string"})
    required = {"id", task, f"pred_{task}"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError(f"{path} has missing or duplicate IDs")

    indexed = frame.set_index("id")
    if reference_ids is None:
        reference_ids = indexed.index.tolist()
        reference_gold = pd.to_numeric(indexed[task], errors="raise").tolist()
    else:
        if set(indexed.index) != set(reference_ids):
            raise ValueError(f"{path} IDs do not match the reference split")
        indexed = indexed.loc[reference_ids]

    gold = pd.to_numeric(indexed[task], errors="raise").to_numpy(dtype=int)
    if not (gold == reference_gold).all():
        raise ValueError(f"{path} gold labels do not match by ID")
    predictions = pd.to_numeric(
        indexed[f"pred_{task}"], errors="raise"
    ).to_numpy(dtype=int)
    if not set(gold).issubset({0, 1}) or not set(predictions).issubset({0, 1}):
        raise ValueError(f"{path} contains values outside 0/1")
    return reference_ids, gold, predictions


def main():
    rows = []
    category_counts = {}

    for split_key, split_name in SPLITS:
        svm_path = PREDICTIONS_DIR / f"baseline_svm_{split_key}.tsv"
        svm = pd.read_csv(svm_path, sep="\t", dtype={"id": "string"})
        if svm["id"].isna().any() or svm["id"].duplicated().any():
            raise ValueError(f"{svm_path} has missing or duplicate IDs")
        reference_ids = svm["id"].tolist()

        for task_key, task_name in TASKS:
            reference_gold = pd.to_numeric(
                svm[task_key], errors="raise"
            ).to_numpy(dtype=int)
            _, gold, transformer_predictions = load_aligned(
                TRANSFORMER_TEMPLATE[task_key].format(split=split_key),
                task_key,
                reference_ids,
                reference_gold,
            )
            _, _, llm_predictions = load_aligned(
                LLM_TEMPLATE.format(split=split_key),
                task_key,
                reference_ids,
                reference_gold,
            )

            transformer_correct = transformer_predictions == gold
            llm_correct = llm_predictions == gold

            both_correct = int((transformer_correct & llm_correct).sum())
            transformer_only = int((transformer_correct & ~llm_correct).sum())
            llm_only = int((~transformer_correct & llm_correct).sum())
            both_wrong = int((~transformer_correct & ~llm_correct).sum())
            total = len(gold)

            categories = {
                "both_correct": both_correct,
                "transformer_only_correct": transformer_only,
                "llm_only_correct": llm_only,
                "both_wrong": both_wrong,
            }
            category_counts[(split_name, task_name)] = categories
            rows.append({
                "split": split_name,
                "task": task_name,
                "n_samples": total,
                "both_correct": both_correct,
                "transformer_only_correct": transformer_only,
                "llm_only_correct": llm_only,
                "both_wrong": both_wrong,
                "both_correct_pct": both_correct / total,
                "transformer_only_correct_pct": transformer_only / total,
                "llm_only_correct_pct": llm_only / total,
                "both_wrong_pct": both_wrong / total,
            })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "common_error_categories.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4%}" if key.endswith("_pct") else
                     (f"{value:.4f}" if isinstance(value, float) else value)
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "common_error_categories.md"
    md_lines = [
        "# D1 - Errori comuni tra UmBERTo ST seed 42 e Qwen 14B Zero-shot",
        "",
        "| Split | Task | Campioni | Entrambi corretti | Solo Transformer corretto | "
        "Solo LLM corretto | Entrambi errati |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['split']} | {row['task']} | {row['n_samples']} "
            f"| {row['both_correct']} ({row['both_correct_pct']:.2%}) "
            f"| {row['transformer_only_correct']} ({row['transformer_only_correct_pct']:.2%}) "
            f"| {row['llm_only_correct']} ({row['llm_only_correct_pct']:.2%}) "
            f"| {row['both_wrong']} ({row['both_wrong_pct']:.2%}) |"
        )
    md_lines.extend([
        "",
        "Nota: il Transformer usato è UmBERTo ST seed 42; l'LLM è Qwen 14B Zero-shot.",
        "Solo Transformer corretto significa che il Transformer è corretto e l'LLM è errato.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "common_error_categories.tex"
    tex_lines = [
        "% D1 - Errori comuni tra modelli",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Task} & \textbf{Campioni} & "
        r"\textbf{Entr. corr.} & \textbf{Solo T corr.} & "
        r"\textbf{Solo LLM corr.} & \textbf{Entr. err.} \\",
        r"\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['split']} & {row['task']} & {row['n_samples']} "
            f"& {row['both_correct']} ({row['both_correct_pct'] * 100:.2f}\\%) "
            f"& {row['transformer_only_correct']} "
            f"({row['transformer_only_correct_pct'] * 100:.2f}\\%) "
            f"& {row['llm_only_correct']} ({row['llm_only_correct_pct'] * 100:.2f}\\%) "
            f"& {row['both_wrong']} ({row['both_wrong_pct'] * 100:.2f}\\%) \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Categorie di correttezza su Hate Speech e Stereotype per UmBERTo ST seed 42 e Qwen 14B Zero-shot.}",
        r"\label{tab:common_error_categories}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
