"""Analizzare citazioni, negazioni e ambiguita lessicale nei test ufficiali."""

import csv
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = Path(
    r"C:\Users\kevin\Downloads\NLP-Project-final-results\resultsfinal\predictions"
)
TABLES_DIR = ROOT / "results" / "tables"

SPLITS = (
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)
TASKS = (
    ("hs", "Hate Speech"),
    ("stereotype", "Stereotype"),
)

QUOTE_PATTERNS = (
    r'["“”«»]',
    r"\b(?:dice|dicono|afferma|affermano|scrive|sostiene|confessa|cit)\w*\b",
)
NEGATION_PATTERNS = (
    r"\b(?:non|mai|nessun[ao]?|senza|niente|né|neanche|nemmeno)\b",
)
AMBIGUITY_PATTERNS = (
    r"\b(?:forse|dubbi[ao]?|apparente|presunt[oa]?|forse|oppure|sembra|potrebbe)\b",
)


def matches(text, patterns):
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def load_aligned(filename, task, ids, gold):
    path = PREDICTIONS_DIR / filename
    frame = pd.read_csv(path, sep="\t", dtype={"id": "string"})
    required = {"id", "text", task, f"pred_{task}"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError(f"{path} has missing or duplicate IDs")
    indexed = frame.set_index("id")
    if set(indexed.index) != set(ids):
        raise ValueError(f"{path} IDs do not match the reference split")
    indexed = indexed.loc[ids]
    aligned_gold = pd.to_numeric(indexed[task], errors="raise").to_numpy(dtype=int)
    if not (aligned_gold == gold).all():
        raise ValueError(f"{path} gold labels do not match by ID")
    predictions = pd.to_numeric(
        indexed[f"pred_{task}"], errors="raise"
    ).to_numpy(dtype=int)
    if not set(predictions).issubset({0, 1}):
        raise ValueError(f"{path} has predictions outside 0/1")
    return indexed, predictions


def main():
    aggregate_rows = []
    example_rows = []

    for split_key, split_name in SPLITS:
        svm_path = PREDICTIONS_DIR / f"baseline_svm_{split_key}.tsv"
        svm = pd.read_csv(svm_path, sep="\t", dtype={"id": "string"})
        ids = svm["id"].tolist()
        if svm["id"].isna().any() or svm["id"].duplicated().any():
            raise ValueError(f"{svm_path} has missing or duplicate IDs")

        for task_key, task_name in TASKS:
            transformer_template = (
                f"umberto-commoncrawl-cased-v1_{'hs' if task_key == 'hs' else 'stereotype'}"
                f"_seed_42_{split_key}.tsv"
            )
            llm_filename = (
                f"llm_zero_shot_qwen2.5_14b-instruct-q4_K_M_{split_key}_v3.tsv"
            )

            svm_indexed = svm.set_index("id").loc[ids]
            gold = pd.to_numeric(
                svm_indexed[task_key], errors="raise"
            ).to_numpy(dtype=int)

            transformer_frame, transformer_predictions = load_aligned(
                transformer_template, task_key, ids, gold
            )
            llm_frame, llm_predictions = load_aligned(
                llm_filename, task_key, ids, gold
            )
            text = transformer_frame["text"].fillna("").astype(str)

            transformer_correct = transformer_predictions == gold
            llm_correct = llm_predictions == gold

            categories = (
                ("possible_quotation", text.map(lambda value: matches(value, QUOTE_PATTERNS))),
                ("negation", text.map(lambda value: matches(value, NEGATION_PATTERNS))),
                ("ambiguity_marker", text.map(lambda value: matches(value, AMBIGUITY_PATTERNS))),
            )
            for cue_name, mask_series in categories:
                mask = mask_series.to_numpy(dtype=bool)
                n = int(mask.sum())
                aggregate_rows.append({
                    "split": split_name,
                    "task": task_name,
                    "cue": cue_name,
                    "n": n,
                    "gold_positive": int((gold[mask] == 1).sum()),
                    "gold_negative": int((gold[mask] == 0).sum()),
                    "transformer_correct": int(transformer_correct[mask].sum()),
                    "llm_correct": int(llm_correct[mask].sum()),
                    "both_wrong": int((~transformer_correct[mask] & ~llm_correct[mask]).sum()),
                    "transformer_only_correct": int(
                        (transformer_correct[mask] & ~llm_correct[mask]).sum()
                    ),
                    "llm_only_correct": int(
                        (~transformer_correct[mask] & llm_correct[mask]).sum()
                    ),
                })

                for i in range(len(ids)):
                    if not mask[i]:
                        continue
                    if transformer_correct[i] and llm_correct[i]:
                        continue
                    example_rows.append({
                        "split": split_name,
                        "task": task_name,
                        "cue": cue_name,
                        "id": ids[i],
                        "text": text.iloc[i],
                        "gold": int(gold[i]),
                        "transformer_pred": int(transformer_predictions[i]),
                        "llm_pred": int(llm_predictions[i]),
                        "transformer_correct": int(transformer_correct[i]),
                        "llm_correct": int(llm_correct[i]),
                    })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "quotes_negations_ambiguity.csv"
    fieldnames = list(aggregate_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    examples_path = TABLES_DIR / "quotes_negations_ambiguity_examples.csv"
    example_fields = list(example_rows[0].keys()) if example_rows else [
        "split", "task", "cue", "id", "text", "gold",
        "transformer_pred", "llm_pred", "transformer_correct", "llm_correct",
    ]
    with examples_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=example_fields)
        writer.writeheader()
        writer.writerows(example_rows)

    md_path = TABLES_DIR / "quotes_negations_ambiguity.md"
    md_lines = [
        "# D4 - Citazioni, negazioni e ambiguita linguistica",
        "",
        "| Split | Task | Euristica | N | Oro positivo | Oro negativo | "
        "UmBERTo corretti | Qwen corretti | Entrambi errati | "
        "Solo UmBERTo | Solo Qwen |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: | :---: |",
    ]
    for row in aggregate_rows:
        md_lines.append(
            f"| {row['split']} | {row['task']} | {row['cue']} | {row['n']} "
            f"| {row['gold_positive']} | {row['gold_negative']} "
            f"| {row['transformer_correct']} | {row['llm_correct']} "
            f"| {row['both_wrong']} | {row['transformer_only_correct']} "
            f"| {row['llm_only_correct']} |"
        )
    md_lines.extend([
        "",
        "Nota: le euristiche sono riproducibili ma non sostituiscono una vera ",
        "annotazione di citazione/negazione/ambiguita. Le virgolette cercano testo ",
        "citato o riportato; i pattern negazione/ambiguita sono lessicali.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "quotes_negations_ambiguity.tex"
    tex_lines = [
        "% D4 - Citazioni, negazioni e ambiguita linguistica",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrrrr}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Task} & \textbf{Euristica} & "
        r"\textbf{N} & \textbf{Gold+} & \textbf{Gold-} & "
        r"\textbf{UmB corr.} & \textbf{Qwn corr.} & "
        r"\textbf{Entr. err.} & \textbf{Solo UmB} & "
        r"\textbf{Solo Qwn} \\",
        r"\midrule",
    ]
    for row in aggregate_rows:
        cue = row["cue"].replace("_", r"\_")
        tex_lines.append(
            f"{row['split']} & {row['task']} & {cue} & {row['n']} "
            f"& {row['gold_positive']} & {row['gold_negative']} "
            f"& {row['transformer_correct']} & {row['llm_correct']} "
            f"& {row['both_wrong']} & {row['transformer_only_correct']} "
            f"& {row['llm_only_correct']} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Euristiche esplorative su Hate Speech e Stereotype per citazioni, negazioni e ambiguità lessicale.}",
        r"\label{tab:quotes_negations_ambiguity}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(
        f"[+] Creati:\n - {csv_path}\n - {examples_path}\n "
        f"- {md_path}\n - {tex_path}"
    )


if __name__ == "__main__":
    main()
