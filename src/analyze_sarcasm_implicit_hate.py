"""Analizzare euristicamente sarcasmo/ironia e odio implicito nelle predizioni."""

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

TRANSFORMER_TEMPLATE = {
    "hs": "umberto-commoncrawl-cased-v1_hs_seed_42_{split}.tsv",
    "stereotype": "umberto-commoncrawl-cased-v1_stereotype_seed_42_{split}.tsv",
}
LLM_TEMPLATE = "llm_zero_shot_qwen2.5_14b-instruct-q4_K_M_{split}_v3.tsv"

SARCASM_PATTERNS = (
    r"\bha ragione\b",
    r"\beccerto\b",
    r"\bperfetto\b",
    r"\bpover(?:o|i|a|e)\b",
    r"\bma porca\b",
    r"\bma dai\b",
    r"\bsolita\b",
    r"\bcert(?:o|amente)\b",
)
OFFENSIVE_PATTERNS = (
    r"\b(?:merda|merde|parassiti?|feccia|bastardi|schifos[ioa]?|cazz[oa]?)\b",
    r"\b(?:bugiard|rosicon|cialtron|vigliacch|assassin|stupratori?|clandestini)\b",
)


def has_sarcasm_cue(text):
    if '"' in text or "“" in text or "”" in text:
        quoted = True
    else:
        quoted = False
    lexical = any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in SARCASM_PATTERNS)
    return bool(quoted or lexical)


def has_explicit_offensive_term(text):
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in OFFENSIVE_PATTERNS)


def load_predictions(filename, task, ids=None, gold=None):
    path = PREDICTIONS_DIR / filename
    frame = pd.read_csv(path, sep="\t", dtype={"id": "string"})
    required = {"id", "text", task, f"pred_{task}"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError(f"{path} missing or duplicate IDs")

    indexed = frame.set_index("id")
    if ids is None:
        ids = indexed.index.tolist()
        gold = pd.to_numeric(indexed[task], errors="raise").to_numpy(dtype=int)
    else:
        if set(indexed.index) != set(ids):
            raise ValueError(f"{path} IDs do not match reference split")
        indexed = indexed.loc[ids]

    aligned_gold = pd.to_numeric(indexed[task], errors="raise").to_numpy(dtype=int)
    if gold is not None and not (aligned_gold == gold).all():
        raise ValueError(f"{path} gold labels do not match by ID")
    predictions = pd.to_numeric(
        indexed[f"pred_{task}"], errors="raise"
    ).to_numpy(dtype=int)
    return indexed, ids, aligned_gold, predictions


def main():
    aggregate_rows = []
    example_rows = []

    for split_key, split_name in SPLITS:
        svm_path = PREDICTIONS_DIR / f"baseline_svm_{split_key}.tsv"
        svm = pd.read_csv(svm_path, sep="\t", dtype={"id": "string"})
        ids = svm["id"].tolist()

        for task_key, task_name in TASKS:
            gold_frame = pd.read_csv(
                PREDICTIONS_DIR / TRANSFORMER_TEMPLATE[task_key].format(split=split_key),
                sep="\t",
                dtype={"id": "string"},
            ).set_index("id").loc[ids]
            gold = pd.to_numeric(gold_frame[task_key], errors="raise").to_numpy(dtype=int)

            transformer_frame, _, _, transformer_predictions = load_predictions(
                TRANSFORMER_TEMPLATE[task_key].format(split=split_key),
                task_key,
                ids,
                gold,
            )
            llm_frame, _, _, llm_predictions = load_predictions(
                LLM_TEMPLATE.format(split=split_key),
                task_key,
                ids,
                gold,
            )

            transformer_correct = transformer_predictions == gold
            llm_correct = llm_predictions == gold
            text = transformer_frame["text"].fillna("").astype(str)

            for cue_name, cue_mask in (
                ("heuristic_sarcasm_or_irony", text.map(has_sarcasm_cue).to_numpy(dtype=bool)),
                (
                    "implicit_without_offensive_term",
                    ((gold == 1) & ~text.map(has_explicit_offensive_term).to_numpy(dtype=bool)),
                ),
            ):
                subset_gold = gold[cue_mask]
                subset_transformer_correct = transformer_correct[cue_mask]
                subset_llm_correct = llm_correct[cue_mask]
                n = int(cue_mask.sum())
                aggregate_rows.append({
                    "split": split_name,
                    "task": task_name,
                    "cue": cue_name,
                    "n": n,
                    "gold_positive": int((subset_gold == 1).sum()),
                    "gold_negative": int((subset_gold == 0).sum()),
                    "transformer_correct": int(subset_transformer_correct.sum()),
                    "llm_correct": int(subset_llm_correct.sum()),
                    "both_wrong": int((~subset_transformer_correct & ~subset_llm_correct).sum()),
                    "transformer_only_correct": int(
                        (subset_transformer_correct & ~subset_llm_correct).sum()
                    ),
                    "llm_only_correct": int(
                        (~subset_transformer_correct & subset_llm_correct).sum()
                    ),
                })

            cue_mask = text.map(has_sarcasm_cue).to_numpy(dtype=bool)
            implicit_mask = (
                (gold == 1)
                & ~text.map(has_explicit_offensive_term).to_numpy(dtype=bool)
            )
            selected = []
            for i, sample_id in enumerate(ids):
                cue = "sarcasm_or_irony" if cue_mask[i] else ""
                implicit = "implicit_without_offensive_term" if implicit_mask[i] else ""
                if (cue or implicit) and (
                    not transformer_correct[i] or not llm_correct[i]
                ):
                    selected.append({
                        "split": split_name,
                        "task": task_name,
                        "id": sample_id,
                        "text": text.iloc[i],
                        "gold": int(gold[i]),
                        "transformer_pred": int(transformer_predictions[i]),
                        "llm_pred": int(llm_predictions[i]),
                        "transformer_correct": int(transformer_correct[i]),
                        "llm_correct": int(llm_correct[i]),
                        "cue": ",".join(part for part in (cue, implicit) if part),
                    })
            example_rows.extend(selected)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    aggregate_csv = TABLES_DIR / "implicit_sarcasm_analysis.csv"
    fieldnames = list(aggregate_rows[0].keys())
    with aggregate_csv.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    md_path = TABLES_DIR / "implicit_sarcasm_analysis.md"
    md_lines = [
        "# D2 - Sarcasmo/ironia e odio implicito",
        "",
        "| Split | Task | Euristica | N | Oro positivo | Oro negativo | "
        "Transformer corretti | LLM corretti | Entrambi errati | "
        "Solo Transformer | Solo LLM |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: |",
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
        "Le euristiche non sono annotazioni umane: “sarcasmo/ironia” usa virgolette "
        "o poche frasi/marker lessicali; “implicito” indica oro positivo senza termini "
        "dispregiativi nella lista configurata nello script.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    examples_csv = TABLES_DIR / "implicit_sarcasm_examples.csv"
    example_fields = list(example_rows[0].keys()) if example_rows else (
        "split", "task", "id", "text", "gold", "transformer_pred",
        "llm_pred", "transformer_correct", "llm_correct", "cue",
    )
    with examples_csv.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=example_fields)
        writer.writeheader()
        writer.writerows(example_rows)

    tex_path = TABLES_DIR / "implicit_sarcasm_analysis.tex"
    tex_lines = [
        "% D2 - Sarcasmo/ironia e odio implicito",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrrrr}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Task} & \textbf{Euristica} & "
        r"\textbf{N} & \textbf{Gold+} & \textbf{Gold-} & "
        r"\textbf{T corr.} & \textbf{LLM corr.} & "
        r"\textbf{Entr. err.} & \textbf{Solo T} & "
        r"\textbf{Solo LLM} \\",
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
        r"\caption{Euristiche esplorative su Hate Speech e Stereotype per sarcasmo, ironia e odio implicito.}",
        r"\label{tab:implicit_sarcasm}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {aggregate_csv}\n - {md_path}\n - {examples_csv}\n - {tex_path}")


if __name__ == "__main__":
    main()
