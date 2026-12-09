"""Analizzare le combinazioni delle etichette HS/Stereotype."""

import csv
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
COMBINATIONS = ("00", "01", "10", "11")


def load_binary(frame, column, source):
    values = pd.to_numeric(frame[column], errors="raise")
    if not values.isin((0, 1)).all():
        raise ValueError(f"{source} has values outside 0/1 in {column}")
    return values.to_numpy(dtype=int)


def align_transformer(task, split, ids, gold_hs, gold_st):
    suffix = "hs" if task == "hs" else "stereotype"
    filename = (
        f"umberto-commoncrawl-cased-v1_{suffix}_seed_42_{split}.tsv"
    )
    path = PREDICTIONS_DIR / filename
    frame = pd.read_csv(path, sep="\t", dtype={"id": "string"})
    required = {"id", task, f"pred_{task}"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError(f"{path} has missing or duplicate IDs")
    indexed = frame.set_index("id").loc[ids]
    gold = load_binary(indexed, task, str(path))
    expected = gold_hs if task == "hs" else gold_st
    if not (gold == expected).all():
        raise ValueError(f"{path} gold labels do not match by ID")
    return load_binary(indexed, f"pred_{task}", str(path))


def align_llm(split, ids, gold_hs, gold_st):
    filename = (
        f"llm_zero_shot_qwen2.5_14b-instruct-q4_K_M_{split}_v3.tsv"
    )
    path = PREDICTIONS_DIR / filename
    frame = pd.read_csv(path, sep="\t", dtype={"id": "string"})
    required = {"id", "hs", "stereotype", "pred_hs", "pred_stereotype"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError(f"{path} has missing or duplicate IDs")
    indexed = frame.set_index("id").loc[ids]
    frame_hs = load_binary(indexed, "hs", str(path))
    frame_st = load_binary(indexed, "stereotype", str(path))
    if not (frame_hs == gold_hs).all() or not (frame_st == gold_st).all():
        raise ValueError(f"{path} gold labels do not match by ID")
    pred_hs = load_binary(indexed, "pred_hs", str(path))
    pred_st = load_binary(indexed, "pred_stereotype", str(path))
    return pred_hs, pred_st


def pair_string(hs_values, st_values, index):
    return f"{int(hs_values[index])}{int(st_values[index])}"


def main():
    rows = []
    prediction_distribution_rows = []

    for split_key, split_name in SPLITS:
        svm_path = PREDICTIONS_DIR / f"baseline_svm_{split_key}.tsv"
        svm = pd.read_csv(svm_path, sep="\t", dtype={"id": "string"})
        if svm["id"].isna().any() or svm["id"].duplicated().any():
            raise ValueError(f"{svm_path} has missing or duplicate IDs")
        ids = svm["id"].tolist()
        gold_hs = load_binary(svm.set_index("id").loc[ids], "hs", str(svm_path))
        gold_st = load_binary(
            svm.set_index("id").loc[ids], "stereotype", str(svm_path)
        )

        transformer_hs = align_transformer("hs", split_key, ids, gold_hs, gold_st)
        transformer_st = align_transformer(
            "stereotype", split_key, ids, gold_hs, gold_st
        )
        llm_hs, llm_st = align_llm(split_key, ids, gold_hs, gold_st)

        gold_pairs = [
            pair_string(gold_hs, gold_st, i)
            for i in range(len(ids))
        ]
        transformer_pairs = [
            pair_string(transformer_hs, transformer_st, i)
            for i in range(len(ids))
        ]
        llm_pairs = [
            pair_string(llm_hs, llm_st, i)
            for i in range(len(ids))
        ]

        for predicted_name, predicted_pairs in (
            ("UmBERTo ST seed 42", transformer_pairs),
            ("Qwen 14B Zero-shot", llm_pairs),
        ):
            counts = {combo: predicted_pairs.count(combo) for combo in COMBINATIONS}
            prediction_distribution_rows.append({
                "split": split_name,
                "model": predicted_name,
                **counts,
                "n_samples": len(ids),
            })

        for combo in COMBINATIONS:
            mask = [pair == combo for pair in gold_pairs]
            n = sum(mask)
            if n == 0:
                continue
            transformer_exact = sum(
                mask[i] and transformer_pairs[i] == combo
                for i in range(len(ids))
            )
            llm_exact = sum(
                mask[i] and llm_pairs[i] == combo
                for i in range(len(ids))
            )
            both_correct = sum(
                mask[i]
                and transformer_pairs[i] == combo
                and llm_pairs[i] == combo
                for i in range(len(ids))
            )
            transformer_only = sum(
                mask[i]
                and transformer_pairs[i] == combo
                and llm_pairs[i] != combo
                for i in range(len(ids))
            )
            llm_only = sum(
                mask[i]
                and transformer_pairs[i] != combo
                and llm_pairs[i] == combo
                for i in range(len(ids))
            )
            both_wrong = sum(
                mask[i]
                and transformer_pairs[i] != combo
                and llm_pairs[i] != combo
                for i in range(len(ids))
            )
            rows.append({
                "split": split_name,
                "gold_hs_st": combo,
                "n_samples": n,
                "transformer_exact": transformer_exact,
                "transformer_exact_pct": transformer_exact / n,
                "llm_exact": llm_exact,
                "llm_exact_pct": llm_exact / n,
                "both_correct": both_correct,
                "transformer_only": transformer_only,
                "llm_only": llm_only,
                "both_wrong": both_wrong,
            })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "stereotype_label_combinations.csv"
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

    distribution_path = TABLES_DIR / "stereotype_predicted_distributions.csv"
    distribution_fields = list(prediction_distribution_rows[0].keys())
    with distribution_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=distribution_fields)
        writer.writeheader()
        writer.writerows(prediction_distribution_rows)

    md_path = TABLES_DIR / "stereotype_label_combinations.md"
    md_lines = [
        "# D3 - Combinazioni delle etichette Hate Speech/Stereotype",
        "",
        "| Split | Gold (Hate Speech/Stereotype) | N | UmBERTo esatto | Qwen esatto | "
        "Entrambi esatti | Solo UmBERTo | Solo Qwen | Entrambi errati |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['split']} | {row['gold_hs_st']} | {row['n_samples']} "
            f"| {row['transformer_exact']} ({row['transformer_exact_pct']:.2%}) "
            f"| {row['llm_exact']} ({row['llm_exact_pct']:.2%}) "
            f"| {row['both_correct']} | {row['transformer_only']} "
            f"| {row['llm_only']} | {row['both_wrong']} |"
        )
    md_lines.extend([
        "",
        "Distribuzione delle predizioni, nell'ordine Hate Speech/Stereotype "
        "(00 = 0/0; 01 = 0/1; 10 = 1/0; 11 = 1/1):",
        "",
    ])
    md_lines.append(
        "| Split | Modello | 00 | 01 | 10 | 11 | N |"
    )
    md_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for row in prediction_distribution_rows:
        md_lines.append(
            f"| {row['split']} | {row['model']} | {row['00']} | {row['01']} "
            f"| {row['10']} | {row['11']} | {row['n_samples']} |"
        )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "stereotype_label_combinations.tex"
    tex_lines = [
        "% D3 - Combinazioni delle etichette Hate Speech/Stereotype",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Gold (HS/ST)} & \textbf{N} & "
        r"\textbf{UmB esatto} & \textbf{Qwn esatto} & "
        r"\textbf{Entrambi} & \textbf{Solo T} & "
        r"\textbf{Solo LLM} & \textbf{Entr. err.} \\",
        r"\midrule",
    ]
    for row in rows:
        tex_lines.append(
            f"{row['split']} & {row['gold_hs_st']} & {row['n_samples']} "
            f"& {row['transformer_exact']} "
            f"({row['transformer_exact_pct'] * 100:.2f}\\%) "
            f"& {row['llm_exact']} ({row['llm_exact_pct'] * 100:.2f}\\%) "
            f"& {row['both_correct']} & {row['transformer_only']} "
            f"& {row['llm_only']} & {row['both_wrong']} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Combinazioni gold/predizione nell'ordine Hate Speech/Stereotype per UmBERTo ST seed 42 e Qwen 14B Zero-shot.}",
        r"\label{tab:stereotype_label_combinations}",
        r"\end{table*}",
        "",
    ])
    tex_lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Modello} & \textbf{00} & "
        r"\textbf{01} & \textbf{10} & \textbf{11} & \textbf{N} \\",
        r"\midrule",
    ])
    for row in prediction_distribution_rows:
        tex_lines.append(
            f"{row['split']} & {row['model']} & {row['00']} & {row['01']} "
            f"& {row['10']} & {row['11']} & {row['n_samples']} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Distribuzione delle coppie predette nell'ordine Hate Speech/Stereotype (00=0/0, 01=0/1, 10=1/0, 11=1/1).}",
        r"\label{tab:stereotype_predicted_distributions}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {distribution_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
