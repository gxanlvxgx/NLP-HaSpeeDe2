"""Selezionare un campione riproducibile di 40 esempi per l'analisi qualitativa."""

import csv
import random
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = Path(
    r"C:\Users\kevin\\Downloads\NLP-Project-final-results\resultsfinal\predictions"
)
TABLES_DIR = ROOT / "results" / "tables"
RANDOM_SEED = 42
SAMPLE_SIZE = 40
CATEGORY_SIZE = 10

SPLITS = (
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)

TRANSFORMER_FILES = {
    "hs": "umberto-commoncrawl-cased-v1_hs_seed_42_{split}.tsv",
    "stereotype": "umberto-commoncrawl-cased-v1_stereotype_seed_42_{split}.tsv",
}
LLM_FILE = "llm_zero_shot_qwen2.5_14b-instruct-q4_K_M_{split}_v3.tsv"


def binary_series(frame, column, source):
    values = pd.to_numeric(frame[column], errors="raise")
    if not values.isin((0, 1)).all():
        raise ValueError(f"{source} has values outside 0/1 in {column}")
    return values.to_numpy(dtype=int)


def load_model_split(split_key):
    svm_path = PREDICTIONS_DIR / f"baseline_svm_{split_key}.tsv"
    svm = pd.read_csv(svm_path, sep="\t", dtype={"id": "string"})
    required = {"id", "text", "hs", "stereotype"}
    missing = required.difference(svm.columns)
    if missing:
        raise ValueError(f"{svm_path} missing columns: {sorted(missing)}")
    if svm["id"].isna().any() or svm["id"].duplicated().any():
        raise ValueError(f"{svm_path} has missing or duplicate IDs")

    ids = svm["id"].tolist()
    indexed = svm.set_index("id").loc[ids]
    gold_hs = binary_series(indexed, "hs", str(svm_path))
    gold_st = binary_series(indexed, "stereotype", str(svm_path))

    prediction_frames = {}
    for task_key, template in TRANSFORMER_FILES.items():
        path = PREDICTIONS_DIR / template.format(split=split_key)
        frame = pd.read_csv(path, sep="\t", dtype={"id": "string"})
        required = {"id", "text", task_key, f"pred_{task_key}"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        if frame["id"].isna().any() or frame["id"].duplicated().any():
            raise ValueError(f"{path} has missing or duplicate IDs")
        indexed_frame = frame.set_index("id").loc[ids]
        gold = binary_series(indexed_frame, task_key, str(path))
        expected = gold_hs if task_key == "hs" else gold_st
        if not (gold == expected).all():
            raise ValueError(f"{path} gold labels do not match by ID")
        prediction_frames[task_key] = binary_series(
            indexed_frame, f"pred_{task_key}", str(path)
        )

    llm_path = PREDICTIONS_DIR / LLM_FILE.format(split=split_key)
    llm = pd.read_csv(llm_path, sep="\t", dtype={"id": "string"})
    required = {"id", "hs", "stereotype", "pred_hs", "pred_stereotype"}
    missing = required.difference(llm.columns)
    if missing:
        raise ValueError(f"{llm_path} missing columns: {sorted(missing)}")
    if llm["id"].isna().any() or llm["id"].duplicated().any():
        raise ValueError(f"{llm_path} has missing or duplicate IDs")
    llm_indexed = llm.set_index("id").loc[ids]
    llm_gold_hs = binary_series(llm_indexed, "hs", str(llm_path))
    llm_gold_st = binary_series(llm_indexed, "stereotype", str(llm_path))
    if not (llm_gold_hs == gold_hs).all() or not (llm_gold_st == gold_st).all():
        raise ValueError(f"{llm_path} gold labels do not match by ID")
    llm_hs = binary_series(llm_indexed, "pred_hs", str(llm_path))
    llm_st = binary_series(llm_indexed, "pred_stereotype", str(llm_path))

    records = []
    texts = indexed["text"].fillna("").astype(str)
    for i, sample_id in enumerate(ids):
        transformer_exact = (
            prediction_frames["hs"][i] == gold_hs[i]
            and prediction_frames["stereotype"][i] == gold_st[i]
        )
        llm_exact = llm_hs[i] == gold_hs[i] and llm_st[i] == gold_st[i]

        if transformer_exact and llm_exact:
            category = "both_correct"
        elif transformer_exact and not llm_exact:
            category = "transformer_only_correct"
        elif llm_exact and not transformer_exact:
            category = "llm_only_correct"
        else:
            category = "both_wrong"

        records.append({
            "id": sample_id,
            "split_key": split_key,
            "text": texts.iloc[i],
            "gold_hs": int(gold_hs[i]),
            "gold_stereotype": int(gold_st[i]),
            "transformer_hs": int(prediction_frames["hs"][i]),
            "transformer_stereotype": int(prediction_frames["stereotype"][i]),
            "llm_hs": int(llm_hs[i]),
            "llm_stereotype": int(llm_st[i]),
            "category": category,
        })
    return records


def balanced_sample(records):
    rng = random.Random(RANDOM_SEED)
    selected = []

    categories = (
        "both_correct",
        "transformer_only_correct",
        "llm_only_correct",
        "both_wrong",
    )
    for category in categories:
        pool = [row for row in records if row["category"] == category]
        if len(pool) < CATEGORY_SIZE:
            raise ValueError(
                f"Category {category} has only {len(pool)} candidates "
                f"for required {CATEGORY_SIZE}"
            )

        category_selected = []
        # 5 Twitter and 5 News in each category.
        for split_key in ("test_tw", "test_news"):
            split_pool = [row for row in pool if row["split_key"] == split_key]
            if len(split_pool) < 5:
                raise ValueError(
                    f"Category {category}, split {split_key} has only "
                    f"{len(split_pool)} candidates"
                )
            rng.shuffle(split_pool)
            category_selected.extend(split_pool[:5])

        selected.extend(category_selected)

    rng.shuffle(selected)
    for rank, row in enumerate(selected, start=1):
        row["rank"] = rank
    return selected


def latex_escape(text):
    escapes = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(
        escapes.get(character, f"[U+{ord(character):04X}]" if ord(character) > 0xFFFF else character)
        for character in str(text)
    )


def main():
    records = []
    split_labels = dict(SPLITS)
    for split_key, _ in SPLITS:
        records.extend(load_model_split(split_key))

    if len(records) == 0:
        raise ValueError("No candidate records found")
    selected = balanced_sample(records)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "selected_error_examples.csv"
    fieldnames = [
        "rank", "id", "split_key", "category", "text",
        "gold_hs", "gold_stereotype",
        "transformer_hs", "transformer_stereotype",
        "llm_hs", "llm_stereotype",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    md_path = TABLES_DIR / "selected_error_examples.md"
    md_lines = [
        "# D5 - Campione riproducibile di 40 esempi",
        "",
        f"Seed: `{RANDOM_SEED}`.",
        "",
        "Bilanciamento: 10 esempi per ciascuna delle quattro categorie;",
        "per categoria, 5 Twitter e 5 News. La selezione usa la coppia",
        "Hate Speech/Stereotype completa per UmBERTo ST seed 42 e Qwen 14B Zero-shot.",
        "",
        "| Rank | Split | Categoria | ID | Testo | Gold (Hate Speech/Stereotype) | UmBERTo (Hate Speech/Stereotype) | Qwen (Hate Speech/Stereotype) |",
        "| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in selected:
        md_lines.append(
            f"| {row['rank']} | {split_labels[row['split_key']]} "
            f"| {row['category']} | {row['id']} "
            f"| {row['text'].replace('|', r'\\|')} "
            f"| {row['gold_hs']}{row['gold_stereotype']} "
            f"| {row['transformer_hs']}{row['transformer_stereotype']} "
            f"| {row['llm_hs']}{row['llm_stereotype']} |"
        )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "selected_error_examples.tex"
    tex_lines = [
        "% D5 - Campione riproducibile di 40 esempi",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{rlllp{7cm}lll}",
        r"\toprule",
        r"\textbf{Rank} & \textbf{Split} & \textbf{Categoria} & "
        r"\textbf{ID} & \textbf{Testo} & \textbf{Gold} & "
        r"\textbf{UmBERTo} & \textbf{Qwen} \\",
        r"\midrule",
    ]
    for row in selected:
        text = latex_escape(row["text"])
        pair_labels = (
            f"{row['gold_hs']}{row['gold_stereotype']}",
            f"{row['transformer_hs']}{row['transformer_stereotype']}",
            f"{row['llm_hs']}{row['llm_stereotype']}",
        )
        tex_lines.append(
            f"{row['rank']} & {split_labels[row['split_key']]} & "
            f"{latex_escape(row['category'])} & {row['id']} & {text} & "
            f"{pair_labels[0]} & {pair_labels[1]} & {pair_labels[2]} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Campione di 40 esempi per error analysis (seed 42). Le coppie gold e predette sono nell'ordine Hate Speech/Stereotype.}",
        r"\label{tab:selected_error_examples}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Selezionati {len(selected)} esempi:")
    print(f" - {csv_path}")
    print(f" - {md_path}")
    print(f" - {tex_path}")


if __name__ == "__main__":
    main()
