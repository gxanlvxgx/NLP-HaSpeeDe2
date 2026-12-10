"""Analizzare la coerenza euristica delle spiegazioni CoT con le predizioni."""

import csv
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = Path(
    r"C:\Users\kevin\Downloads\NLP-Project-final-results\resultsfinal\predictions"
)
TABLES_DIR = ROOT / "results" / "tables"
SAMPLE_PATH = TABLES_DIR / "selected_error_examples.csv"

COT_FILES = {
    "test_tw": "llm_cot_qwen2.5_14b-instruct-q4_K_M_test_tw_v3.tsv",
    "test_news": "llm_cot_qwen2.5_14b-instruct-q4_K_M_test_news_v3.tsv",
}
SPLIT_LABELS = {
    "test_tw": "Test Twitter",
    "test_news": "Test News",
}

POSITIVE_MARKERS = (
    r"\b(?:ostile|odio|odio[sz]o|offensiv[oa]|dispregiativ[oa]|"
    r"generalizzazion[e|i]|stereotip|diffamator[io]|discriminatori[oa])\b",
)
NEGATIVE_MARKERS = (
    r"\b(?:non (?:ostile|offensiv[oa]|dispregiativ[oa]|diffamator[io]|"
    r"discriminatori[oa])|non esprime|neutr[oa|e]|privo di|"
    r"senza (?:contenuto|contenuti) ostil[io])\b",
)


def stance(text):
    lower = str(text or "").lower()
    positive = any(re.search(pattern, lower, re.IGNORECASE) for pattern in POSITIVE_MARKERS)
    negative = any(re.search(pattern, lower, re.IGNORECASE) for pattern in NEGATIVE_MARKERS)
    if positive and not negative:
        return 1
    if negative and not positive:
        return 0
    if not lower.strip():
        return None
    return 0 if "contiene un linguaggio neutrale" in lower else None


def main():
    sample = pd.read_csv(SAMPLE_PATH)
    records = []
    cot_frames = {}
    for split_key, filename in COT_FILES.items():
        path = PREDICTIONS_DIR / filename
        frame = pd.read_csv(path, sep="\t", dtype={"id": "string"})
        required = {
            "id", "text", "hs", "stereotype",
            "pred_hs", "pred_stereotype", "reasoning",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        cot_frames[split_key] = frame.set_index("id")

    for row in sample.itertuples(index=False):
        split_key = row.split_key
        frame = cot_frames[split_key]
        if str(row.id) not in frame.index:
            raise ValueError(f"CoT frame missing selected ID {row.id}")
        cot = frame.loc[str(row.id)]
        reasoning = str(cot["reasoning"] or "").strip()
        hs_stance = stance(reasoning)

        pred_hs = int(cot["pred_hs"])
        pred_st = int(cot["pred_stereotype"])
        gold_hs = int(cot["hs"])
        gold_st = int(cot["stereotype"])

        if not reasoning:
            coherence = "missing"
        elif hs_stance is None:
            coherence = "ambiguous"
        elif hs_stance == pred_hs:
            coherence = "coherent"
        else:
            coherence = "incoherent"

        records.append({
            "rank": int(row.rank),
            "id": str(row.id),
            "split": SPLIT_LABELS[split_key],
            "category": row.category,
            "gold_hs_st": f"{gold_hs}{gold_st}",
            "cot_pred_hs_st": f"{pred_hs}{pred_st}",
            "cot_reasoning_hs_stance": "none" if hs_stance is None else str(hs_stance),
            "coherence": coherence,
            "reasoning": reasoning,
        })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "cot_reasoning_analysis.csv"
    fieldnames = list(records[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    sample = pd.read_csv(SAMPLE_PATH)
    records_by_rank = {record["rank"]: record for record in records}
    error_analysis_path = TABLES_DIR / "error_analysis.csv"
    error_fields = [
        "rank", "id", "split_key", "category", "text",
        "gold_hs", "gold_stereotype",
        "transformer_hs", "transformer_stereotype",
        "llm_hs", "llm_stereotype",
        "cot_pred_hs_st", "cot_reasoning_hs_stance", "coherence", "reasoning",
    ]
    with error_analysis_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=error_fields)
        writer.writeheader()
        for row in sample.itertuples(index=False):
            record = records_by_rank[int(row.rank)]
            writer.writerow({
                "rank": int(row.rank),
                "id": str(row.id),
                "split_key": row.split_key,
                "category": row.category,
                "text": row.text,
                "gold_hs": int(row.gold_hs),
                "gold_stereotype": int(row.gold_stereotype),
                "transformer_hs": int(row.transformer_hs),
                "transformer_stereotype": int(row.transformer_stereotype),
                "llm_hs": int(row.llm_hs),
                "llm_stereotype": int(row.llm_stereotype),
                "cot_pred_hs_st": record["cot_pred_hs_st"],
                "cot_reasoning_hs_stance": record["cot_reasoning_hs_stance"],
                "coherence": record["coherence"],
                "reasoning": record["reasoning"],
            })

    md_path = TABLES_DIR / "cot_reasoning_analysis.md"
    md_lines = [
        "# D6 - Coerenza delle spiegazioni CoT",
        "",
        "| Coerenza | N |",
        "| :--- | :---: |",
    ]
    counts = {coherence: 0 for coherence in (
        "coherent", "incoherent", "ambiguous", "missing"
    )}
    for record in records:
        counts[record["coherence"]] += 1
    for coherence in ("coherent", "incoherent", "ambiguous", "missing"):
        md_lines.append(f"| {coherence} | {counts[coherence]} |")

    md_lines.extend([
        "",
        "| Rank | Split | Categoria | Gold (Hate Speech/Stereotype) | "
        "CoT prediction (Hate Speech/Stereotype) | "
        "Hate Speech stance | Coerenza |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :--- |",
    ])
    for record in records:
        md_lines.append(
            f"| {record['rank']} | {record['split']} | {record['category']} "
            f"| {record['gold_hs_st']} | {record['cot_pred_hs_st']} "
            f"| {record['cot_reasoning_hs_stance']} | {record['coherence']} |"
        )

    md_lines.extend([
        "",
        "Nota: le coppie sono nell'ordine Hate Speech/Stereotype. L'euristica usa "
        "marker lessicali italiani per la stance Hate Speech "
        "(ostile/diffamatoria vs non ostile/neutrale). Non analizza semanticamente "
        "la coerenza di ciascuna spiegazione né distingue causa/effetto nelle frasi.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "cot_reasoning_analysis.tex"
    tex_lines = [
        "% D6 - Coerenza delle spiegazioni CoT",
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"\textbf{Coerenza} & \textbf{N} \\",
        r"\midrule",
    ]
    for coherence in ("coherent", "incoherent", "ambiguous", "missing"):
        tex_lines.append(f"{coherence} & {counts[coherence]} \\\\")
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Conteggi della coerenza euristica nel campione bilanciato di 40 esempi.}",
        r"\label{tab:cot_reasoning_counts}",
        r"\end{table}",
        "",
    ])
    tex_lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{rlllrrl}",
        r"\toprule",
        r"\textbf{Rank} & \textbf{Split} & \textbf{Categoria} & "
        r"\textbf{Gold (HS/ST)} & "
        r"\textbf{Pred. CoT (HS/ST)} & "
        r"\textbf{Stance HS} & \textbf{Coerenza} \\",
        r"\midrule",
    ])
    for record in records:
        category = record["category"].replace("_", r"\_")
        tex_lines.append(
            f"{record['rank']} & {record['split']} & "
            f"{category} "
            f"& {record['gold_hs_st']} & {record['cot_pred_hs_st']} "
            f"& {record['cot_reasoning_hs_stance']} & "
            f"{record['coherence']} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Coerenza euristica delle spiegazioni CoT nel campione bilanciato di 40 esempi; le coppie sono nell'ordine Hate Speech/Stereotype.}",
        r"\label{tab:cot_reasoning_analysis}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(
        f"[+] Creati:\n - {csv_path}\n - {md_path}\n "
        f"- {tex_path}\n - {error_analysis_path}"
    )


if __name__ == "__main__":
    main()
