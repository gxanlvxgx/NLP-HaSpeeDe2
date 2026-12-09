"""Confrontare i migliori modelli locali con i risultati ufficiali HaSpeeDe-2."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HELDOUT_PATH = ROOT / "results" / "metrics" / "supervised_heldout_multiseed_summary.json"
TABLES_DIR = ROOT / "results" / "tables"

TASKS = {
    "hs": "Hate Speech",
    "stereotype": "Stereotype",
}

CONFIG_NAMES = {
    "umberto-commoncrawl-cased-v1_st": "UmBERTo (ST)",
    "bert-base-italian-xxl-cased_st": "BERT cased (ST)",
    "bert-base-italian-xxl-uncased_st": "BERT uncased (ST)",
    "umberto-commoncrawl-cased-v1_mtl": "UmBERTo (MTL)",
    "bert-base-italian-xxl-cased_mtl": "BERT cased (MTL)",
    "bert-base-italian-xxl-uncased_mtl": "BERT uncased (MTL)",
    "umberto-commoncrawl-cased-v1_mtl_preprocessed": "UmBERTo (MTL prep)",
}

OFFICIAL = {
    ("hs", "test_tw"): {"score": 0.8088, "team": "TheNorth_2"},
    ("hs", "test_news"): {"score": 0.7744, "team": "CHILab_1"},
    ("stereotype", "test_tw"): {"score": 0.7719, "team": "TheNorth_1"},
    ("stereotype", "test_news"): {"score": 0.7203, "team": "CHILab_1"},
}

SPLIT_NAMES = {
    "test_tw": "Test Twitter",
    "test_news": "Test News",
}


def mean(values):
    return sum(values) / len(values)


def sample_std(values):
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return (sum((value - avg) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def main():
    with HELDOUT_PATH.open("r", encoding="utf-8") as source:
        heldout = json.load(source)

    rows = []
    for task_key, task_name in TASKS.items():
        for split_key, split_name in SPLIT_NAMES.items():
            configs = heldout["splits"][split_key]["configurations"]
            candidates = []
            for config_key, config in configs.items():
                if task_key not in ("hs", "stereotype"):
                    continue
                scores = [
                    config["runs"][f"seed_{seed}"][task_key]["macro_f1"]
                    for seed in (42, 123, 999)
                ]
                candidates.append({
                    "config_key": config_key,
                    "scores": scores,
                    "mean": mean(scores),
                    "std": sample_std(scores),
                })

            best = max(candidates, key=lambda candidate: candidate["mean"])
            official = OFFICIAL[(task_key, split_key)]
            rows.append({
                "task": task_name,
                "split": split_name,
                "our_model": CONFIG_NAMES[best["config_key"]],
                "our_mean": best["mean"],
                "our_std": best["std"],
                "seed_42": best["scores"][0],
                "seed_123": best["scores"][1],
                "seed_999": best["scores"][2],
                "official_team": official["team"],
                "official_macro_f1": official["score"],
                "delta": best["mean"] - official["score"],
            })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = TABLES_DIR / "sota_comparison.csv"
    fieldnames = [
        "task", "split", "our_model", "our_mean", "our_std",
        "seed_42", "seed_123", "seed_999", "official_team",
        "official_macro_f1", "delta",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{value:.4f}" if isinstance(value, float) else value)
                             for key, value in row.items()})

    md_path = TABLES_DIR / "sota_comparison.md"
    md_lines = [
        "# Confronto con lo stato dell'arte ufficiale HaSpeeDe-2",
        "",
        "| Task | Split | Miglior configurazione locale | Media ± Std (3 seed) | SOTA ufficiale | Modello SOTA | Delta locale - SOTA |",
        "| :--- | :--- | :--- | :---: | :---: | :--- | :---: |",
    ]
    for row in rows:
        delta = f"{row['delta']:+.4f}"
        md_lines.append(
            f"| {row['task']} | {row['split']} | {row['our_model']} "
            f"| {row['our_mean']:.4f} ± {row['our_std']:.4f} "
            f"| {row['official_macro_f1']:.4f} | {row['official_team']} | {delta} |"
        )
    md_lines.extend([
        "",
        "Nota: i valori locali sono medie Macro-F1 su seed 42, 123 e 999 sul test ufficiale "
        "Twitter/News. Il confronto è descrittivo: i punteggi ufficiali provengono da submission "
        "diverse e non sono stati sottoposti nello stesso esperimento a test statistico.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "sota_comparison.tex"
    tex_lines = [
        "% Confronto con lo stato dell'arte ufficiale HaSpeeDe-2",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcclc}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Split} & \textbf{Config. locale} & "
        r"\textbf{Media loc. $\pm$ Std} & "
        r"\textbf{Macro-F1 SOTA} & \textbf{Modello SOTA} & "
        r"\textbf{$\Delta$ loc.-SOTA} \\",
        r"\midrule",
    ]
    for row in rows:
        our_model = row["our_model"].replace("&", r"\&")
        official_team = row["official_team"].replace("_", r"\_")
        tex_lines.append(
            f"{row['task']} & {row['split']} & {our_model} "
            f"& {row['our_mean']:.4f} $\\pm$ {row['our_std']:.4f} "
            f"& {row['official_macro_f1']:.4f} & {official_team} "
            f"& {row['delta']:+.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Confronto per Hate Speech e Stereotype tra i migliori risultati locali e i massimi ufficiali EVALITA 2020 (Macro-F1).}",
        r"\label{tab:sota_comparison}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
