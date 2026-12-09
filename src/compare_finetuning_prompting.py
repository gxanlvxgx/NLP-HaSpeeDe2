"""Confrontare le migliori configurazioni fine-tuned e prompted selezionate dalla validation."""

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
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)


def mean(values):
    return sum(values) / len(values)


def sample_std(values):
    avg = mean(values)
    return (sum((value - avg) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def load_json(path):
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def main():
    svm_val = load_json(METRICS_DIR / "baseline_svm_val.json")
    multiseed_val = load_json(METRICS_DIR / "multiseed_transformers_summary.json")
    heldout = load_json(METRICS_DIR / "supervised_heldout_multiseed_summary.json")

    val_llm = {}
    llm_specs = (
        ("Qwen 7B", "qwen2.5_7b"),
        ("Qwen 14B", "qwen2.5_14b-instruct-q4_K_M"),
        ("Minerva 7B", "minerva_7b-q4_K_M-native"),
        ("Velvet 14B", "Almawave_Velvet_14b-q4_K_M"),
    )
    mode_names = {
        "zero_shot": "Zero-shot",
        "few_shot": "Few-shot",
        "cot": "CoT",
    }
    for mode in ("zero_shot", "few_shot", "cot"):
        for model_name, slug in llm_specs:
            path = METRICS_DIR / f"llm_{mode}_{slug}_val_v3.json"
            report = load_json(path)
            val_llm[(model_name, mode)] = {
                "hs": float(report["hs"]["macro_f1"]),
                "stereotype": float(report["stereotype"]["macro_f1"]),
            }

    rows = []
    for task_key, task_name in TASKS:
        svm_val_score = float(
            svm_val["task_a_hs"]["metrics"]["macro_f1"]
            if task_key == "hs"
            else svm_val["task_b_stereotype"]["metrics"]["macro_f1"]
        )

        transformer_candidates = {}
        for config_key, config in multiseed_val["configurations"].items():
            score = float(config["task_a_hs"]["mean"] if task_key == "hs"
                          else config["task_b_st"]["mean"])
            transformer_candidates[config_key] = score
        transformer_config_key = max(
            transformer_candidates, key=transformer_candidates.get
        )
        transformer_val_score = transformer_candidates[transformer_config_key]
        transformer_name = {
            "umberto-commoncrawl-cased-v1_st": "UmBERTo ST",
            "umberto-commoncrawl-cased-v1_mtl": "UmBERTo MTL",
            "umberto-commoncrawl-cased-v1_mtl_preprocessed": "UmBERTo MTL prep",
            "bert-base-italian-xxl-cased_st": "BERT cased ST",
            "bert-base-italian-xxl-cased_mtl": "BERT cased MTL",
            "bert-base-italian-xxl-uncased_st": "BERT uncased ST",
            "bert-base-italian-xxl-uncased_mtl": "BERT uncased MTL",
        }.get(transformer_config_key, transformer_config_key)

        llm_candidates = {
            f"{model_name} ({mode_names[mode]})": scores[task_key]
            for (model_name, mode), scores in val_llm.items()
        }
        llm_name = max(llm_candidates, key=llm_candidates.get)
        llm_val_score = llm_candidates[llm_name]

        systems = (
            ("SVM", "TF-IDF + LinearSVC", svm_val_score),
            ("Transformer", transformer_name, transformer_val_score),
            ("LLM", llm_name, llm_val_score),
        )

        for split_key, split_name in SPLITS:
            split_data = heldout["splits"][split_key]
            svm_heldout = float(split_data["svm"][task_key]["macro_f1"])

            transformer_scores = [
                float(split_data["configurations"][transformer_config_key]["runs"][f"seed_{seed}"][task_key]["macro_f1"])
                for seed in (42, 123, 999)
            ]
            transformer_heldout = mean(transformer_scores)
            transformer_std = sample_std(transformer_scores)

            llm_model_name = llm_name.rsplit(" (", 1)[0]
            llm_mode = llm_name.rsplit(" (", 1)[1].rstrip(")")
            mode_key = {"Zero-shot": "zero_shot", "Few-shot": "few_shot", "CoT": "cot"}[llm_mode]
            model_slug = {
                "Qwen 7B": "qwen2.5_7b",
                "Qwen 14B": "qwen2.5_14b-instruct-q4_K_M",
                "Minerva 7B": "minerva_7b-q4_K_M-native",
                "Velvet 14B": "Almawave_Velvet_14b-q4_K_M",
            }[llm_model_name]
            llm_report = load_json(
                METRICS_DIR / f"llm_{mode_key}_{model_slug}_{split_key}_v3.json"
            )
            llm_heldout = float(llm_report[task_key]["macro_f1"])

            heldout_scores = (
                svm_heldout,
                transformer_heldout,
                llm_heldout,
            )
            heldout_std = (None, transformer_std, None)
            validation_scores = (
                svm_val_score,
                transformer_val_score,
                llm_val_score,
            )

            names = (
                "TF-IDF + LinearSVC",
                transformer_name,
                llm_name,
            )
            for family, system_name, val_score, heldout_score, std in zip(
                ("SVM", "Transformer", "LLM"),
                names,
                validation_scores,
                heldout_scores,
                heldout_std,
            ):
                rows.append({
                    "family": family,
                    "task": task_name,
                    "split": split_name,
                    "system": system_name,
                    "validation_macro_f1": val_score,
                    "heldout_macro_f1": heldout_score,
                    "heldout_std": std,
                })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "fine_tuning_vs_prompting.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else
                     ("" if value is None else value)
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "fine_tuning_vs_prompting.md"
    md_lines = [
        "# C10 - Fine-Tuning vs Prompting",
        "",
        "| Famiglia | Task | Split | Sistema migliore da Validation | "
        "Validation Macro-F1 | Test Macro-F1 | Std test |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in rows:
        std = f"{row['heldout_std']:.4f}" if row["heldout_std"] is not None else "n/a"
        md_lines.append(
            f"| {row['family']} | {row['task']} | {row['split']} "
            f"| {row['system']} | {row['validation_macro_f1']:.4f} "
            f"| {row['heldout_macro_f1']:.4f} | {std} |"
        )
    md_lines.extend([
        "",
        "Nota: il sistema miglior viene selezionato indipendentemente per ciascuna famiglia "
        "in base alla Macro-F1 combinata o al task specifico sulla validation.",
        "Gli LLM non usano fine-tuning sul task; i Transformer sono mediati su tre seed. "
        "`n/a` indica una run singola, per la quale la deviazione standard non è applicabile.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "fine_tuning_vs_prompting.tex"
    tex_lines = [
        "% C10 - Fine-Tuning vs Prompting",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llllrrr}",
        r"\toprule",
        r"\textbf{Famiglia} & \textbf{Task} & \textbf{Split} & "
        r"\textbf{Sistema in Val.} & "
        r"\textbf{Macro-F1 Val.} & \textbf{Macro-F1 Test} & "
        r"\textbf{Std test} \\",
        r"\midrule",
    ]
    for row in rows:
        std = f"{row['heldout_std']:.4f}" if row["heldout_std"] is not None else r"\text{n/a}"
        tex_lines.append(
            f"{row['family']} & {row['task']} & {row['split']} "
            f"& {row['system']} & {row['validation_macro_f1']:.4f} "
            f"& {row['heldout_macro_f1']:.4f} & {std} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Confronto fine-tuning vs prompting per Hate Speech e Stereotype. Std è la deviazione standard campionaria sui seed; n/a indica una run singola.}",
        r"\label{tab:fine_tuning_vs_prompting}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")


if __name__ == "__main__":
    main()
