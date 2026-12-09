"""Generare confusion matrix per i modelli di riferimento."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = Path(
    r"C:\Users\kevin\Downloads\NLP-Project-final-results\resultsfinal\predictions"
)
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

SPLITS = (
    ("test_tw", "Test Twitter"),
    ("test_news", "Test News"),
)
TASKS = (
    ("hs", "Hate Speech"),
    ("stereotype", "Stereotype"),
)

MODELS = (
    (
        "SVM",
        "baseline_svm_{split}.tsv",
    ),
    (
        "UmBERTo ST seed 42",
        "umberto-commoncrawl-cased-v1_{task}_seed_42_{split}.tsv",
    ),
    (
        "UmBERTo MTL seed 42",
        "multitask_umberto-commoncrawl-cased-v1_seed_42_{split}.tsv",
    ),
    (
        "Qwen 14B Zero-shot",
        "llm_zero_shot_qwen2.5_14b-instruct-q4_K_M_{split}_v3.tsv",
    ),
)


def align_model_predictions(model_name, filename_template, split, task, ids, gold):
    path = PREDICTIONS_DIR / filename_template.format(split=split, task=task)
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
    if set(indexed.index) != set(ids):
        raise ValueError(f"{path} IDs do not match reference split")
    indexed = indexed.loc[ids]

    aligned_gold = pd.to_numeric(indexed[task], errors="raise").to_numpy(dtype=int)
    if not (aligned_gold == gold).all():
        raise ValueError(f"{path} gold labels do not match by ID")
    predictions = pd.to_numeric(
        indexed[f"pred_{task}"], errors="raise"
    ).to_numpy(dtype=int)
    if not set(predictions).issubset({0, 1}):
        raise ValueError(f"{path} predictions outside 0/1")
    return predictions


def confusion_matrix(gold, predictions):
    matrix = [
        [
            int(((gold == 0) & (predictions == 0)).sum()),
            int(((gold == 0) & (predictions == 1)).sum()),
        ],
        [
            int(((gold == 1) & (predictions == 0)).sum()),
            int(((gold == 1) & (predictions == 1)).sum()),
        ],
    ]
    return matrix


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    aggregate_matrices = {}

    for split_key, split_name in SPLITS:
        svm_path = PREDICTIONS_DIR / f"baseline_svm_{split_key}.tsv"
        svm = pd.read_csv(svm_path, sep="\t", dtype={"id": "string"})
        if svm["id"].isna().any() or svm["id"].duplicated().any():
            raise ValueError(f"{svm_path} has missing or duplicate IDs")
        ids = svm["id"].tolist()

        for task_key, task_name in TASKS:
            svm_indexed = svm.set_index("id").loc[ids]
            gold = pd.to_numeric(
                svm_indexed[task_key], errors="raise"
            ).to_numpy(dtype=int)

            fig, axes = plt.subplots(
                2,
                2,
                figsize=(11, 8),
                constrained_layout=True,
            )

            for model_index, (model_name, filename_template) in enumerate(MODELS):
                predictions = align_model_predictions(
                    model_name,
                    filename_template,
                    split_key,
                    task_key,
                    ids,
                    gold,
                )
                matrix = confusion_matrix(gold, predictions)
                aggregate_matrices[(split_name, task_name, model_name)] = matrix

                tn, fp = matrix[0]
                fn, tp = matrix[1]
                rows.append({
                    "split": split_name,
                    "task": task_name,
                    "model": model_name,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "n_samples": len(gold),
                    "accuracy": (tn + tp) / len(gold),
                })

                ax = axes.flat[model_index]
                sns.heatmap(
                    matrix,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    cbar=False,
                    square=True,
                    xticklabels=("0", "1"),
                    yticklabels=("0", "1"),
                    ax=ax,
                    linewidths=0.5,
                    linecolor="white",
                )
                ax.set_title(model_name)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Gold")

            fig.suptitle(f"Confusion Matrix - {split_name} - {task_name}")
            png_path = FIGURES_DIR / f"confusion_{split_key}_{task_key}.png"
            pdf_path = FIGURES_DIR / f"confusion_{split_key}_{task_key}.pdf"
            fig.savefig(png_path, dpi=300, bbox_inches="tight")
            fig.savefig(pdf_path, bbox_inches="tight")
            plt.close(fig)

    csv_path = TABLES_DIR / "confusion_matrices.csv"
    fieldnames = [
        "split", "task", "model", "tn", "fp", "fn", "tp",
        "n_samples", "accuracy",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in row.items()
            })

    md_path = TABLES_DIR / "confusion_matrices.md"
    md_lines = [
        "# E5 - Confusion Matrix",
        "",
        "| Split | Task | Modello | TN | FP | FN | TP | N | Accuracy |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['split']} | {row['task']} | {row['model']} "
            f"| {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} "
            f"| {row['n_samples']} | {row['accuracy']:.4f} |"
        )
    md_lines.extend([
        "",
        "Nota: TN = vero negativo, FP = falso positivo, FN = falso negativo, ",
        "TP = vero positivo. 0 = non Hate Speech/non Stereotype; ",
        "1 = classe positiva.",
        "",
    ])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tex_path = TABLES_DIR / "confusion_matrices.tex"
    tex_lines = [
        "% E5 - Confusion matrices",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lllrrrrrr}",
        r"\topplus",
    ]
    tex_lines.extend([
        r"\textbf{Split} & \textbf{Task} & \textbf{Modello} & "
        r"\textbf{TN} & \textbf{FP} & \textbf{FN} & "
        r"\textbf{TP} & \textbf{N} & \textbf{Accuracy} \\",
        r"\midrule",
    ])
    for row in rows:
        tex_lines.append(
            f"{row['split']} & {row['task']} & {row['model']} "
            f"& {row['tn']} & {row['fp']} & {row['fn']} & {row['tp']} "
            f"& {row['n_samples']} & {row['accuracy']:.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Matrici di confusione per Hate Speech e Stereotype sui test Twitter e News.}",
        r"\label{tab:confusion_matrices}",
        r"\end{table*}",
        "",
    ])
    tex_path.write_text(
        "\n".join(tex_lines).replace(r"\topplus", r"\toprule"),
        encoding="utf-8",
    )

    print(f"[+] Creati:\n - {csv_path}\n - {md_path}\n - {tex_path}")
    print("[+] PNG/PDF generati in results/figures/")


if __name__ == "__main__":
    main()
