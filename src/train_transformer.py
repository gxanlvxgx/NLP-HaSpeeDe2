"""
Experiment 2: Supervised Transformer Fine-Tuning for EVALITA 2020 HaSpeeDe-2.
Supports:
  - Musixmatch/umberto-commoncrawl-cased-v1
  - dbmdz/bert-base-italian-xxl-cased
  - dbmdz/bert-base-italian-xxl-uncased
Evaluates both Task A (Hate Speech) and Task B (Stereotype) using official Macro-F1.
"""

import os
import json
import argparse
import inspect
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)
from datasets import Dataset

from evaluate import compute_official_metrics, print_metrics_summary

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results/metrics"
PREDICTIONS_DIR = "results/predictions"
CHECKPOINTS_DIR = "checkpoints"


def load_data_as_hf_datasets(target_col: str):
    """Loads processed splits and wraps them into Hugging Face Dataset format."""
    train_path = os.path.join(PROCESSED_DIR, "train_split.tsv")
    val_path = os.path.join(PROCESSED_DIR, "val_split.tsv")

    df_train = pd.read_csv(train_path, sep="\t")
    df_val = pd.read_csv(val_path, sep="\t")

    # Select input text and the target label
    df_train = df_train[["text", target_col]].rename(columns={target_col: "label"})
    df_val = df_val[["text", target_col]].rename(columns={target_col: "label"})

    df_train["text"] = df_train["text"].fillna("").astype(str)
    df_val["text"] = df_val["text"].fillna("").astype(str)
    df_train["label"] = df_train["label"].astype(int)
    df_val["label"] = df_val["label"].astype(int)

    train_ds = Dataset.from_pandas(df_train)
    val_ds = Dataset.from_pandas(df_val)

    return train_ds, val_ds


def compute_metrics_wrapper(eval_pred):
    """Adapter function for Hugging Face Trainer to log official Macro-F1."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    
    # We use our centralized evaluate module
    report = compute_official_metrics(labels, preds, task_name="Validation")
    return {
        "macro_f1": report["macro_f1"],
        "accuracy": report["accuracy"],
        "class_0_f1": report["class_0"]["f1"],
        "class_1_f1": report["class_1"]["f1"],
    }


def train_and_evaluate(
    model_name: str,
    target_col: str,
    task_name: str,
    learning_rate: float = 2e-5,
    batch_size: int = 32,
    epochs: int = 4,
    seed: int = 42,
):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'=' * 65}")
    print(f"TRAINING: {model_name} | TASK: {task_name.upper()} | DEVICE: {device}")
    print(f"{'=' * 65}")

    train_ds, val_ds = load_data_as_hf_datasets(target_col)

    print(f"[*] Loading tokenizer for: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_func(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    print("[*] Tokenizing train and validation sets...")
    train_encoded = train_ds.map(tokenize_func, batched=True)
    val_encoded = val_ds.map(tokenize_func, batched=True)

    print(f"[*] Initializing Sequence Classification Model ({model_name})...")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # Safe folder name for checkpoints
    model_slug = model_name.split("/")[-1]
    output_dir = os.path.join(CHECKPOINTS_DIR, f"{model_slug}_{target_col}_seed_{seed}")

    # Support both older and newer Transformers 4.x argument names.
    strategy_arg = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters
        else "evaluation_strategy"
    )
    training_args = TrainingArguments(
        output_dir=output_dir,
        **{strategy_arg: "epoch"},
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=50,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        seed=seed,
        data_seed=seed,
        report_to="none",
    )

    tokenizer_arg = (
        "processing_class"
        if "processing_class" in inspect.signature(Trainer.__init__).parameters
        else "tokenizer"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_encoded,
        eval_dataset=val_encoded,
        **{tokenizer_arg: tokenizer},
        compute_metrics=compute_metrics_wrapper,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("[*] Starting model fine-tuning...")
    trainer.train()

    # Trainer has restored the best checkpoint selected on validation Macro-F1.
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError("No best checkpoint was selected during training.")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[+] Best model saved to: {output_dir}")
    print(f"[+] Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"[+] Best validation Macro-F1: {trainer.state.best_metric}")

    print("[*] Evaluating best model on validation split...")

    # Generate full metrics breakdown
    predictions = trainer.predict(val_encoded)
    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids
    detailed_report = compute_official_metrics(labels, preds, task_name=f"{model_name} on {task_name}")

    detailed_report["training_config"] = {
        "model_name": model_name,
        "target_col": target_col,
        "seed": seed,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "max_epochs": epochs,
        "max_length": 128,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "early_stopping_patience": 2,
        "fp16": bool(training_args.fp16),
        "device": str(training_args.device),
        "optimizer": training_args.optim.value,
        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
        "train_samples": len(train_ds),
        "validation_samples": len(val_ds),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_macro_f1": float(trainer.state.best_metric),
        "saved_model_dir": output_dir,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "versions": {name: version(name) for name in (
            "torch", "transformers", "datasets", "accelerate", "scikit-learn"
        )},
    }

    print_metrics_summary(detailed_report)

    validation_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val_split.tsv"), sep="\t")
    prediction_frame = validation_df[["id", "text", "hs", "stereotype"]].copy()
    if len(preds) != len(prediction_frame) or not np.array_equal(
        labels, prediction_frame[target_col].to_numpy()
    ):
        raise RuntimeError("Validation predictions and gold labels are not aligned.")
    prediction_frame[f"pred_{target_col}"] = preds
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    predictions_file = os.path.join(
        PREDICTIONS_DIR,
        f"{model_name.split('/')[-1]}_{target_col}_seed_{seed}_val.tsv",
    )
    prediction_frame.to_csv(predictions_file, sep="\t", index=False)
    print(f"[+] Predictions successfully exported to: {predictions_file}")

    return detailed_report


def main():
    parser = argparse.ArgumentParser(description="Transformer Fine-Tuning for HaSpeeDe-2")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Musixmatch/umberto-commoncrawl-cased-v1",
        choices=[
            "Musixmatch/umberto-commoncrawl-cased-v1",
            "dbmdz/bert-base-italian-xxl-cased",
            "dbmdz/bert-base-italian-xxl-uncased",
        ],
        help="Pretrained Hugging Face model identifier",
    )
    parser.add_argument("--task", type=str, default="both", choices=["hs", "stereotype", "both"],
                        help="Target task: 'hs' (Task A), 'stereotype' (Task B), or 'both'")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size per device")
    parser.add_argument("--epochs", type=int, default=4, help="Maximum number of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    tasks_to_run = []
    if args.task in ["hs", "both"]:
        tasks_to_run.append(("hs", "Task A - Hate Speech"))
    if args.task in ["stereotype", "both"]:
        tasks_to_run.append(("stereotype", "Task B - Stereotype"))

    model_slug = args.model_name.split("/")[-1]
    all_results = {}

    for target_col, task_name in tasks_to_run:
        report = train_and_evaluate(
            model_name=args.model_name,
            target_col=target_col,
            task_name=task_name,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
        )
        all_results[target_col] = report

    # Export results
    out_file = os.path.join(RESULTS_DIR, f"{model_slug}_seed_{args.seed}_{args.task}_val.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)

    print(f"\n[+] Validation evaluation successfully exported to: {out_file}")


if __name__ == "__main__":
    main()