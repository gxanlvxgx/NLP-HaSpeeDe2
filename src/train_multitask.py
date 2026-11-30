"""
Multi-Task Learning (MTL) Experiment for EVALITA 2020 HaSpeeDe-2.
Architecture: Shared Transformer Backbone + Dual Task Classification Heads.
Supports optional social media text preprocessing.
"""

import os
import json
import argparse
import re
import time
import hashlib
from importlib.metadata import version
from typing import Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup, set_seed

from evaluate import compute_official_metrics, print_metrics_summary
from preprocess import preprocess_tweet

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results/metrics"
PREDICTIONS_DIR = "results/predictions"
CHECKPOINTS_DIR = "checkpoints"
MAX_LENGTH = 128
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
EARLY_STOPPING_PATIENCE = 2


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class MultiTaskDataset(Dataset):
    """PyTorch Dataset returning tokenized sequences and dual labels (HS and Stereotype)."""
    def __init__(self, texts, hs_labels, st_labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        self.hs_labels = torch.tensor(hs_labels, dtype=torch.long)
        self.st_labels = torch.tensor(st_labels, dtype=torch.long)

    def __len__(self):
        return len(self.hs_labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["hs_label"] = self.hs_labels[idx]
        item["st_label"] = self.st_labels[idx]
        return item


class MultiTaskTransformer(nn.Module):
    """
    Hard Parameter Sharing Architecture:
    Shared Transformer encoder with two parallel linear heads.
    """
    def __init__(self, pretrained_model_name: str, dropout_prob: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier_hs = nn.Linear(hidden_size, 2)
        self.classifier_st = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**kwargs)
        cls_rep = outputs.last_hidden_state[:, 0, :]
        cls_rep = self.dropout(cls_rep)

        logits_hs = self.classifier_hs(cls_rep)
        logits_st = self.classifier_st(cls_rep)
        return logits_hs, logits_st


def evaluate(model, dataloader, device):
    """Evaluates the multi-task model on validation data across both tasks."""
    model.eval()
    all_hs_preds, all_hs_true = [], []
    all_st_preds, all_st_true = [], []
    total_val_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            hs_labels = batch["hs_label"].to(device)
            st_labels = batch["st_label"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits_hs, logits_st = model(input_ids, attention_mask, token_type_ids)
                loss_hs = criterion(logits_hs, hs_labels)
                loss_st = criterion(logits_st, st_labels)
                loss = 0.5 * loss_hs + 0.5 * loss_st
            total_val_loss += loss.item() * hs_labels.size(0)

            preds_hs = torch.argmax(logits_hs, dim=1).cpu().numpy()
            preds_st = torch.argmax(logits_st, dim=1).cpu().numpy()

            all_hs_preds.extend(preds_hs)
            all_hs_true.extend(hs_labels.cpu().numpy())
            all_st_preds.extend(preds_st)
            all_st_true.extend(st_labels.cpu().numpy())

    metrics_hs = compute_official_metrics(all_hs_true, all_hs_preds, task_name="Task A - Hate Speech (MTL)")
    metrics_st = compute_official_metrics(all_st_true, all_st_preds, task_name="Task B - Stereotype (MTL)")

    avg_loss = total_val_loss / len(all_hs_true)
    combined_macro_f1 = (metrics_hs["macro_f1"] + metrics_st["macro_f1"]) / 2.0

    return (
        metrics_hs,
        metrics_st,
        avg_loss,
        combined_macro_f1,
        all_hs_preds,
        all_st_preds,
    )


def train_multitask(
    model_name: str,
    epochs: int = 4,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    seed: int = 42,
    do_preprocess: bool = False,
    run_id: Optional[str] = None,
):
    if run_id is not None and re.fullmatch(r"[A-Za-z0-9_-]+", run_id) is None:
        raise ValueError("run_id may contain only letters, numbers, underscores, and hyphens")

    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")

    set_seed(seed)
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocess_tag = "PREPROCESSED" if do_preprocess else "RAW"
    print(f"\n{'=' * 65}")
    print(f"MULTI-TASK TRAINING: {model_name} | TEXT: {preprocess_tag} | DEVICE: {device}")
    print(f"{'=' * 65}")

    # 1. Load Data
    df_train = pd.read_csv(os.path.join(PROCESSED_DIR, "train_split.tsv"), sep="\t")
    df_val = pd.read_csv(os.path.join(PROCESSED_DIR, "val_split.tsv"), sep="\t")

    train_texts = df_train["text"].fillna("").astype(str).tolist()
    val_texts = df_val["text"].fillna("").astype(str).tolist()

    if do_preprocess:
        print("[*] Applying social media text normalization ([USER], [URL], hashtags)...")
        train_texts = [preprocess_tweet(t) for t in train_texts]
        val_texts = [preprocess_tweet(t) for t in val_texts]
        print(f"Sample preprocessed text:\n  -> Original:     {df_train['text'].values[0]}")
        print(f"  -> Normalized:   {train_texts[0]}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_dataset = MultiTaskDataset(
        train_texts, df_train["hs"].to_numpy(dtype=int),
        df_train["stereotype"].to_numpy(dtype=int), tokenizer, max_length=MAX_LENGTH
    )
    val_dataset = MultiTaskDataset(
        val_texts, df_val["hs"].to_numpy(dtype=int),
        df_val["stereotype"].to_numpy(dtype=int), tokenizer, max_length=MAX_LENGTH
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 2. Build Model
    model = MultiTaskTransformer(model_name).to(device)

    # 3. Optimizer & Scheduler
    # Match the usual Trainer AdamW policy: no decay on biases or LayerNorm.
    norm_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm)
                for p in m.parameters(recurse=False)}
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if name.endswith("bias") or id(p) in norm_ids else decay).append(p)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=learning_rate)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(np.ceil(total_steps * WARMUP_RATIO))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))

    best_combined_f1 = -1.0
    best_results = None
    best_hs_preds = None
    best_st_preds = None
    model_slug = model_name.split("/")[-1]
    suffix = "_preprocessed" if do_preprocess else ""
    # Retain compatibility with run_multiseed_transformers.py, which passes seed_N.
    run_suffix = f"_{run_id}" if run_id and run_id != f"seed_{seed}" else ""
    artifact_name = f"multitask_{model_slug}{suffix}_seed_{seed}{run_suffix}"
    history = []
    epochs_without_improvement = 0
    best_model_path = os.path.join(CHECKPOINTS_DIR, f"{artifact_name}_best.pt")
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    tokenizer_dir = os.path.join(CHECKPOINTS_DIR, f"{artifact_name}_tokenizer")
    tokenizer.save_pretrained(tokenizer_dir)

    print(f"[*] Training for {epochs} epochs ({total_steps} total steps)...")

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            hs_labels = batch["hs_label"].to(device)
            st_labels = batch["st_label"].to(device)

            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                logits_hs, logits_st = model(input_ids, attention_mask, token_type_ids)
                loss_hs = criterion(logits_hs, hs_labels)
                loss_st = criterion(logits_st, st_labels)
                joint_loss = 0.5 * loss_hs + 0.5 * loss_st

            scaler.scale(joint_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # Do not advance the schedule if AMP skipped the optimizer update.
            if scaler.get_scale() >= old_scale:
                scheduler.step()

            total_train_loss += joint_loss.item() * hs_labels.size(0)

        avg_train_loss = total_train_loss / len(train_dataset)
        (
            metrics_hs,
            metrics_st,
            val_loss,
            combined_f1,
            hs_preds,
            st_preds,
        ) = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"HS F1: {metrics_hs['macro_f1']:.4f} | ST F1: {metrics_st['macro_f1']:.4f} | "
            f"Combined F1: {combined_f1:.4f}"
        )

        history.append({
            "epoch": epoch, "train_loss": avg_train_loss, "val_loss": val_loss,
            "hs_macro_f1": metrics_hs["macro_f1"],
            "stereotype_macro_f1": metrics_st["macro_f1"],
            "combined_macro_f1": combined_f1,
        })

        if combined_f1 > best_combined_f1:
            epochs_without_improvement = 0
            best_combined_f1 = combined_f1
            best_results = {
                "epoch": epoch,
                "preprocessing": do_preprocess,
                "combined_macro_f1": float(combined_f1),
                "hs": metrics_hs,
                "stereotype": metrics_st,
            }
            best_hs_preds = hs_preds
            best_st_preds = st_preds
            torch.save(model.state_dict(), best_model_path)
            print(f"  [+] New best checkpoint saved to: {best_model_path}")

        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"[*] Early stopping at epoch {epoch}.")
                break

    if best_results is None:
        raise RuntimeError("No best checkpoint was selected.")

    # Restore the selected checkpoint before the final evaluation.
    model.load_state_dict(torch.load(best_model_path, map_location="cpu", weights_only=True))
    metrics_hs, metrics_st, val_loss, combined_f1, best_hs_preds, best_st_preds = evaluate(
        model, val_loader, device
    )
    if not np.isclose(combined_f1, best_combined_f1, rtol=0, atol=1e-8):
        raise RuntimeError("Restored checkpoint does not reproduce the selected score.")
    best_results.update({
        "hs": metrics_hs, "stereotype": metrics_st,
        "combined_macro_f1": float(combined_f1),
        "epoch_history": history,
        "training_config": {
            "model_name": model_name, "seed": seed, "run_id": run_id,
            "learning_rate": learning_rate, "batch_size": batch_size,
            "max_epochs": epochs, "epochs_completed": len(history),
            "max_length": MAX_LENGTH, "dropout": 0.1,
            "weight_decay": WEIGHT_DECAY, "warmup_ratio": WARMUP_RATIO,
            "warmup_steps": warmup_steps, "optimizer": "AdamW",
            "loss_weights": {"hs": 0.5, "stereotype": 0.5},
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "selection_metric": "mean_of_task_macro_f1",
            "gradient_clip_norm": 1.0, "fp16": device.type == "cuda",
            "device": str(device), "train_samples": len(train_dataset),
            "validation_samples": len(val_dataset),
            "best_checkpoint": best_model_path, "tokenizer_dir": tokenizer_dir,
            "model_revision": getattr(model.encoder.config, "_commit_hash", None),
            "train_sha256": file_sha256(os.path.join(PROCESSED_DIR, "train_split.tsv")),
            "validation_sha256": file_sha256(os.path.join(PROCESSED_DIR, "val_split.tsv")),
            "versions": {name: version(name) for name in (
                "torch", "transformers", "datasets", "scikit-learn"
            )},
            "elapsed_seconds": time.perf_counter() - started,
        },
    })

    # Final summary display
    print("\n" + "=" * 60)
    print(f"BEST MULTI-TASK ({preprocess_tag}): {model_name} (Epoch {best_results['epoch']})")
    print("=" * 60)
    print(f"Combined Mean Macro-F1: {best_results['combined_macro_f1']:.4f}")
    print_metrics_summary(best_results["hs"])
    print_metrics_summary(best_results["stereotype"])

    predictions = df_val[["id", "text", "hs", "stereotype"]].copy()
    if len(best_hs_preds) != len(predictions) or len(best_st_preds) != len(predictions):
        raise RuntimeError("Validation prediction count mismatch.")
    predictions["pred_hs"] = best_hs_preds
    predictions["pred_stereotype"] = best_st_preds
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    predictions_file = os.path.join(PREDICTIONS_DIR, f"{artifact_name}_val.tsv")
    predictions.to_csv(predictions_file, sep="\t", index=False)
    print(f"[+] Predictions successfully exported to: {predictions_file}")

    # Export metrics JSON
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(RESULTS_DIR, f"{artifact_name}_val.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(best_results, f, indent=4)
    print(f"[+] Metrics successfully saved to: {out_file}")
    return best_results


def main():
    parser = argparse.ArgumentParser(description="Multi-Task Transformer Training with Preprocessing")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Musixmatch/umberto-commoncrawl-cased-v1",
        choices=[
            "Musixmatch/umberto-commoncrawl-cased-v1",
            "dbmdz/bert-base-italian-xxl-uncased",
            "dbmdz/bert-base-italian-xxl-cased"
        ],
        help="Pretrained Hugging Face model identifier",
    )
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--preprocess", action="store_true", help="Apply Twitter social normalization")
    parser.add_argument("--run_id", type=str, default=None, help="Optional extra run identifier")
    args = parser.parse_args()

    train_multitask(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        do_preprocess=args.preprocess,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    main()