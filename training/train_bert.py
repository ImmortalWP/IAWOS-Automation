# training/train_bert.py
# Fine-tune bert-base-uncased (or any HF BERT checkpoint via --model) on the
# 36-intent IAWOS v2 dataset splits (train/val/test).
# Pure PyTorch training loop: no `datasets` / `accelerate` dependencies required.
# Logs real per-epoch train/val loss, accuracy, and macro F1; saves best checkpoint,
# tokenizer, label_map.json, training history, and untouched test-set predictions.

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.nlp import normalize_text

SPLITS_DIR = os.path.join(PROJECT_ROOT, "data", "splits")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "models", "bert_intent_classifier")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "training", "results")


def load_splits():
    """Read the splits with the text cleaned exactly as the running app cleans it."""
    frames = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(os.path.join(SPLITS_DIR, f"{name}.csv"))
        df["normalized"] = df["text"].astype(str).map(normalize_text)
        frames[name] = df
    held_out = set(frames["val"]["normalized"]) | set(frames["test"]["normalized"])
    train = frames["train"]
    frames["train"] = train[~train["normalized"].isin(held_out)].drop_duplicates("normalized").reset_index(drop=True)
    return frames["train"], frames["val"], frames["test"]


def current_model_val_f1(model_dir, val_df, max_len, device):
    """Macro F1 of the model the app uses now, on the same validation rows (None if absent)."""
    label_path = os.path.join(model_dir, "label_map.json")
    if not os.path.exists(label_path):
        return None
    with open(label_path, "r", encoding="utf-8") as f:
        labels = {int(k): v for k, v in json.load(f).items()}
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    preds = []
    texts = val_df["normalized"].tolist()
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
            preds.extend(labels[j] for j in model(**enc).logits.argmax(-1).tolist())
    return float(f1_score(val_df["intent"], preds, average="macro", zero_division=0))


def promote(candidate_dir, live_dir):
    """Swap the new model in and keep the old one beside it."""
    previous = live_dir + "_previous"
    if os.path.isdir(live_dir):
        if os.path.isdir(previous):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            previous = f"{previous}_{stamp}"
        shutil.move(live_dir, previous)
        print(f"  Previous model kept in: {previous}")
    shutil.move(candidate_dir, live_dir)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CommandDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = 40):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding=False,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def make_collate_fn(pad_token_id: int):
    def collate_fn(batch):
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for b in batch:
            pad_n = max_len - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(b["attention_mask"] + [0] * pad_n)
            labels.append(b["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate_fn


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_confs = []
    all_second_confs = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)

        probs = torch.softmax(logits, dim=-1)
        top2_vals, top2_idx = torch.topk(probs, k=2, dim=-1)
        all_preds.extend(top2_idx[:, 0].cpu().tolist())
        all_confs.extend(top2_vals[:, 0].cpu().tolist())
        all_second_confs.extend(top2_vals[:, 1].cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    n = len(all_labels)
    avg_loss = total_loss / max(n, 1)
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    rec = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return {
        "loss": float(avg_loss),
        "accuracy": float(acc),
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
        "preds": all_preds,
        "labels": all_labels,
        "confs": all_confs,
        "second_confs": all_second_confs,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT for IAWOS 36-intent classification")
    parser.add_argument("--model", default="bert-base-uncased", help="HF pretrained model checkpoint")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-len", type=int, default=40)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="where the app's model lives")
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--force", action="store_true", help="use the new model even if it is not better on validation")
    args = parser.parse_args()
    live_dir = os.path.abspath(args.output_dir)
    candidate_dir = live_dir + "_candidate"
    results_dir = args.results_dir
    shutil.rmtree(candidate_dir, ignore_errors=True)

    set_seed(args.seed)
    os.makedirs(candidate_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(os.cpu_count() or 4, 16))

    print("=" * 68)
    print(f"  IAWOS — BERT Intent Classifier Fine-Tuning ({args.model})")
    print("=" * 68)
    print(f"  Device: {device} | Threads: {torch.get_num_threads()} | Epochs: {args.epochs} | Batch: {args.batch_size}")

    train_df, val_df, test_df = load_splits()

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["intent"]).tolist()
    y_val = le.transform(val_df["intent"]).tolist()
    y_test = le.transform(test_df["intent"]).tolist()
    num_labels = len(le.classes_)
    label_map = {int(i): str(cls) for i, cls in enumerate(le.classes_)}

    print(f"  Dataset: train={len(train_df)} | val={len(val_df)} | test={len(test_df)} | classes={num_labels}")

    # Load tokenizer & model (offline-first for cached weights)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=num_labels, local_files_only=True
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=num_labels
        )
    model.config.id2label = label_map
    model.config.label2id = {v: k for k, v in label_map.items()}
    model.to(device)

    train_texts = train_df["normalized"].astype(str).tolist()
    val_texts = val_df["normalized"].astype(str).tolist()
    test_texts = test_df["normalized"].astype(str).tolist()

    train_ds = CommandDataset(train_texts, y_train, tokenizer, max_len=args.max_len)
    val_ds = CommandDataset(val_texts, y_val, tokenizer, max_len=args.max_len)
    test_ds = CommandDataset(test_texts, y_test, tokenizer, max_len=args.max_len)

    collate = make_collate_fn(tokenizer.pad_token_id or 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate)

    # Balanced class weights
    cls_weights = compute_class_weight(class_weight="balanced", classes=np.arange(num_labels), y=np.array(y_train))
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(cls_weights, dtype=torch.float32, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    history = {
        "model_name": args.model,
        "epochs": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_f1_macro": [],
        "epoch_seconds": [],
    }

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        train_preds = []
        train_true = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * labels.size(0)
            train_preds.extend(torch.argmax(logits, dim=-1).detach().cpu().tolist())
            train_true.extend(labels.detach().cpu().tolist())

        train_loss = running_loss / len(train_ds)
        train_acc = accuracy_score(train_true, train_preds)
        val_res = evaluate_loader(model, val_loader, criterion, device)
        ep_sec = time.time() - ep_t0

        history["epochs"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["train_accuracy"].append(float(train_acc))
        history["val_loss"].append(val_res["loss"])
        history["val_accuracy"].append(val_res["accuracy"])
        history["val_f1_macro"].append(val_res["f1_macro"])
        history["epoch_seconds"].append(float(ep_sec))

        print(
            f"  Epoch {epoch}/{args.epochs} ({ep_sec:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_res['loss']:.4f} Acc: {val_res['accuracy']:.4f} F1: {val_res['f1_macro']:.4f}",
            flush=True,
        )

        if val_res["f1_macro"] > best_val_f1:
            best_val_f1 = val_res["f1_macro"]
            best_epoch = epoch
            no_improve = 0
            model.save_pretrained(candidate_dir)
            tokenizer.save_pretrained(candidate_dir)
            with open(os.path.join(candidate_dir, "label_map.json"), "w", encoding="utf-8") as f:
                json.dump(label_map, f, indent=2)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).")
                break

    total_train_sec = time.time() - t_start

    # Reload best checkpoint and evaluate on untouched TEST set
    best_model = AutoModelForSequenceClassification.from_pretrained(candidate_dir, local_files_only=True).to(device)
    test_res = evaluate_loader(best_model, test_loader, criterion, device)

    # Latency benchmark (single query CPU inference)
    sample_inp = tokenizer(test_texts[0], return_tensors="pt", truncation=True, max_length=args.max_len).to(device)
    with torch.no_grad():
        for _ in range(3):
            best_model(**sample_inp)
        lat_t0 = time.time()
        for _ in range(25):
            best_model(**sample_inp)
        avg_latency_ms = ((time.time() - lat_t0) / 25.0) * 1000.0

    # Keep the new model only if it beats the current one on validation
    old_val_f1 = current_model_val_f1(live_dir, val_df, args.max_len, device)
    better = args.force or old_val_f1 is None or best_val_f1 > old_val_f1
    print(f"\n  Validation macro F1: new {best_val_f1:.4f} | current {old_val_f1 if old_val_f1 is None else round(old_val_f1, 4)}")
    if not better:
        results_dir = candidate_dir   # leave the published results alone

    # Save history, metrics, metadata, and test predictions
    history["best_epoch"] = best_epoch
    history["best_val_f1_macro"] = float(best_val_f1)
    history["total_train_seconds"] = float(total_train_sec)
    with open(os.path.join(results_dir, "bert_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    pred_df = pd.DataFrame({
        "text": test_df["text"],
        "normalized": test_df["normalized"],
        "workflow_category": test_df["workflow_category"],
        "actual": test_df["intent"],
        "predicted": [label_map[i] for i in test_res["preds"]],
        "confidence": test_res["confs"],
        "second_confidence": test_res["second_confs"],
    })
    pred_df["correct"] = pred_df["actual"] == pred_df["predicted"]
    pred_df.to_csv(os.path.join(results_dir, "bert_test_predictions.csv"), index=False, encoding="utf-8")

    metrics = {
        "model_name": args.model,
        "num_classes": num_labels,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "best_epoch": best_epoch,
        "epochs_run": len(history["epochs"]),
        "total_train_seconds": float(total_train_sec),
        "avg_inference_latency_ms": float(avg_latency_ms),
        "val_f1_macro": float(best_val_f1),
        "previous_model_val_f1_macro": old_val_f1,
        "test_loss": test_res["loss"],
        "test_accuracy": test_res["accuracy"],
        "test_precision_macro": test_res["precision_macro"],
        "test_recall_macro": test_res["recall_macro"],
        "test_f1_macro": test_res["f1_macro"],
        "test_errors": int((~pred_df["correct"]).sum()),
    }
    with open(os.path.join(results_dir, "bert_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(candidate_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 68)
    print(f"  BERT TEST EVALUATION ({args.model}, best epoch {best_epoch})")
    print("=" * 68)
    print(f"  Test Accuracy   : {test_res['accuracy']:.4f} ({int((~pred_df['correct']).sum())}/{len(test_df)} errors)")
    print(f"  Macro Precision : {test_res['precision_macro']:.4f}")
    print(f"  Macro Recall    : {test_res['recall_macro']:.4f}")
    print(f"  Macro F1        : {test_res['f1_macro']:.4f}")
    print(f"  Total Train Time: {total_train_sec:.1f}s | Avg Latency: {avg_latency_ms:.1f} ms/query")
    del best_model   # Windows cannot move a file that is still mapped
    gc.collect()
    if better:
        promote(candidate_dir, live_dir)
        print(f"  New model is now used by the app: {live_dir}")
    else:
        print(f"  New model was NOT better on validation; the app keeps the current one. Candidate: {candidate_dir}")


if __name__ == "__main__":
    main()
