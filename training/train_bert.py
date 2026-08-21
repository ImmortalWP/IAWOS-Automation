# training/train_bert.py
# Fine-tune BERT for intent classification
# Requires 2000+ samples for best results — run on Google Colab (free GPU)

import os
import sys
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder

# ── Config ────────────────────────────────────────────────
MODEL_NAME = "bert-base-uncased"
DATA_PATH  = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw_commands.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "bert_intent_classifier")
NUM_EPOCHS = 5
BATCH_SIZE = 16
MAX_LEN    = 64

print("=" * 50)
print("  IAWOS — BERT Intent Classifier Training")
print("=" * 50)

# Check for transformers
try:
    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer
    )
    import torch
except ImportError:
    print("\n[Train] ERROR: Required packages not installed.")
    print("[Train] Run: pip install transformers datasets torch")
    print("[Train] For best results, use Google Colab with GPU.")
    sys.exit(1)

# ── Load data ─────────────────────────────────────────────
print(f"\n[Train] Loading data from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)
le = LabelEncoder()
df["label_id"] = le.fit_transform(df["label"])
num_labels = len(le.classes_)

print(f"[Train] Classes ({num_labels}): {list(le.classes_)}")
print(f"[Train] Total samples: {len(df)}")

if len(df) < 100:
    print("\n[Train] WARNING: Very small dataset. Results may be poor.")
    print("[Train] Recommend 2000+ samples for BERT fine-tuning.")

# ── Tokenize ──────────────────────────────────────────────
print("\n[Train] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN
    )

dataset = Dataset.from_pandas(df[["text", "label_id"]].rename(
    columns={"label_id": "labels"}
))
dataset = dataset.map(tokenize, batched=True)
dataset = dataset.train_test_split(test_size=0.2, seed=42)

print(f"[Train] Train samples: {len(dataset['train'])}")
print(f"[Train] Test samples: {len(dataset['test'])}")

# ── Model ─────────────────────────────────────────────────
print("\n[Train] Loading BERT model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels
)

# ── Metrics ───────────────────────────────────────────────
def compute_metrics(pred):
    labels = pred.label_ids
    preds  = np.argmax(pred.predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1":       f1_score(labels, preds, average="macro")
    }

# ── Training args ─────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_steps=10,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics,
)

# ── Train ─────────────────────────────────────────────────
print("\n[Train] Starting fine-tuning...")
print("[Train] This may take a while on CPU. Use GPU for faster training.\n")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# Save label mapping
with open(os.path.join(OUTPUT_DIR, "label_map.json"), "w") as f:
    json.dump({int(i): c for i, c in enumerate(le.classes_)}, f, indent=2)

print(f"\n[Train] Model saved to {OUTPUT_DIR}")
print("[Train] Final evaluation:")
results = trainer.evaluate()
for k, v in results.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
print("\n[Train] BERT training complete! ✓")
