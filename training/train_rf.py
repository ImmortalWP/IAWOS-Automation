# training/train_rf.py
# Train leak-free Random Forest (TF-IDF Pipeline) + Semantic MiniLM-L6-v2
# baseline on the EXACT same 36-intent train/val/test splits used by BERT
# for a strictly fair head-to-head comparison.

import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

SPLITS_DIR = os.path.join(PROJECT_ROOT, "data", "splits")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "rf_baseline")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "training", "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    print("=" * 68)
    print("  IAWOS — Random Forest (TF-IDF) & Semantic Baseline Training (v2)")
    print("=" * 68)

    train_df = pd.read_csv(os.path.join(SPLITS_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(SPLITS_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(SPLITS_DIR, "test.csv"))

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["intent"])
    y_val = le.transform(val_df["intent"])
    y_test = le.transform(test_df["intent"])
    label_map = {int(i): str(c) for i, c in enumerate(le.classes_)}

    X_train = train_df["normalized"].astype(str).tolist()
    X_val = val_df["normalized"].astype(str).tolist()
    X_test = test_df["normalized"].astype(str).tolist()

    # ── 1. Random Forest (TF-IDF Pipeline) ──────────────────────────────────
    t0 = time.time()
    rf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)),
        ("rf", RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            class_weight="balanced",
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    rf_pipe.fit(X_train, y_train)
    train_sec = time.time() - t0

    val_pred = rf_pipe.predict(X_val)
    test_proba = rf_pipe.predict_proba(X_test)
    test_pred = np.argmax(test_proba, axis=1)
    test_confs = np.max(test_proba, axis=1)

    # Single-query latency benchmark
    lat_t0 = time.time()
    for _ in range(100):
        rf_pipe.predict_proba([X_test[0]])
    avg_latency_ms = ((time.time() - lat_t0) / 100.0) * 1000.0

    rf_metrics = {
        "model_name": "Random Forest (TF-IDF Pipeline)",
        "num_classes": len(le.classes_),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "total_train_seconds": float(train_sec),
        "avg_inference_latency_ms": float(avg_latency_ms),
        "val_accuracy": float(accuracy_score(y_val, val_pred)),
        "val_f1_macro": float(f1_score(y_val, val_pred, average="macro", zero_division=0)),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_precision_macro": float(precision_score(y_test, test_pred, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_test, test_pred, average="macro", zero_division=0)),
        "test_f1_macro": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "test_errors": int(np.sum(test_pred != y_test)),
    }

    pred_df = pd.DataFrame({
        "text": test_df["text"],
        "normalized": test_df["normalized"],
        "workflow_category": test_df["workflow_category"],
        "actual": test_df["intent"],
        "predicted": [label_map[int(i)] for i in test_pred],
        "confidence": test_confs,
    })
    pred_df["correct"] = pred_df["actual"] == pred_df["predicted"]
    pred_df.to_csv(os.path.join(RESULTS_DIR, "rf_test_predictions.csv"), index=False, encoding="utf-8")

    with open(os.path.join(RESULTS_DIR, "rf_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rf_metrics, f, indent=2)

    joblib.dump(rf_pipe, os.path.join(MODEL_DIR, "rf_pipeline.pkl"))
    joblib.dump(rf_pipe.named_steps["rf"], os.path.join(MODEL_DIR, "rf_model.pkl"))
    joblib.dump(rf_pipe.named_steps["tfidf"], os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    with open(os.path.join(MODEL_DIR, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    print(f"  [RF] Val Accuracy  : {rf_metrics['val_accuracy']:.4f} | Val F1 : {rf_metrics['val_f1_macro']:.4f}")
    print(f"  [RF] Test Accuracy : {rf_metrics['test_accuracy']:.4f} ({rf_metrics['test_errors']}/{len(test_df)} errors)")
    print(f"  [RF] Test Precision: {rf_metrics['test_precision_macro']:.4f} | Recall: {rf_metrics['test_recall_macro']:.4f} | F1: {rf_metrics['test_f1_macro']:.4f}")
    print(f"  [RF] Train Time    : {train_sec:.2f}s | Avg Latency: {avg_latency_ms:.2f} ms/query")

    # ── 2. Semantic (all-MiniLM-L6-v2 + LogisticRegression + centroids) ────
    try:
        from sentence_transformers import SentenceTransformer
        try:
            encoder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            encoder = SentenceTransformer("all-MiniLM-L6-v2")

        emb_train = encoder.encode(X_train, convert_to_numpy=True, normalize_embeddings=True)
        emb_test = encoder.encode(X_test, convert_to_numpy=True, normalize_embeddings=True)

        sem_clf = LogisticRegression(C=10.0, max_iter=1000, class_weight="balanced", random_state=42)
        sem_clf.fit(emb_train, y_train)
        sem_pred = sem_clf.predict(emb_test)

        centroids = []
        for idx in range(len(le.classes_)):
            mv = emb_train[y_train == idx].mean(axis=0)
            n = np.linalg.norm(mv)
            centroids.append(mv / n if n > 0 else mv)
        np.savez(os.path.join(MODEL_DIR, "semantic_centroids.npz"), centroids=np.asarray(centroids, dtype=np.float32))
        joblib.dump(sem_clf, os.path.join(MODEL_DIR, "semantic_clf.pkl"))
        joblib.dump(le, os.path.join(MODEL_DIR, "semantic_label_encoder.pkl"))
        with open(os.path.join(MODEL_DIR, "semantic_label_map.json"), "w", encoding="utf-8") as f:
            json.dump(label_map, f, indent=2)

        sem_acc = float(accuracy_score(y_test, sem_pred))
        sem_f1 = float(f1_score(y_test, sem_pred, average="macro", zero_division=0))
        print(f"  [Semantic MiniLM] Test Accuracy: {sem_acc:.4f} | Test F1: {sem_f1:.4f}")
        with open(os.path.join(RESULTS_DIR, "semantic_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({
                "model_name": "Semantic (all-MiniLM-L6-v2 + LogReg)",
                "test_accuracy": sem_acc,
                "test_precision_macro": float(precision_score(y_test, sem_pred, average="macro", zero_division=0)),
                "test_recall_macro": float(recall_score(y_test, sem_pred, average="macro", zero_division=0)),
                "test_f1_macro": sem_f1,
                "test_errors": int(np.sum(sem_pred != y_test)),
            }, f, indent=2)
    except Exception as e:
        print(f"  [Semantic] Skipped ({e})")

    print(f"  Saved RF artifacts to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
