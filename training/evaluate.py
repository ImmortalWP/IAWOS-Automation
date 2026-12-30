# training/evaluate.py
# Leak-free 5-fold Stratified Cross-Validation Evaluation for RF (TF-IDF)
# and Semantic (all-MiniLM-L6-v2 + LogisticRegression) classifiers.
# Saves text/CSV reports always; saves PNG plots when matplotlib/seaborn are installed.

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from core.nlp import normalize_text

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw_commands.csv")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "training", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _try_save_plots(cm, class_names, y, y_pred_cv, cv_accuracy, cv_f1, df, suffix=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("[Eval] matplotlib/seaborn not installed — skipping PNG plots.")
        return

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted Intent", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Intent", fontsize=12, fontweight="bold")
    ax.set_title(f"IAWOS Confusion Matrix {suffix}(5-Fold Stratified CV)", fontsize=14, fontweight="bold", pad=16)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # Per-Class F1
    report_dict = classification_report(y, y_pred_cv, target_names=class_names, output_dict=True)
    sorted_classes = sorted(
        [(c, report_dict[c]["f1-score"]) for c in class_names],
        key=lambda x: x[1],
        reverse=True,
    )
    labels = [c[0] for c in sorted_classes][::-1]
    vals = [c[1] for c in sorted_classes][::-1]
    colors = ["#2ecc71" if v >= 0.8 else "#e2a03f" if v >= 0.6 else "#ef4444" for v in vals]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(labels, vals, color=colors, edgecolor="white", height=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1.1)
    ax.set_title(f"IAWOS Per-Class F1 Scores {suffix}", fontsize=14, fontweight="bold", pad=14)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "per_class_f1.png"), dpi=150)
    plt.close()

    # CV Folds
    folds = list(range(1, 6))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([f - 0.18 for f in folds], cv_accuracy, color="#4e6bff", width=0.35, label="Accuracy")
    ax.bar([f + 0.18 for f in folds], cv_f1, color="#a78bfa", width=0.35, label="F1 (macro)")
    ax.set_xticks(folds)
    ax.set_xticklabels([f"Fold {i}" for i in folds])
    ax.set_ylim(0, 1.12)
    ax.set_title(f"IAWOS 5-Fold Stratified CV {suffix}", fontsize=14, fontweight="bold", pad=14)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "cv_fold_scores.png"), dpi=150)
    plt.close()

    # Class Distribution
    counts = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(counts)), counts.values, color="#4e6bff", width=0.6)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index, rotation=45, ha="right", fontsize=9)
    ax.set_title("IAWOS Training Dataset Class Distribution", fontsize=14, fontweight="bold", pad=14)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=150)
    plt.close()


def main():
    print("=" * 60)
    print("  IAWOS -- Leak-Free Classifier Evaluation & Comparison")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    df["normalized"] = df["text"].astype(str).apply(normalize_text)
    texts = df["normalized"].tolist()

    le = LabelEncoder()
    y = le.fit_transform(df["label"])
    class_names = le.classes_
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ── Model 1: RF (TF-IDF) Pipeline ──────────────────────────────────────
    rf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("rf", RandomForestClassifier(
            n_estimators=500, max_features="sqrt", class_weight="balanced",
            min_samples_leaf=2, random_state=42, n_jobs=-1,
        )),
    ])
    rf_acc = cross_val_score(rf_pipe, texts, y, cv=cv, scoring="accuracy")
    rf_f1 = cross_val_score(rf_pipe, texts, y, cv=cv, scoring="f1_macro")
    rf_prec = cross_val_score(rf_pipe, texts, y, cv=cv, scoring="precision_macro")
    rf_rec = cross_val_score(rf_pipe, texts, y, cv=cv, scoring="recall_macro")
    rf_pred = cross_val_predict(rf_pipe, texts, y, cv=cv)

    print(f"\n[RF TF-IDF] Accuracy: {rf_acc.mean():.4f} (+/- {rf_acc.std():.4f}) | F1: {rf_f1.mean():.4f}")

    # ── Model 2: Semantic (MiniLM-L6-v2 + LogReg) ──────────────────────────
    sem_acc = sem_f1 = sem_prec = sem_rec = sem_pred = None
    try:
        from sentence_transformers import SentenceTransformer
        try:
            encoder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            encoder = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        sem_clf = LogisticRegression(C=10.0, max_iter=1000, class_weight="balanced", random_state=42)
        sem_acc = cross_val_score(sem_clf, embeddings, y, cv=cv, scoring="accuracy")
        sem_f1 = cross_val_score(sem_clf, embeddings, y, cv=cv, scoring="f1_macro")
        sem_prec = cross_val_score(sem_clf, embeddings, y, cv=cv, scoring="precision_macro")
        sem_rec = cross_val_score(sem_clf, embeddings, y, cv=cv, scoring="recall_macro")
        sem_pred = cross_val_predict(sem_clf, embeddings, y, cv=cv)
        print(f"[Semantic ] Accuracy: {sem_acc.mean():.4f} (+/- {sem_acc.std():.4f}) | F1: {sem_f1.mean():.4f}")
    except Exception as e:
        print(f"[Semantic ] Skipped ({e})")

    # Report best model in primary files + full comparison JSON
    best_name, best_acc, best_f1, best_prec, best_rec, best_pred = (
        ("Random Forest (TF-IDF, normalized)", rf_acc, rf_f1, rf_prec, rf_rec, rf_pred)
    )
    if sem_acc is not None and sem_acc.mean() >= rf_acc.mean():
        best_name, best_acc, best_f1, best_prec, best_rec, best_pred = (
            "Semantic (all-MiniLM-L6-v2 + LogReg)", sem_acc, sem_f1, sem_prec, sem_rec, sem_pred
        )

    report_str = classification_report(y, best_pred, target_names=class_names)
    rf_report_str = classification_report(y, rf_pred, target_names=class_names)

    with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write("IAWOS -- Leak-Free Classifier Evaluation (5-Fold Stratified CV)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Dataset: {len(df)} samples, {len(class_names)} classes\n")
        f.write("Preprocessing: core.nlp.normalize_text\n\n")
        f.write(f"Random Forest (TF-IDF Pipeline):\n")
        f.write(f"  Accuracy:   {rf_acc.mean():.4f} (+/- {rf_acc.std():.4f})\n")
        f.write(f"  F1 (macro): {rf_f1.mean():.4f} (+/- {rf_f1.std():.4f})\n")
        f.write(f"  Precision:  {rf_prec.mean():.4f} (+/- {rf_prec.std():.4f})\n")
        f.write(f"  Recall:     {rf_rec.mean():.4f} (+/- {rf_rec.std():.4f})\n\n")
        if sem_acc is not None:
            f.write(f"Semantic (all-MiniLM-L6-v2 + LogisticRegression):\n")
            f.write(f"  Accuracy:   {sem_acc.mean():.4f} (+/- {sem_acc.std():.4f})\n")
            f.write(f"  F1 (macro): {sem_f1.mean():.4f} (+/- {sem_f1.std():.4f})\n")
            f.write(f"  Precision:  {sem_prec.mean():.4f} (+/- {sem_prec.std():.4f})\n")
            f.write(f"  Recall:     {sem_rec.mean():.4f} (+/- {sem_rec.std():.4f})\n\n")
        f.write(f"Best Model Per-Class Report ({best_name}):\n")
        f.write(report_str + "\n")
        if best_name.startswith("Semantic"):
            f.write("\nRandom Forest Per-Class Report:\n")
            f.write(rf_report_str)

    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "F1 Score (macro)", "Precision (macro)", "Recall (macro)"],
        "Mean": [best_acc.mean(), best_f1.mean(), best_prec.mean(), best_rec.mean()],
        "Std Dev": [best_acc.std(), best_f1.std(), best_prec.std(), best_rec.std()],
        "Min": [best_acc.min(), best_f1.min(), best_prec.min(), best_rec.min()],
        "Max": [best_acc.max(), best_f1.max(), best_prec.max(), best_rec.max()],
    })
    metrics_df.to_csv(os.path.join(RESULTS_DIR, "metrics_summary.csv"), index=False)

    comparison = {
        "rf_tfidf": {
            "accuracy_mean": float(rf_acc.mean()),
            "accuracy_std": float(rf_acc.std()),
            "f1_macro_mean": float(rf_f1.mean()),
            "precision_macro_mean": float(rf_prec.mean()),
            "recall_macro_mean": float(rf_rec.mean()),
            "fold_accuracies": [float(v) for v in rf_acc],
            "errors": int(np.sum(y != rf_pred)),
        },
        "best_model": best_name,
    }
    if sem_acc is not None:
        comparison["semantic_minilm"] = {
            "accuracy_mean": float(sem_acc.mean()),
            "accuracy_std": float(sem_acc.std()),
            "f1_macro_mean": float(sem_f1.mean()),
            "precision_macro_mean": float(sem_prec.mean()),
            "recall_macro_mean": float(sem_rec.mean()),
            "fold_accuracies": [float(v) for v in sem_acc],
            "errors": int(np.sum(y != sem_pred)),
        }
    with open(os.path.join(RESULTS_DIR, "model_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    misclassified_mask = y != best_pred
    misclassified_df = df[misclassified_mask].copy()
    misclassified_df["actual"] = misclassified_df["label"]
    misclassified_df["predicted"] = le.inverse_transform(best_pred[misclassified_mask])
    misclassified_df[["text", "actual", "predicted"]].to_csv(
        os.path.join(RESULTS_DIR, "misclassified_commands.csv"), index=False
    )

    cm = confusion_matrix(y, best_pred)
    _try_save_plots(cm, class_names, y, best_pred, best_acc, best_f1, df, suffix=f"({best_name}) ")

    print(f"\n[Eval] Best model: {best_name}")
    print(f"[Eval] Accuracy: {best_acc.mean():.2%} (+/- {best_acc.std():.2%}) | Errors: {int(np.sum(misclassified_mask))}/{len(df)}")
    print(f"[Eval] Saved reports to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
