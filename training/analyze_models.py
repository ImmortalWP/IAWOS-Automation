# training/analyze_models.py
# Generates ALL real ML visualizations, comparison tables, and error analysis
# reports from actual IAWOS v2 dataset splits, BERT history, and test outputs.

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(PROJECT_ROOT, "data", "iawos_commands_v2.csv")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "training", "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"


def save_fig(name: str):
    path = os.path.join(PLOTS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] Saved {path}")


def main():
    print("=" * 64)
    print("  IAWOS — ML Data Analysis, Visualization & Error Analysis")
    print("=" * 64)

    df = pd.read_csv(DATA_CSV)
    rf_pred_df = pd.read_csv(os.path.join(RESULTS_DIR, "rf_test_predictions.csv"))
    bert_pred_df = pd.read_csv(os.path.join(RESULTS_DIR, "bert_test_predictions.csv"))
    with open(os.path.join(RESULTS_DIR, "rf_metrics.json"), "r", encoding="utf-8") as f:
        rf_metrics = json.load(f)
    with open(os.path.join(RESULTS_DIR, "bert_metrics.json"), "r", encoding="utf-8") as f:
        bert_metrics = json.load(f)
    with open(os.path.join(RESULTS_DIR, "bert_history.json"), "r", encoding="utf-8") as f:
        bert_hist = json.load(f)

    sem_metrics = None
    sem_path = os.path.join(RESULTS_DIR, "semantic_metrics.json")
    if os.path.exists(sem_path):
        with open(sem_path, "r", encoding="utf-8") as f:
            sem_metrics = json.load(f)

    # 1. Workflow Category Distribution
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    cat_counts = df["workflow_category"].value_counts()
    palette = ["#4f46e5", "#10b981", "#f59e0b", "#6366f1", "#64748b"]
    bars = ax.bar(cat_counts.index, cat_counts.values, color=palette[:len(cat_counts)], width=0.58)
    for bar, val in zip(bars, cat_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 5, str(val), ha="center", fontweight="bold", fontsize=10)
    ax.set_title("IAWOS v2 Dataset Distribution by Workflow Category", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Unique Samples")
    ax.set_ylim(0, max(cat_counts.values) * 1.15)
    save_fig("01_category_distribution.png")

    # 2. Intent-wise Sample Distribution (36 intents)
    fig, ax = plt.subplots(figsize=(11, 10))
    intent_counts = df["intent"].value_counts().sort_values()
    cat_map = df.drop_duplicates("intent").set_index("intent")["workflow_category"].to_dict()
    color_map = {"STUDENT": "#10b981", "WEB": "#2563eb", "DESKTOP": "#f59e0b", "MACRO": "#6366f1", "UNKNOWN": "#64748b"}
    bar_colors = [color_map.get(cat_map.get(i, ""), "#4f46e5") for i in intent_counts.index]
    bars = ax.barh(intent_counts.index, intent_counts.values, color=bar_colors, height=0.72)
    for bar, val in zip(bars, intent_counts.values):
        ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.5)
    ax.set_title("Intent-Wise Sample Distribution (36 Intents, 1,363 Total Samples)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Samples")
    from matplotlib.patches import Patch
    legend_handles = [Patch(color=c, label=k) for k, c in color_map.items()]
    ax.legend(handles=legend_handles, title="Category", loc="lower right")
    save_fig("02_intent_distribution.png")

    # 3. BERT Training vs Validation Accuracy
    epochs = bert_hist["epochs"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(epochs, [v * 100 for v in bert_hist["train_accuracy"]], marker="o", linewidth=2.2, color="#4f46e5", label="Train Accuracy")
    ax.plot(epochs, [v * 100 for v in bert_hist["val_accuracy"]], marker="s", linewidth=2.2, color="#10b981", label="Validation Accuracy")
    ax.axvline(bert_hist["best_epoch"], linestyle="--", color="#f59e0b", alpha=0.8, label=f"Best Epoch ({bert_hist['best_epoch']})")
    ax.set_title(f"BERT ({bert_hist['model_name']}) — Training vs. Validation Accuracy", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(epochs)
    ax.legend(loc="lower right")
    save_fig("03_bert_accuracy_curve.png")

    # 4. BERT Training vs Validation Loss
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(epochs, bert_hist["train_loss"], marker="o", linewidth=2.2, color="#ef4444", label="Train Loss")
    ax.plot(epochs, bert_hist["val_loss"], marker="s", linewidth=2.2, color="#f59e0b", label="Validation Loss")
    ax.axvline(bert_hist["best_epoch"], linestyle="--", color="#4f46e5", alpha=0.8, label=f"Best Epoch ({bert_hist['best_epoch']})")
    ax.set_title(f"BERT ({bert_hist['model_name']}) — Training vs. Validation Loss", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.legend(loc="upper right")
    save_fig("04_bert_loss_curve.png")

    # 5. Confusion Matrices (RF & BERT)
    labels_sorted = sorted(df["intent"].unique())
    cm_rf = confusion_matrix(rf_pred_df["actual"], rf_pred_df["predicted"], labels=labels_sorted)
    cm_bert = confusion_matrix(bert_pred_df["actual"], bert_pred_df["predicted"], labels=labels_sorted)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9.2))
    sns.heatmap(cm_rf, cmap="Blues", xticklabels=labels_sorted, yticklabels=labels_sorted,
                ax=axes[0], annot=True, fmt="d", cbar=False, annot_kws={"size": 6.5})
    axes[0].set_title(f"Random Forest (TF-IDF) Confusion Matrix\nTest Acc: {rf_metrics['test_accuracy']*100:.2f}%", fontsize=12, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=90, labelsize=7)
    axes[0].tick_params(axis="y", rotation=0, labelsize=7)

    sns.heatmap(cm_bert, cmap="Greens", xticklabels=labels_sorted, yticklabels=labels_sorted,
                ax=axes[1], annot=True, fmt="d", cbar=False, annot_kws={"size": 6.5})
    axes[1].set_title(f"BERT ({bert_metrics['model_name']}) Confusion Matrix\nTest Acc: {bert_metrics['test_accuracy']*100:.2f}%", fontsize=12, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=90, labelsize=7)
    axes[1].tick_params(axis="y", rotation=0, labelsize=7)
    save_fig("05_confusion_matrices_rf_vs_bert.png")

    # 6. Overall Classification Performance Comparison
    metric_keys = ["test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"]
    metric_labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    x = np.arange(len(metric_labels))
    width = 0.25 if sem_metrics else 0.34

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    rf_vals = [rf_metrics[k] * 100 for k in metric_keys]
    bert_vals = [bert_metrics[k] * 100 for k in metric_keys]
    b1 = ax.bar(x - width / (1 if sem_metrics else 2), rf_vals, width, label="Random Forest (TF-IDF)", color="#6366f1")
    b2 = ax.bar(x + (0 if sem_metrics else width / 2), bert_vals, width, label=f"BERT ({bert_metrics['model_name']})", color="#10b981")
    for b in (b1, b2):
        for rect in b:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    if sem_metrics:
        sem_vals = [sem_metrics[k] * 100 for k in metric_keys]
        b3 = ax.bar(x + width, sem_vals, width, label="Semantic (MiniLM + LogReg)", color="#f59e0b")
        for rect in b3:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison on Held-Out Test Set (n=205, 36 Intents)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    save_fig("06_model_comparison_bar.png")

    # 7. Per-Class F1 Comparison (RF vs BERT)
    rf_rep = classification_report(rf_pred_df["actual"], rf_pred_df["predicted"], labels=labels_sorted, output_dict=True, zero_division=0)
    bert_rep = classification_report(bert_pred_df["actual"], bert_pred_df["predicted"], labels=labels_sorted, output_dict=True, zero_division=0)
    y_pos = np.arange(len(labels_sorted))
    rf_f1 = [rf_rep[l]["f1-score"] for l in labels_sorted]
    bert_f1 = [bert_rep[l]["f1-score"] for l in labels_sorted]

    fig, ax = plt.subplots(figsize=(11.5, 10.5))
    ax.barh(y_pos - 0.19, rf_f1, height=0.36, color="#6366f1", label="Random Forest (TF-IDF)")
    ax.barh(y_pos + 0.19, bert_f1, height=0.36, color="#10b981", label="BERT")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_sorted, fontsize=8.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Class F1 Score Comparison: Random Forest vs. BERT (36 Intents)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    save_fig("07_per_class_f1_comparison.png")

    # 8. Precision, Recall, F1 Heatmap for BERT
    prf_matrix = pd.DataFrame(
        {
            "Precision": [bert_rep[l]["precision"] for l in labels_sorted],
            "Recall": [bert_rep[l]["recall"] for l in labels_sorted],
            "F1-Score": [bert_rep[l]["f1-score"] for l in labels_sorted],
        },
        index=labels_sorted,
    )
    fig, ax = plt.subplots(figsize=(6.8, 10.5))
    sns.heatmap(prf_matrix, annot=True, fmt=".2f", cmap="YlGn", vmin=0.0, vmax=1.0, ax=ax, annot_kws={"size": 8})
    ax.set_title("BERT Per-Intent Precision / Recall / F1 (Test Set)", fontsize=12, fontweight="bold", pad=12)
    save_fig("08_bert_prf_heatmap.png")

    # 9. Error Analysis (CSV + Markdown)
    bert_errs = bert_pred_df[~bert_pred_df["correct"]].copy()
    rf_errs = rf_pred_df[~rf_pred_df["correct"]].copy()
    bert_errs["model"] = "BERT"
    rf_errs["model"] = "RF"
    all_errs = pd.concat([bert_errs, rf_errs], ignore_index=True)
    all_errs.to_csv(os.path.join(RESULTS_DIR, "error_analysis.csv"), index=False, encoding="utf-8")

    # Build consolidated model_comparison.json for GUI Analytics page
    comparison = {
        "dataset": {
            "total_samples": int(len(df)),
            "num_intents": int(len(labels_sorted)),
            "test_samples": int(len(bert_pred_df)),
        },
        "rf_tfidf": {
            "accuracy_mean": rf_metrics["test_accuracy"],
            "f1_macro_mean": rf_metrics["test_f1_macro"],
            "precision_macro_mean": rf_metrics["test_precision_macro"],
            "recall_macro_mean": rf_metrics["test_recall_macro"],
            "errors": rf_metrics["test_errors"],
            "train_seconds": rf_metrics["total_train_seconds"],
            "latency_ms": rf_metrics["avg_inference_latency_ms"],
        },
        "bert": {
            "model_name": bert_metrics["model_name"],
            "accuracy_mean": bert_metrics["test_accuracy"],
            "f1_macro_mean": bert_metrics["test_f1_macro"],
            "precision_macro_mean": bert_metrics["test_precision_macro"],
            "recall_macro_mean": bert_metrics["test_recall_macro"],
            "errors": bert_metrics["test_errors"],
            "train_seconds": bert_metrics["total_train_seconds"],
            "latency_ms": bert_metrics["avg_inference_latency_ms"],
            "best_epoch": bert_metrics["best_epoch"],
        },
    }
    if sem_metrics:
        comparison["semantic_minilm"] = {
            "accuracy_mean": sem_metrics["test_accuracy"],
            "f1_macro_mean": sem_metrics["test_f1_macro"],
            "precision_macro_mean": sem_metrics["test_precision_macro"],
            "recall_macro_mean": sem_metrics["test_recall_macro"],
            "errors": sem_metrics["test_errors"],
        }
    with open(os.path.join(RESULTS_DIR, "model_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    # Error analysis markdown report
    md_lines = [
        "# IAWOS v2 Error Analysis Report",
        "",
        f"- **Dataset:** {len(df)} unique samples, {len(labels_sorted)} intents (test set: {len(bert_pred_df)} samples)",
        f"- **BERT (`{bert_metrics['model_name']}`) Test Errors:** {len(bert_errs)}/{len(bert_pred_df)} ({len(bert_errs)/len(bert_pred_df):.1%})",
        f"- **Random Forest (TF-IDF) Test Errors:** {len(rf_errs)}/{len(rf_pred_df)} ({len(rf_errs)/len(rf_pred_df):.1%})",
        "",
        "## BERT Misclassified Commands",
        "",
        "| Command | Actual | Predicted | Confidence |",
        "|---|---|---|---:|",
    ]
    if len(bert_errs) == 0:
        md_lines.append("| *(None — 0 errors on test split)* | — | — | — |")
    else:
        for _, r in bert_errs.iterrows():
            md_lines.append(f"| `{r['text']}` | `{r['actual']}` | `{r['predicted']}` | {r['confidence']:.2f} |")

    md_lines += [
        "",
        "## Random Forest Misclassified Commands (up to 25 shown)",
        "",
        "| Command | Actual | Predicted | Confidence |",
        "|---|---|---|---:|",
    ]
    for _, r in rf_errs.head(25).iterrows():
        md_lines.append(f"| `{r['text']}` | `{r['actual']}` | `{r['predicted']}` | {r['confidence']:.2f} |")

    md_lines += [
        "",
        "## Limitations & Observed Failure Patterns",
        "- Semantically overlapping intents (e.g., `OPEN_GOOGLE` vs. `SEARCH_GOOGLE` vs. `WEB_SEARCH_INFO` vs. `STUDENT_SEARCH_TOPIC`) cause occasional boundary confusion, especially in bag-of-words TF-IDF models.",
        "- Out-of-scope (`UNKNOWN`) commands containing words like `'email'`, `'close'`, or `'study'` require confidence thresholding and top-2 margin ambiguity checks.",
        "- CPU-only training of 110M-parameter `bert-base-uncased` is significantly slower than TF-IDF Random Forest; GPU training or model distillation (e.g., `all-MiniLM-L6-v2` / `distilbert-base-uncased`) is faster for iterative experiments.",
        "- Short/noisy Whisper transcriptions benefit from domain-specific ASR corrections in `core/nlp.py`.",
    ]
    with open(os.path.join(RESULTS_DIR, "error_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n  [Report] Saved error_analysis.csv, error_analysis.md, and model_comparison.json")
    print(f"  [Done] All 8 graphs saved in {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
