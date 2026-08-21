# training/evaluate.py
# IAWOS — Classifier Evaluation with Metrics and Graphs
# Generates: confusion matrix, classification report, accuracy charts
# Saves all plots to training/results/

import os
import sys
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score
)
from sklearn.model_selection import cross_val_score, cross_val_predict

# ── Paths ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH    = os.path.join(PROJECT_ROOT, "data", "raw_commands.csv")
RF_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "rf_baseline")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "training", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 56)
print("  IAWOS -- Classifier Evaluation & Error Analysis")
print("=" * 56)

# ── Load data ─────────────────────────────────────────────
print("\n[Eval] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"[Eval] Total samples: {len(df)}")
print(f"[Eval] Classes: {df['label'].nunique()}")

# ── Load RF model ─────────────────────────────────────────
print("[Eval] Loading Random Forest model...")
rf    = joblib.load(os.path.join(RF_MODEL_DIR, "rf_model.pkl"))
tfidf = joblib.load(os.path.join(RF_MODEL_DIR, "tfidf_vectorizer.pkl"))
le    = joblib.load(os.path.join(RF_MODEL_DIR, "label_encoder.pkl"))

# ── Feature extraction ────────────────────────────────────
X = tfidf.transform(df["text"])
y = le.transform(df["label"])
class_names = le.classes_

# ═══════════════════════════════════════════════════════════
# 1. CROSS-VALIDATION METRICS
# ═══════════════════════════════════════════════════════════
print("\n[Eval] Running 5-fold cross-validation...")
cv_accuracy  = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
cv_f1        = cross_val_score(rf, X, y, cv=5, scoring='f1_macro')
cv_precision = cross_val_score(rf, X, y, cv=5, scoring='precision_macro')
cv_recall    = cross_val_score(rf, X, y, cv=5, scoring='recall_macro')

# Cross-validated predictions for confusion matrix
y_pred_cv = cross_val_predict(rf, X, y, cv=5)

print(f"\n[Eval] --- Cross-Validation Results (5-Fold) ---")
print(f"  Accuracy:   {cv_accuracy.mean():.4f}  (+/- {cv_accuracy.std():.4f})")
print(f"  F1 (macro): {cv_f1.mean():.4f}  (+/- {cv_f1.std():.4f})")
print(f"  Precision:  {cv_precision.mean():.4f}  (+/- {cv_precision.std():.4f})")
print(f"  Recall:     {cv_recall.mean():.4f}  (+/- {cv_recall.std():.4f})")

# ═══════════════════════════════════════════════════════════
# 2. FULL CLASSIFICATION REPORT
# ═══════════════════════════════════════════════════════════
print(f"\n[Eval] --- Per-Class Classification Report ---")
report_str = classification_report(y, y_pred_cv, target_names=class_names)
print(report_str)

# Save report as text
with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
    f.write("IAWOS -- Random Forest Classifier Evaluation\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Dataset: {len(df)} samples, {len(class_names)} classes\n")
    f.write(f"Cross-Validation: 5-fold\n\n")
    f.write(f"Accuracy:   {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std():.4f})\n")
    f.write(f"F1 (macro): {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})\n")
    f.write(f"Precision:  {cv_precision.mean():.4f} (+/- {cv_precision.std():.4f})\n")
    f.write(f"Recall:     {cv_recall.mean():.4f} (+/- {cv_recall.std():.4f})\n\n")
    f.write("Per-Class Report:\n")
    f.write(report_str)

# ═══════════════════════════════════════════════════════════
# 3. CONFUSION MATRIX HEATMAP
# ═══════════════════════════════════════════════════════════
print("[Eval] Generating confusion matrix heatmap...")

cm = confusion_matrix(y, y_pred_cv)

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    ax=ax, linewidths=0.5,
    cbar_kws={'label': 'Count'}
)
ax.set_xlabel('Predicted Intent', fontsize=12, fontweight='bold')
ax.set_ylabel('True Intent', fontsize=12, fontweight='bold')
ax.set_title('IAWOS Intent Classification - Confusion Matrix\n(5-Fold Cross-Validation)',
             fontsize=14, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print(f"  Saved: {os.path.join(RESULTS_DIR, 'confusion_matrix.png')}")

# ═══════════════════════════════════════════════════════════
# 4. PER-CLASS F1 SCORE BAR CHART
# ═══════════════════════════════════════════════════════════
print("[Eval] Generating per-class F1 score chart...")

report_dict = classification_report(y, y_pred_cv, target_names=class_names, output_dict=True)
per_class_f1 = {cls: report_dict[cls]['f1-score'] for cls in class_names}

# Sort by F1 score
sorted_classes = sorted(per_class_f1.items(), key=lambda x: x[1], reverse=True)
classes_sorted = [c[0] for c in sorted_classes]
f1_sorted = [c[1] for c in sorted_classes]

# Color gradient: green for high, red for low
colors = ['#2ecc71' if f >= 0.8 else '#e2a03f' if f >= 0.6 else '#ef4444' for f in f1_sorted]

fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(classes_sorted[::-1], f1_sorted[::-1], color=colors[::-1], edgecolor='white', height=0.6)

# Add value labels
for bar, f1 in zip(bars, f1_sorted[::-1]):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
            f'{f1:.2f}', va='center', fontsize=10, fontweight='bold')

ax.set_xlim(0, 1.1)
ax.set_xlabel('F1 Score', fontsize=12, fontweight='bold')
ax.set_title('IAWOS -- Per-Class F1 Scores (Random Forest)\n(5-Fold Cross-Validation)',
             fontsize=14, fontweight='bold', pad=15)
ax.axvline(x=0.8, color='#2ecc71', linestyle='--', alpha=0.5, label='Good (0.8)')
ax.axvline(x=0.6, color='#e2a03f', linestyle='--', alpha=0.5, label='Fair (0.6)')
ax.legend(loc='lower right', fontsize=9)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "per_class_f1.png"), dpi=150)
plt.close()
print(f"  Saved: {os.path.join(RESULTS_DIR, 'per_class_f1.png')}")

# ═══════════════════════════════════════════════════════════
# 5. CROSS-VALIDATION ACCURACY ACROSS FOLDS
# ═══════════════════════════════════════════════════════════
print("[Eval] Generating cross-validation fold chart...")

fig, ax = plt.subplots(figsize=(10, 6))

folds = range(1, 6)
ax.bar(folds, cv_accuracy, color='#4e6bff', edgecolor='white', width=0.5, label='Accuracy', alpha=0.8)
ax.bar([f + 0.35 for f in folds], cv_f1, color='#a78bfa', edgecolor='white', width=0.5, label='F1 (macro)', alpha=0.8)

# Add value labels
for i, (acc, f1) in enumerate(zip(cv_accuracy, cv_f1)):
    ax.text(i + 1, acc + 0.01, f'{acc:.2f}', ha='center', fontsize=9, fontweight='bold')
    ax.text(i + 1.35, f1 + 0.01, f'{f1:.2f}', ha='center', fontsize=9, fontweight='bold')

# Mean lines
ax.axhline(y=cv_accuracy.mean(), color='#4e6bff', linestyle='--', alpha=0.6,
           label=f'Mean Acc: {cv_accuracy.mean():.2f}')
ax.axhline(y=cv_f1.mean(), color='#a78bfa', linestyle='--', alpha=0.6,
           label=f'Mean F1: {cv_f1.mean():.2f}')

ax.set_xticks([f + 0.175 for f in folds])
ax.set_xticklabels([f'Fold {i}' for i in folds], fontsize=10)
ax.set_ylim(0, 1.15)
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('IAWOS -- Cross-Validation Performance Across Folds',
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='lower right', fontsize=9)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "cv_fold_scores.png"), dpi=150)
plt.close()
print(f"  Saved: {os.path.join(RESULTS_DIR, 'cv_fold_scores.png')}")

# ═══════════════════════════════════════════════════════════
# 6. DATASET CLASS DISTRIBUTION
# ═══════════════════════════════════════════════════════════
print("[Eval] Generating class distribution chart...")

class_counts = df['label'].value_counts()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(range(len(class_counts)), class_counts.values,
              color='#4e6bff', edgecolor='white', width=0.6)

for bar, count in zip(bars, class_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            str(count), ha='center', fontsize=10, fontweight='bold')

ax.set_xticks(range(len(class_counts)))
ax.set_xticklabels(class_counts.index, rotation=45, ha='right', fontsize=9)
ax.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
ax.set_title('IAWOS -- Training Dataset Class Distribution',
             fontsize=14, fontweight='bold', pad=15)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=150)
plt.close()
print(f"  Saved: {os.path.join(RESULTS_DIR, 'class_distribution.png')}")

# ═══════════════════════════════════════════════════════════
# 7. METRICS SUMMARY TABLE
# ═══════════════════════════════════════════════════════════
print("[Eval] Generating metrics summary...")

metrics_data = {
    "Metric": ["Accuracy", "F1 Score (macro)", "Precision (macro)", "Recall (macro)"],
    "Mean": [cv_accuracy.mean(), cv_f1.mean(), cv_precision.mean(), cv_recall.mean()],
    "Std Dev": [cv_accuracy.std(), cv_f1.std(), cv_precision.std(), cv_recall.std()],
    "Min": [cv_accuracy.min(), cv_f1.min(), cv_precision.min(), cv_recall.min()],
    "Max": [cv_accuracy.max(), cv_f1.max(), cv_precision.max(), cv_recall.max()],
}
metrics_df = pd.DataFrame(metrics_data)
metrics_df.to_csv(os.path.join(RESULTS_DIR, "metrics_summary.csv"), index=False)
print(f"  Saved: {os.path.join(RESULTS_DIR, 'metrics_summary.csv')}")

# ═══════════════════════════════════════════════════════════
# 8. ERROR ANALYSIS
# ═══════════════════════════════════════════════════════════
print("[Eval] Performing error analysis...")

# Find misclassified samples
misclassified_mask = y != y_pred_cv
misclassified_df = df[misclassified_mask].copy()
misclassified_df['predicted'] = le.inverse_transform(y_pred_cv[misclassified_mask])
misclassified_df['actual'] = misclassified_df['label']

error_count = len(misclassified_df)
total = len(df)
error_rate = error_count / total

print(f"\n  Total errors: {error_count}/{total} ({error_rate:.1%})")
print(f"  Error rate: {error_rate:.4f}")

if len(misclassified_df) > 0:
    print(f"\n  Misclassified commands:")
    for _, row in misclassified_df.iterrows():
        print(f"    '{row['text']}' -> Predicted: {row['predicted']}, Actual: {row['actual']}")

    misclassified_df[['text', 'actual', 'predicted']].to_csv(
        os.path.join(RESULTS_DIR, "misclassified_commands.csv"), index=False
    )
    print(f"\n  Saved: {os.path.join(RESULTS_DIR, 'misclassified_commands.csv')}")

# ═══════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 56}")
print(f"  EVALUATION COMPLETE")
print(f"{'=' * 56}")
print(f"\n  Model:     Random Forest (500 trees)")
print(f"  Dataset:   {total} samples, {len(class_names)} classes")
print(f"  Accuracy:  {cv_accuracy.mean():.2%} (+/- {cv_accuracy.std():.2%})")
print(f"  F1 Score:  {cv_f1.mean():.2%} (+/- {cv_f1.std():.2%})")
print(f"  Errors:    {error_count}/{total} ({error_rate:.1%})")
print(f"\n  Results saved to: {RESULTS_DIR}/")
print(f"    - confusion_matrix.png")
print(f"    - per_class_f1.png")
print(f"    - cv_fold_scores.png")
print(f"    - class_distribution.png")
print(f"    - classification_report.txt")
print(f"    - metrics_summary.csv")
print(f"    - misclassified_commands.csv")
print()
