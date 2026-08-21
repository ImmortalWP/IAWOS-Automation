# training/train_rf.py
# Train a Random Forest classifier with TF-IDF features
# Run this FIRST — it works even with a small dataset (~200 samples)

import pandas as pd
import joblib
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw_commands.csv")
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "rf_baseline")
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 50)
print("  IAWOS — Random Forest Classifier Training")
print("=" * 50)

# Load data
print(f"\n[RF] Loading data from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)
print(f"[RF] Total samples: {len(df)}")
print(f"[RF] Classes: {df['label'].nunique()}")
print(f"\n[RF] Class distribution:")
print(df['label'].value_counts().to_string())

# Label encoding
le = LabelEncoder()
y = le.fit_transform(df["label"])

# TF-IDF feature extraction
print("\n[RF] Extracting TF-IDF features...")
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),     # unigrams + bigrams
    max_features=5000,
    sublinear_tf=True
)
X = tfidf.fit_transform(df["text"])
print(f"[RF] Feature matrix shape: {X.shape}")

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"[RF] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# Train Random Forest
print("\n[RF] Training Random Forest classifier...")
rf = RandomForestClassifier(
    n_estimators=500,
    max_features="sqrt",
    class_weight="balanced",
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1           # Use all CPU cores
)
rf.fit(X_train, y_train)

# Evaluate
y_pred = rf.predict(X_test)
print("\n[RF] --- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=le.classes_))
print(f"[RF] Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# Cross-validation
print("\n[RF] Running 5-fold cross-validation...")
cv_scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
print(f"[RF] CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Save model + vectorizer + label encoder
joblib.dump(rf,    os.path.join(MODEL_DIR, "rf_model.pkl"))
joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
joblib.dump(le,    os.path.join(MODEL_DIR, "label_encoder.pkl"))

# Save label mapping as JSON for reference
label_map = {int(i): c for i, c in enumerate(le.classes_)}
with open(os.path.join(MODEL_DIR, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=2)

print(f"\n[RF] Models saved to {MODEL_DIR}/")
print("[RF] Training complete!")
