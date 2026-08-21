# core/classifier.py — Intent Classifier
# 3-tier classification: RF model → keyword fallback → ask user
# Unified pipeline for both voice and text input

import os
import re
import numpy as np
import joblib
from datetime import datetime

# ── Keyword patterns for reliable fallback matching ─────────
# These patterns are checked when the ML model has low confidence
KEYWORD_PATTERNS = {
    "STUDY_WORKFLOW": {
        "strong": ["study session", "study mode", "start studying", "begin studying",
                   "study environment", "study routine", "learning mode", "revision session"],
        "words":  ["study", "studying", "learn", "learning", "revision", "revise", "lecture"]
    },
    "CODING_WORKFLOW": {
        "strong": ["coding session", "coding mode", "start coding", "begin coding",
                   "development session", "programming session", "code editor",
                   "coding environment", "launch vscode", "open vscode"],
        "words":  ["code", "coding", "program", "programming", "develop", "development",
                   "debug", "vscode", "ide"]
    },
    "ASSIGNMENT_WORKFLOW": {
        "strong": ["assignment work", "prepare assignment", "start assignment",
                   "begin assignment", "homework session", "essay writing"],
        "words":  ["assignment", "homework", "essay", "report", "thesis", "submit"]
    },
    "BREAK_WORKFLOW": {
        "strong": ["take a break", "break time", "short break", "need a break"],
        "words":  ["break", "rest", "pause", "relax", "chill"]
    },
    "END_SESSION": {
        "strong": ["end session", "stop working", "close everything",
                   "finish session", "shut down", "wrap up"],
        "words":  ["end", "stop", "quit", "exit", "close", "shutdown", "finish", "done"]
    },
    "OPEN_YOUTUBE": {
        "strong": ["open youtube", "go to youtube", "launch youtube", "play youtube"],
        "words":  ["youtube"]
    },
    "OPEN_CHATGPT": {
        "strong": ["open chatgpt", "launch chatgpt", "open gpt", "open ai chat"],
        "words":  ["chatgpt", "gpt"]
    },
    "SEARCH_GOOGLE": {
        "strong": ["open google", "search google", "google search", "launch google"],
        "words":  ["google", "search"]
    },
    "CREATE_FOLDER": {
        "strong": ["create folder", "new folder", "make folder", "create directory"],
        "words":  ["folder", "directory", "mkdir"]
    },
    "TAKE_SCREENSHOT": {
        "strong": ["take screenshot", "screen capture", "screenshot", "capture screen",
                   "print screen", "screengrab", "screen shot"],
        "words":  ["screenshot", "screengrab", "capture"]
    },
    # Additional system commands
    "OPEN_CHROME": {
        "strong": ["open chrome", "launch chrome", "start chrome"],
        "words":  ["chrome"]
    },
    "OPEN_TERMINAL": {
        "strong": ["open terminal", "launch terminal", "open cmd", "open powershell"],
        "words":  ["terminal", "cmd", "powershell", "command prompt"]
    },
    "OPEN_DOWNLOADS": {
        "strong": ["open downloads", "show downloads", "downloads folder"],
        "words":  ["downloads"]
    },
}


class IntentClassifier:
    def __init__(self, model_dir="models"):
        print("[Classifier] Initializing intent classifier...")
        self.mode = "keyword"
        self.rf_model = None
        self.vectorizer = None
        self.label_encoder = None

        rf_path = os.path.join(model_dir, "rf_baseline")
        rf_model_path = os.path.join(rf_path, "rf_model.pkl")
        rf_tfidf_path = os.path.join(rf_path, "tfidf_vectorizer.pkl")
        rf_label_path = os.path.join(rf_path, "label_encoder.pkl")

        if os.path.exists(rf_model_path) and os.path.exists(rf_tfidf_path):
            try:
                self.rf_model = joblib.load(rf_model_path)
                self.vectorizer = joblib.load(rf_tfidf_path)
                self.label_encoder = joblib.load(rf_label_path)
                self.mode = "rf+fallback"
                print("[Classifier] Loaded Random Forest model (with keyword fallback).")
                return
            except Exception as e:
                print(f"[Classifier] RF load failed: {e}")

        print("[Classifier] No trained model found. Using keyword matching only.")

    def predict(self, text: str, embedding=None):
        """
        Predict intent using tiered strategy:
          1. Try RF model
          2. If RF confidence is high enough (>0.40), use it
          3. If RF confidence is low, try keyword fallback
          4. If keyword fallback matches, use it
          5. If nothing matches, return UNKNOWN

        Returns: (intent, confidence, method_used)
        """
        text_clean = text.lower().strip()
        timestamp = datetime.now().strftime("%H:%M:%S")

        # ── Tier 1: RF Model prediction ──
        rf_intent = None
        rf_confidence = 0.0

        if self.rf_model is not None:
            try:
                features = self.vectorizer.transform([text_clean])
                proba = self.rf_model.predict_proba(features)[0]
                idx = np.argmax(proba)
                rf_confidence = float(proba[idx])
                rf_intent = self.label_encoder.inverse_transform([idx])[0]
            except Exception as e:
                print(f"[{timestamp}] [Classifier] RF prediction error: {e}")

        # ── Tier 2: Keyword-based fallback ──
        kw_intent, kw_confidence = self._keyword_match(text_clean)

        # ── Decision logic ──
        # If RF is highly confident, use it directly
        if rf_intent and rf_confidence >= 0.55:
            print(f"[{timestamp}] [Classifier] Intent: {rf_intent} | Confidence: {rf_confidence:.2f} | Method: RF")
            return rf_intent, rf_confidence

        # If keyword found a strong match, prefer it
        if kw_intent and kw_confidence >= 0.85:
            print(f"[{timestamp}] [Classifier] Intent: {kw_intent} | Confidence: {kw_confidence:.2f} | Method: Keyword (strong)")
            return kw_intent, kw_confidence

        # If RF gave a result and keyword agrees, boost confidence
        if rf_intent and kw_intent and rf_intent == kw_intent:
            combined = min(rf_confidence + 0.3, 0.95)
            print(f"[{timestamp}] [Classifier] Intent: {rf_intent} | Confidence: {combined:.2f} | Method: RF+Keyword")
            return rf_intent, combined

        # If RF gave a result (even low confidence), use it with the keyword as backup
        if rf_intent and rf_confidence >= 0.30:
            # Check if keyword also found something
            if kw_intent and kw_confidence >= 0.65:
                print(f"[{timestamp}] [Classifier] Intent: {kw_intent} | Confidence: {kw_confidence:.2f} | Method: Keyword fallback")
                return kw_intent, kw_confidence
            else:
                print(f"[{timestamp}] [Classifier] Intent: {rf_intent} | Confidence: {rf_confidence:.2f} | Method: RF (low conf)")
                return rf_intent, rf_confidence

        # If only keyword matched
        if kw_intent and kw_confidence >= 0.50:
            print(f"[{timestamp}] [Classifier] Intent: {kw_intent} | Confidence: {kw_confidence:.2f} | Method: Keyword")
            return kw_intent, kw_confidence

        # Nothing matched
        print(f"[{timestamp}] [Classifier] No intent matched for: '{text_clean}'")
        return "UNKNOWN", 0.0

    def _keyword_match(self, text: str):
        """
        Match text against keyword patterns.
        Returns: (intent, confidence)

        Strong phrase match → 0.90 confidence
        Multiple word matches → 0.65-0.85
        Single word match → 0.50-0.65
        """
        text_lower = text.lower()
        best_intent = None
        best_score = 0.0

        for intent, patterns in KEYWORD_PATTERNS.items():
            score = 0.0

            # Check strong phrase matches first (high confidence)
            strong_matches = sum(1 for phrase in patterns["strong"] if phrase in text_lower)
            if strong_matches > 0:
                score = min(0.85 + (strong_matches * 0.05), 0.95)

            # Check individual word matches
            if score == 0.0:
                word_matches = sum(1 for word in patterns["words"] if word in text_lower)
                if word_matches > 0:
                    score = min(0.50 + (word_matches * 0.15), 0.80)

            if score > best_score:
                best_score = score
                best_intent = intent

        return best_intent, best_score
