# core/classifier.py — Hybrid Intent Classifier (BERT + Semantic + RF + Keyword)
# Priority tiers:
#   0. Command guard for close/stop/pause and commands without a trained class
#   1. Fine-tuned BERT (`models/bert_intent_classifier/`) with confidence + top-2 margin check
#   2. Semantic Embedding classifier (`all-MiniLM-L6-v2` + LogReg / centroids)
#   3. Random Forest (TF-IDF Pipeline)
#   4. Compiled word-boundary keyword fallback across all 36 intents
#   5. UNKNOWN / LOW_CONFIDENCE handling for out-of-scope or ambiguous commands

import json
import os
import re
import threading
from datetime import datetime

import joblib
import numpy as np

from core.command_rules import is_unsafe_guess, match_exact_open, match_guard, match_structure
from core.nlp import normalize_text

# Confidence & ambiguity defaults for BERT inference
DEFAULT_BERT_CONF_THRESHOLD = 0.45
DEFAULT_BERT_MARGIN_THRESHOLD = 0.12

# Study session control intents (evaluated BEFORE STUDY_WORKFLOW so
# "stop/pause/resume study session" can NEVER trigger start-study!)
_STUDY_CONTROL_PATTERNS = {
    "STOP_STUDY_SESSION": [
        re.compile(r"\b(?:stop|end|finish|close|terminate|quit|exit|wrap up|complete)\s+(?:the\s+|my\s+|this\s+)?study(?:ing)?\s*(?:session|mode|workflow|routine)?\b"),
        re.compile(r"\b(?:stop|finish|done)\s+studying\b"),
        re.compile(r"\b(?:i am|i'm|im)\s+done\s+(?:with\s+)?(?:my\s+)?study(?:ing)?\b"),
    ],
    "PAUSE_STUDY_SESSION": [
        re.compile(r"\bpause\s+(?:the\s+|my\s+|this\s+)?study(?:ing)?\s*(?:session|mode|timer|workflow)?\b"),
        re.compile(r"\bhold\s+(?:the\s+|my\s+)?study\s+session\b"),
        re.compile(r"\bpause\s+studying\b"),
    ],
    "RESUME_STUDY_SESSION": [
        re.compile(r"\b(?:resume|continue|unpause|restart)\s+(?:the\s+|my\s+|this\s+)?study(?:ing)?\s*(?:session|mode|timer|workflow)?\b"),
        re.compile(r"\b(?:resume|continue)\s+studying\b"),
        re.compile(r"\bback\s+to\s+studying\b"),
    ],
}

# Compiled word-boundary fallback patterns for core + safety intents
_KEYWORD_PATTERNS_RAW = {
    "STUDY_WORKFLOW": {
        "strong": [
            "start study session", "start studying session", "start studying",
            "begin studying", "begin study session", "begin my study session",
            "activate study mode", "study mode", "study environment",
            "study routine", "study workflow", "prepare my study environment",
            "prepare my study workspace", "study workspace",
        ],
        "words": ["study", "studying", "revision"],
    },
    "CODING_WORKFLOW": {
        "strong": ["coding session", "coding mode", "start coding", "begin coding", "coding workflow", "dev workspace", "development environment"],
        "words": ["coding", "programming", "ide"],
    },
    "ASSIGNMENT_WORKFLOW": {
        "strong": ["assignment workflow", "prepare assignment", "start assignment", "assignment workspace", "homework session"],
        "words": ["assignment", "homework", "thesis"],
    },
    "BREAK_WORKFLOW": {
        "strong": ["take a break", "break time", "short break", "need a break", "break workflow"],
        "words": ["break", "relax", "breather"],
    },
    "END_SESSION": {
        "strong": ["end session", "stop working", "finish session", "wrap up", "done for today", "terminate session"],
        "words": ["finalize"],
    },
    "OPEN_VSCODE": {
        "strong": ["open vscode", "launch vscode", "start vscode", "open code editor"],
        "words": ["vscode"],
    },
    "OPEN_CALCULATOR": {
        "strong": ["open calculator", "launch calculator", "start calculator"],
        "words": ["calculator"],
    },
    "OPEN_NOTEPAD": {
        "strong": ["open notepad", "launch notepad", "start notepad"],
        "words": ["notepad"],
    },
    "OPEN_STUDY_FOLDER": {
        "strong": ["open study folder", "open my study folder", "study materials folder"],
        "words": [],
    },
    "CREATE_STUDY_NOTE": {
        "strong": ["create study note", "create a study note", "make a study note", "write a study note", "lecture note"],
        "words": [],
    },
    "READ_DOCUMENT": {
        "strong": ["read pdf", "read my pdf", "open pdf", "summarize my pdf", "read document"],
        "words": [],
    },
    "SET_STUDY_REMINDER": {
        "strong": ["set a study reminder", "set study reminder", "remind me to", "pomodoro timer"],
        "words": ["reminder"],
    },
    "GET_DATE_TIME": {
        "strong": ["what time is it", "current time", "today's date", "date and time", "what day is it", "current date"],
        "words": [],
    },
    "OPEN_GOOGLE": {
        "strong": ["open google", "go to google", "launch google", "google homepage"],
        "words": [],
    },
    "SEARCH_GOOGLE": {
        "strong": ["search google for", "google search"],
        "words": [],
    },
    "OPEN_YOUTUBE": {
        "strong": ["open youtube", "go to youtube", "launch youtube"],
        "words": ["youtube"],
    },
    "SEARCH_YOUTUBE": {
        "strong": ["search youtube for", "youtube search"],
        "words": [],
    },
    "OPEN_GMAIL": {
        "strong": ["open gmail", "check gmail", "open email", "open inbox"],
        "words": ["gmail"],
    },
    "OPEN_CHATGPT": {
        "strong": ["open chatgpt", "launch chatgpt", "go to chatgpt", "open gpt"],
        "words": ["chatgpt"],
    },
    "SEARCH_AND_SUMMARIZE": {
        "strong": ["search and summarize", "summarize search results", "browser search and summarize"],
        "words": [],
    },
    "OPEN_URL": {
        "strong": ["open url", "open link"],
        "words": [],
    },
    "OPEN_FILE_EXPLORER": {
        "strong": ["open file explorer", "launch explorer", "open downloads", "show downloads", "downloads folder", "open documents folder", "this pc"],
        "words": ["explorer"],
    },
    "CREATE_FOLDER": {
        "strong": ["create folder", "create a folder", "new folder", "make folder", "create directory"],
        "words": ["mkdir"],
    },
    "CREATE_TEXT_FILE": {
        "strong": ["create text file", "create a text file", "new text file", "make txt file"],
        "words": [],
    },
    "TAKE_SCREENSHOT": {
        "strong": ["take screenshot", "take a screenshot", "screen capture", "capture screen", "print screen", "screengrab"],
        "words": ["screenshot", "screengrab"],
    },
    "ADJUST_VOLUME": {
        "strong": ["increase volume", "decrease volume", "volume up", "volume down", "turn up the volume", "turn down the volume", "mute volume", "unmute volume"],
        "words": ["mute", "unmute"],
    },
    "LOCK_COMPUTER": {
        "strong": ["lock the computer", "lock computer", "lock my pc", "lock screen", "lock windows", "lock workstation"],
        "words": [],
    },
    "GUI_AUTOMATION": {
        "strong": ["scroll down", "scroll up", "press enter", "press escape", "double click", "right click", "select all", "switch window"],
        "words": [],
    },
    # Chrome, terminal and downloads use the same labels as the training data
    "OPEN_APP": {
        "strong": ["open chrome", "launch chrome", "start chrome", "chrome browser",
                   "open terminal", "launch terminal", "open cmd", "open powershell", "command prompt"],
        "words": ["chrome", "terminal", "powershell"],
    },
}

COMPILED_KEYWORD_PATTERNS = {
    intent: {
        "strong": [re.compile(rf"\b{re.escape(p)}\b") for p in groups["strong"]],
        "words": [re.compile(rf"\b{re.escape(w)}\b") for w in groups["words"]],
    }
    for intent, groups in _KEYWORD_PATTERNS_RAW.items()
}


class IntentClassifier:
    def __init__(
        self,
        model_dir: str = "models",
        bert_confidence_threshold: float = DEFAULT_BERT_CONF_THRESHOLD,
        bert_margin_threshold: float = DEFAULT_BERT_MARGIN_THRESHOLD,
    ):
        print("[Classifier] Initializing hybrid intent classifier...")
        self.mode = "keyword"
        self.last_method = "none"
        self.last_top2: list[tuple[str, float]] = []
        self.bert_conf_threshold = bert_confidence_threshold
        self.bert_margin_threshold = bert_margin_threshold

        self.bert_model = None
        self.bert_tokenizer = None
        self.bert_label_map = None
        self.bert_device = "cpu"

        self.rf_model = None
        self.vectorizer = None
        self.label_encoder = None
        self._rf_paths = None                # set while the forest is on disk but not loaded yet
        self._rf_lock = threading.Lock()

        self.semantic_clf = None
        self.semantic_label_encoder = None
        self.semantic_centroids = None
        self.semantic_labels = None

        self._load_bert(os.path.join(model_dir, "bert_intent_classifier"))
        self._find_rf(os.path.join(model_dir, "rf_baseline"))
        self._load_semantic(os.path.join(model_dir, "rf_baseline"))

        parts = []
        if self.bert_model is not None:
            parts.append("bert")
        if self.semantic_clf is not None or self.semantic_centroids is not None:
            parts.append("semantic")
        if self._rf_paths is not None:
            parts.append("rf")
        parts.append("keyword")
        self.mode = "+".join(parts)
        print(f"[Classifier] Ready (active tiers: {self.mode}).")

    def _load_bert(self, bert_dir: str):
        label_map_path = os.path.join(bert_dir, "label_map.json")
        config_path = os.path.join(bert_dir, "config.json")
        if not (os.path.exists(config_path) and os.path.exists(label_map_path)):
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.bert_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.bert_tokenizer = AutoTokenizer.from_pretrained(bert_dir, local_files_only=True)
            self.bert_model = AutoModelForSequenceClassification.from_pretrained(bert_dir, local_files_only=True)
            self.bert_model.to(self.bert_device)
            self.bert_model.eval()
            with open(label_map_path, "r", encoding="utf-8") as f:
                self.bert_label_map = {int(k): str(v) for k, v in json.load(f).items()}
            print(f"[Classifier] Loaded fine-tuned BERT ({len(self.bert_label_map)} intents, device={self.bert_device}).")
        except Exception as e:
            print(f"[Classifier] BERT load skipped: {e}")
            self.bert_model = None

    def _find_rf(self, rf_dir: str):
        """Note where the forest is. It takes 150 MB and is rarely needed, so it loads on first use."""
        m_path = os.path.join(rf_dir, "rf_model.pkl")
        v_path = os.path.join(rf_dir, "tfidf_vectorizer.pkl")
        l_path = os.path.join(rf_dir, "label_encoder.pkl")
        if not (os.path.exists(m_path) and os.path.exists(v_path) and os.path.exists(l_path)):
            return
        self._rf_paths = (m_path, v_path, l_path)

    def _load_rf(self):
        with self._rf_lock:
            if self._rf_paths is None:
                return
            m_path, v_path, l_path = self._rf_paths
            self._rf_paths = None            # one attempt only, also when it fails
            try:
                self.vectorizer = joblib.load(v_path)
                self.label_encoder = joblib.load(l_path)
                self.rf_model = joblib.load(m_path)
                print("[Classifier] Loaded Random Forest (TF-IDF) model.")
            except Exception as e:
                print(f"[Classifier] RF load failed: {e}")

    def _load_semantic(self, model_dir: str):
        clf_path = os.path.join(model_dir, "semantic_clf.pkl")
        le_path = os.path.join(model_dir, "semantic_label_encoder.pkl")
        centroids_path = os.path.join(model_dir, "semantic_centroids.npz")
        labels_path = os.path.join(model_dir, "semantic_label_map.json")
        if os.path.exists(clf_path) and os.path.exists(le_path):
            try:
                self.semantic_clf = joblib.load(clf_path)
                self.semantic_label_encoder = joblib.load(le_path)
                print("[Classifier] Loaded Semantic (MiniLM + LogReg) model.")
            except Exception as e:
                print(f"[Classifier] Semantic clf load failed: {e}")
        if os.path.exists(centroids_path) and os.path.exists(labels_path):
            try:
                data = np.load(centroids_path)
                self.semantic_centroids = data["centroids"]
                with open(labels_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.semantic_labels = [raw[str(i)] for i in range(len(raw))]
            except Exception:
                pass

    def _predict_bert(self, text: str):
        if self.bert_model is None or self.bert_tokenizer is None:
            return None, 0.0, 0.0
        try:
            import torch
            inputs = self.bert_tokenizer(
                text, return_tensors="pt", truncation=True, padding=True, max_length=48
            ).to(self.bert_device)
            with torch.no_grad():
                logits = self.bert_model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                top2_vals, top2_idx = torch.topk(probs, k=min(2, probs.size(0)))
            top1_label = self.bert_label_map[int(top2_idx[0].item())]
            top1_conf = float(top2_vals[0].item())
            top2_conf = float(top2_vals[1].item()) if len(top2_vals) > 1 else 0.0
            self.last_top2 = [
                (self.bert_label_map[int(top2_idx[i].item())], float(top2_vals[i].item()))
                for i in range(len(top2_vals))
            ]
            return top1_label, top1_conf, top1_conf - top2_conf
        except Exception as e:
            print(f"[Classifier] BERT prediction error: {e}")
            return None, 0.0, 0.0

    def _predict_rf(self, text: str):
        self._load_rf()
        if self.rf_model is None or self.vectorizer is None:
            return None, 0.0
        try:
            feats = self.vectorizer.transform([text])
            proba = self.rf_model.predict_proba(feats)[0]
            idx = int(np.argmax(proba))
            return str(self.label_encoder.inverse_transform([idx])[0]), float(proba[idx])
        except Exception:
            return None, 0.0

    def _predict_semantic(self, embedding):
        if embedding is None:
            return None, 0.0
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        n = np.linalg.norm(vec)
        if n == 0:
            return None, 0.0
        vec = vec / n
        if self.semantic_clf is not None and self.semantic_label_encoder is not None:
            try:
                proba = self.semantic_clf.predict_proba([vec])[0]
                idx = int(np.argmax(proba))
                return str(self.semantic_label_encoder.inverse_transform([idx])[0]), float(proba[idx])
            except Exception:
                pass
        return None, 0.0

    def _match_study_control(self, text: str) -> str | None:
        """Strictly prioritize stop/pause/resume study session over start study."""
        for intent, patterns in _STUDY_CONTROL_PATTERNS.items():
            if any(pat.search(text) for pat in patterns):
                return intent
        return None

    def _keyword_match(self, text: str):
        # Never let a control command ("stop/pause/resume study") match STUDY_WORKFLOW
        ctrl = self._match_study_control(text)
        if ctrl is not None:
            return ctrl, 0.96

        structured = match_structure(text)
        if structured is not None:
            return structured, 0.93

        best_intent = None
        best_score = 0.0
        for intent, patterns in COMPILED_KEYWORD_PATTERNS.items():
            strong_hits = sum(1 for pat in patterns["strong"] if pat.search(text))
            if strong_hits > 0:
                score = min(0.85 + (strong_hits * 0.05), 0.95)
            else:
                word_hits = sum(1 for pat in patterns["words"] if pat.search(text))
                score = min(0.35 + (word_hits * 0.15), 0.75) if word_hits > 0 else 0.0
            if score > best_score:
                best_score = score
                best_intent = intent
        return best_intent, best_score

    def _finalize(self, intent: str, conf: float, method: str, text_clean: str, return_method: bool):
        if is_unsafe_guess(intent, text_clean):
            intent, conf, method = "UNKNOWN", 0.0, "Safety check"
        ts = datetime.now().strftime("%H:%M:%S")
        self.last_method = method
        print(f"[{ts}] [Classifier] Intent: {intent} | Confidence: {conf:.2f} | Method: {method} | Text: '{text_clean}'")
        return (intent, conf, method) if return_method else (intent, conf)

    def predict(self, text: str, embedding=None, return_method: bool = False):
        """
        Classify a command into one of the 35 actionable intents or UNKNOWN.
        Returns (intent, confidence) or (intent, confidence, method_used).
        """
        text_clean = normalize_text(text)
        self.last_top2 = []
        if not text_clean:
            return self._finalize("UNKNOWN", 0.0, "empty", text_clean, return_method)

        # Priority guard: study session lifecycle control commands
        # (STOP/PAUSE/RESUME must NEVER be misrouted as STUDY_WORKFLOW!)
        ctrl_intent = self._match_study_control(text_clean)
        if ctrl_intent is not None:
            return self._finalize(ctrl_intent, 0.96, "Study control", text_clean, return_method)

        guard_intent = match_guard(text_clean) or match_exact_open(text_clean)
        if guard_intent is not None:
            return self._finalize(guard_intent, 0.96, "Command guard", text_clean, return_method)

        # Tier 0: Fine-tuned BERT primary model (with confidence & ambiguity guard)
        bert_intent, bert_conf, bert_margin = self._predict_bert(text_clean)
        kw_intent, kw_conf = self._keyword_match(text_clean)

        if bert_intent is not None:
            if bert_intent == "UNKNOWN" and bert_conf >= 0.40:
                # Allow very strong explicit command keywords to rescue false UNKNOWNs
                if kw_intent and kw_conf >= 0.90:
                    return self._finalize(kw_intent, kw_conf, "Keyword (rescue)", text_clean, return_method)
                return self._finalize("UNKNOWN", bert_conf, "BERT (out-of-scope)", text_clean, return_method)

            if bert_conf >= self.bert_conf_threshold and bert_margin >= self.bert_margin_threshold:
                method = "BERT+Keyword" if kw_intent == bert_intent else "BERT"
                conf = min(bert_conf + 0.04, 0.99) if kw_intent == bert_intent else bert_conf
                return self._finalize(bert_intent, conf, method, text_clean, return_method)

            # Ambiguous / low-confidence BERT: try strong keyword tie-breaker,
            # otherwise fall through to Semantic/RF tiers below.
            if kw_intent and kw_conf >= 0.85:
                return self._finalize(kw_intent, kw_conf, "Keyword (disambiguated)", text_clean, return_method)

        # Tier 1: Semantic + RF + Keyword fallback (also handles ambiguous BERT)
        sem_intent, sem_conf = self._predict_semantic(embedding)

        if kw_intent and kw_conf >= 0.85:
            return self._finalize(kw_intent, kw_conf, "Keyword (strong)", text_clean, return_method)
        if sem_intent and sem_conf >= 0.55 and sem_intent != "UNKNOWN":
            return self._finalize(sem_intent, sem_conf, "Semantic", text_clean, return_method)
        rf_intent, rf_conf = self._predict_rf(text_clean)
        if rf_intent and rf_conf >= 0.55 and rf_intent != "UNKNOWN":
            return self._finalize(rf_intent, rf_conf, "RF", text_clean, return_method)
        if sem_intent == "UNKNOWN" and sem_conf >= 0.50:
            return self._finalize("UNKNOWN", sem_conf, "Semantic (out-of-scope)", text_clean, return_method)
        if kw_intent and kw_conf >= 0.50:
            return self._finalize(kw_intent, kw_conf, "Keyword fallback", text_clean, return_method)

        return self._finalize("UNKNOWN", 0.0, "none", text_clean, return_method)
