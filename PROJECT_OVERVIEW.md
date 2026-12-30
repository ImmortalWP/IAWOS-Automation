# IAWOS Project Overview

## 1. Project Description
IAWOS (Intelligent Academic Workflow System) is a Python desktop application designed to automate academic and development workflows. It takes voice or text commands, normalizes and embeds them semantically, classifies the intent with a hybrid ML pipeline, extracts entities (apps, tasks, time expressions, search queries, folder names), and orchestrates desktop automation workflows logged to SQLite.

**Processing Pipeline:**
`Voice / Text Input` → `Whisper ASR (RMS silence gate)` → `NLP (Normalize + Entities + MiniLM-L6-v2 Embeddings)` → `Hybrid Classifier (BERT* → RF + Semantic + Word-Boundary Keywords)` → `Workflow Orchestrator` → `Automation Engine` → `SQLite DB & GUI`

---

## 2. Architecture & Completed Modules

### A. Automatic Speech Recognition (`core/asr.py`)
- Offline speech-to-text powered by `faster-whisper` (`int8` CPU quantization, configurable via `whisper_model` in `config.json`, currently `small.en`; benchmarked with `large-v3` at **3.12% WER / 96.88% word accuracy** on 20 synthetic gTTS commands).
- Includes RMS silence gating (skips Whisper inference on silence to save CPU and prevent hallucinations), multi-threaded CPU tuning, and early-stop support via `threading.Event`.

### B. NLP & Entity Extraction (`core/nlp.py`)
- Pre-compiled regex text normalizer (`normalize_text()`) shared by both live inference and training (`training/train_rf.py`, `training/evaluate.py`).
- Expands contractions, preserves technical tokens (`c++`, `c#`, `main.py`, `.net`), removes hesitation fillers & stutters, strips polite prefixes/suffixes, and corrects real ASR mistakes observed in test logs (`end season` → `end session`, `coding system` → `coding session`, `vs code` → `vscode`, etc.).
- Extracts structured entities: `apps`, `tasks`, `time`, `query` (for Google searches), and `folder_name` (for folder creation).
- Encodes normalized commands into unit-normalized 384-dim embeddings using `all-MiniLM-L6-v2` (gracefully degrades if unavailable).

### C. Hybrid Intent Classifier (`core/classifier.py`)
- Multi-tier strategy supporting `predict(..., return_method=True)`:
  1. **BERT (auto-detected):** Automatically loads a fine-tuned model from `models/bert_intent_classifier/` when present.
  2. **Semantic Embedding Classifier (`all-MiniLM-L6-v2` + Logistic Regression & unit-normalized class centroids):** Actively consumes the 384-dim embeddings.
  3. **Random Forest (`TfidfVectorizer` + 500-tree `RandomForestClassifier`):** Trained inside a leak-free `sklearn.pipeline.Pipeline`.
  4. **Compiled Word-Boundary Keyword Fallback:** Regex `\b...\b` matching prevents false positives (e.g., `"send"` no longer matches `"end"`). Supports 3 extra system commands (`OPEN_CHROME`, `OPEN_TERMINAL`, `OPEN_DOWNLOADS`).

### D. Workflow Orchestrator (`core/orchestrator.py`, `workflows/`)
- Loads 5 JSON workflows (`coding_session.json`, `study_session.json`, `assignment_session.json`, `break_workflow.json`, `end_session.json`).
- Owns the SQLite session lifecycle (no duplicate unclosed session rows), computes `duration_seconds`, and routes `END_SESSION` to close active sessions.
- Forwards extracted entities to single-action commands (`SEARCH_GOOGLE` builds query URLs; `CREATE_FOLDER` sanitizes custom names; `OPEN_CHROME` launches Chrome directly with fallback).

### E. Automation Engine (`core/automation.py`)
- Cross-platform executable discovery (`shutil.which` + standard Windows/macOS install directories) for VS Code, Notion, Word, and Chrome.
- Supports app launch (with accurate existence checks), browser URLs (honoring `config.json` keys), Chrome launch, terminal launch, Pomodoro/focus timers, DB-backed task popup, assignment checklist popup, desktop screenshots (`pyautogui`), and sanitized folder creation.

### F. Desktop GUI & Database (`gui/main_window.py`, `database/db.py`)
- Dark-themed `customtkinter` GUI with 7 working sidebar views: **Dashboard**, **Workflows**, **Commands**, **Analytics**, **Task List** (full CRUD), **Dataset**, and **Settings** (saves directly to `config.json`).
- Thread-safe SQLite layer (`iawos.db`) with WAL mode, timeout handling, indexes, and helper functions (`get_today_stats`, `get_recent_commands`, `get_session_summary`, `close_open_sessions`, full task CRUD).

---

## 3. Remaining Future Work
- **Fine-tuned BERT Training:** Collect 2,000+ diverse commands and run `training/train_bert.py` (GPU/Colab recommended). Once saved to `models/bert_intent_classifier/`, `IntentClassifier` loads it automatically.
- **Wake-word / Continuous Listening:** Add background wake-word detection (e.g., Porcupine / openWakeWord) for hands-free activation.
- **Macro Recording:** Optional `pyautogui` UI macro recording for apps without CLI support.
