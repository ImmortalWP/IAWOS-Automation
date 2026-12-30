# IAWOS (Intelligent AI Windows Operating System) — Major Project Report

**Final-Year Computer Engineering Major Project Documentation**  
**Date:** December 29, 2026  
**Repository:** `IAWOS-Automation` (`main` branch)

---

## 1. Project Overview
IAWOS (Intelligent AI Windows Operating System) is an offline-capable, voice-driven desktop assistant designed for Windows students and developers. It accepts spoken or typed natural-language commands, transcribes speech with **Whisper (`faster-whisper`)**, normalizes text and extracts structured entities, classifies intent with a **fine-tuned BERT (`bert-base-uncased`)** transformer inside a multi-tier hybrid classifier, orchestrates **30 concrete Student, Web, and Desktop commands** plus **5 multi-step academic workflows**, executes real OS and browser operations (including **Playwright**), logs activity to **SQLite**, and responds via **non-blocking TTS (`pyttsx3` / SAPI5)** and a **CustomTkinter GUI**.

## 2. Problem Statement
Students and knowledge workers repeatedly switch among IDEs, documents, PDFs, folders, browsers, search engines, timers, and OS utilities. Traditional Windows assistants either rely on rigid keyword rules (which fail on paraphrases and trigger false positives) or require constant cloud connectivity and send private audio to third-party APIs. There is a need for a **local-first, modular, NLP-powered Windows assistant** capable of accurately classifying diverse academic and desktop intents and executing end-to-end tasks reliably.

## 3. Objectives
1. Replace the standalone keyword/Random Forest classifier with a **fine-tuned BERT-based intent classification model** while preserving backwards compatibility and comparing models fairly.
2. Build a **clean, leak-free, validated dataset** covering **36 intents** (`10 Student + 10 Web + 10 Desktop + 5 Macro Workflows + UNKNOWN`).
3. Implement **genuine end-to-end execution** for all three core workflows — including entity extraction, OS automation, Playwright web summarization, PDF reading, and spoken TTS feedback.
4. Provide **reproducible ML evaluation, Matplotlib/Seaborn graphical analysis, and error analysis** derived exclusively from real model outputs.
5. Maintain a **clean, modular, testable Python architecture** with graceful degradation, GUI navigation, and academic documentation.

## 4. Existing System Analysis
Prior to this enhancement, `IAWOS-Automation` included:
- `faster-whisper` ASR (`small.en` / `large-v3`), `all-MiniLM-L6-v2` embeddings (computed but unused in the original baseline), a 10-class Random Forest (`TF-IDF`) baseline (`data/raw_commands.csv`, 200 samples), 5 JSON macro workflows, a basic `AutomationEngine`, SQLite logging, and a dark-themed GUI.
- **Limitations found during audit:** No fine-tuned BERT model; only 10 intents (missing 20+ requested Student/Web/Desktop commands); no TTS response module; no Playwright browser automation or search summarizer; no out-of-scope (`UNKNOWN`) class; TF-IDF data leakage in earlier CV scripts; duplicate SQLite session rows; and missing Matplotlib/Seaborn visualization pipeline.

## 5. Proposed System
The upgraded IAWOS v2 architecture introduces:
- **36-intent structured dataset** (`data/iawos_commands_v2.csv`, 1,363 unique samples, 70/15/15 stratified splits with zero leakage).
- **Fine-tuned `bert-base-uncased` classifier** (`models/bert_intent_classifier/`) with confidence thresholding and top-2 margin ambiguity checks, integrated into a hybrid tier (`BERT → Semantic MiniLM → Random Forest → Word-Boundary Keyword`).
- **Expanded NLP entity extractor** (`core/nlp.py`) extracting apps, websites, URLs, files, paths, folder names, study notes, reminders, durations, volume levels, search queries, and GUI hotkeys/actions.
- **Dedicated Playwright web automation** (`core/web_automation.py`) with `BeautifulSoup` extractive search summarization and HTTP fallback.
- **Non-blocking TTS module** (`core/tts.py`) powered by `pyttsx3` (Windows SAPI5) in a worker thread.
- **Full 30-command execution** across Student, Web, and Desktop workflows plus all 5 original macro workflows.
- **Real ML analysis suite** (`training/analyze_models.py`) producing 8 high-resolution PNG graphs, comparison JSON, and error analysis reports.

## 6. System Architecture Diagram
```
Voice / Text Input (GUI Mic / Entry / CLI)
   │
   ▼
Whisper ASR (core/asr.py) — faster-whisper small.en (int8 CPU, RMS silence gate)
   │
   ▼
Text Preprocessing & Entity Extraction (core/nlp.py)
   │   ├── Contractions, fillers, stutters, ASR typo fixes
   │   └── Entities: app, website, url, query, folder_name, file_name,
   │                 target_path, note_text, reminder_text, duration_seconds,
   │                 volume_action/level, gui_action/key/keys/type_text
   ▼
Hybrid Intent Classifier (core/classifier.py)
   │   Tier 1: Fine-tuned BERT (bert-base-uncased, 36 intents)
   │           + confidence threshold (0.45) + top-2 margin (0.12)
   │   Tier 2: Semantic (all-MiniLM-L6-v2 + LogReg)
   │   Tier 3: Random Forest (TF-IDF Pipeline)
   │   Tier 4: Compiled \b word-boundary keyword fallback
   │   Tier 5: UNKNOWN / ambiguous response
   ▼
Workflow Orchestrator (core/orchestrator.py)
   │   ├── 5 Macro JSON Workflows (Study, Coding, Assignment, Break, End)
   │   ├── 10 Student Commands
   │   ├── 10 Web Commands
   │   └── 10 Desktop Commands
   ▼
Execution Engines
   │   ├── AutomationEngine (core/automation.py): subprocess, psutil, pycaw, pypdf, pyautogui, ctypes
   │   └── WebAutomation (core/web_automation.py): Playwright headless Chromium, BeautifulSoup, webbrowser
   ▼
Outputs & Persistence
   ├── TTSModule (core/tts.py): spoken voice reply (pyttsx3 / SAPI5)
   ├── CustomTkinter GUI (gui/main_window.py): 7 live pages
   └── SQLite DB (database/db.py, WAL mode): sessions, commands, tasks
```

## 7. Workflow Diagrams
1. **Student Demo (E2E):** `"create a study note about transformer attention"` → Normalize → BERT/Disambiguate (`CREATE_STUDY_NOTE`) → Extract `note_text="transformer attention"` → Write `Study/Notes/transformer_attention.md` → Speak/Display confirmation → Log to SQLite.
2. **Web Demo (E2E):** `"search google for bert fine tuning"` → Normalize → Classify (`SEARCH_GOOGLE`) → Extract `query="bert fine tuning"` → Launch `https://www.google.com/search?q=bert+fine+tuning` → Speak/Display confirmation → Log to SQLite.
3. **Desktop Demo (E2E):** `"lock my pc"` → Normalize → BERT+Keyword (`LOCK_COMPUTER`, conf 0.56) → Execute `ctypes.windll.user32.LockWorkStation()` → Speak/Display confirmation → Log to SQLite.

## 8. Dataset Generation and Preprocessing Methodology
- **Script:** `training/build_dataset.py`
- **Output:** `data/iawos_commands_v2.csv` (**1,363 unique samples**, **36 intents**, 0 nulls, 0 duplicate normalized texts, 0 cross-split leakage).
- **Sources:** 199 compatible seed commands preserved from `data/raw_commands.csv` + 1,164 curated natural-language variations (`curated_v2`).
- **Category distribution:** `WEB`: 370 | `DESKTOP`: 367 | `STUDENT`: 336 | `MACRO`: 255 | `UNKNOWN`: 35.
- **Min/Max samples per intent:** 26 (`OPEN_VSCODE`) to 54 (`SEARCH_GOOGLE`).
- **Deterministic stratified splits (70/15/15, seed 42):** `train.csv` = **954**, `val.csv` = **204**, `test.csv` = **205**.
- **Preprocessing (`normalize_text`):** Lowercasing, contraction expansion (`let's` → `let us`, `can't` → `cannot`), preserving technical symbols (`+#.-:/` for `c++`, `main.py`, URLs, paths), hesitation filler stripping, stutter collapsing, prefix/suffix removal, and real ASR error corrections from project logs (`end season` → `end session`, `coding system` → `coding session`, `g mail` → `gmail`).

## 9. BERT Model Architecture and Implementation
- **Model:** `bert-base-uncased` (12 transformer layers, 768 hidden size, 12 attention heads, ~110M parameters) with a 36-class linear classification head (`AutoModelForSequenceClassification`).
- **Trainer:** `training/train_bert.py` (pure PyTorch loop, no extra `datasets`/`accelerate` dependency).
- **Hyperparameters:** 6 epochs, batch size 16, AdamW (`lr=3e-5`, weight decay `0.01`), linear warmup (10%), gradient clipping (`1.0`), `max_len=40`, dynamic padding per batch, balanced class-weighted `CrossEntropyLoss`, early stopping patience `3` on validation macro F1.
- **Hardware:** CPU only (16 logical threads, PyTorch `2.13.0+cpu`), total training time **362.2 seconds** (~6.0 min).
- **Saved artifacts:** `models/bert_intent_classifier/` (`model.safetensors`, `config.json`, `tokenizer.json`, `label_map.json`, `metadata.json`).

## 10. Random Forest vs. BERT Comparison (Held-Out Test Set, n = 205)
All three models were evaluated on the **exact same untouched `data/splits/test.csv`** (205 samples across 36 intents):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Errors / 205 | Train Time | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (TF-IDF Pipeline)** | 81.46% | 85.26% | 81.53% | 81.04% | 38 (18.5%) | **1.11 s** | 67.18 ms |
| **BERT (`bert-base-uncased`, 6 epochs)** | **81.95%** | **85.29%** | **82.15%** | 80.39% | **37 (18.0%)** | 362.17 s | **29.70 ms** |
| **Semantic (`all-MiniLM-L6-v2` + LogReg)** | **91.22%** | **91.60%** | **91.13%** | **90.72%** | **18 (8.8%)** | fast | — |

## 11. Model Evaluation and Performance Analysis
- **BERT epoch progression (`training/results/bert_history.json`):**
  - Epoch 1: Train Loss `3.5334` / Acc `5.97%` | Val Loss `3.2867` / Acc `11.27%` / F1 `0.0674`
  - Epoch 2: Train Loss `3.1180` / Acc `24.00%` | Val Loss `2.8155` / Acc `42.16%` / F1 `0.3926`
  - Epoch 3: Train Loss `2.5666` / Acc `58.81%` | Val Loss `2.2263` / Acc `71.57%` / F1 `0.6815`
  - Epoch 4: Train Loss `2.0524` / Acc `76.52%` | Val Loss `1.8284` / Acc `82.35%` / F1 `0.7973`
  - Epoch 5: Train Loss `1.7091` / Acc `86.27%` | Val Loss `1.5873` / Acc `85.29%` / F1 `0.8263`
  - Epoch 6 (Best): Train Loss `1.5221` / Acc `90.36%` | Val Loss `1.4979` / Acc `85.29%` / F1 `0.8297`
- **Key Insight:** Both train and validation loss were **still monotonically decreasing** at epoch 6 (`1.52` / `1.50`), showing `bert-base-uncased` is **under-trained** after 6 CPU epochs on a 36-class problem (whereas the pretrained sentence-transformer `all-MiniLM-L6-v2` embedding space already separates semantic intents cleanly at **91.22%**). BERT inference (**29.7 ms/query**) is actually **2.26× faster** than the 500-tree TF-IDF Random Forest (**67.2 ms/query**).

## 12. Graphical Analysis
Generated automatically by `training/analyze_models.py` in `training/results/plots/`:
1. `01_category_distribution.png` — Workflow category distribution
2. `02_intent_distribution.png` — All 36 intents sample distribution
3. `03_bert_accuracy_curve.png` — BERT training vs. validation accuracy curve
4. `04_bert_loss_curve.png` — BERT training vs. validation loss curve
5. `05_confusion_matrices_rf_vs_bert.png` — Side-by-side 36×36 confusion matrices
6. `06_model_comparison_bar.png` — Overall Accuracy / Precision / Recall / F1 bar chart
7. `07_per_class_f1_comparison.png` — Per-intent F1 score comparison (RF vs. BERT)
8. `08_bert_prf_heatmap.png` — BERT Precision / Recall / F1 heatmap

## 13. Error Analysis
Full details are saved in `training/results/error_analysis.csv` and `training/results/error_analysis.md`.
- **BERT errors:** 37/205 (18.0%). **Random Forest errors:** 38/205 (18.5%).
- **Primary confusion clusters:**
  1. Overlapping web/search intents (`OPEN_GOOGLE` vs. `SEARCH_GOOGLE` vs. `WEB_SEARCH_INFO` vs. `STUDENT_SEARCH_TOPIC`).
  2. Shared application nouns (`CLOSE_APP` `"close vs code"` → `OPEN_VSCODE`; `"terminate process notepad.exe"` → `OPEN_NOTEPAD`).
  3. Out-of-scope (`UNKNOWN`) sentences containing action-like nouns (`"send an email to bob about lunch"` → `OPEN_GMAIL`, `"what is two plus two"` → `GET_DATE_TIME`).
  4. Soft probabilities due to 6-epoch CPU fine-tuning (`0.07–0.39` on hard examples), mitigated at runtime by the hybrid confidence + margin check and keyword disambiguation tier.

## 14. Student, Web, and Desktop Workflow Descriptions
- **Student Workflow (10 commands):** `OPEN_VSCODE`, `OPEN_CALCULATOR`, `OPEN_NOTEPAD`, `OPEN_STUDY_FOLDER`, `STUDENT_SEARCH_TOPIC`, `STUDENT_EDU_YOUTUBE`, `CREATE_STUDY_NOTE`, `READ_DOCUMENT` (`pypdf` text preview + file open), `SET_STUDY_REMINDER` (timer popup + SQLite task), `GET_DATE_TIME`.
- **Web Workflow (10 commands):** `OPEN_GOOGLE`, `SEARCH_GOOGLE`, `OPEN_YOUTUBE`, `SEARCH_YOUTUBE`, `OPEN_GMAIL`, `OPEN_CHATGPT`, `OPEN_WEBSITE` (35+ aliases), `WEB_SEARCH_INFO`, `OPEN_URL` (validated/normalized), `SEARCH_AND_SUMMARIZE` (headless Playwright Chromium + BeautifulSoup extractive summary + HTTP fallback).
- **Desktop Workflow (10 commands):** `OPEN_APP` (25+ aliases + executable discovery), `CLOSE_APP` (`psutil`), `OPEN_FILE_EXPLORER`, `CREATE_FOLDER` (sanitized), `CREATE_TEXT_FILE` (sanitized), `TAKE_SCREENSHOT` (`pyautogui`), `ADJUST_VOLUME` (`pycaw` CoreAudio + media-key fallback), `LOCK_COMPUTER` (`ctypes.windll.user32.LockWorkStation`), `OPEN_FILE_OR_DIR`, `GUI_AUTOMATION` (`pyautogui` scroll/click/type/keys/hotkeys).
- **Preserved Macro Workflows (5 JSON workflows):** `STUDY_WORKFLOW`, `CODING_WORKFLOW`, `ASSIGNMENT_WORKFLOW`, `BREAK_WORKFLOW`, `END_SESSION`.

## 15. Implementation Details
- `core/asr.py`: Offline-first `faster-whisper`, RMS silence gating, CPU thread tuning, early stop.
- `core/nlp.py`: Pre-compiled regex normalizer, ASR typo corrections, 19-field entity dictionary, offline-first `all-MiniLM-L6-v2` embeddings.
- `core/classifier.py`: Multi-tier `bert+semantic+rf+keyword` classifier with confidence thresholding and top-2 margin ambiguity detection.
- `core/web_automation.py`: URL/website resolution, browser launch, Playwright search & summarization.
- `core/automation.py`: Cross-platform app discovery, `psutil`, `pycaw`, `pypdf`, `pyautogui`, `ctypes`, timers, notes, tasks, screenshots.
- `core/orchestrator.py`: Central router for all 35 actionable intents + legacy aliases, single-row SQLite session lifecycle, TTS/text response dispatch.
- `core/tts.py`: Thread-safe `pyttsx3` (SAPI5) asynchronous voice output.
- `gui/main_window.py`: 7 live pages (`Dashboard`, `Workflows`, `Commands`, `Analytics`, `Task List`, `Dataset`, `Settings`), AI tier badge, voice-reply switch, live assistant response panel.

## 16. Testing and Results
Executed `tests/test_iawos_full.py` (`python tests/test_iawos_full.py`):
- **Result:** **9/9 test methods passed in 9.875s (`OK`)**
  - `test_dataset_schema_and_no_leakage` — PASS (1,363 samples, 36 intents, 0 nulls/dups/leakage)
  - `test_asr_normalization_and_entities` — PASS
  - `test_url_and_website_resolution` — PASS
  - `test_ddg_parser` — PASS
  - `test_bert_loaded_and_classifies_all_three_workflows` — PASS (11/11 intents incl. `UNKNOWN`)
  - `test_student_workflow_commands` — PASS (incl. missing PDF error handling)
  - `test_web_workflow_commands` — PASS (incl. mocked Playwright HTML summarization & invalid URL guard)
  - `test_desktop_workflow_commands_safe_mocks` — PASS (real temp folder/file creation; mocked lock/scroll/psutil close; missing-app error handling)
  - `test_three_end_to_end_workflow_demos` — PASS (Student note, Web Google search, Desktop lock + SQLite logging)
- **GUI Smoke Test:** All 7 pages rendered headless with zero exceptions (`GUI V2 ALL 7 PAGES OK`).

## 17. Limitations
1. **CPU Training Speed:** Fine-tuning 110M-param `bert-base-uncased` took ~6 minutes for 6 epochs on CPU; further epochs or larger datasets are best trained on GPU (e.g., Google Colab).
2. **Dataset Size:** 1,363 curated samples (~35/intent) is strong for a prototype, but real-world noisy speech would benefit from 100+ user-collected utterances per intent.
3. **Under-fitted Softmax Confidence:** At 6 epochs, BERT probabilities remain soft on hard commands, causing the hybrid classifier to rely more heavily on keyword disambiguation.
4. **No Continuous Wake Word:** Voice capture is currently push-to-talk rather than always-on `"Hey IAWOS"`.
5. **External Web Scraping Sensitivity:** Live DuckDuckGo/Playwright search HTML selectors may change or be rate-limited; the system gracefully falls back to opening Google search in the default browser.

## 18. Future Enhancements
- Train `bert-base-uncased` for 10–15 epochs on GPU (or distill into `distilbert-base-uncased` / fine-tuned `all-MiniLM-L6-v2`) to raise standalone BERT test accuracy above **95%+**.
- Consolidate overlapping search intents (`SEARCH_GOOGLE` vs. `WEB_SEARCH_INFO` vs. `STUDENT_SEARCH_TOPIC`) into a unified `WEB_SEARCH` intent with entity flags.
- Add offline wake-word detection (`openWakeWord` / Porcupine) and real-time voice activity endpointing.
- Add user feedback labeling inside the GUI `Commands` page to grow the dataset with real corrected logs.
- Integrate a local small LLM (e.g., Ollama) for richer abstractive summarization of PDFs and web search snippets.

## 19. Conclusion
**IAWOS (Intelligent AI Windows Operating System)** was successfully upgraded from a 10-intent Random Forest prototype into a modular, end-to-end AI voice assistant featuring **Whisper ASR**, **fine-tuned `bert-base-uncased`**, **36 intents** across **Student, Web, Desktop, and Macro workflows**, **Playwright web automation**, **non-blocking TTS**, **SQLite persistence**, **comprehensive ML visualizations**, and **verified unit/integration tests**. All reported metrics and graphs were produced directly from real execution on the project dataset and test splits.

## 20. References
1. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
2. Radford, A., et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)*. ICML.
3. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
4. Wang, W., et al. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. NeurIPS.
5. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR.
6. Microsoft. *Playwright for Python Documentation*. https://playwright.dev/python/
7. Hugging Face. *Transformers Documentation*. https://huggingface.co/docs/transformers/
