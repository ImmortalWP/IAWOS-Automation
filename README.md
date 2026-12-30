# IAWOS — Intelligent AI Windows Operating System

Final-year Computer Engineering major project: an offline-capable AI voice assistant for Windows featuring **Whisper ASR**, **fine-tuned BERT (`bert-base-uncased`)** intent classification (plus Semantic MiniLM & Random Forest tiers), **structured entity extraction**, **Playwright web automation**, **Windows desktop control**, **non-blocking TTS voice responses**, **SQLite persistence**, and a **7-page CustomTkinter GUI**.

## Architecture Pipeline
```
Voice / Text Input
  -> Whisper ASR (faster-whisper small.en, int8 CPU, RMS silence gate)
  -> Text Preprocessing & Entity Extraction (core/nlp.py)
  -> Hybrid Intent Classification (BERT -> Semantic MiniLM -> Random Forest -> Keyword)
  -> Workflow Orchestrator (5 Macro Workflows + 10 Student + 10 Web + 10 Desktop)
  -> Real Execution (AutomationEngine + WebAutomation / Playwright)
  -> Voice (pyttsx3 / SAPI5) & GUI Response + SQLite Logging
```

## Setup & Installation

```bash
git clone https://github.com/ImmortalWP/IAWOS-Automation.git
cd IAWOS-Automation

# Create & activate virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Install Playwright Chromium browser (for search & summarize)
python -m playwright install chromium
```

## Running the Project

```bash
# Launch desktop voice assistant GUI
python main.py
```

### Training, Evaluation & Analysis Commands
```bash
# 1. Rebuild & validate the 36-intent dataset (data/iawos_commands_v2.csv + 70/15/15 splits)
python training/build_dataset.py

# 2. Train Random Forest (TF-IDF) & Semantic (MiniLM-L6-v2) baselines on the same splits
python training/train_rf.py

# 3. Fine-tune BERT (bert-base-uncased) — saves model/tokenizer to models/bert_intent_classifier/
python training/train_bert.py --model bert-base-uncased --epochs 6 --batch-size 16 --lr 3e-5

# 4. Generate all 8 Matplotlib/Seaborn graphs & error analysis report
python training/analyze_models.py

# 5. Run the comprehensive unit & end-to-end test suite
python tests/test_iawos_full.py
```

## Key Deliverables
- `data/iawos_commands_v2.csv` & `data/splits/{train,val,test}.csv` (1,363 unique samples, 36 intents)
- `models/bert_intent_classifier/` (fine-tuned `bert-base-uncased` checkpoint + tokenizer + `label_map.json`)
- `models/rf_baseline/` (retrained RF pipeline + Semantic MiniLM classifier)
- `training/results/plots/` (8 real Matplotlib/Seaborn evaluation figures)
- `training/results/error_analysis.md` & `model_comparison.json`
- `PROJECT_REPORT.md` & `IAWOS_Major_Project_Report.pdf` (20-section academic report)
- `tests/test_iawos_full.py` (9 test methods covering dataset, NLP, BERT, Student, Web, Desktop, and 3 E2E demos)

## Measured Held-Out Test Results (n = 205, 36 Intents)
| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Errors | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest (TF-IDF) | 81.46% | 85.26% | 81.53% | 81.04% | 38 / 205 | 67.18 ms |
| **BERT (`bert-base-uncased`, 6 ep)** | **81.95%** | **85.29%** | **82.15%** | **80.39%** | **37 / 205** | **29.70 ms** |
| Semantic (`all-MiniLM-L6-v2` + LogReg) | 91.22% | 91.60% | 91.13% | 90.72% | 18 / 205 | — |

Configuration (paths, URLs, Whisper model size, TTS rate, BERT confidence threshold) can be edited in `config.json` or inside the GUI **Settings** page.
