# IAWOS Project Overview

## 1. Project Description
IAWOS (Intelligent Academic Workflow System) is a Python-based desktop application designed to automate academic and development workflows. It acts as a smart assistant that takes voice or text commands, processes them semantically, classifies the intent using machine learning models, and then orchestrates automation tasks (e.g., opening IDEs, tracking time, creating folders).

The core processing pipeline is:
**Voice/Text Input** → **Whisper ASR** → **NLP (Sentence Transformers)** → **Intent Classifier (RF / BERT)** → **Orchestrator** → **Automation Engine Actions**

---

## 2. Completed Architecture and Modules (What we have done)

### A. Automatic Speech Recognition (ASR)
* **Status:** Completed (`core/asr.py`)
* **Algorithm/Library:** Uses `faster-whisper`.
* **Details:** Captures voice from the microphone offline and transcribes it into text. It uses the `large-v3` model running on `int8` for high accuracy on CPU.

### B. NLP & Semantic Processing
* **Status:** Completed (`core/nlp.py`)
* **Algorithm/Library:** Uses `sentence-transformers`.
* **Details:** Cleans the transcribed text (removes punctuation, strips filler words like "um", "uh") and uses the `"all-MiniLM-L6-v2"` BERT-based encoder to convert the text into 384-dimensional semantic embeddings.

### C. Intent Classification
* **Status:** Completed (`core/classifier.py` & `training/`)
* **Algorithms Used:**
  1. **Random Forest (Baseline):** A Scikit-Learn `RandomForestClassifier` trained on TF-IDF vectors. This is the current default model (`models/rf_baseline/`). It achieved high accuracy in tests and handles the current command set well.
  2. **BERT Fine-Tuning:** A training script (`train_bert.py`) has been fully developed to fine-tune the `"bert-base-uncased"` model using Hugging Face `transformers` for much higher accuracy on complex sentences.
  3. **Keyword Fallback:** A hardcoded rule-based tier that guarantees execution (e.g., matching "open vscode" to a coding session) if the ML models return low confidence.
* **Details:** Predicts standard intents like `CODING_WORKFLOW`, `STUDY_WORKFLOW`, `ASSIGNMENT_WORKFLOW`, or simple commands like `TAKE_SCREENSHOT` and `OPEN_YOUTUBE`.

### D. Workflow Orchestrator
* **Status:** Completed (`core/orchestrator.py`, `workflows/`)
* **Details:** Once the intent is classified, the orchestrator looks up JSON configurations in the `workflows/` directory. For example, `coding_session.json` defines a sequence of steps. The orchestrator iterates through these steps, managing retries, handling critical vs. non-critical step failures, and logging the session state to the database.

### E. Automation Engine
* **Status:** Completed (`core/automation.py`)
* **Details:** Executes the physical actions on the user's OS. Supported actions include:
  * `subprocess` for launching apps (VS Code, Notion, Word) and opening terminals.
  * `webbrowser` for opening specific URLs (Google, ChatGPT, YouTube).
  * `pyautogui` for capturing desktop screenshots.
  * `tkinter` threading for popping up Pomodoro timers and interactive assignment checklists.
  * File system operations to automatically generate timestamped folders.

### F. Desktop GUI and Database
* **Status:** Completed (`gui/main_window.py`, `database/db.py`, `main.py`)
* **Details:** 
  * A `customtkinter` Graphical User Interface allows the user to click buttons or speak commands directly. A CLI fallback exists if the GUI fails to load.
  * A local SQLite database (`iawos.db`) actively logs every command (timestamp, raw text, predicted intent, confidence score) and tracks the start and end times of workflow sessions.

---

## 3. Work Left to be Completed (TODOs & Future Improvements)

While the foundational pipeline is complete, the following areas require future development:

### A. Full BERT Integration
* Currently, the system defaults to the Random Forest baseline. The `train_bert.py` script is finished, but we need to collect a larger dataset (2000+ samples recommended) to train the model properly. Once trained, `classifier.py` needs to be updated to load the Hugging Face BERT model instead of the Random Forest `pkl` file as the primary classifier tier.

### B. Advanced GUI Features
* The database currently logs tasks, commands, and sessions, but the GUI lacks a dedicated "Analytics Dashboard" tab for users to review their productivity history, past commands, or time spent in `coding` vs `study` workflows.

### C. Enhanced Automation Reliability
* Currently, `pyautogui` is used for screenshots. Depending on user demand, GUI-based macro recording (simulating mouse clicks and keyboard typing) could be added to the Automation Engine to handle complex, multi-step UI tasks that don't have CLI arguments.
* Error handling for Windows vs MacOS vs Linux app paths needs to be made more robust (e.g., automatically finding the VS Code executable if it isn't in the global PATH).

### D. Continuous Active Listening
* The ASR currently uses a push-to-talk or single-listen mechanism (`asr.listen_and_transcribe(duration=6)`). A major future upgrade is implementing a Wakeword engine (like `Porcupine` or `snowboy`) so the assistant can run silently in the background and wake up only when it hears "Hey IAWOS".
