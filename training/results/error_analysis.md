# IAWOS v2 Error Analysis Report

- **Dataset:** 1363 unique samples, 36 intents (test set: 205 samples)
- **BERT (`bert-base-uncased`) Test Errors:** 20/205 (9.8%)
- **Random Forest (TF-IDF) Test Errors:** 38/205 (18.5%)

## BERT Misclassified Commands

| Command | Actual | Predicted | Confidence |
|---|---|---|---:|
| `launch spotify` | `OPEN_APP` | `OPEN_WEBSITE` | 0.70 |
| `open my lecture document` | `READ_DOCUMENT` | `OPEN_STUDY_FOLDER` | 0.90 |
| `open my computer` | `OPEN_FILE_EXPLORER` | `LOCK_COMPUTER` | 0.58 |
| `access google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.86 |
| `navigate to google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.86 |
| `start preparing my submission` | `ASSIGNMENT_WORKFLOW` | `CODING_WORKFLOW` | 0.49 |
| `search for information` | `SEARCH_GOOGLE` | `WEB_SEARCH_INFO` | 0.54 |
| `search google for concept of recursion` | `STUDENT_SEARCH_TOPIC` | `SEARCH_GOOGLE` | 0.89 |
| `look up on google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.78 |
| `send an email to bob about lunch` | `UNKNOWN` | `OPEN_GMAIL` | 0.63 |
| `done studying for now` | `END_SESSION` | `STUDY_WORKFLOW` | 0.58 |
| `generate a folder screenshots` | `CREATE_FOLDER` | `TAKE_SCREENSHOT` | 0.77 |
| `launch google drive` | `OPEN_WEBSITE` | `SEARCH_GOOGLE` | 0.67 |
| `type hello world` | `GUI_AUTOMATION` | `OPEN_FILE_OR_DIR` | 0.38 |
| `i want to code` | `CODING_WORKFLOW` | `OPEN_VSCODE` | 0.48 |
| `get vscode and console ready` | `CODING_WORKFLOW` | `OPEN_VSCODE` | 0.89 |
| `decode the json payload carefully` | `UNKNOWN` | `CODING_WORKFLOW` | 0.26 |
| `find notes about compiler design phases` | `STUDENT_SEARCH_TOPIC` | `CREATE_STUDY_NOTE` | 0.70 |
| `read the contents of notes.docx` | `READ_DOCUMENT` | `OPEN_FILE_OR_DIR` | 0.48 |
| `open google search engine homepage` | `OPEN_GOOGLE` | `SEARCH_GOOGLE` | 0.89 |

## Random Forest Misclassified Commands (up to 25 shown)

| Command | Actual | Predicted | Confidence |
|---|---|---|---:|
| `nothing really just checking` | `UNKNOWN` | `GUI_AUTOMATION` | 0.24 |
| `go to http://127.0.0.1:5000` | `OPEN_URL` | `OPEN_WEBSITE` | 0.68 |
| `mute speakers` | `ADJUST_VOLUME` | `GUI_AUTOMATION` | 0.23 |
| `find youtube lecture about computer networks` | `STUDENT_EDU_YOUTUBE` | `SEARCH_YOUTUBE` | 0.42 |
| `give me summarized search results for jwt auth` | `SEARCH_AND_SUMMARIZE` | `SEARCH_GOOGLE` | 0.29 |
| `find videos on youtube about chess openings` | `SEARCH_YOUTUBE` | `STUDENT_EDU_YOUTUBE` | 0.72 |
| `open my lecture document` | `READ_DOCUMENT` | `OPEN_GMAIL` | 0.28 |
| `make notes on database normalization` | `CREATE_STUDY_NOTE` | `CREATE_FOLDER` | 0.19 |
| `end application powerpoint` | `CLOSE_APP` | `END_SESSION` | 0.21 |
| `open my computer` | `OPEN_FILE_EXPLORER` | `OPEN_GMAIL` | 0.30 |
| `open paint program` | `OPEN_APP` | `OPEN_WEBSITE` | 0.44 |
| `initiate revision session` | `STUDY_WORKFLOW` | `END_SESSION` | 0.46 |
| `begin homework` | `ASSIGNMENT_WORKFLOW` | `CODING_WORKFLOW` | 0.29 |
| `access google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.59 |
| `navigate to google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.71 |
| `end my coding session` | `END_SESSION` | `CODING_WORKFLOW` | 0.49 |
| `start preparing my submission` | `ASSIGNMENT_WORKFLOW` | `OPEN_APP` | 0.19 |
| `search google for concept of recursion` | `STUDENT_SEARCH_TOPIC` | `SEARCH_GOOGLE` | 0.88 |
| `look up on google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.38 |
| `terminate process notepad.exe` | `CLOSE_APP` | `OPEN_NOTEPAD` | 0.81 |
| `do an internet search for healthy recipes` | `WEB_SEARCH_INFO` | `SEARCH_GOOGLE` | 0.31 |
| `send an email to bob about lunch` | `UNKNOWN` | `OPEN_GMAIL` | 0.11 |
| `start a focused learning session` | `STUDY_WORKFLOW` | `END_SESSION` | 0.30 |
| `begin software engineering session` | `CODING_WORKFLOW` | `END_SESSION` | 0.43 |
| `begin learning mode` | `STUDY_WORKFLOW` | `CODING_WORKFLOW` | 0.37 |

## Limitations & Observed Failure Patterns
- Semantically overlapping intents (e.g., `OPEN_GOOGLE` vs. `SEARCH_GOOGLE` vs. `WEB_SEARCH_INFO` vs. `STUDENT_SEARCH_TOPIC`) cause occasional boundary confusion, especially in bag-of-words TF-IDF models.
- Out-of-scope (`UNKNOWN`) commands containing words like `'email'`, `'close'`, or `'study'` require confidence thresholding and top-2 margin ambiguity checks.
- CPU-only training of 110M-parameter `bert-base-uncased` is significantly slower than TF-IDF Random Forest; GPU training or model distillation (e.g., `all-MiniLM-L6-v2` / `distilbert-base-uncased`) is faster for iterative experiments.
- Short/noisy Whisper transcriptions benefit from domain-specific ASR corrections in `core/nlp.py`.
