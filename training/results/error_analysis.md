# IAWOS v2 Error Analysis Report

- **Dataset:** 1363 unique samples, 36 intents (test set: 205 samples)
- **BERT (`bert-base-uncased`) Test Errors:** 37/205 (18.0%)
- **Random Forest (TF-IDF) Test Errors:** 38/205 (18.5%)

## BERT Misclassified Commands

| Command | Actual | Predicted | Confidence |
|---|---|---|---:|
| `open explorer to downloads` | `OPEN_FILE_EXPLORER` | `OPEN_FILE_OR_DIR` | 0.16 |
| `launch spotify` | `OPEN_APP` | `OPEN_GOOGLE` | 0.08 |
| `open my lecture document` | `READ_DOCUMENT` | `OPEN_STUDY_FOLDER` | 0.18 |
| `end application powerpoint` | `CLOSE_APP` | `OPEN_APP` | 0.17 |
| `open my computer` | `OPEN_FILE_EXPLORER` | `LOCK_COMPUTER` | 0.17 |
| `maybe do something later` | `UNKNOWN` | `BREAK_WORKFLOW` | 0.11 |
| `start system settings` | `OPEN_APP` | `LOCK_COMPUTER` | 0.14 |
| `initiate revision session` | `STUDY_WORKFLOW` | `CODING_WORKFLOW` | 0.16 |
| `switch window` | `GUI_AUTOMATION` | `OPEN_APP` | 0.14 |
| `close installed app paint` | `CLOSE_APP` | `OPEN_APP` | 0.17 |
| `create a 45 minute focus reminder` | `SET_STUDY_REMINDER` | `CODING_WORKFLOW` | 0.09 |
| `access google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.35 |
| `thats enough for today` | `END_SESSION` | `UNKNOWN` | 0.11 |
| `navigate to google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.39 |
| `visit edx website` | `OPEN_WEBSITE` | `OPEN_GOOGLE` | 0.17 |
| `start preparing my submission` | `ASSIGNMENT_WORKFLOW` | `CODING_WORKFLOW` | 0.16 |
| `search for information` | `SEARCH_GOOGLE` | `WEB_SEARCH_INFO` | 0.27 |
| `search google for concept of recursion` | `STUDENT_SEARCH_TOPIC` | `SEARCH_GOOGLE` | 0.19 |
| `look up on google` | `SEARCH_GOOGLE` | `OPEN_GOOGLE` | 0.29 |
| `open word and scholar for assignment` | `ASSIGNMENT_WORKFLOW` | `STUDY_WORKFLOW` | 0.14 |
| `terminate process notepad.exe` | `CLOSE_APP` | `OPEN_NOTEPAD` | 0.15 |
| `start a five minute break timer` | `BREAK_WORKFLOW` | `END_SESSION` | 0.13 |
| `send an email to bob about lunch` | `UNKNOWN` | `OPEN_GMAIL` | 0.16 |
| `open email in browser` | `OPEN_GMAIL` | `OPEN_FILE_OR_DIR` | 0.11 |
| `done studying for now` | `END_SESSION` | `STUDY_WORKFLOW` | 0.17 |
| `find examples of greedy algorithms` | `STUDENT_SEARCH_TOPIC` | `SEARCH_AND_SUMMARIZE` | 0.16 |
| `scroll up a little` | `GUI_AUTOMATION` | `ADJUST_VOLUME` | 0.20 |
| `launch google drive` | `OPEN_WEBSITE` | `OPEN_GOOGLE` | 0.34 |
| `type hello world` | `GUI_AUTOMATION` | `OPEN_FILE_OR_DIR` | 0.13 |
| `i want to code` | `CODING_WORKFLOW` | `OPEN_VSCODE` | 0.07 |
| `get vscode and console ready` | `CODING_WORKFLOW` | `OPEN_VSCODE` | 0.24 |
| `open assignment folder word and checklist` | `ASSIGNMENT_WORKFLOW` | `OPEN_FILE_OR_DIR` | 0.10 |
| `decode the json payload carefully` | `UNKNOWN` | `SEARCH_AND_SUMMARIZE` | 0.12 |
| `find notes about compiler design phases` | `STUDENT_SEARCH_TOPIC` | `CREATE_STUDY_NOTE` | 0.16 |
| `close vs code` | `CLOSE_APP` | `OPEN_VSCODE` | 0.36 |
| `what is two plus two` | `UNKNOWN` | `GET_DATE_TIME` | 0.18 |
| `read the contents of notes.docx` | `READ_DOCUMENT` | `OPEN_FILE_OR_DIR` | 0.15 |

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
