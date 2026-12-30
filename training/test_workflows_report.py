# training/test_workflows_report.py
# Tests:
#   1. All 7 natural variations of the Study Session command
#   2. All 30 core commands across Student (10), Web (10), and Desktop (10)
# Records real success/failure, predicted intent, confidence, method, and execution time (ms).
# Saves:
#   - results/study_session_verification.json
#   - results/workflow_test_results.csv

import json
import os
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.automation import AutomationEngine
from core.classifier import IntentClassifier
from core.nlp import NLPProcessor, extract_entities
from core.orchestrator import WorkflowOrchestrator
from core.web_automation import WebAutomation
from database import db as db_mod

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

STUDY_VARIATIONS = [
    "Start studying session",
    "Start study session",
    "I want to study",
    "Let's begin studying",
    "Activate study mode",
    "Prepare my study environment",
    "Begin my study session",
]

# Representative command for each of the 30 core commands
WORKFLOW_COMMANDS = [
    # Student (10)
    ("STUDENT", "OPEN_VSCODE", "open vs code"),
    ("STUDENT", "OPEN_CALCULATOR", "open calculator"),
    ("STUDENT", "OPEN_NOTEPAD", "open notepad"),
    ("STUDENT", "OPEN_STUDY_FOLDER", "open study folder"),
    ("STUDENT", "STUDENT_SEARCH_TOPIC", "search google for study topic binary trees"),
    ("STUDENT", "STUDENT_EDU_YOUTUBE", "open youtube educational videos for calculus"),
    ("STUDENT", "CREATE_STUDY_NOTE", "create a study note about neural networks"),
    ("STUDENT", "READ_DOCUMENT", "read sample_eval.txt"),
    ("STUDENT", "SET_STUDY_REMINDER", "remind me to review notes in 25 minutes"),
    ("STUDENT", "GET_DATE_TIME", "tell me the current date and time"),
    # Web (10)
    ("WEB", "OPEN_GOOGLE", "open google"),
    ("WEB", "SEARCH_GOOGLE", "search google for python tutorials"),
    ("WEB", "OPEN_YOUTUBE", "open youtube"),
    ("WEB", "SEARCH_YOUTUBE", "search youtube for lo fi beats"),
    ("WEB", "OPEN_GMAIL", "open gmail"),
    ("WEB", "OPEN_CHATGPT", "open chatgpt"),
    ("WEB", "OPEN_WEBSITE", "open github"),
    ("WEB", "WEB_SEARCH_INFO", "search the web for renewable energy"),
    ("WEB", "OPEN_URL", "open url https://example.com"),
    ("WEB", "SEARCH_AND_SUMMARIZE", "search and summarize bert nlp"),
    # Desktop (10)
    ("DESKTOP", "OPEN_APP", "open chrome"),
    ("DESKTOP", "CLOSE_APP", "close notepad"),
    ("DESKTOP", "OPEN_FILE_EXPLORER", "open file explorer"),
    ("DESKTOP", "CREATE_FOLDER", "create folder lab_demo"),
    ("DESKTOP", "CREATE_TEXT_FILE", "create text file notes.txt"),
    ("DESKTOP", "TAKE_SCREENSHOT", "take a screenshot"),
    ("DESKTOP", "ADJUST_VOLUME", "increase volume"),
    ("DESKTOP", "LOCK_COMPUTER", "lock the computer"),
    ("DESKTOP", "OPEN_FILE_OR_DIR", "open file sample_eval.txt"),
    ("DESKTOP", "GUI_AUTOMATION", "scroll down"),
]


def main():
    with open(os.path.join(PROJECT_ROOT, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)

    nlp = NLPProcessor()
    clf = IntentClassifier(
        model_dir=os.path.join(PROJECT_ROOT, "models"),
        bert_confidence_threshold=float(config.get("bert_confidence_threshold", 0.55)),
    )

    study_results = []
    wf_results = []

    with tempfile.TemporaryDirectory() as tmpdir:
        orig_db = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(tmpdir, "wf_eval.db")
        db_mod.init_db()

        study_dir = Path(tmpdir) / "Study"
        study_dir.mkdir(parents=True, exist_ok=True)
        (study_dir / "sample_eval.txt").write_text("Operating systems study notes.", encoding="utf-8")

        eval_cfg = {
            **config,
            "study_folder": str(study_dir),
            "project_folder": os.path.join(tmpdir, "Projects"),
            "assignment_folder": os.path.join(tmpdir, "Assignments"),
            "downloads_folder": os.path.join(tmpdir, "Downloads"),
        }
        engine = AutomationEngine(eval_cfg)
        orch = WorkflowOrchestrator(engine, tts=None)

        fake_html = (
            '<div class="result"><h2 class="result__title"><a class="result__a">BERT Overview</a></h2>'
            '<a class="result__snippet">BERT is a transformer model for NLP tasks.</a></div>'
        )

        class _FakeProc:
            info = {"pid": 2001, "name": "notepad.exe"}
            def terminate(self):
                pass

        # Redirect Desktop creation to tmpdir so sandbox doesn't falsely fail file creation tests
        orig_create_folder = engine._create_folder
        orig_create_text = engine._create_text_file
        orig_open_file = engine._open_file_or_dir
        orig_read_doc = engine._read_document

        def _safe_create_folder(params):
            return orig_create_folder({**params, "base_dir": tmpdir, "silent": True})

        def _safe_create_text(params):
            return orig_create_text({**params, "base_dir": tmpdir, "silent": True})

        def _safe_open_file(params):
            tp = params.get("target_path", "")
            cand = study_dir / tp
            return orig_open_file({**params, "target_path": str(cand) if cand.exists() else tp})

        def _safe_read_doc(params):
            fn = params.get("file_name", "")
            cand = study_dir / fn
            return orig_read_doc({**params, "file_name": str(cand) if cand.exists() else fn, "silent": True})

        with ExitStack() as stack:
            stack.enter_context(patch("core.automation.subprocess.Popen"))
            stack.enter_context(patch("core.automation.os.startfile", create=True))
            stack.enter_context(patch("core.automation.resolve_executable", return_value="C:/mock_app.exe"))
            stack.enter_context(patch("core.automation.ctypes.windll.user32.LockWorkStation"))
            stack.enter_context(patch("core.automation.pyautogui.scroll"))
            stack.enter_context(patch("core.automation.pyautogui.screenshot"))
            stack.enter_context(patch("core.automation.psutil.process_iter", return_value=[_FakeProc()]))
            stack.enter_context(patch("core.web_automation.webbrowser.open"))
            stack.enter_context(patch.object(engine, "_request_window_close", return_value=0))
            stack.enter_context(patch.object(engine, "_open_recycle_bin", return_value=(True, "Opened the Recycle Bin.")))
            stack.enter_context(patch.object(engine, "_empty_recycle_bin", return_value=(True, "Emptied the Recycle Bin.")))
            stack.enter_context(patch.object(engine, "_skip_media", return_value=(True, "Skipped.")))
            stack.enter_context(patch.object(WebAutomation, "_fetch_with_playwright", return_value=fake_html))
            stack.enter_context(patch.object(engine, "_start_timer", return_value=(True, "Started timer.")))
            stack.enter_context(patch.object(engine, "_load_tasks", return_value=(True, "Loaded tasks.")))
            stack.enter_context(patch.object(engine, "_show_checklist", return_value=(True, "Displayed checklist.")))
            stack.enter_context(patch.object(engine, "_adjust_volume", return_value=(True, "Adjusted volume.")))
            stack.enter_context(patch.object(engine, "_create_folder", side_effect=_safe_create_folder))
            stack.enter_context(patch.object(engine, "_create_text_file", side_effect=_safe_create_text))
            stack.enter_context(patch.object(engine, "_open_file_or_dir", side_effect=_safe_open_file))
            stack.enter_context(patch.object(engine, "_read_document", side_effect=_safe_read_doc))
            stack.enter_context(patch.object(engine, "_open_path_in_file_manager"))

            print("\n=== PART 1: STUDY SESSION VARIATIONS ===")
            for cmd in STUDY_VARIATIONS:
                t0 = time.perf_counter()
                orch = WorkflowOrchestrator(engine, tts=None)   # each variation starts from idle
                norm, emb = nlp.process(cmd)
                intent, conf, method = clf.predict(norm, emb, return_method=True)
                ok, steps = orch.dispatch(intent, conf, cmd, extract_entities(norm, cmd))
                ms = (time.perf_counter() - t0) * 1000.0
                rec = {
                    "command": cmd,
                    "normalized": norm,
                    "predicted_intent": intent,
                    "confidence": round(float(conf), 3),
                    "method": method,
                    "success": bool(ok and intent == "STUDY_WORKFLOW"),
                    "steps_completed": f"{sum(1 for s in steps if s['success'])}/{len(steps)}",
                    "exec_time_ms": round(ms, 2),
                    "response": orch.last_response,
                }
                study_results.append(rec)
                print(f"  [{'PASS' if rec['success'] else 'FAIL'}] '{cmd}' -> {intent} ({rec['steps_completed']}, {ms:.1f} ms)")

            orch = WorkflowOrchestrator(engine, tts=None)
            print("\n=== PART 4: 30 CORE WORKFLOW COMMANDS ===")
            for category, expected, cmd in WORKFLOW_COMMANDS:
                t0 = time.perf_counter()
                norm, emb = nlp.process(cmd)
                entities = extract_entities(norm, cmd)
                pred, conf, method = clf.predict(norm, emb, return_method=True)
                ok, steps = orch.dispatch(pred, conf, cmd, entities)
                ms = (time.perf_counter() - t0) * 1000.0
                intent_ok = (pred == expected)
                overall_ok = bool(ok and intent_ok)   # a successful but wrong action is a failure
                wf_results.append({
                    "category": category,
                    "command": cmd,
                    "expected_intent": expected,
                    "predicted_intent": pred,
                    "intent_match": intent_ok,
                    "executed_ok": bool(ok),
                    "confidence": round(float(conf), 3),
                    "method": method,
                    "status": "PASS" if overall_ok else "FAIL",
                    "exec_time_ms": round(ms, 2),
                    "response": orch.last_response.replace("\n", " ")[:180],
                })
                print(f"  [{'PASS' if overall_ok else 'FAIL'}] [{category}] '{cmd}' -> {pred} (exp={expected}, {ms:.1f} ms)")

        db_mod.DB_PATH = orig_db

    with open(os.path.join(RESULTS_DIR, "study_session_verification.json"), "w", encoding="utf-8") as f:
        json.dump(study_results, f, indent=2)
    df = pd.DataFrame(wf_results)
    df.to_csv(os.path.join(RESULTS_DIR, "workflow_test_results.csv"), index=False)

    print("\n=== SUMMARY BY WORKFLOW ===")
    for cat in ("STUDENT", "WEB", "DESKTOP"):
        sub = df[df["category"] == cat]
        passed = int((sub["status"] == "PASS").sum())
        avg_ms = float(sub["exec_time_ms"].mean())
        print(f"  {cat:8s}: {passed}/{len(sub)} passed ({passed/len(sub)*100:.1f}%) | avg {avg_ms:.1f} ms")


if __name__ == "__main__":
    main()
