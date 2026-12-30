"""IAWOS Comprehensive Pipeline Test Suite.
Validates NLP normalization, entity extraction, ASR typo correction,
hybrid intent classification (including false-positive word-boundary guards),
folder sanitization, and duplicate-free SQLite session logging.
"""
import json
import os
import sys
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from core.automation import AutomationEngine, sanitize_folder_name
from core.classifier import IntentClassifier
from core.nlp import NLPProcessor, extract_entities, normalize_text
from core.orchestrator import WorkflowOrchestrator
from database import db as db_mod


def run_tests():
    print("=" * 64)
    print("  IAWOS -- Comprehensive End-to-End Test Suite")
    print("=" * 64)

    passed = 0
    failed = 0

    def check(label: str, cond: bool, detail: str = ""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {label}" + (f" ({detail})" if detail else ""))
        else:
            failed += 1
            print(f"  [FAIL] {label}" + (f" ({detail})" if detail else ""))

    # 1. Config & DB initialization (isolated temp DB for non-destructive testing)
    with open(os.path.join(PROJECT_ROOT, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    check("Config has whisper_model", "whisper_model" in config, config.get("whisper_model", ""))

    # 2. NLP Normalization & ASR Corrections
    print("\n--- NLP Normalization & Entity Extraction ---")
    norm_cases = [
        ("um, please open vs code!", "open vscode"),
        ("end season", "end session"),
        ("start coding system", "start coding session"),
        ("take a screen shot please", "take a screenshot"),
        ("hey iawos open open youtube", "open youtube"),
        ("open c++ main.py", "open c++ main.py"),
    ]
    for raw, expected in norm_cases:
        got = normalize_text(raw)
        check(f"normalize('{raw}')", got == expected, f"got='{got}'")

    ent_search = extract_entities(normalize_text("search google for python tutorials"))
    check("extract_entities search query", ent_search["query"] == "python tutorials", str(ent_search))

    ent_folder = extract_entities(normalize_text("create folder biology notes"))
    check("extract_entities folder name", ent_folder["folder_name"] == "biology notes", str(ent_folder))

    ent_app = extract_entities(normalize_text("open vscode for my assignment tomorrow"))
    check(
        "extract_entities app/task/time",
        "vscode" in ent_app["apps"] and "assignment" in ent_app["tasks"] and "tomorrow" in ent_app["time"],
        str(ent_app),
    )

    # 3. Folder name sanitization
    print("\n--- Automation Helpers ---")
    sanitized = sanitize_folder_name('My:Bio/Notes*2026?')
    check("sanitize_folder_name strips illegal chars", not any(c in sanitized for c in ':/\\*?"<>|'), sanitized)

    # 4. Hybrid Classifier (RF + Semantic + Word-Boundary Keyword Fallback)
    print("\n--- Hybrid Intent Classification ---")
    nlp = NLPProcessor()
    classifier = IntentClassifier(model_dir=os.path.join(PROJECT_ROOT, "models"))

    intent_cases = [
        ("start coding session", "CODING_WORKFLOW"),
        ("start study session", "STUDY_WORKFLOW"),
        ("begin studying", "STUDY_WORKFLOW"),
        ("prepare assignment", "ASSIGNMENT_WORKFLOW"),
        ("open youtube", "OPEN_YOUTUBE"),
        ("take screenshot", "TAKE_SCREENSHOT"),
        ("open chrome", "OPEN_APP"),
        ("open terminal", "OPEN_APP"),
        ("open downloads", "OPEN_FILE_EXPLORER"),
        ("take a break", "BREAK_WORKFLOW"),
        ("search google", "SEARCH_GOOGLE"),
        ("open chatgpt", "OPEN_CHATGPT"),
        ("end season", "END_SESSION"),
        ("start coding system", "CODING_WORKFLOW"),
        ("i feel tired need a pause", "BREAK_WORKFLOW"),
        ("open my python ide", "CODING_WORKFLOW"),
        ("wrap everything up for tonight", "END_SESSION"),
    ]
    for text, expected in intent_cases:
        norm, emb = nlp.process(text)
        intent, conf, method = classifier.predict(norm, emb, return_method=True)
        check(f"classify('{text}') -> {expected}", intent == expected, f"got={intent}, conf={conf:.2f}, via={method}")

    # False-positive word-boundary regression checks
    print("\n--- Word-Boundary False-Positive Guards ---")
    for benign in ["send an email to bob", "interest rate formula", "decode the json payload"]:
        norm = normalize_text(benign)
        kw_intent, kw_conf = classifier._keyword_match(norm)
        check(f"keyword('{benign}') no false trigger", kw_intent is None, f"got={kw_intent} ({kw_conf})")

    # 5. Orchestrator single-row session lifecycle test (using temp SQLite DB)
    print("\n--- Orchestrator & DB Lifecycle (Temp DB) ---")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "test_iawos.db")
        orig_db_path = db_mod.DB_PATH
        try:
            db_mod.DB_PATH = tmp_db
            db_mod.init_db()

            class DummyEngine:
                def __init__(self, cfg):
                    self.config = cfg
                    self.calls = []

                def execute_with_message(self, action, params):
                    self.calls.append((action, params))
                    if action == "close_sessions":
                        db_mod.close_open_sessions()
                    return True, "ok"

            dummy = DummyEngine(config)
            orch = WorkflowOrchestrator(dummy)

            # A coding session opens one row that stays open until "end session"
            ok, steps = orch.dispatch("CODING_WORKFLOW", 0.95, "start coding session")
            check("CODING_WORKFLOW dispatch succeeds", ok and len(steps) == 4, f"steps={len(steps)}")

            sessions = db_mod.get_recent_sessions()
            check("No duplicate session rows created", len(sessions) == 1, f"count={len(sessions)}")
            check("Coding session stays open while working", sessions[0]["end_time"] is None)
            orch.dispatch("END_SESSION", 0.95, "end session")
            sessions = db_mod.get_recent_sessions()
            check(
                "Ended session has end_time, completed_flag=1, duration_seconds>=0",
                sessions[0]["end_time"] is not None
                and sessions[0]["completed_flag"] == 1
                and sessions[0]["duration_seconds"] is not None,
                str(sessions[0]),
            )

            # Test open session closed by END_SESSION (no orphan END_SESSION row)
            open_id = db_mod.start_session("STUDY_WORKFLOW")
            ok_end, _ = orch.dispatch("END_SESSION", 0.92, "end session")
            check("END_SESSION dispatch succeeds", ok_end)
            sessions_after = db_mod.get_recent_sessions()
            open_row = next(s for s in sessions_after if s["session_id"] == open_id)
            check("END_SESSION closes open session", open_row["end_time"] is not None and open_row["completed_flag"] == 1)
            check("END_SESSION creates no extra session row", len(sessions_after) == 2, f"count={len(sessions_after)}")

            # Test SEARCH_GOOGLE entity query forwarding
            ok_q, _ = orch.dispatch("SEARCH_GOOGLE", 0.90, "search google for python", entities={"query": "python"})
            check(
                "SEARCH_GOOGLE uses extracted query",
                ok_q and dummy.calls[-1] == ("search_google", {"query": "python"}),
                str(dummy.calls[-1]),
            )

            # Test OPEN_CHROME routes to open_chrome action
            ok_c, _ = orch.dispatch("OPEN_CHROME", 0.90, "open chrome")
            check(
                "OPEN_CHROME dispatches open_chrome action",
                ok_c and dummy.calls[-1][0] == "open_chrome",
                str(dummy.calls[-1]),
            )

            # Test task CRUD
            tid = db_mod.add_task("Finish unit tests")
            db_mod.toggle_task(tid, True)
            tasks = db_mod.get_tasks()
            check("Task CRUD add & toggle", len(tasks) == 1 and tasks[0]["completed"] == 1)
            db_mod.delete_task(tid)
            check("Task CRUD delete", len(db_mod.get_tasks()) == 0)
        finally:
            db_mod.DB_PATH = orig_db_path

    print("\n" + "=" * 64)
    print(f"  Results: {passed}/{passed + failed} passed, {failed} failed")
    print("=" * 64)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    run_tests()
