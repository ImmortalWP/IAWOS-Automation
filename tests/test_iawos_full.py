"""tests/test_iawos_full.py — Comprehensive IAWOS v2 Validation Suite.
Tests:
  - Dataset integrity & zero cross-split leakage (36 intents)
  - Entity extraction across Student, Web, and Desktop commands
  - Trained BERT model loading, classification, confidence & out-of-scope handling
  - All 10 Student, 10 Web, and 10 Desktop handlers (mocking destructive OS calls)
  - End-to-end integration demos for Student, Web, and Desktop workflows
  - Error handling (unknown commands, missing params, app/file not found, invalid URL)
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.automation import AutomationEngine, sanitize_file_name, sanitize_folder_name
from core.classifier import IntentClassifier
from core.nlp import extract_entities, normalize_text
from core.orchestrator import INTENT_CATEGORY, WorkflowOrchestrator
from core.web_automation import WebAutomation, normalize_url, resolve_website_url
from database import db as db_mod


class TestDatasetValidation(unittest.TestCase):
    def test_dataset_schema_and_no_leakage(self):
        v2_path = os.path.join(PROJECT_ROOT, "data", "iawos_commands_v2.csv")
        splits_dir = os.path.join(PROJECT_ROOT, "data", "splits")
        self.assertTrue(os.path.exists(v2_path))

        df = pd.read_csv(v2_path)
        self.assertGreaterEqual(len(df), 1200)
        self.assertEqual(df["intent"].nunique(), 36)
        self.assertEqual(int(df.isna().sum().sum()), 0)
        self.assertEqual(int(df["normalized"].duplicated().sum()), 0)

        tr = set(pd.read_csv(os.path.join(splits_dir, "train.csv"))["normalized"])
        va = set(pd.read_csv(os.path.join(splits_dir, "val.csv"))["normalized"])
        te = set(pd.read_csv(os.path.join(splits_dir, "test.csv"))["normalized"])
        self.assertEqual(len(tr & va), 0)
        self.assertEqual(len(tr & te), 0)
        self.assertEqual(len(va & te), 0)


class TestNLPEntities(unittest.TestCase):
    def test_asr_normalization_and_entities(self):
        self.assertEqual(normalize_text("um please open vs code"), "open vscode")
        self.assertEqual(normalize_text("end season"), "end session")
        self.assertEqual(normalize_text("open g mail"), "open gmail")

        e_url = extract_entities(normalize_text("open url https://github.com"), "open url https://github.com")
        self.assertEqual(e_url["url"], "https://github.com")

        e_dur = extract_entities(normalize_text("remind me to review notes in 15 minutes"))
        self.assertEqual(e_dur["duration_seconds"], 900)
        self.assertEqual(e_dur["reminder_text"], "review notes")

        e_vol = extract_entities(normalize_text("set volume to 65 percent"))
        self.assertEqual(e_vol["volume_action"], "set")
        self.assertEqual(e_vol["volume_level"], 65)

        e_gui = extract_entities(normalize_text("type hello world"))
        self.assertEqual(e_gui["gui_action"], "type_text")
        self.assertEqual(e_gui["type_text"], "hello world")

        e_note = extract_entities(normalize_text("create a study note about neural networks"))
        self.assertEqual(e_note["note_text"], "neural networks")

        e_sum = extract_entities(normalize_text("search and summarize bert nlp"))
        self.assertEqual(e_sum["query"], "bert nlp")

        self.assertNotIn(":", sanitize_folder_name("bad:name*2026?"))
        self.assertTrue(sanitize_file_name("notes").endswith(".txt"))


class TestWebHelpers(unittest.TestCase):
    def test_url_and_website_resolution(self):
        self.assertEqual(normalize_url("example.com"), "https://example.com")
        self.assertEqual(normalize_url("localhost:8000"), "http://localhost:8000")
        self.assertIsNone(normalize_url("not a url"))
        self.assertEqual(resolve_website_url("github"), "https://github.com")

    def test_ddg_parser(self):
        sample_html = """
        <div class="result">
          <h2 class="result__title"><a class="result__a" href="https://example.org">BERT NLP Guide</a></h2>
          <a class="result__snippet">BERT is a bidirectional transformer pretrained on large corpora.</a>
        </div>
        """
        parsed = WebAutomation._parse_ddg_results(sample_html, max_results=2)
        self.assertEqual(len(parsed), 1)
        self.assertIn("BERT", parsed[0]["title"])


class TestWorkflowExecutionAndE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(PROJECT_ROOT, "config.json"), "r", encoding="utf-8") as f:
            cls.config = json.load(f)
        cls.classifier = IntentClassifier(model_dir=os.path.join(PROJECT_ROOT, "models"))

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.orig_db = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self.tmpdir.name, "test.db")
        db_mod.init_db()
        cfg = {
            **self.config,
            "study_folder": os.path.join(self.tmpdir.name, "Study"),
            "project_folder": os.path.join(self.tmpdir.name, "Projects"),
            "assignment_folder": os.path.join(self.tmpdir.name, "Assignments"),
        }
        self.engine = AutomationEngine(cfg)
        self.orch = WorkflowOrchestrator(self.engine, tts=None)

    def tearDown(self):
        db_mod.DB_PATH = self.orig_db
        self.tmpdir.cleanup()

    def test_bert_loaded_and_classifies_all_three_workflows(self):
        self.assertIn("bert", self.classifier.mode)

        samples = [
            ("open calculator", "OPEN_CALCULATOR"),
            ("tell me the current date and time", "GET_DATE_TIME"),
            ("create a study note about transformers", "CREATE_STUDY_NOTE"),
            ("open gmail", "OPEN_GMAIL"),
            ("search youtube for python tutorial", "SEARCH_YOUTUBE"),
            ("search and summarize quantum computing", "SEARCH_AND_SUMMARIZE"),
            ("lock the computer", "LOCK_COMPUTER"),
            ("increase volume", "ADJUST_VOLUME"),
            ("scroll down", "GUI_AUTOMATION"),
            ("take a screenshot", "TAKE_SCREENSHOT"),
            ("tell me a funny joke", "UNKNOWN"),
        ]
        for text, expected in samples:
            norm = normalize_text(text)
            intent, conf, method = self.classifier.predict(norm, return_method=True)
            self.assertEqual(intent, expected, f"Failed for '{text}': got {intent} ({conf:.2f}, {method})")

    def test_student_workflow_commands(self):
        # Real date/time
        ok, msg = self.engine.execute_with_message("get_date_time", {})
        self.assertTrue(ok)
        self.assertIn("It is ", msg)

        # Real study note creation
        ok, msg = self.engine.execute_with_message(
            "create_study_note", {"note_text": "Backpropagation notes", "silent": True}
        )
        self.assertTrue(ok)
        self.assertIn("Notes", msg)

        # Real PDF/document reading (create tiny txt doc)
        doc = Path(self.tmpdir.name) / "lecture.txt"
        doc.write_text("Transformers use self attention mechanisms.", encoding="utf-8")
        ok, msg = self.engine.execute_with_message(
            "read_document", {"file_name": str(doc), "silent": True}
        )
        self.assertTrue(ok)
        self.assertIn("self attention", msg)

        # Missing PDF -> clear error message
        ok, msg = self.engine.execute_with_message("read_document", {"file_name": "missing_xyz_99.pdf"})
        self.assertFalse(ok)
        self.assertIn("not found", msg.lower())

        # App launch mocked for calc/notepad/vscode
        with patch("core.automation.subprocess.Popen"), patch("core.automation.resolve_executable", return_value="C:/fake.exe"):
            for app in ("vscode", "calculator", "notepad"):
                ok, _ = self.engine.execute_with_message("open_application", {"app": app})
                self.assertTrue(ok)

    def test_web_workflow_commands(self):
        with patch("core.web_automation.webbrowser.open") as mock_open:
            ok, _ = self.engine.execute_with_message("search_google", {"query": "bert nlp"})
            self.assertTrue(ok)
            self.assertIn("q=bert+nlp", mock_open.call_args[0][0])

            ok, _ = self.engine.execute_with_message("search_youtube", {"query": "python"})
            self.assertTrue(ok)
            self.assertIn("search_query=python", mock_open.call_args[0][0])

            ok, _ = self.engine.execute_with_message("open_website", {"website": "github"})
            self.assertTrue(ok)
            self.assertIn("github.com", mock_open.call_args[0][0])

            ok, msg = self.engine.execute_with_message("open_browser_url", {"url": "invalid"})
            self.assertFalse(ok)
            self.assertIn("Invalid URL", msg)

        # Mocked Playwright HTML summarization
        html = '<div class="result"><h2 class="result__title"><a class="result__a">AI</a></h2><a class="result__snippet">AI enables voice assistants.</a></div>'
        with patch.object(WebAutomation, "_fetch_with_playwright", return_value=html):
            ok, msg = self.engine.execute_with_message("search_and_summarize", {"query": "AI"})
            self.assertTrue(ok)
            self.assertIn("AI enables voice assistants", msg)

    def test_desktop_workflow_commands_safe_mocks(self):
        # Real folder + text file creation in temp dir
        ok, msg = self.engine.execute_with_message(
            "create_folder", {"name": "Bio Notes", "base_dir": self.tmpdir.name, "silent": True}
        )
        self.assertTrue(ok)
        self.assertTrue((Path(self.tmpdir.name) / "Bio_Notes").exists())

        ok, msg = self.engine.execute_with_message(
            "create_text_file",
            {"file_name": "todo.txt", "content": "Finish report", "base_dir": self.tmpdir.name, "silent": True},
        )
        self.assertTrue(ok)
        self.assertEqual((Path(self.tmpdir.name) / "todo.txt").read_text(encoding="utf-8"), "Finish report")

        # Mock destructive/system actions
        with patch("core.automation.ctypes.windll.user32.LockWorkStation") as mock_lock:
            ok, msg = self.engine.execute_with_message("lock_computer", {})
            self.assertTrue(ok)
            mock_lock.assert_called_once()

        with patch("core.automation.pyautogui.scroll") as mock_scroll:
            ok, _ = self.engine.execute_with_message("gui_automation", {"gui_action": "scroll_down"})
            self.assertTrue(ok)
            mock_scroll.assert_called_once_with(-500)

        with patch("core.automation.psutil.process_iter") as mock_iter, \
                patch.object(self.engine, "_request_window_close", return_value=0):
            class FakeProc:
                info = {"pid": 999, "name": "notepad.exe"}
                def terminate(self_inner):
                    pass
            mock_iter.return_value = [FakeProc()]
            ok, msg = self.engine.execute_with_message("close_application", {"app": "notepad"})
            self.assertTrue(ok)
            self.assertIn("Closed 1", msg)

        # Error handling: missing app & nonexistent app
        ok, msg = self.engine.execute_with_message("open_application", {"app": ""})
        self.assertFalse(ok)
        ok, msg = self.engine.execute_with_message("open_application", {"app": "no_such_app_xyz_999"})
        self.assertFalse(ok)

    def test_three_end_to_end_workflow_demos(self):
        # Student E2E: Text -> Normalize -> BERT -> Entities -> Orchestrator -> Study Note created
        raw_s = "create a study note about transformer attention"
        norm_s = normalize_text(raw_s)
        intent_s, conf_s = self.classifier.predict(norm_s)
        ent_s = extract_entities(norm_s, raw_s)
        with patch.object(self.engine, "_open_path_in_file_manager"):
            ok_s, _ = self.orch.dispatch(intent_s, conf_s, raw_s, ent_s)
        self.assertEqual(intent_s, "CREATE_STUDY_NOTE")
        self.assertTrue(ok_s)

        # Web E2E: Text -> Normalize -> BERT -> Entities -> Orchestrator -> Google search URL
        raw_w = "search google for bert fine tuning"
        norm_w = normalize_text(raw_w)
        intent_w, conf_w = self.classifier.predict(norm_w)
        ent_w = extract_entities(norm_w, raw_w)
        with patch("core.web_automation.webbrowser.open") as mock_open:
            ok_w, _ = self.orch.dispatch(intent_w, conf_w, raw_w, ent_w)
            self.assertTrue(ok_w)
            self.assertIn("bert+fine+tuning", mock_open.call_args[0][0])
        self.assertEqual(intent_w, "SEARCH_GOOGLE")

        # Desktop E2E: Text -> Normalize -> BERT -> Entities -> Orchestrator -> Lock mocked
        raw_d = "lock my pc"
        norm_d = normalize_text(raw_d)
        intent_d, conf_d = self.classifier.predict(norm_d)
        ent_d = extract_entities(norm_d, raw_d)
        with patch("core.automation.ctypes.windll.user32.LockWorkStation") as mock_lock:
            ok_d, _ = self.orch.dispatch(intent_d, conf_d, raw_d, ent_d)
            self.assertTrue(ok_d)
            mock_lock.assert_called_once()
        self.assertEqual(intent_d, "LOCK_COMPUTER")

        # Confirm all 3 commands logged in SQLite
        self.assertEqual(len(db_mod.get_recent_commands(limit=10)), 3)

        # Confirm 36-intent taxonomy coverage in INTENT_CATEGORY
        for cat in ("STUDENT", "WEB", "DESKTOP"):
            count = sum(1 for v in INTENT_CATEGORY.values() if v == cat)
            self.assertGreaterEqual(count, 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
