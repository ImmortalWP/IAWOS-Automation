"""tests/test_sessions_and_features.py - checks that need no models, no microphone and no real apps.
Run: python -m unittest tests.test_sessions_and_features -v
"""
import os
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core import orchestrator as orch_mod
from core.asr import BLOCK_SECONDS, ASRModule
from core.classifier import IntentClassifier
from core.nlp import extract_entities, normalize_text
from core import session_windows as sw
from core.orchestrator import WorkflowOrchestrator
from core.web_automation import WebAutomation
from database import db as db_mod


class FakeEngine:
    """Records every action instead of doing it."""

    def __init__(self):
        self.config = {}
        self.calls = []
        self.active_timer = None

    def execute_with_message(self, action, params):
        self.calls.append(action)
        if action == "close_sessions":
            db_mod.close_open_sessions()
        if action == "start_timer":
            self.active_timer = {"remaining": params.get("duration_seconds", 1500)}
        if action == "stop_timer":
            self.active_timer = None
        return True, "ok"


class TempDb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self.tmp.name, "t.db")
        db_mod.init_db()

    def tearDown(self):
        db_mod.DB_PATH = self.old
        self.tmp.cleanup()

    def rows(self):
        return sorted(db_mod.get_recent_sessions(limit=50), key=lambda r: r["session_id"])


class TestSessions(TempDb):
    def setUp(self):
        super().setUp()
        self.engine = FakeEngine()
        self.orch = WorkflowOrchestrator(self.engine)
        self.clock = datetime(2026, 1, 1, 10, 0, 0)
        test = self

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return test.clock

        for p in (patch.object(db_mod, "datetime", Clock),
                  patch.object(orch_mod.time, "time", lambda: test.clock.timestamp())):
            p.start()
            self.addCleanup(p.stop)

    def say(self, intent, then=0):
        result = self.orch.dispatch(intent, 0.9, intent.lower())
        self.clock += timedelta(seconds=then)
        return result

    def test_coding_session_counts_real_time(self):
        self.say("CODING_WORKFLOW", then=600)
        self.assertIsNone(self.rows()[0]["end_time"])
        self.assertEqual(self.orch.active_focus_seconds(), 600)
        self.say("END_SESSION")
        self.assertEqual(self.rows()[0]["duration_seconds"], 600)

    def test_repeating_start_does_not_open_twice(self):
        self.say("CODING_WORKFLOW")
        n = len(self.engine.calls)
        self.say("CODING_WORKFLOW")
        self.assertEqual(len(self.engine.calls), n)
        self.assertEqual(len(self.rows()), 1)

    def test_pause_is_not_counted(self):
        self.say("STUDY_WORKFLOW", then=100)
        self.say("PAUSE_STUDY_SESSION", then=1000)
        self.say("RESUME_STUDY_SESSION", then=50)
        self.say("STOP_STUDY_SESSION")
        self.assertEqual(self.rows()[0]["duration_seconds"], 150)

    def test_break_pauses_study_and_resume_ends_break(self):
        self.say("STUDY_WORKFLOW", then=100)
        self.say("BREAK_WORKFLOW", then=300)
        self.assertEqual(self.orch.study_state, "STUDY_PAUSED")
        self.say("RESUME_SESSION", then=200)
        self.assertEqual(self.orch.study_state, "STUDY_ACTIVE")
        self.say("END_SESSION")
        study, rest = self.rows()
        self.assertEqual((study["duration_seconds"], rest["duration_seconds"]), (300, 300))

    def test_new_work_ends_the_old_session(self):
        self.say("STUDY_WORKFLOW", then=100)
        self.say("CODING_WORKFLOW", then=50)
        self.orch.shutdown()
        self.assertEqual([r["duration_seconds"] for r in self.rows()], [100, 50])

    def test_unknown_command_is_logged_and_does_nothing(self):
        ok, _ = self.orch.dispatch("UNKNOWN", 0.0, "sing me a song")
        self.assertFalse(ok)
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(len(db_mod.get_recent_commands(limit=5)), 1)


class FakeDesktop:
    """Windows that exist only in memory; starting a program adds one."""

    def __init__(self, test):
        self.windows = {1: (10, "chrome.exe", "Mine"), 2: (11, "code.exe", "Mine")}
        self.next = 100
        for p in (patch.object(sw, "list_windows", lambda: dict(self.windows)),
                  patch.object(sw, "close_window", lambda h: self.windows.pop(h, None)),
                  patch.object(sw.subprocess, "Popen", self.popen),
                  patch.object(sw.time, "sleep", lambda s: None)):
            p.start()
            test.addCleanup(p.stop)

    def add(self, name, pid=50):
        self.next += 1
        self.windows[self.next] = (pid, name, "New")
        return self.next

    def popen(self, args):
        if "--new-window" in args:
            self.add("chrome.exe")


class TestSessionWindows(TempDb):
    def setUp(self):
        super().setUp()
        self.desk = FakeDesktop(self)

    def test_only_session_windows_close(self):
        t = sw.SessionWindows("C:/chrome.exe")
        t.open_url("https://a.com")
        t.open_url("https://b.com")          # a tab, not a second window
        self.assertEqual(len(self.desk.windows), 3)
        t.expect("winword.exe")
        word = self.desk.add("winword.exe")
        other = self.desk.add("spotify.exe")
        users_chrome = self.desk.add("chrome.exe")
        self.assertEqual(t.close(), 2)
        self.assertEqual(set(self.desk.windows), {1, 2, other, users_chrome})
        self.assertNotIn(word, self.desk.windows)

    def test_reused_handle_is_left_alone(self):
        t = sw.SessionWindows("C:/chrome.exe")
        t.expect("notepad.exe")
        h = self.desk.add("notepad.exe", pid=50)
        t.scan()
        self.desk.windows[h] = (99, "notepad.exe", "Someone else")
        self.assertEqual(t.close(), 0)
        self.assertIn(h, self.desk.windows)

    def session(self, intent):
        """Start a session on an engine whose every step opens one new window."""
        desk = self.desk

        class Engine(FakeEngine):
            def begin_session_windows(self):
                self.tracker = sw.SessionWindows("C:/chrome.exe")
                return self.tracker

            def finish_session_windows(self):
                self.tracker.scan()

            def execute_with_message(self, action, params):
                if action.startswith("open_"):
                    self.tracker.expect(action)
                    desk.add(action)
                return super().execute_with_message(action, params)

        orch = WorkflowOrchestrator(Engine())
        orch.dispatch(intent, 0.9, intent)
        self.assertGreater(len(desk.windows), 2)
        return orch

    def test_end_session_closes_every_kind(self):
        for intent in ("STUDY_WORKFLOW", "CODING_WORKFLOW", "ASSIGNMENT_WORKFLOW", "BREAK_WORKFLOW"):
            with self.subTest(intent):
                orch = self.session(intent)
                orch.dispatch("END_SESSION", 0.9, "end session")
                self.assertEqual(set(self.desk.windows), {1, 2})
                self.assertIn("it had opened", orch.last_response)

    def test_stop_study_session_closes_its_windows(self):
        self.session("STUDY_WORKFLOW").dispatch("STOP_STUDY_SESSION", 0.9, "stop study session")
        self.assertEqual(set(self.desk.windows), {1, 2})

    def test_closing_the_app_leaves_windows_open(self):
        orch = self.session("STUDY_WORKFLOW")
        n = len(self.desk.windows)
        orch.shutdown()
        self.assertEqual(len(self.desk.windows), n)


class TestDatabase(TempDb):
    def add(self, kind, start, seconds, done=1):
        end = (start + timedelta(seconds=seconds)).isoformat() if seconds is not None else None
        with db_mod.db_session() as c:
            c.execute("INSERT INTO sessions (workflow_type,start_time,end_time,duration_seconds,completed_flag) VALUES (?,?,?,?,?)",
                      (kind, start.isoformat(), end, seconds, done))

    def test_productivity_score_uses_weights(self):
        now = datetime.now() - timedelta(hours=3)
        self.add("STUDY_WORKFLOW", now, 3600)
        self.add("ASSIGNMENT_WORKFLOW", now, 3600)
        self.add("BREAK_WORKFLOW", now, 3600)
        self.assertAlmostEqual(db_mod.get_productivity_score(), 1.0 + 0.9 + 0.1, places=2)

    def test_repair_fixes_stale_sessions_once(self):
        self.add("STUDY_WORKFLOW", datetime.now() - timedelta(days=40), 40 * 86400)
        self.add("STUDY_WORKFLOW", datetime.now() - timedelta(days=2), 1500)
        self.assertGreaterEqual(db_mod.repair_sessions(), 1)
        self.assertLessEqual(max(r["duration_seconds"] or 0 for r in self.rows()), db_mod.MAX_SESSION_SECONDS)
        self.assertIn(1500, [r["duration_seconds"] for r in self.rows()])
        self.assertEqual(db_mod.repair_sessions(), 0)

    def test_sus_score(self):
        self.assertEqual(db_mod.sus_score([5, 1] * 5), 100.0)
        self.assertEqual(db_mod.sus_score([3] * 10), 50.0)
        db_mod.add_sus_response([5, 1] * 5)
        db_mod.add_sus_response([3] * 10)
        self.assertEqual(tuple(db_mod.get_sus_summary()), (2, 75.0))


class TestRules(unittest.TestCase):
    """The rules must work with no models at all (keyword mode)."""

    @classmethod
    def setUpClass(cls):
        cls.clf = IntentClassifier(model_dir=os.path.join(PROJECT_ROOT, "no_models_here"))

    def test_close_and_stop_never_open_or_start(self):
        for text, want in [
            ("close notepad", "CLOSE_APP"),
            ("close chrome", "CLOSE_APP"),
            ("stop study session", "STOP_STUDY_SESSION"),
            ("pause study session", "PAUSE_STUDY_SESSION"),
            ("open github", "OPEN_WEBSITE"),
            ("take a break", "BREAK_WORKFLOW"),
            ("open recycle bin", "OPEN_RECYCLE_BIN"),
            ("empty the recycle bin", "EMPTY_RECYCLE_BIN"),
            ("ask chatgpt to explain recursion", "ASK_CHATGPT"),
            ("skip 10 seconds", "SKIP_MEDIA"),
            ("open my computer", "OPEN_FILE_EXPLORER"),
            ("read sample_eval.txt", "READ_DOCUMENT"),
            ("lock the computer", "LOCK_COMPUTER"),
        ]:
            with self.subTest(text):
                self.assertEqual(self.clf.predict(normalize_text(text))[0], want)

    def test_misheard_session_commands(self):
        for text in ("stop steady session", "stop study season", "top study session", "stopped study session",
                     "stop the study section", "the story says on", "top story says son"):
            with self.subTest(text):
                self.assertEqual(self.clf.predict(normalize_text(text))[0], "STOP_STUDY_SESSION")
        self.assertEqual(self.clf.predict(normalize_text("start steady session"))[0], "STUDY_WORKFLOW")

    def test_wrong_model_guess_cannot_lock_the_pc(self):
        with patch.object(self.clf, "_predict_bert", return_value=("LOCK_COMPUTER", 0.99, 0.98)):
            self.assertEqual(self.clf.predict("tidy up my laptop")[0], "UNKNOWN")
            self.assertEqual(self.clf.predict("lock my laptop")[0], "LOCK_COMPUTER")

    def test_entities(self):
        text = "ask chatgpt to explain recursion"
        self.assertIn("explain recursion", extract_entities(normalize_text(text), text)["ai_prompt"])


class TestYouTubeParser(unittest.TestCase):
    def test_bad_page_gives_no_results(self):
        self.assertEqual(WebAutomation._parse_youtube_results("<html></html>"), [])

    def test_reads_titles(self):
        page = ('<script>var ytInitialData = {"a":[{"videoRenderer":{"videoId":"x1","title":{"runs":[{"text":"BERT explained"}]},'
                '"ownerText":{"runs":[{"text":"NLP Channel"}]},"lengthText":{"simpleText":"10:01"}}}]};</script>')
        out = WebAutomation._parse_youtube_results(page)
        self.assertEqual(len(out), 1)
        self.assertIn("BERT explained", str(out[0]))


class TestSpeed(unittest.TestCase):
    """The recording ends soon after the speaker, and the backup model loads only when used."""

    @staticmethod
    def _stopped_at(levels):
        seen = []
        for n, level in enumerate(levels, start=1):
            if ASRModule._speech_ended(seen, level):
                return n * BLOCK_SECONDS
        return None

    def test_short_pause_inside_a_command_does_not_end_it(self):
        levels = [0.001] * 10 + [0.05] * 15 + [0.001] * 12 + [0.05] * 15    # 0.6 s pause
        self.assertIsNone(self._stopped_at(levels))

    def test_recording_ends_within_a_second_of_the_last_word(self):
        levels = [0.001] * 10 + [0.05] * 20 + [0.001] * 40                  # speech ends at 1.5 s
        self.assertLessEqual(self._stopped_at(levels), 2.5)

    def test_random_forest_loads_on_first_use(self):
        clf = IntentClassifier.__new__(IntentClassifier)
        clf.rf_model = clf.vectorizer = clf.label_encoder = clf._rf_paths = None
        clf._rf_lock = threading.Lock()
        clf._find_rf(os.path.join(PROJECT_ROOT, "models", "rf_baseline"))
        self.assertIsNone(clf.rf_model)
        intent, confidence = clf._predict_rf("open notepad")
        self.assertEqual(intent, "OPEN_NOTEPAD")
        self.assertGreater(confidence, 0.0)
        self.assertIsNotNone(clf.rf_model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
