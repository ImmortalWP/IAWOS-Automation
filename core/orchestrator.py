# core/orchestrator.py — Workflow Orchestrator
# Routes all 35 actionable intents (5 macro workflows + 10 Student + 10 Web +
# 10 Desktop) plus legacy aliases to AutomationEngine. Owns SQLite session
# lifecycle, tracks last_response for GUI/TTS output, and handles ambiguity.

import json
import os
import time

from database.db import end_session, log_command, start_session

# Spoken names for the sessions that stay open until they are ended
SESSION_NAMES = {
    "STUDY_WORKFLOW": "Study session",
    "CODING_WORKFLOW": "Coding session",
    "ASSIGNMENT_WORKFLOW": "Assignment session",
    "BREAK_WORKFLOW": "Break",
}

WORKFLOW_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "workflows")

# Maps intents to their high-level workflow category
INTENT_CATEGORY = {
    # Macro
    "STUDY_WORKFLOW": "MACRO",
    "STOP_STUDY_SESSION": "MACRO",
    "PAUSE_STUDY_SESSION": "MACRO",
    "RESUME_STUDY_SESSION": "MACRO",
    "CODING_WORKFLOW": "MACRO",
    "ASSIGNMENT_WORKFLOW": "MACRO",
    "BREAK_WORKFLOW": "MACRO",
    "END_SESSION": "MACRO",
    "PAUSE_SESSION": "MACRO",
    "RESUME_SESSION": "MACRO",
    # Student (10)
    "OPEN_VSCODE": "STUDENT",
    "OPEN_CALCULATOR": "STUDENT",
    "OPEN_NOTEPAD": "STUDENT",
    "OPEN_STUDY_FOLDER": "STUDENT",
    "STUDENT_SEARCH_TOPIC": "STUDENT",
    "STUDENT_EDU_YOUTUBE": "STUDENT",
    "CREATE_STUDY_NOTE": "STUDENT",
    "READ_DOCUMENT": "STUDENT",
    "SET_STUDY_REMINDER": "STUDENT",
    "GET_DATE_TIME": "STUDENT",
    # Web (10)
    "OPEN_GOOGLE": "WEB",
    "SEARCH_GOOGLE": "WEB",
    "OPEN_YOUTUBE": "WEB",
    "SEARCH_YOUTUBE": "WEB",
    "OPEN_GMAIL": "WEB",
    "OPEN_CHATGPT": "WEB",
    "OPEN_WEBSITE": "WEB",
    "WEB_SEARCH_INFO": "WEB",
    "OPEN_URL": "WEB",
    "SEARCH_AND_SUMMARIZE": "WEB",
    # Desktop (10)
    "OPEN_APP": "DESKTOP",
    "CLOSE_APP": "DESKTOP",
    "OPEN_FILE_EXPLORER": "DESKTOP",
    "CREATE_FOLDER": "DESKTOP",
    "CREATE_TEXT_FILE": "DESKTOP",
    "TAKE_SCREENSHOT": "DESKTOP",
    "ADJUST_VOLUME": "DESKTOP",
    "LOCK_COMPUTER": "DESKTOP",
    "OPEN_FILE_OR_DIR": "DESKTOP",
    "GUI_AUTOMATION": "DESKTOP",
    # Rule-handled extras (no trained class)
    "ASK_CHATGPT": "WEB",
    "SUMMARIZE_YOUTUBE": "WEB",
    "SKIP_MEDIA": "WEB",
    "OPEN_RECYCLE_BIN": "DESKTOP",
    "EMPTY_RECYCLE_BIN": "DESKTOP",
    # Backwards-compatible aliases
    "OPEN_CHROME": "DESKTOP",
    "OPEN_TERMINAL": "DESKTOP",
    "OPEN_DOWNLOADS": "DESKTOP",
}


class WorkflowOrchestrator:
    def __init__(self, automation_engine, tts=None):
        self.engine = automation_engine
        self.tts = tts
        self.registry = self._load_registry()
        self.current_session_id = None      # open Coding / Assignment / Break session
        self.current_intent = None
        self.current_paused = False
        self.study_session_id = None
        self._started_at: dict[int, float] = {}
        self._pause_started: dict[int, float] = {}   # session id -> when the pause began
        self._pause_total: dict[int, float] = {}     # session id -> paused seconds so far
        self._study_timer_left: int | None = None    # study timer set aside during a break
        self._windows: dict = {}                     # session id -> windows that session opened
        self._closed_windows = 0
        self.study_state = "IDLE"   # IDLE | STUDY_ACTIVE | STUDY_PAUSED | STUDY_COMPLETED
        self.last_response = ""
        print(f"[Orchestrator] Loaded {len(self.registry)} workflow definitions.")

    def _load_registry(self) -> dict:
        registry = {}
        if not os.path.exists(WORKFLOW_DIR):
            return registry
        for filename in sorted(os.listdir(WORKFLOW_DIR)):
            if filename.endswith(".json"):
                path = os.path.join(WORKFLOW_DIR, filename)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        wf = json.load(f)
                        registry[wf["intent"]] = wf
                except Exception as e:
                    print(f"[Orchestrator] Error loading {filename}: {e}")
        return registry

    def _respond(self, message: str) -> None:
        self.last_response = message
        if message:
            print(f"[IAWOS] {message}")
            if self.tts is not None:
                self.tts.speak(message)

    def dispatch(
        self,
        intent: str,
        confidence: float,
        raw_text: str = "",
        entities: dict | None = None,
    ):
        """
        Execute a macro workflow or single-action command.
        Returns: (success: bool, step_results: list[dict])
        """
        if intent in ("LOW_CONFIDENCE", "UNKNOWN"):
            msg = f"I could not understand '{raw_text}'. Please try rephrasing your command."
            self._log_command(raw_text, intent, confidence)
            self._respond(msg)
            return False, [{"id": 1, "description": msg, "success": False}]

        entities = entities or {}
        self._closed_windows = 0
        self._log_command(raw_text, intent, confidence)

        # Study session lifecycle control handlers (state machine)
        if intent == "STOP_STUDY_SESSION":
            return self._handle_stop_study_session()
        if intent == "PAUSE_STUDY_SESSION":
            return self._handle_pause_study_session()
        if intent == "RESUME_STUDY_SESSION":
            return self._handle_resume_study_session()
        if intent in ("PAUSE_SESSION", "RESUME_SESSION"):
            return self._handle_pause_resume(pause=intent == "PAUSE_SESSION")

        # Repeating a start command must not open everything a second time
        if intent in ("CODING_WORKFLOW", "ASSIGNMENT_WORKFLOW") and intent == self.current_intent:
            msg = f"{SESSION_NAMES[intent]} is already active. Say 'end session' to finish it."
            self._respond(msg)
            return True, [{"id": 1, "description": msg, "success": True}]

        # Prevent duplicate STUDY_WORKFLOW starts when already active/paused
        if intent == "STUDY_WORKFLOW" and self.study_state in ("STUDY_ACTIVE", "STUDY_PAUSED"):
            state_desc = "active" if self.study_state == "STUDY_ACTIVE" else "paused"
            msg = (
                f"A study session is already {state_desc}. "
                f"Say 'stop study session' to end it"
                + (" or 'resume study session' to continue." if self.study_state == "STUDY_PAUSED" else " or 'pause study session' to pause.")
            )
            self._respond(msg)
            return True, [{"id": 1, "description": msg, "success": True}]

        # Single-action commands (Student, Web, Desktop + aliases)
        if intent not in self.registry:
            success, message = self._dispatch_single_action(intent, entities)
            self._respond(message)
            return success, [{"id": 1, "description": message, "success": success}]

        # Multi-step macro workflows
        workflow = self.registry[intent]
        print(f"\n[Orchestrator] --- Dispatching: {workflow['description']} ---")

        if intent == "END_SESSION":
            return self._handle_end_session(workflow)

        self._prepare_new_session(intent)
        session_id = self._start_session(intent)
        started_at = time.time()
        if session_id is not None and intent != "STUDY_WORKFLOW":
            self.current_session_id = session_id
            self.current_intent = intent
            self.current_paused = False
        if session_id is not None:
            self._started_at[session_id] = started_at

        begin = getattr(self.engine, "begin_session_windows", None)
        tracker = begin() if begin and session_id is not None else None
        if tracker is not None:
            self._windows[session_id] = tracker
        try:
            return self._run_steps(intent, workflow, session_id)
        finally:
            if tracker is not None:
                self.engine.finish_session_windows()

    def _run_steps(self, intent: str, workflow: dict, session_id):
        """Run the steps of a macro workflow and report how it went."""
        success_count = 0
        total_steps = len(workflow["steps"])
        step_results = []

        for step in workflow["steps"]:
            step_desc = step["description"]
            step_id = step["id"]
            action = step.get("action")
            print(f"[Orchestrator] Step {step_id}/{total_steps}: {step_desc}")

            if action == "log_session" and session_id is not None:
                success, step_msg = True, f"Session recorded (id={session_id})."
            else:
                success, step_msg = self._execute_step(step)

            display_desc = step_desc if success else f"{step_desc} — FAILED: {step_msg}"
            step_results.append({
                "id": step_id,
                "description": display_desc,
                "success": success,
                "error": "" if success else step_msg,
            })

            if success:
                success_count += 1
            elif step.get("critical", False):
                self._end_session(session_id, completed=False)
                self.current_session_id = None
                self.current_intent = None
                msg = f"{workflow['description']} stopped: '{step_desc}' failed ({step_msg})."
                self._respond(msg)
                return False, step_results
            else:
                print(f"[Orchestrator]   [FAIL] Non-critical step failed: {step_msg}")

        failed_steps = [r for r in step_results if not r["success"]]
        if intent == "STUDY_WORKFLOW":
            # Keep STUDY_WORKFLOW open in STUDY_ACTIVE state until STOP_STUDY_SESSION!
            self.study_session_id = session_id
            self.study_state = "STUDY_ACTIVE"
            if failed_steps:
                failed_names = "; ".join(r["description"] for r in failed_steps)
                msg = f"Study session started ({success_count}/{total_steps} steps succeeded). Failed: {failed_names}"
            else:
                msg = f"Study session started ({success_count}/{total_steps} steps). Say 'pause study session' or 'stop study session' anytime."
        elif failed_steps:
            failed_names = "; ".join(r["description"] for r in failed_steps)
            msg = f"{SESSION_NAMES.get(intent, workflow['description'])} started ({success_count}/{total_steps} steps succeeded). Failed: {failed_names}"
        else:
            msg = f"{SESSION_NAMES.get(intent, workflow['description'])} started ({success_count}/{total_steps} steps). Say 'end session' when you finish."

        self._respond(msg)
        return len(failed_steps) == 0, step_results

    # ── Study Session State-Machine Handlers ────────────────────────────────
    def _handle_stop_study_session(self):
        if self.study_state not in ("STUDY_ACTIVE", "STUDY_PAUSED"):
            msg = "No active study session to stop."
            self._respond(msg)
            return True, [{"id": 1, "description": msg, "success": True}]

        # During a break the running timer belongs to the break, so leave it alone
        timer_ok, timer_msg = (False, "")
        if self.current_session_id is None:
            timer_ok, timer_msg = self.engine.execute_with_message("stop_timer", {})
        duration_sec = self._end_session(self.study_session_id, completed=True)
        self.study_session_id = None
        self._study_timer_left = None
        self.study_state = "STUDY_COMPLETED"

        mins, secs = divmod(int(duration_sec), 60)
        msg = f"Study session stopped and saved (duration: {mins}m {secs}s)." + self._closed_note()
        self._respond(msg)
        return True, [
            {"id": 1, "description": timer_msg if timer_ok else "Timer stopped (no running timer found)", "success": True},
            {"id": 2, "description": f"Saved study session end time & duration ({mins}m {secs}s)", "success": True},
        ]

    def _handle_pause_study_session(self):
        if self.study_state == "STUDY_PAUSED":
            msg = "Study session is already paused. Say 'resume study session' to continue."
            self._respond(msg)
            return True, [{"id": 1, "description": msg, "success": True}]
        if self.study_state != "STUDY_ACTIVE":
            msg = "No active study session to pause."
            self._respond(msg)
            return False, [{"id": 1, "description": msg, "success": False}]

        ok, timer_msg = self.engine.execute_with_message("pause_timer", {})
        self._pause_clock(self.study_session_id)
        self.study_state = "STUDY_PAUSED"
        msg = f"Study session paused. {timer_msg}"
        self._respond(msg)
        return True, [{"id": 1, "description": msg, "success": ok}]

    def _handle_resume_study_session(self):
        if self.study_state == "STUDY_ACTIVE":
            msg = "Study session is already active."
            self._respond(msg)
            return True, [{"id": 1, "description": msg, "success": True}]
        if self.study_state != "STUDY_PAUSED":
            msg = "No paused study session to resume. Say 'start study session' to begin one."
            self._respond(msg)
            return False, [{"id": 1, "description": msg, "success": False}]

        self._finish_current_session()   # a break ends when studying resumes
        if self._study_timer_left:
            ok, timer_msg = self.engine.execute_with_message(
                "start_timer", {"duration_seconds": self._study_timer_left, "label": "Study Session"}
            )
            self._study_timer_left = None
        else:
            ok, timer_msg = self.engine.execute_with_message("resume_timer", {})
        self._resume_clock(self.study_session_id)
        self.study_state = "STUDY_ACTIVE"
        msg = f"Study session resumed. {timer_msg}"
        self._respond(msg)
        return True, [{"id": 1, "description": msg, "success": ok}]

    # ── Session Lifecycle Helpers ───────────────────────────────────────────
    def _pause_clock(self, session_id) -> None:
        if session_id is not None:
            self._pause_started.setdefault(session_id, time.time())

    def _resume_clock(self, session_id) -> None:
        started = self._pause_started.pop(session_id, None)
        if started is not None:
            self._pause_total[session_id] = self._pause_total.get(session_id, 0.0) + time.time() - started

    def _closed_note(self) -> str:
        n = self._closed_windows
        return f" Closed {n} window{'' if n == 1 else 's'} it had opened." if n else ""

    def _finish_current_session(self) -> int | None:
        """End the open Coding / Assignment / Break session and stop its timer."""
        if self.current_session_id is None:
            return None
        self.engine.execute_with_message("stop_timer", {})
        duration = self._end_session(self.current_session_id, completed=True)
        self.current_session_id = None
        self.current_intent = None
        self.current_paused = False
        return duration

    def _finish_study_session(self) -> int | None:
        if self.study_session_id is None:
            return None
        self.engine.execute_with_message("stop_timer", {})
        duration = self._end_session(self.study_session_id, completed=True)
        self.study_session_id = None
        self._study_timer_left = None
        self.study_state = "STUDY_COMPLETED"
        return duration

    def _prepare_new_session(self, intent: str) -> None:
        """Only one session counts time at once. A break pauses studying; other work ends it."""
        self._finish_current_session()
        if intent == "BREAK_WORKFLOW" and self.study_session_id is not None:
            if self._study_timer_left is None:
                timer = getattr(self.engine, "active_timer", None)
                self._study_timer_left = timer["remaining"] if timer else None
            self._pause_clock(self.study_session_id)
            self.study_state = "STUDY_PAUSED"
        elif intent != "STUDY_WORKFLOW":
            self._finish_study_session()

    def _handle_end_session(self, workflow: dict):
        finished = []
        for name, finish in (
            (SESSION_NAMES.get(self.current_intent, "Session"), self._finish_current_session),
            (SESSION_NAMES["STUDY_WORKFLOW"], self._finish_study_session),
        ):
            duration = finish()
            if duration is not None:
                mins, secs = divmod(int(duration), 60)
                finished.append(f"{name} ended ({mins}m {secs}s)")
        # Registry step closes anything another run of the app left open
        results = []
        for step in workflow["steps"]:
            ok, step_msg = self._execute_step(step)
            results.append({
                "id": step["id"], "description": step["description"] if ok else step_msg,
                "success": ok, "error": "" if ok else step_msg,
            })
        msg = ". ".join(finished) + "." if finished else "There was no active session to end."
        msg += self._closed_note()
        self._respond(msg)
        return all(r["success"] for r in results), results

    def _handle_pause_resume(self, pause: bool):
        """'pause coding session' / 'resume session' for the session that is open now."""
        if self.current_session_id is None:
            return self._handle_pause_study_session() if pause else self._handle_resume_study_session()
        # "resume session" during a break means going back to studying
        if not pause and not self.current_paused and self.study_state == "STUDY_PAUSED":
            return self._handle_resume_study_session()
        name = SESSION_NAMES.get(self.current_intent, "Session")
        if pause == self.current_paused:
            msg = f"{name} is already {'paused' if pause else 'running'}."
            self._respond(msg)
            return True, [{"id": 1, "description": msg, "success": True}]
        _, timer_msg = self.engine.execute_with_message("pause_timer" if pause else "resume_timer", {})
        (self._pause_clock if pause else self._resume_clock)(self.current_session_id)
        self.current_paused = pause
        msg = f"{name} {'paused' if pause else 'resumed'}. {timer_msg}"
        self._respond(msg)
        return True, [{"id": 1, "description": msg, "success": True}]

    def active_focus_seconds(self) -> int:
        """Focus time of the sessions still running, for the live dashboard."""
        total = 0.0
        for sid in {self.study_session_id, self.current_session_id} - {None}:
            if sid == self.current_session_id and self.current_intent == "BREAK_WORKFLOW":
                continue
            now = self._pause_started.get(sid, time.time())
            total += max(0.0, now - self._started_at.get(sid, now) - self._pause_total.get(sid, 0.0))
        return int(total)

    def shutdown(self) -> None:
        """Close open sessions when the app window closes, so no session is left running.

        The windows a session opened stay open: closing the assistant is not ending the work.
        """
        self._windows.clear()
        self._finish_current_session()
        self._finish_study_session()

    def _execute_step(self, step: dict, max_retries: int = 1) -> tuple[bool, str]:
        action = step["action"]
        params = step.get("params", {})
        last_msg = "Unknown error."
        for attempt in range(max_retries + 1):
            try:
                ok, msg = self.engine.execute_with_message(action, params)
                if ok:
                    return True, msg
                last_msg = msg
                # Don't waste retries when an app/file simply does not exist
                if "not found" in msg.lower():
                    break
            except Exception as e:
                last_msg = str(e)
                print(f"[Orchestrator]   Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries:
                    time.sleep(0.4)
        return False, last_msg

    @staticmethod
    def _educational_query(query: str) -> str:
        """Keep YouTube results educational when the topic alone would not."""
        if not query:
            return "educational videos"
        words = ("tutorial", "lecture", "lesson", "course", "educational", "explained")
        return query if any(w in query for w in words) else f"{query} tutorial"

    def _dispatch_single_action(self, intent: str, entities: dict) -> tuple[bool, str]:
        cfg = getattr(self.engine, "config", {}) or {}
        query = entities.get("query") or ""
        app = entities.get("app") or ""
        website = entities.get("website") or ""
        url = entities.get("url") or ""
        folder_name = entities.get("folder_name") or ""
        file_name = entities.get("file_name") or ""
        target_path = entities.get("target_path") or ""
        note_text = entities.get("note_text") or ""
        reminder_text = entities.get("reminder_text") or ""
        duration_seconds = entities.get("duration_seconds")
        volume_action = entities.get("volume_action") or ""
        volume_level = entities.get("volume_level")
        gui_action = entities.get("gui_action") or ""

        # Dispatch map: intent -> (action_name, params)
        mapping = {
            # Student (10)
            "OPEN_VSCODE":          ("open_application", {"app": "vscode"}),
            "OPEN_CALCULATOR":      ("open_application", {"app": "calculator"}),
            "OPEN_NOTEPAD":         ("open_application", {"app": "notepad"}),
            "OPEN_STUDY_FOLDER":    ("open_folder", {"path_config_key": "study_folder"}),
            "STUDENT_SEARCH_TOPIC": ("search_google", {"query": query}),
            "STUDENT_EDU_YOUTUBE":  ("search_youtube", {"query": self._educational_query(query)}),
            "CREATE_STUDY_NOTE":    ("create_study_note", {"note_text": note_text}),
            "READ_DOCUMENT":        ("read_document", {"file_name": file_name or target_path}),
            "SET_STUDY_REMINDER":   ("set_reminder", {"duration_seconds": duration_seconds or 1500, "reminder_text": reminder_text or "Study Reminder"}),
            "GET_DATE_TIME":        ("get_date_time", {}),
            # Web (10)
            "OPEN_GOOGLE":          ("open_browser_url", {"url": cfg.get("google_url", "https://www.google.com")}),
            "SEARCH_GOOGLE":        ("search_google", {"query": query}),
            "OPEN_YOUTUBE":         ("open_browser_url", {"url": cfg.get("youtube_url", "https://www.youtube.com")}),
            "SEARCH_YOUTUBE":       ("search_youtube", {"query": query}),
            "OPEN_GMAIL":           ("open_browser_url", {"url": cfg.get("gmail_url", "https://mail.google.com")}),
            "OPEN_CHATGPT":         ("open_browser_url", {"url": cfg.get("chatgpt_url", "https://chatgpt.com")}),
            "OPEN_WEBSITE":         ("open_website", {"website": website or query}),
            "WEB_SEARCH_INFO":      ("search_google", {"query": query}),
            "OPEN_URL":             ("open_url", {"url": url}),
            "SEARCH_AND_SUMMARIZE": ("search_and_summarize", {"query": query}),
            # Desktop (10)
            "OPEN_APP":             ("open_application", {"app": app}),
            "CLOSE_APP":            ("close_application", {"app": app}),
            "OPEN_FILE_EXPLORER":   ("open_file_explorer", {"target_path": target_path}),
            "CREATE_FOLDER":        ("create_folder", {"name": folder_name} if folder_name else {}),
            "CREATE_TEXT_FILE":     ("create_text_file", {"file_name": file_name}),
            "TAKE_SCREENSHOT":      ("take_screenshot", {}),
            "ADJUST_VOLUME":        ("adjust_volume", {"volume_action": volume_action, "volume_level": volume_level}),
            "LOCK_COMPUTER":        ("lock_computer", {}),
            "OPEN_FILE_OR_DIR":     ("open_file_or_dir", {"target_path": target_path or file_name or folder_name}),
            "GUI_AUTOMATION":       ("gui_automation", {
                "gui_action": gui_action,
                "key": entities.get("key"),
                "keys": entities.get("keys"),
                "type_text": entities.get("type_text"),
            }),
            # Rule-handled extras
            "ASK_CHATGPT":          ("ask_chatgpt", {"prompt": entities.get("ai_prompt") or ""}),
            "SUMMARIZE_YOUTUBE":    ("summarize_youtube", {"query": query}),
            "SKIP_MEDIA":           ("skip_media", {"seconds": duration_seconds or 10, "back": entities.get("skip_back")}),
            "OPEN_RECYCLE_BIN":     ("open_recycle_bin", {}),
            "EMPTY_RECYCLE_BIN":    ("empty_recycle_bin", {}),
            # Legacy aliases
            "OPEN_CHROME":          ("open_chrome", {"url": cfg.get("google_url", "https://www.google.com")}),
            "OPEN_TERMINAL":        ("open_terminal", {"path_config_key": "project_folder"}),
            "OPEN_DOWNLOADS":       ("open_file_explorer", {"target_path": "downloads"}),
        }

        if intent not in mapping:
            return False, f"No handler registered for intent '{intent}'."

        action, params = mapping[intent]
        # Map OPEN_URL -> open_browser_url when valid URL given, else fail clearly
        if action == "open_url":
            if not params.get("url"):
                return False, "Please specify a valid URL to open."
            action = "open_browser_url"

        print(f"[Orchestrator] Executing: {intent} -> {action} ({params})")
        ok, msg = self.engine.execute_with_message(action, params)
        return ok, msg

    def _start_session(self, workflow_type: str):
        try:
            return start_session(workflow_type)
        except Exception as e:
            print(f"[Orchestrator] DB session start error: {e}")
            return None

    def _end_session(self, session_id, completed: bool = True) -> int:
        if session_id is None:
            return 0
        self._resume_clock(session_id)
        self._started_at.pop(session_id, None)
        tracker = self._windows.pop(session_id, None)
        if tracker is not None:
            try:
                self._closed_windows += tracker.close()
            except Exception as e:
                print(f"[Orchestrator] Could not close the session windows: {e}")
        paused = self._pause_total.pop(session_id, 0.0)
        try:
            return end_session(session_id, completed=completed, paused_seconds=paused)
        except Exception as e:
            print(f"[Orchestrator] DB session end error: {e}")
            return 0

    def _log_command(self, raw_text: str, intent: str, confidence: float):
        try:
            log_command(raw_text, intent, confidence)
        except Exception as e:
            print(f"[Orchestrator] DB command log error: {e}")
