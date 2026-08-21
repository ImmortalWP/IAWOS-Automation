# core/orchestrator.py — Workflow Orchestrator
# Maps classified intents to workflow steps and executes them via the automation engine

import json
import os
import time
from database.db import get_connection
from datetime import datetime

WORKFLOW_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "workflows")


class WorkflowOrchestrator:
    def __init__(self, automation_engine):
        self.engine = automation_engine
        self.registry = self._load_registry()
        self.current_session_id = None
        print(f"[Orchestrator] Loaded {len(self.registry)} workflow definitions.")

    def _load_registry(self):
        """Load all JSON workflow definitions into memory at startup."""
        registry = {}
        if not os.path.exists(WORKFLOW_DIR):
            print(f"[Orchestrator] Warning: workflows directory not found at {WORKFLOW_DIR}")
            return registry

        for filename in os.listdir(WORKFLOW_DIR):
            if filename.endswith(".json"):
                path = os.path.join(WORKFLOW_DIR, filename)
                try:
                    with open(path, "r") as f:
                        workflow = json.load(f)
                        registry[workflow["intent"]] = workflow
                except Exception as e:
                    print(f"[Orchestrator] Error loading {filename}: {e}")
        return registry

    def dispatch(self, intent: str, confidence: float, raw_text: str = ""):
        """
        Main dispatch method.
        Maps classified intent → workflow steps → executes via automation engine.
        Returns: (success: bool, results: list of step results)
        """
        if intent in ("LOW_CONFIDENCE", "UNKNOWN"):
            print("[Orchestrator] Cannot dispatch unknown intent.")
            return False, []

        # Log the command
        self._log_command(raw_text, intent, confidence)

        if intent not in self.registry:
            # Single-action intents (OPEN_YOUTUBE, SEARCH_GOOGLE, etc.)
            success = self._dispatch_single_action(intent)
            return success, []

        # Multi-step workflow
        workflow = self.registry[intent]
        print(f"\n[Orchestrator] --- Dispatching: {workflow['description']} ---")

        session_id = self._start_session(intent)
        self.current_session_id = session_id
        success_count = 0
        total_steps = len(workflow["steps"])
        step_results = []

        for step in workflow["steps"]:
            step_desc = step['description']
            step_id = step['id']
            print(f"[Orchestrator] Step {step_id}/{total_steps}: {step_desc}")

            success = self._execute_step(step)
            step_results.append({
                "id": step_id,
                "description": step_desc,
                "success": success
            })
            # #region agent log
            import json as _json, time as _time
            open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "post-fix", "hypothesisId": "G", "location": "core/orchestrator.py:dispatch", "message": "Workflow step result", "data": {"intent": intent, "step_id": step_id, "action": step.get("action"), "success": success, "critical": step.get("critical", False)}, "timestamp": int(_time.time() * 1000)}) + "\n")
            # #endregion

            if success:
                success_count += 1
                print(f"[Orchestrator]   [OK] Step {step_id} completed")
            elif step.get("critical", False):
                print(f"[Orchestrator]   [FAIL] CRITICAL step failed. Halting workflow.")
                self._end_session(session_id, completed=False)
                return False, step_results
            else:
                print(f"[Orchestrator]   [SKIP] Non-critical step skipped")

        # Compute workflow success rate
        success_rate = success_count / total_steps if total_steps > 0 else 0
        print(f"[Orchestrator] --- Workflow complete. Success rate: {success_rate:.0%} ---\n")
        self._end_session(session_id, completed=True)
        return True, step_results

    def _execute_step(self, step: dict, max_retries=2):
        """Execute a single step with retry logic."""
        action = step["action"]
        params = step["params"]

        for attempt in range(max_retries + 1):
            try:
                result = self.engine.execute(action, params)
                if result:
                    return True
            except Exception as e:
                print(f"[Orchestrator]   Attempt {attempt+1} failed: {e}")
                if attempt < max_retries:
                    time.sleep(1)

        if not step.get("critical", False):
            return True     # skip non-critical failures
        return False

    def _dispatch_single_action(self, intent: str):
        """Handle single-action commands that don't have a workflow JSON."""
        action_map = {
            "OPEN_YOUTUBE":    ("open_browser_url", {"url": "https://youtube.com"}),
            "OPEN_CHATGPT":    ("open_browser_url", {"url": "https://chat.openai.com"}),
            "SEARCH_GOOGLE":   ("open_browser_url", {"url": "https://google.com"}),
            "TAKE_SCREENSHOT": ("take_screenshot", {}),
            "CREATE_FOLDER":   ("create_folder", {}),
            "OPEN_CHROME":     ("open_browser_url", {"url": "https://google.com"}),
            "OPEN_TERMINAL":   ("open_terminal", {}),
            "OPEN_DOWNLOADS":  ("open_folder", {"path_config_key": "downloads_folder"}),
        }
        if intent in action_map:
            action, params = action_map[intent]
            print(f"[Orchestrator] Executing: {intent} -> {action}")
            return self.engine.execute(action, params)
        print(f"[Orchestrator] No handler for intent: {intent}")
        return False

    def _start_session(self, workflow_type):
        """Record session start in database."""
        try:
            conn = get_connection()
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO sessions (workflow_type, start_time) VALUES (?, ?)",
                (workflow_type, datetime.now().isoformat())
            )
            session_id = cur.lastrowid
            conn.commit()
            conn.close()
            return session_id
        except Exception as e:
            print(f"[Orchestrator] DB session start error: {e}")
            return None

    def _end_session(self, session_id, completed=True):
        """Record session end in database."""
        if session_id is None:
            return
        try:
            conn = get_connection()
            cur = conn.cursor()
            cur.execute("""
                UPDATE sessions
                SET end_time=?, completed_flag=?
                WHERE session_id=?
            """, (datetime.now().isoformat(), int(completed), session_id))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[Orchestrator] DB session end error: {e}")

    def _log_command(self, raw_text, intent, confidence):
        """Log every command to the database."""
        try:
            conn = get_connection()
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO commands (raw_text, predicted_intent, confidence_score, timestamp)
                VALUES (?, ?, ?, ?)
            """, (raw_text, intent, confidence, datetime.now().isoformat()))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[Orchestrator] DB command log error: {e}")
