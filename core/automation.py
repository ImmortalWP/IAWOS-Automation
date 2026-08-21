# core/automation.py — Automation Engine
# Routes workflow step actions to sub-engine handlers
# Supports: app launch, browser URLs, folders, terminal, timers, tasks, screenshots

import subprocess
import os
import sys
import threading
import webbrowser
from pathlib import Path
from datetime import datetime

# Conditional imports for desktop automation
try:
    import pyautogui
    HAS_PYAUTOGUI = True
except ImportError:
    HAS_PYAUTOGUI = False
    print("[Automation] pyautogui not installed. Screenshot/GUI automation disabled.")


class AutomationEngine:
    def __init__(self, config: dict):
        """
        config: dict loaded from config.json
        Contains user-specific paths like vscode path, project folder, etc.
        """
        self.config = config

    def execute(self, action: str, params: dict) -> bool:
        """Route action string to the correct sub-engine method."""
        action_handlers = {
            "open_application":  self._open_application,
            "open_browser_url":  self._open_browser_url,
            "open_folder":       self._open_folder,
            "open_terminal":     self._open_terminal,
            "start_timer":       self._start_timer,
            "load_tasks":        self._load_tasks,
            "log_session":       self._log_session,
            "show_checklist":    self._show_checklist,
            "take_screenshot":   self._take_screenshot,
            "create_folder":     self._create_folder,
        }
        handler = action_handlers.get(action)
        if not handler:
            print(f"[Automation] Unknown action: {action}")
            return False
        try:
            return handler(params)
        except Exception as e:
            print(f"[Automation] Error executing {action}: {e}")
            return False

    def _open_application(self, params: dict) -> bool:
        """Open a desktop application by name or path."""
        app = params.get("app", "")
        args = list(params.get("args", []))
        # Resolve app path from user config (e.g., "vscode" → config["vscode_path"])
        app_path = self.config.get(f"{app}_path", app)

        # VS Code workflow uses args ["."] — open the configured project folder instead
        if app == "vscode":
            project_folder = os.path.expanduser(self.config.get("project_folder", ""))
            if project_folder:
                os.makedirs(project_folder, exist_ok=True)
                if not args or args == ["."]:
                    args = [project_folder]

        try:
            if sys.platform == "win32":
                # code.cmd is not a Win32 exe; Popen(shell=False) raises WinError 193
                cmd = subprocess.list2cmdline([app_path] + args)
                subprocess.Popen(f'start "" {cmd}', shell=True)
            else:
                subprocess.Popen([app_path] + args)
            print(f"[Automation] Opened: {app}")
            # #region agent log
            import json as _json, time as _time
            open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "post-fix", "hypothesisId": "G", "location": "core/automation.py:_open_application", "message": "App launch succeeded", "data": {"app": app, "app_path": app_path, "args": args}, "timestamp": int(_time.time() * 1000)}) + "\n")
            # #endregion
            return True
        except Exception as e:
            print(f"[Automation] App launch failed: {app_path}: {e}")
            # #region agent log
            import json as _json, time as _time
            open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "post-fix", "hypothesisId": "G", "location": "core/automation.py:_open_application", "message": "App launch failed", "data": {"app": app, "app_path": app_path, "args": args, "error": str(e), "error_type": type(e).__name__}, "timestamp": int(_time.time() * 1000)}) + "\n")
            # #endregion
            return False

    def _open_browser_url(self, params: dict) -> bool:
        """Open a URL in the default web browser."""
        url = params.get("url", "https://google.com")
        webbrowser.open(url)
        print(f"[Automation] Opened URL: {url}")
        return True

    def _open_folder(self, params: dict) -> bool:
        """Open a folder in the system file explorer."""
        config_key = params.get("path_config_key", "")
        folder_path = self.config.get(config_key, os.path.expanduser("~"))

        # Expand user paths
        folder_path = os.path.expanduser(folder_path)

        # Create if it doesn't exist
        os.makedirs(folder_path, exist_ok=True)

        try:
            if sys.platform == "win32":
                os.startfile(folder_path)
            else:
                subprocess.Popen(["xdg-open", folder_path])
            print(f"[Automation] Opened folder: {folder_path}")
            return True
        except Exception as e:
            print(f"[Automation] Folder open failed: {e}")
            return False

    def _open_terminal(self, params: dict) -> bool:
        """Open a system terminal window."""
        try:
            if sys.platform == "win32":
                # Try Windows Terminal first, fall back to cmd
                try:
                    subprocess.Popen(["wt.exe"])
                except FileNotFoundError:
                    subprocess.Popen(["cmd.exe"], creationflags=subprocess.CREATE_NEW_CONSOLE)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "Terminal"])
            else:
                subprocess.Popen(["gnome-terminal"])
            print("[Automation] Terminal opened.")
            return True
        except Exception as e:
            print(f"[Automation] Terminal failed: {e}")
            return False

    def _start_timer(self, params: dict) -> bool:
        """Start a Pomodoro/focus timer in a popup window."""
        duration = params.get("duration_seconds", 1500)
        label = params.get("label", "Focus Session")

        def timer_thread():
            import tkinter as tk

            root = tk.Tk()
            root.title(f"⏱ {label}")
            root.geometry("320x120")
            root.attributes("-topmost", True)
            root.configure(bg="#1a1a2e")
            root.resizable(False, False)

            remaining = [duration]

            # Timer label
            timer_lbl = tk.Label(
                root, font=("Consolas", 36, "bold"),
                fg="#e0e0e0", bg="#1a1a2e"
            )
            timer_lbl.pack(expand=True)

            # Session label
            session_lbl = tk.Label(
                root, text=label, font=("Segoe UI", 10),
                fg="#888888", bg="#1a1a2e"
            )
            session_lbl.pack(pady=(0, 10))

            def update():
                mins, secs = divmod(remaining[0], 60)
                timer_lbl.config(text=f"{mins:02d}:{secs:02d}")
                if remaining[0] > 0:
                    remaining[0] -= 1
                    root.after(1000, update)
                else:
                    timer_lbl.config(text="✅ Done!", fg="#2ecc71")
                    root.after(5000, root.destroy)

            update()
            root.mainloop()

        threading.Thread(target=timer_thread, daemon=True).start()
        print(f"[Automation] Timer started: {duration}s — {label}")
        return True

    def _load_tasks(self, params: dict) -> bool:
        """Load and display pending tasks from the database."""
        from database.db import get_connection

        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT description FROM tasks WHERE completed=0 ORDER BY due_date"
        )
        tasks = cur.fetchall()
        conn.close()

        if not tasks:
            print("[Automation] No pending tasks found.")
            return True

        def show_tasks():
            import tkinter as tk

            root = tk.Tk()
            root.title("📋 Today's Tasks")
            root.geometry("380x320")
            root.configure(bg="#1a1a2e")
            root.attributes("-topmost", True)

            tk.Label(
                root, text="Today's Tasks",
                font=("Segoe UI", 14, "bold"),
                fg="#e0e0e0", bg="#1a1a2e"
            ).pack(pady=10)

            for task in tasks:
                tk.Label(
                    root, text=f"  •  {task[0]}",
                    anchor="w", font=("Segoe UI", 11),
                    fg="#cccccc", bg="#1a1a2e"
                ).pack(fill="x", padx=20, pady=2)

            tk.Button(
                root, text="OK", command=root.destroy,
                font=("Segoe UI", 10), bg="#2d2d44", fg="#e0e0e0",
                relief="flat", padx=20, pady=4
            ).pack(pady=15)

            root.mainloop()

        threading.Thread(target=show_tasks, daemon=True).start()
        return True

    def _log_session(self, params: dict) -> bool:
        """Log a workflow session start to the database."""
        from database.db import get_connection

        workflow_type = params.get("workflow_type", "UNKNOWN")
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO sessions (workflow_type, start_time) VALUES (?, ?)",
            (workflow_type, datetime.now().isoformat())
        )
        conn.commit()
        conn.close()
        print(f"[Automation] Session logged: {workflow_type}")
        return True

    def _show_checklist(self, params: dict) -> bool:
        """Display an interactive checklist popup."""
        config_key = params.get("checklist_config_key", "")
        items = self.config.get(config_key, [
            "Read assignment requirements",
            "Gather references",
            "Create outline",
            "Write first draft",
            "Review and submit"
        ])

        def show():
            import tkinter as tk

            root = tk.Tk()
            root.title("✅ Assignment Checklist")
            root.geometry("380x320")
            root.configure(bg="#1a1a2e")
            root.attributes("-topmost", True)

            tk.Label(
                root, text="Assignment Checklist",
                font=("Segoe UI", 13, "bold"),
                fg="#e0e0e0", bg="#1a1a2e"
            ).pack(pady=10)

            for item in items:
                var = tk.BooleanVar()
                cb = tk.Checkbutton(
                    root, text=item, variable=var,
                    font=("Segoe UI", 10),
                    fg="#cccccc", bg="#1a1a2e",
                    selectcolor="#2d2d44",
                    activebackground="#1a1a2e",
                    activeforeground="#e0e0e0"
                )
                cb.pack(anchor="w", padx=20, pady=2)

            tk.Button(
                root, text="Close", command=root.destroy,
                font=("Segoe UI", 10), bg="#2d2d44", fg="#e0e0e0",
                relief="flat", padx=20, pady=4
            ).pack(pady=10)

            root.mainloop()

        threading.Thread(target=show, daemon=True).start()
        return True

    def _take_screenshot(self, params: dict) -> bool:
        """Capture a screenshot and save to Desktop."""
        if not HAS_PYAUTOGUI:
            print("[Automation] pyautogui not available for screenshots.")
            return False
        try:
            screenshot = pyautogui.screenshot()
            path = Path.home() / "Desktop" / f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            screenshot.save(path)
            print(f"[Automation] Screenshot saved: {path}")
            return True
        except Exception as e:
            print(f"[Automation] Screenshot failed: {e}")
            return False

    def _create_folder(self, params: dict) -> bool:
        """Create a new folder on Desktop and open it."""
        folder_name = params.get("name", f"New_Folder_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        path = Path.home() / "Desktop" / folder_name
        path.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(path)
            else:
                subprocess.Popen(["xdg-open", str(path)])
            print(f"[Automation] Folder created: {path}")
            return True
        except Exception as e:
            print(f"[Automation] Folder creation failed: {e}")
            return False
