# core/automation.py — Complete Windows Desktop, Student & Web Automation Engine
# Implements real OS execution for all 30 Student / Web / Desktop commands plus
# the 5 macro workflow actions. Returns clear success flags and human-readable
# response messages suitable for GUI display and TTS voice output.

import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from core.session_windows import BROWSERS, SessionWindows
from core.web_automation import WebAutomation, normalize_url

try:
    import pyautogui
    pyautogui.FAILSAFE = True
    HAS_PYAUTOGUI = True
except ImportError:
    HAS_PYAUTOGUI = False
    print("[Automation] pyautogui not installed. Screenshot/GUI automation disabled.")

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# Map friendly app names -> executable names / Windows URIs
_APP_ALIASES = {
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "notepad": "notepad.exe",
    "word": "winword",
    "microsoft word": "winword",
    "excel": "excel",
    "powerpoint": "powerpnt",
    "chrome": "chrome",
    "edge": "msedge",
    "firefox": "firefox",
    "terminal": "wt.exe",
    "powershell": "powershell.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "paint": "mspaint.exe",
    "taskmgr": "taskmgr.exe",
    "task manager": "taskmgr.exe",
    "control": "control.exe",
    "control panel": "control.exe",
    "snippingtool": "snippingtool.exe",
    "settings": "ms-settings:",
    "notion": "notion",
    "spotify": "spotify",
    "discord": "discord",
    "vlc": "vlc",
    "teams": "teams",
    "zoom": "zoom",
    "obsidian": "obsidian",
    "sublime": "sublime_text",
    "pycharm": "pycharm64",
    "explorer": "explorer.exe",
}

_CLOSE_PROCESS_NAMES = {
    "vscode": ["code.exe"],
    "code": ["code.exe"],
    "notepad": ["notepad.exe"],
    "chrome": ["chrome.exe"],
    "edge": ["msedge.exe"],
    "firefox": ["firefox.exe"],
    "calculator": ["calculatorapp.exe", "calculator.exe", "win32calc.exe"],
    "calc": ["calculatorapp.exe", "calculator.exe", "win32calc.exe"],
    "word": ["winword.exe"],
    "winword": ["winword.exe"],
    "excel": ["excel.exe"],
    "powerpoint": ["powerpnt.exe"],
    "paint": ["mspaint.exe"],
    "spotify": ["spotify.exe"],
    "discord": ["discord.exe"],
    "vlc": ["vlc.exe"],
    "teams": ["ms-teams.exe", "teams.exe"],
    "zoom": ["zoom.exe"],
    "notion": ["notion.exe"],
    "terminal": ["windowsterminal.exe", "wt.exe"],
    "cmd": ["cmd.exe"],
    "powershell": ["powershell.exe"],
}

_WINDOWS_APP_CANDIDATES = {
    "vscode": [
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft VS Code\Code.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft VS Code\Code.exe"),
    ],
    "notion": [
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Notion\Notion.exe"),
    ],
    "winword": [
        os.path.expandvars(r"%ProgramFiles%\Microsoft Office\root\Office16\WINWORD.EXE"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft Office\root\Office16\WINWORD.EXE"),
    ],
    "word": [
        os.path.expandvars(r"%ProgramFiles%\Microsoft Office\root\Office16\WINWORD.EXE"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft Office\root\Office16\WINWORD.EXE"),
    ],
    "excel": [
        os.path.expandvars(r"%ProgramFiles%\Microsoft Office\root\Office16\EXCEL.EXE"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft Office\root\Office16\EXCEL.EXE"),
    ],
    "powerpoint": [
        os.path.expandvars(r"%ProgramFiles%\Microsoft Office\root\Office16\POWERPNT.EXE"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft Office\root\Office16\POWERPNT.EXE"),
    ],
    "chrome": [
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ],
    "edge": [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
    ],
    "firefox": [
        os.path.expandvars(r"%ProgramFiles%\Mozilla Firefox\firefox.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Mozilla Firefox\firefox.exe"),
    ],
    "vlc": [
        os.path.expandvars(r"%ProgramFiles%\VideoLAN\VLC\vlc.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\VideoLAN\VLC\vlc.exe"),
    ],
    "spotify": [
        os.path.expandvars(r"%APPDATA%\Spotify\Spotify.exe"),
    ],
    "obsidian": [
        os.path.expandvars(r"%LOCALAPPDATA%\Obsidian\Obsidian.exe"),
    ],
    "sublime": [
        os.path.expandvars(r"%ProgramFiles%\Sublime Text\sublime_text.exe"),
    ],
}

_INVALID_FS_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_folder_name(name: str) -> str:
    cleaned = _INVALID_FS_CHARS.sub("_", name).strip(" .")
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned or f"New_Folder_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def sanitize_file_name(name: str, default_ext: str = ".txt") -> str:
    raw = os.path.basename(name.strip())
    stem, ext = os.path.splitext(raw)
    clean_stem = _INVALID_FS_CHARS.sub("_", stem).strip(" .") or f"file_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    clean_ext = ext if ext else default_ext
    return f"{clean_stem}{clean_ext}"


def resolve_executable(app_name: str, configured_path: str) -> str | None:
    if configured_path.startswith("ms-settings:"):
        return configured_path
    expanded = os.path.expanduser(os.path.expandvars(configured_path))
    if os.path.isabs(expanded) and os.path.exists(expanded):
        return expanded
    found = shutil.which(expanded)
    if found and app_name.lower() in ("vscode", "code") and found.lower().endswith("code.cmd"):
        # Start the program itself: the .cmd wrapper opens an extra console window
        program = os.path.join(os.path.dirname(os.path.dirname(found)), "Code.exe")
        if os.path.exists(program):
            return program
    if found:
        return found
    if sys.platform == "win32":
        for candidate in _WINDOWS_APP_CANDIDATES.get(app_name.lower(), []):
            if candidate and os.path.exists(candidate):
                return candidate
    elif sys.platform == "darwin":
        mac_map = {
            "vscode": "/Applications/Visual Studio Code.app",
            "notion": "/Applications/Notion.app",
            "chrome": "/Applications/Google Chrome.app",
        }
        mac_path = mac_map.get(app_name.lower())
        if mac_path and os.path.exists(mac_path):
            return mac_path
    return None


class AutomationEngine:
    def __init__(self, config: dict):
        self.config = config
        self.web = WebAutomation(config=config)
        self.last_message = ""
        self._timer_lock = threading.Lock()
        self.active_timer: dict | None = None
        self._tracker: SessionWindows | None = None   # set only while a session is starting

    def execute(self, action: str, params: dict) -> bool:
        ok, msg = self.execute_with_message(action, params)
        self.last_message = msg
        return ok

    def execute_with_message(self, action: str, params: dict) -> tuple[bool, str]:
        handlers = {
            # Core / Macro
            "open_application":    self._open_application,
            "close_application":   self._close_application,
            "open_browser_url":    self._open_browser_url,
            "open_chrome":         self._open_chrome,
            "open_folder":         self._open_folder,
            "open_file_or_dir":    self._open_file_or_dir,
            "open_file_explorer":  self._open_file_explorer,
            "open_terminal":       self._open_terminal,
            "start_timer":         self._start_timer,
            "pause_timer":         self._pause_timer,
            "resume_timer":        self._resume_timer,
            "stop_timer":          self._stop_timer,
            "set_reminder":        self._set_reminder,
            "load_tasks":          self._load_tasks,
            "log_session":         self._log_session,
            "close_sessions":      self._close_sessions,
            "show_checklist":      self._show_checklist,
            "take_screenshot":     self._take_screenshot,
            "create_folder":       self._create_folder,
            "create_text_file":    self._create_text_file,
            "create_study_note":   self._create_study_note,
            "read_document":       self._read_document,
            "get_date_time":       self._get_date_time,
            "adjust_volume":       self._adjust_volume,
            "lock_computer":       self._lock_computer,
            "gui_automation":      self._gui_automation,
            # Web helpers
            "open_website":        self._open_website,
            "search_google":       self._search_google,
            "search_youtube":      self._search_youtube,
            "search_and_summarize": self._search_and_summarize,
            "ask_chatgpt":         self._ask_chatgpt,
            "summarize_youtube":   self._summarize_youtube,
            "skip_media":          self._skip_media,
            "open_recycle_bin":    self._open_recycle_bin,
            "empty_recycle_bin":   self._empty_recycle_bin,
        }
        handler = handlers.get(action)
        if not handler:
            msg = f"Unknown automation action: '{action}'."
            print(f"[Automation] {msg}")
            return False, msg
        try:
            res = handler(params or {})
            if isinstance(res, tuple):
                return bool(res[0]), str(res[1])
            return bool(res), "Done." if res else f"Action '{action}' failed."
        except Exception as e:
            msg = f"Error executing '{action}': {e}"
            print(f"[Automation] {msg}")
            return False, msg

    def _open_path_in_file_manager(self, folder_path: str) -> None:
        if sys.platform == "win32":
            os.startfile(folder_path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder_path])
        else:
            subprocess.Popen(["xdg-open", folder_path])

    # ── Session windows ─────────────────────────────────────────────────────
    def begin_session_windows(self) -> SessionWindows | None:
        """Start remembering which windows the next steps open."""
        if sys.platform != "win32":
            return None
        browser = resolve_executable("chrome", self.config.get("chrome_path", "chrome"))
        if not browser or os.path.basename(browser).lower() not in BROWSERS:
            browser = resolve_executable("edge", "msedge")
        self._tracker = SessionWindows(browser)
        return self._tracker

    def finish_session_windows(self) -> None:
        if self._tracker is not None:
            self._tracker.watch()
            self._tracker = None

    def _expect_window(self, *programs: str) -> None:
        if self._tracker is not None:
            self._tracker.expect(*programs)

    def _open_page(self, url: str) -> tuple[bool, str]:
        """During a session start, use the session's own browser window."""
        page = normalize_url(url)
        if self._tracker is not None and page:
            try:
                if self._tracker.open_url(page):
                    return True, f"Opened {page}."
            except OSError as e:
                print(f"[Automation] Session browser failed ({e}); using the default browser.")
        return self.web.open_url(url)

    # ── Applications ────────────────────────────────────────────────────────
    def _open_application(self, params: dict) -> tuple[bool, str]:
        app = (params.get("app") or "").strip().lower()
        if not app:
            return False, "Please specify which application to open."
        if app == "terminal":
            return self._open_terminal({"path_config_key": "project_folder"})

        args = list(params.get("args", []))
        alias_target = _APP_ALIASES.get(app, app)
        configured = self.config.get(f"{app}_path", alias_target)
        resolved = resolve_executable(app, configured)

        if resolved is None:
            # Practical web fallback for Notion when the desktop app is not installed
            if app == "notion":
                ok, _ = self._open_page(self.config.get("notion_url", "https://www.notion.so"))
                if ok:
                    msg = "Notion desktop app not found; opened Notion Web in browser."
                    print(f"[Automation] {msg}")
                    return True, msg
            msg = f"Application '{app}' was not found on this computer."
            print(f"[Automation] {msg}")
            return False, msg

        self._expect_window(*_CLOSE_PROCESS_NAMES.get(app, [os.path.basename(resolved)]))
        if app in ("vscode", "code"):
            project_folder = os.path.expanduser(self.config.get("project_folder", ""))
            if project_folder:
                os.makedirs(project_folder, exist_ok=True)
                if not args or args == ["."]:
                    args = [project_folder]

        try:
            if sys.platform == "win32":
                if resolved.startswith("ms-settings:"):
                    os.startfile(resolved)
                elif resolved.lower().endswith((".cmd", ".bat")):
                    cmd = subprocess.list2cmdline([resolved] + args)
                    subprocess.Popen(f'start "" {cmd}', shell=True)
                else:
                    subprocess.Popen([resolved] + args)
            elif sys.platform == "darwin" and resolved.endswith(".app"):
                subprocess.Popen(["open", "-a", resolved] + (["--args"] + args if args else []))
            else:
                subprocess.Popen([resolved] + args)
            msg = f"Opened {app}."
            print(f"[Automation] {msg} ({resolved})")
            return True, msg
        except Exception as e:
            msg = f"Failed to launch '{app}': {e}"
            print(f"[Automation] {msg}")
            return False, msg

    def _close_application(self, params: dict) -> tuple[bool, str]:
        app = (params.get("app") or "").strip().lower()
        if not app:
            return False, "Please specify which application to close."
        if not HAS_PSUTIL:
            return False, "psutil is not installed; cannot close running applications."

        # Exact names only: a prefix match on "msedge" also hits msedgewebview2.exe,
        # which other programs depend on.
        candidates = set(_CLOSE_PROCESS_NAMES.get(app, [f"{app}.exe"]))
        procs = [
            p for p in psutil.process_iter(["pid", "name"])
            if (p.info.get("name") or "").lower() in candidates
        ]
        # Ask the windows to close first, so the app can offer to save unsaved work
        windows = self._request_window_close({p.info["pid"] for p in procs})
        if windows:
            return True, f"Asked {app} to close ({windows} window(s))."
        closed = 0
        for proc in procs:
            try:
                proc.terminate()
                closed += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if closed == 0:
            return False, f"'{app}' does not appear to be running."
        return True, f"Closed {closed} process(es) for {app}."

    @staticmethod
    def _request_window_close(pids: set[int]) -> int:
        """Send WM_CLOSE to the visible windows of these processes; return how many."""
        if sys.platform != "win32" or not pids:
            return 0
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        handles = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def visit(hwnd, _lparam):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
            if (pid.value in pids and user32.IsWindowVisible(wintypes.HWND(hwnd))
                    and user32.GetWindowTextLengthW(wintypes.HWND(hwnd)) > 0):
                handles.append(hwnd)
            return True

        user32.EnumWindows(visit, 0)
        for hwnd in handles:
            user32.PostMessageW(wintypes.HWND(hwnd), 0x0010, 0, 0)  # WM_CLOSE
        return len(handles)

    # ── Web ─────────────────────────────────────────────────────────────────
    def _open_browser_url(self, params: dict) -> tuple[bool, str]:
        url_key = params.get("url_config_key")
        default_url = params.get("url", self.config.get("google_url", "https://google.com"))
        url = self.config.get(url_key, default_url) if url_key else default_url
        return self._open_page(url)

    def _open_website(self, params: dict) -> tuple[bool, str]:
        return self.web.open_website(params.get("website", ""))

    def _search_google(self, params: dict) -> tuple[bool, str]:
        return self.web.search_google(params.get("query", ""))

    def _search_youtube(self, params: dict) -> tuple[bool, str]:
        return self.web.search_youtube(params.get("query", ""))

    def _search_and_summarize(self, params: dict) -> tuple[bool, str]:
        return self.web.search_and_summarize(params.get("query", ""))

    def _ask_chatgpt(self, params: dict) -> tuple[bool, str]:
        return self.web.ask_chatgpt(params.get("prompt", ""))

    def _summarize_youtube(self, params: dict) -> tuple[bool, str]:
        return self.web.summarize_youtube(params.get("query", ""))

    def _skip_media(self, params: dict) -> tuple[bool, str]:
        """Skip in the YouTube tab that is showing. J / L move 10 s, the arrow keys 5 s."""
        if not HAS_PYAUTOGUI:
            return False, "pyautogui is not installed; cannot control video playback."
        seconds = max(5, int(params.get("seconds") or 10))
        back = bool(params.get("back"))
        try:
            import pygetwindow
            windows = [w for w in pygetwindow.getAllWindows() if "youtube" in (w.title or "").lower()]
        except Exception as e:
            return False, f"Could not look for the YouTube window: {e}"
        if not windows:
            return False, "No YouTube video is showing. Open the video tab first."
        try:
            if windows[0].isMinimized:
                windows[0].restore()
            windows[0].activate()
        except Exception as e:
            # Windows sometimes reports an error even though the window did come forward
            print(f"[Automation] YouTube window activation: {e}")
        time.sleep(0.3)
        active = pygetwindow.getActiveWindow()
        if active is None or "youtube" not in (active.title or "").lower():
            return False, "Could not bring the YouTube window to the front."
        units = round(seconds / 5)
        for _ in range(units // 2):
            pyautogui.press("j" if back else "l")
        if units % 2:
            pyautogui.press("left" if back else "right")
        return True, f"Skipped {'back' if back else 'ahead'} {units * 5} seconds."

    def _open_recycle_bin(self, params: dict) -> tuple[bool, str]:
        if sys.platform != "win32":
            return False, "The recycle bin is only available on Windows."
        subprocess.Popen(["explorer.exe", "shell:RecycleBinFolder"])
        return True, "Opened the Recycle Bin."

    def _empty_recycle_bin(self, params: dict) -> tuple[bool, str]:
        """Empty the bin. Windows shows its own confirmation dialog first."""
        if sys.platform != "win32":
            return False, "The recycle bin is only available on Windows."
        result = ctypes.windll.shell32.SHEmptyRecycleBinW(None, None, 0)
        if result == 0:
            return True, "Recycle Bin emptied."
        return False, "The Recycle Bin was not emptied. It is already empty or you cancelled."

    def _open_chrome(self, params: dict) -> tuple[bool, str]:
        url = params.get("url", self.config.get("google_url", "https://google.com"))
        resolved = resolve_executable("chrome", self.config.get("chrome_path", "chrome"))
        if resolved:
            try:
                if sys.platform == "darwin" and resolved.endswith(".app"):
                    subprocess.Popen(["open", "-a", resolved, url])
                else:
                    subprocess.Popen([resolved, url])
                return True, f"Opened Google Chrome at {url}."
            except Exception as e:
                print(f"[Automation] Chrome launch failed ({e}), falling back to default browser.")
        ok, _ = self.web.open_url(url)
        return ok, f"Opened default browser at {url}." if ok else "Failed to open browser."

    # ── Files, Folders & Notes ──────────────────────────────────────────────
    def _open_folder(self, params: dict) -> tuple[bool, str]:
        config_key = params.get("path_config_key", "")
        folder_path = params.get("path") or self.config.get(config_key, os.path.expanduser("~"))
        folder_path = os.path.expanduser(os.path.expandvars(folder_path))
        os.makedirs(folder_path, exist_ok=True)
        self._expect_window("explorer.exe")
        try:
            self._open_path_in_file_manager(folder_path)
            return True, f"Opened folder: {folder_path}."
        except Exception as e:
            return False, f"Folder open failed: {e}"

    def _open_file_explorer(self, params: dict) -> tuple[bool, str]:
        target = (params.get("target_path") or "").strip().lower()
        known = {
            "downloads": self.config.get("downloads_folder", str(Path.home() / "Downloads")),
            "documents": str(Path.home() / "Documents"),
            "desktop": str(Path.home() / "Desktop"),
            "pictures": str(Path.home() / "Pictures"),
            "videos": str(Path.home() / "Videos"),
            "music": str(Path.home() / "Music"),
            "home": str(Path.home()),
        }
        if target in known:
            return self._open_folder({"path": known[target]})
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer.exe"])
                return True, "Opened File Explorer."
            return self._open_folder({"path": str(Path.home())})
        except Exception as e:
            return False, f"Failed to open File Explorer: {e}"

    def _open_file_or_dir(self, params: dict) -> tuple[bool, str]:
        target = (params.get("target_path") or "").strip()
        if not target:
            return False, "Please specify a file or directory path to open."
        path = Path(os.path.expanduser(os.path.expandvars(target)))
        if not path.is_absolute():
            # Search common workspace/user roots for convenient voice commands
            search_roots = [
                Path.cwd(),
                Path.home() / "Desktop",
                Path.home() / "Documents",
                Path.home() / "Downloads",
                Path(os.path.expanduser(self.config.get("study_folder", str(Path.home() / "Desktop" / "Study")))),
                Path(os.path.expanduser(self.config.get("project_folder", str(Path.home() / "Desktop" / "Projects")))),
            ]
            for root in search_roots:
                cand = root / target
                if cand.exists():
                    path = cand
                    break
        if not path.exists():
            return False, f"File or directory not found: '{target}'."
        try:
            self._open_path_in_file_manager(str(path))
            return True, f"Opened {path}."
        except Exception as e:
            return False, f"Failed to open '{path}': {e}"

    @staticmethod
    def _writable_dir(preferred: Path) -> Path:
        """Return the preferred folder, or Documents / the home folder when Windows blocks it.

        Controlled Folder Access can deny Python write access to the Desktop.
        """
        error = None
        for folder in (preferred, Path.home() / "Documents", Path.home() / "IAWOS_Files"):
            try:
                folder.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryFile(dir=folder):
                    return folder
            except OSError as e:
                error = error or e
        raise error

    def _create_folder(self, params: dict) -> tuple[bool, str]:
        raw_name = params.get("name") or f"New_Folder_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        folder_name = sanitize_folder_name(raw_name)
        base_dir = Path(os.path.expanduser(params.get("base_dir", str(Path.home() / "Desktop"))))
        try:
            base_dir = self._writable_dir(base_dir)
            path = base_dir / folder_name
            path.mkdir(parents=True, exist_ok=True)
            if not params.get("silent", False):
                self._open_path_in_file_manager(str(path))
            return True, f"Created folder '{folder_name}' at {path}."
        except Exception as e:
            return False, f"Folder creation failed: {e}"

    def _create_text_file(self, params: dict) -> tuple[bool, str]:
        raw_name = params.get("file_name") or f"note_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        fname = sanitize_file_name(raw_name, default_ext=".txt")
        content = params.get("content", "")
        base_dir = Path(os.path.expanduser(params.get("base_dir", str(Path.home() / "Desktop"))))
        try:
            base_dir = self._writable_dir(base_dir)
            path = base_dir / fname
            if path.exists():  # never overwrite a file the user already has
                path = base_dir / f"{path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}"
            path.write_text(content, encoding="utf-8")
            if not params.get("silent", False):
                self._open_path_in_file_manager(str(path))
            return True, f"Created text file: {path}."
        except Exception as e:
            return False, f"Failed to create text file: {e}"

    def _create_study_note(self, params: dict) -> tuple[bool, str]:
        study_dir = Path(
            os.path.expanduser(self.config.get("study_folder", str(Path.home() / "Desktop" / "Study")))
        )
        notes_dir = study_dir / "Notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        note_text = (params.get("note_text") or "").strip()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = sanitize_folder_name(note_text[:32]) if note_text else f"study_note_{ts}"
        path = notes_dir / f"{slug}.md"
        body = (
            f"# Study Note — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"{note_text or 'Write your notes here...'}\n"
        )
        try:
            path.write_text(body, encoding="utf-8")
            if not params.get("silent", False):
                self._open_path_in_file_manager(str(path))
            return True, f"Study note saved to {path}."
        except Exception as e:
            return False, f"Failed to create study note: {e}"

    def _read_document(self, params: dict) -> tuple[bool, str]:
        file_name = (params.get("file_name") or params.get("target_path") or "").strip()
        if not file_name:
            return False, "Please specify which PDF or document to read (for example, 'read report.pdf')."

        ok, resolved_msg = self._resolve_doc_path(file_name)
        if not ok:
            return False, resolved_msg
        doc_path = Path(resolved_msg)

        if doc_path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(doc_path))
                pages = len(reader.pages)
                extracted = []
                for p in reader.pages[:2]:
                    t = (p.extract_text() or "").strip()
                    if t:
                        extracted.append(t)
                preview = " ".join(" ".join(extracted).split())[:450]
                if not params.get("silent", False):
                    self._open_path_in_file_manager(str(doc_path))
                if preview:
                    return True, f"Opened '{doc_path.name}' ({pages} pages). Preview: {preview}"
                return True, f"Opened '{doc_path.name}' ({pages} pages, no selectable text extracted)."
            except Exception as e:
                if not params.get("silent", False):
                    self._open_path_in_file_manager(str(doc_path))
                return True, f"Opened '{doc_path.name}' (PDF text extraction failed: {e})."
        else:
            if doc_path.suffix.lower() in (".txt", ".md", ".csv", ".json", ".py", ".log"):
                preview = " ".join(doc_path.read_text(encoding="utf-8", errors="ignore").split())[:450]
                if not params.get("silent", False):
                    self._open_path_in_file_manager(str(doc_path))
                return True, f"Opened '{doc_path.name}'. Preview: {preview}"
            self._open_path_in_file_manager(str(doc_path))
            return True, f"Opened document '{doc_path.name}'."

    def _resolve_doc_path(self, target: str) -> tuple[bool, str]:
        p = Path(os.path.expanduser(os.path.expandvars(target)))
        if p.exists():
            return True, str(p)
        roots = [
            Path.cwd(),
            Path(os.path.expanduser(self.config.get("study_folder", str(Path.home() / "Desktop" / "Study")))),
            Path(os.path.expanduser(self.config.get("assignment_folder", str(Path.home() / "Desktop" / "Assignments")))),
            Path.home() / "Desktop",
            Path.home() / "Documents",
            Path.home() / "Downloads",
        ]
        for root in roots:
            cand = root / target
            if cand.exists():
                return True, str(cand)
        return False, f"Document '{target}' was not found in your study, Desktop, Documents, or Downloads folders."

    # ── System Utilities ────────────────────────────────────────────────────
    def _open_terminal(self, params: dict) -> tuple[bool, str]:
        folder = params.get("path") or self.config.get(params.get("path_config_key", ""), "")
        folder = os.path.expanduser(os.path.expandvars(folder)) if folder else str(Path.home())
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError:
            folder = str(Path.home())
        try:
            if sys.platform == "win32":
                wt = shutil.which("wt.exe")
                self._expect_window("windowsterminal.exe" if wt else "cmd.exe")
                if wt:
                    subprocess.Popen([wt, "-d", os.path.normpath(folder)])
                else:
                    subprocess.Popen(["cmd.exe"], cwd=folder, creationflags=subprocess.CREATE_NEW_CONSOLE)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "Terminal", folder])
            else:
                for term in ("gnome-terminal", "konsole", "xterm"):
                    path = shutil.which(term)
                    if path:
                        subprocess.Popen([path], cwd=folder)
                        break
                else:
                    return False, "No supported Linux terminal found."
            return True, f"Opened terminal in {folder}."
        except Exception as e:
            return False, f"Terminal launch failed: {e}"

    def _get_date_time(self, params: dict) -> tuple[bool, str]:
        now = datetime.now()
        return True, f"It is {now.strftime('%A, %B %d, %Y at %I:%M %p')}."

    def _adjust_volume(self, params: dict) -> tuple[bool, str]:
        action = (params.get("volume_action") or "").lower()
        level = params.get("volume_level")
        if not action:
            return False, "Please specify whether to increase, decrease, mute, unmute, or set the volume."

        # Primary: pycaw (exact Windows CoreAudio control)
        if sys.platform == "win32":
            try:
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                vol = ctypes.cast(interface, ctypes.POINTER(IAudioEndpointVolume))
                if action == "mute":
                    vol.SetMute(1, None)
                    return True, "System volume muted."
                if action == "unmute":
                    vol.SetMute(0, None)
                    return True, "System volume unmuted."
                if action == "set" and level is not None:
                    clamped = max(0, min(100, int(level)))
                    vol.SetMasterVolumeLevelScalar(clamped / 100.0, None)
                    return True, f"System volume set to {clamped}%."
                curr = vol.GetMasterVolumeLevelScalar()
                delta = 0.10 if action == "up" else -0.10
                target = max(0.0, min(1.0, curr + delta))
                vol.SetMasterVolumeLevelScalar(target, None)
                return True, f"System volume adjusted to {int(round(target * 100))}%."
            except Exception as e:
                print(f"[Automation] pycaw volume control failed ({e}), trying media keys...")

        # Fallback: pyautogui media keys
        if HAS_PYAUTOGUI:
            if action == "up":
                for _ in range(4):
                    pyautogui.press("volumeup")
                return True, "Increased system volume."
            if action == "down":
                for _ in range(4):
                    pyautogui.press("volumedown")
                return True, "Decreased system volume."
            if action in ("mute", "unmute"):
                pyautogui.press("volumemute")
                return True, "Toggled system mute."
        return False, "Volume control is unavailable on this device."

    def _lock_computer(self, params: dict) -> tuple[bool, str]:
        if sys.platform != "win32":
            return False, "Locking the computer is only implemented for Windows."
        try:
            ctypes.windll.user32.LockWorkStation()
            return True, "Computer locked."
        except Exception as e:
            return False, f"Failed to lock workstation: {e}"

    def _gui_automation(self, params: dict) -> tuple[bool, str]:
        if not HAS_PYAUTOGUI:
            return False, "pyautogui is not installed; keyboard/mouse automation disabled."
        g_action = params.get("gui_action")
        if not g_action:
            return False, "Please specify a keyboard or mouse action (e.g., scroll down, copy, paste, press enter)."
        try:
            if g_action == "scroll_down":
                pyautogui.scroll(-500)
                return True, "Scrolled down."
            if g_action == "scroll_up":
                pyautogui.scroll(500)
                return True, "Scrolled up."
            if g_action == "click":
                pyautogui.click()
                return True, "Performed left click."
            if g_action == "double_click":
                pyautogui.doubleClick()
                return True, "Performed double click."
            if g_action == "right_click":
                pyautogui.rightClick()
                return True, "Performed right click."
            if g_action == "type_text":
                txt = params.get("type_text") or ""
                if not txt:
                    return False, "Please specify the text to type."
                pyautogui.write(txt, interval=0.02)
                return True, f"Typed '{txt}'."
            if g_action == "press_key":
                key = params.get("key") or "enter"
                pyautogui.press(key)
                return True, f"Pressed {key}."
            if g_action == "hotkey":
                keys = params.get("keys") or []
                if not keys:
                    return False, "No shortcut keys specified."
                pyautogui.hotkey(*keys)
                return True, f"Pressed shortcut {' + '.join(keys)}."
            return False, f"Unsupported GUI action: '{g_action}'."
        except Exception as e:
            return False, f"GUI automation error: {e}"

    # ── Timers, Reminders, Tasks, Checklists, Screenshots ───────────────────
    def _stop_timer(self, params: dict) -> tuple[bool, str]:
        """Stop the currently running Pomodoro/focus timer, if any."""
        with self._timer_lock:
            timer = self.active_timer
            self.active_timer = None
        if timer is None:
            return False, "No active timer is currently running."
        timer["stop_event"].set()
        timer["paused"] = False
        root = timer.get("root")
        if root is not None:
            try:
                root.after(0, root.destroy)
            except Exception:
                pass
        return True, f"Stopped timer '{timer.get('label', 'Focus Session')}'."

    def _pause_timer(self, params: dict) -> tuple[bool, str]:
        """Pause the currently running timer without destroying it."""
        with self._timer_lock:
            timer = self.active_timer
        if timer is None or timer["stop_event"].is_set():
            return False, "No active timer to pause."
        if timer["paused"]:
            return True, f"Timer '{timer['label']}' is already paused ({timer['remaining']}s left)."
        timer["paused"] = True
        return True, f"Paused timer '{timer['label']}' ({timer['remaining']}s remaining)."

    def _resume_timer(self, params: dict) -> tuple[bool, str]:
        """Resume a paused timer from its preserved remaining time."""
        with self._timer_lock:
            timer = self.active_timer
        if timer is None or timer["stop_event"].is_set():
            return False, "No paused timer to resume."
        if not timer["paused"]:
            return True, f"Timer '{timer['label']}' is already running."
        timer["paused"] = False
        return True, f"Resumed timer '{timer['label']}' ({timer['remaining']}s remaining)."

    def _start_timer(self, params: dict) -> tuple[bool, str]:
        duration = int(params.get("duration_seconds", 1500))
        label = params.get("label", "Focus Session")

        # A reminder runs beside the session timer and must not replace it
        standalone = bool(params.get("standalone"))

        # Prevent duplicate timers when starting a new session
        old_timer = None
        if not standalone:
            with self._timer_lock:
                old_timer = self.active_timer
                self.active_timer = None
        if old_timer is not None:
            old_timer["stop_event"].set()
            old_root = old_timer.get("root")
            if old_root is not None:
                try:
                    old_root.after(0, old_root.destroy)
                except Exception:
                    pass

        timer_state = {
            "label": label,
            "remaining": duration,
            "paused": False,
            "stop_event": threading.Event(),
            "root": None,
        }
        if not standalone:
            with self._timer_lock:
                self.active_timer = timer_state

        def timer_thread():
            try:
                import tkinter as tk
                root = tk.Tk()
                timer_state["root"] = root
                root.title(f"⏱ {label}")
                root.geometry("320x120")
                root.attributes("-topmost", True)
                root.configure(bg="#FAF9F7")
                root.resizable(False, False)
                timer_lbl = tk.Label(root, font=("Bahnschrift", 38), fg="#D7263D", bg="#FAF9F7")
                timer_lbl.pack(expand=True)
                status_lbl = tk.Label(root, text=label, font=("Segoe UI", 10), fg="#55524E", bg="#FAF9F7")
                status_lbl.pack(pady=(0, 10))

                def update():
                    if timer_state["stop_event"].is_set():
                        try:
                            root.destroy()
                        except Exception:
                            pass
                        return
                    mins, secs = divmod(timer_state["remaining"], 60)
                    timer_lbl.config(text=f"{mins:02d}:{secs:02d}")
                    if timer_state["paused"]:
                        status_lbl.config(text=f"{label} (Paused)", fg="#191817")
                        root.after(500, update)
                        return
                    status_lbl.config(text=label, fg="#55524E")
                    if timer_state["remaining"] > 0:
                        timer_state["remaining"] -= 1
                        root.after(1000, update)
                    else:
                        timer_lbl.config(text="Done!", fg="#191817")
                        with self._timer_lock:
                            if self.active_timer is timer_state:
                                self.active_timer = None
                        root.after(5000, root.destroy)

                update()
                root.mainloop()
            except Exception as e:
                print(f"[Automation] Timer UI error: {e}")

        threading.Thread(target=timer_thread, daemon=True).start()
        mins = max(1, round(duration / 60)) if duration >= 60 else duration
        unit = "minute(s)" if duration >= 60 else "second(s)"
        return True, f"Started '{label}' timer for {mins} {unit}."

    def _set_reminder(self, params: dict) -> tuple[bool, str]:
        duration = int(params.get("duration_seconds") or 1500)
        label = params.get("reminder_text") or "Study Reminder"
        # Persist reminder in SQLite tasks list as well
        try:
            from database.db import add_task
            add_task(f"[Reminder] {label}")
        except Exception:
            pass
        return self._start_timer({"duration_seconds": duration, "label": label, "standalone": True})

    def _load_tasks(self, params: dict) -> tuple[bool, str]:
        from database.db import get_tasks
        tasks = get_tasks(include_completed=False)
        if not tasks:
            return True, "No pending tasks found."

        def show_tasks():
            try:
                import tkinter as tk
                root = tk.Tk()
                root.title("Today's Tasks")
                root.geometry("380x320")
                root.configure(bg="#FAF9F7")
                root.attributes("-topmost", True)
                tk.Label(root, text="Today's Tasks", font=("Bahnschrift SemiBold", 15), fg="#191817", bg="#FAF9F7").pack(pady=10)
                for task in tasks:
                    tk.Label(root, text=f"  •  {task['description']}", anchor="w", font=("Segoe UI", 11),
                             fg="#191817", bg="#FAF9F7").pack(fill="x", padx=20, pady=2)
                tk.Button(root, text="OK", command=root.destroy, font=("Segoe UI", 10),
                          bg="#ECEAE6", fg="#191817", relief="flat", padx=20, pady=4).pack(pady=15)
                root.mainloop()
            except Exception as e:
                print(f"[Automation] Tasks popup error: {e}")

        threading.Thread(target=show_tasks, daemon=True).start()
        return True, f"Loaded {len(tasks)} pending task(s)."

    def _log_session(self, params: dict) -> tuple[bool, str]:
        from database.db import start_session
        wf = params.get("workflow_type", "UNKNOWN")
        sid = start_session(wf)
        return True, f"Session logged ({wf}, id={sid})."

    def _close_sessions(self, params: dict) -> tuple[bool, str]:
        from database.db import close_open_sessions
        closed = close_open_sessions()
        return True, f"Closed {closed} active session(s)."

    def _show_checklist(self, params: dict) -> tuple[bool, str]:
        items = self.config.get(params.get("checklist_config_key", ""), [
            "Read assignment requirements", "Gather references", "Create outline",
            "Write first draft", "Review and submit",
        ])

        def show():
            try:
                import tkinter as tk
                root = tk.Tk()
                root.title("Assignment Checklist")
                root.geometry("380x320")
                root.configure(bg="#FAF9F7")
                root.attributes("-topmost", True)
                tk.Label(root, text="Assignment Checklist", font=("Bahnschrift SemiBold", 15),
                         fg="#191817", bg="#FAF9F7").pack(pady=10)
                for item in items:
                    var = tk.BooleanVar()
                    tk.Checkbutton(root, text=item, variable=var, font=("Segoe UI", 10),
                                   fg="#191817", bg="#FAF9F7", selectcolor="#ECEAE6",
                                   activebackground="#FAF9F7", activeforeground="#191817").pack(anchor="w", padx=20, pady=2)
                tk.Button(root, text="Close", command=root.destroy, font=("Segoe UI", 10),
                          bg="#ECEAE6", fg="#191817", relief="flat", padx=20, pady=4).pack(pady=10)
                root.mainloop()
            except Exception as e:
                print(f"[Automation] Checklist popup error: {e}")

        threading.Thread(target=show, daemon=True).start()
        return True, "Displayed assignment checklist."

    def _take_screenshot(self, params: dict) -> tuple[bool, str]:
        if not HAS_PYAUTOGUI:
            return False, "pyautogui not available for screenshots."
        try:
            desktop = self._writable_dir(Path.home() / "Desktop")
            path = desktop / f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            pyautogui.screenshot().save(path)
            return True, f"Screenshot saved to {path}."
        except Exception as e:
            return False, f"Screenshot failed: {e}"
