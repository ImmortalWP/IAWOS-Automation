# core/session_windows.py - remembers the windows a session opened, so ending it can close them
#
# Only windows that appear while the session is starting, belong to a program the session
# launched, and were not there before are remembered. Windows the user already had are never closed.

import ctypes
import os
import subprocess
import sys
import threading
import time
from collections import Counter

WATCH_SECONDS = 12       # slow programs such as Word need time to show their window
BROWSERS = {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe"}
OWN_POPUPS = {"Today's Tasks", "Assignment Checklist"}
_WM_CLOSE = 0x0010


def list_windows() -> dict[int, tuple[int, str, str]]:
    """Visible top-level windows as {handle: (process id, program name, title)}."""
    if sys.platform != "win32":
        return {}
    import psutil
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found, names = {}, {}

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _lparam):
        h = wintypes.HWND(hwnd)
        length = user32.GetWindowTextLengthW(h)
        if not user32.IsWindowVisible(h) or length == 0:
            return True
        title = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(h, title, length + 1)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value not in names:
            try:
                names[pid.value] = psutil.Process(pid.value).name().lower()
            except psutil.Error:
                names[pid.value] = ""
        found[int(hwnd)] = (pid.value, names[pid.value], title.value)
        return True

    user32.EnumWindows(visit, 0)
    return found


def close_window(hwnd: int) -> None:
    """Same as clicking X, so the program can still ask about unsaved work."""
    from ctypes import wintypes
    ctypes.windll.user32.PostMessageW(wintypes.HWND(hwnd), _WM_CLOSE, 0, 0)


class SessionWindows:
    def __init__(self, browser_path: str | None):
        self.browser_path = browser_path
        self.before = list_windows()
        self.expected: Counter = Counter()        # program name -> windows the session may own
        self.owned: dict[int, tuple[int, str]] = {}
        self.closing = False
        self._browser_ready = False
        self._lock = threading.Lock()
        self._deadline = time.time() + WATCH_SECONDS

    def expect(self, *programs: str) -> None:
        """The session is launching one window of one of these programs."""
        with self._lock:
            for p in programs:
                self.expected[p.lower()] += 1
            self._deadline = time.time() + WATCH_SECONDS

    def open_url(self, url: str) -> bool:
        """Open the first page in a new browser window and the others as tabs in it."""
        if not self.browser_path:
            return False
        program = os.path.basename(self.browser_path).lower()
        if self._browser_ready:
            subprocess.Popen([self.browser_path, url])
            return True
        self.expect(program)
        subprocess.Popen([self.browser_path, "--new-window", url])
        end = time.time() + 6
        while time.time() < end:
            self.scan()
            if any(name == program for _pid, name in self.owned.values()):
                time.sleep(0.4)          # let it come to the front so the next tab lands in it
                self._browser_ready = True
                break
            time.sleep(0.2)
        return True

    def scan(self) -> None:
        with self._lock:
            for hwnd, (pid, name, title) in list_windows().items():
                if hwnd in self.before or hwnd in self.owned:
                    continue
                popup = pid == os.getpid() and title in OWN_POPUPS
                if not popup:
                    have = sum(1 for _p, n in self.owned.values() if n == name)
                    if have >= self.expected[name]:
                        continue
                self.owned[hwnd] = (pid, name)

    def watch(self) -> None:
        """Keep looking for slow windows in the background after the last step."""
        def run():
            while time.time() < self._deadline:
                self.scan()
                if self.closing:
                    self._close_owned()
                time.sleep(0.4)
        threading.Thread(target=run, daemon=True).start()

    def _close_owned(self) -> int:
        now = list_windows()
        with self._lock:
            owned, self.owned = self.owned, {}
            for hwnd, (pid, name) in owned.items():
                self.before[hwnd] = (pid, name, "")   # ask each window only once
                if name in self.expected:
                    self.expected[name] -= 1
        closed = 0
        for hwnd, (pid, _name) in owned.items():
            if hwnd in now and now[hwnd][0] == pid:   # handles can be reused by other programs
                close_window(hwnd)
                closed += 1
        return closed

    def close(self) -> int:
        if time.time() < self._deadline:
            self.scan()
        self.closing = True
        return self._close_owned()
