# training/capture_ui.py
# Launches the real CustomTkinter GUI briefly and captures screenshots of
# the Dashboard (1280x720 + 1360x780), Workflows, and Analytics pages.

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from PIL import ImageGrab

from core.automation import AutomationEngine
from core.orchestrator import WorkflowOrchestrator
from gui.main_window import create_app
from main import load_config

SHOT_DIR = os.path.join(PROJECT_ROOT, "results", "screenshots")
os.makedirs(SHOT_DIR, exist_ok=True)


def grab_window(app, filename: str):
    app.update_idletasks()
    app.update()
    time.sleep(0.6)
    app.lift()
    app.attributes("-topmost", True)
    app.update()
    time.sleep(0.4)
    x = app.winfo_rootx()
    y = app.winfo_rooty()
    w = app.winfo_width()
    h = app.winfo_height()
    img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
    out = os.path.join(SHOT_DIR, filename)
    img.save(out)
    print(f"[Screenshot] Saved {out} ({w}x{h})")


def main():
    cfg = load_config()
    orch = WorkflowOrchestrator(AutomationEngine(cfg))
    app = create_app(orchestrator=orch, config=cfg)
    app.geometry("1240x680+0+0")
    try:
        grab_window(app, "ui_dark_dashboard.png")
        app._set_page("workflows")
        grab_window(app, "ui_dark_workflows.png")
        app._set_page("analytics")
        grab_window(app, "ui_dark_analytics.png")
    finally:
        app.destroy()


if __name__ == "__main__":
    main()
