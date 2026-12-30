# gui/main_window.py - IAWOS desktop window (CustomTkinter)
# Colours and type live in ui/theme.py, drawn widgets in ui/widgets.py.

import csv
import json
import os
import sys
import threading
import time
import tkinter as tk
from collections import Counter
from datetime import datetime, timedelta

import customtkinter as ctk

from database import db as db_mod
from ui.theme import COLORS, FONTS, icon_path, init_fonts, mic_image, paint_titlebar
from ui.widgets import Bars, CommandLog, DayColumns, VoiceTrace, surface

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Standard ten-item System Usability Scale (Brooke, 1996)
SUS_QUESTIONS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]


PAGES = [
    ("dashboard", "Dashboard"), ("workflows", "Workflows"), ("commands", "Commands"),
    ("analytics", "Analytics"), ("tasks", "Task List"), (None, None),
    ("dataset", "Dataset"), ("survey", "Usability Survey"), ("settings", "Settings"),
]

# intent, name, phrase to say, what it opens
WORKFLOWS = [
    ("STUDY_WORKFLOW", "Study session", "start study session", "25 min, Classroom, Scholar"),
    ("CODING_WORKFLOW", "Coding session", "start coding session", "60 min, VS Code, docs"),
    ("ASSIGNMENT_WORKFLOW", "Assignment", "prepare assignment", "Word, folder, checklist"),
    ("BREAK_WORKFLOW", "Break", "take a break", "5 min, YouTube"),
]
WORKFLOW_NAMES = {intent: name for intent, name, _, _ in WORKFLOWS}
WORKFLOW_NAMES["END_SESSION"] = "End session"

COMMANDS = [
    ("Student", [
        ("OPEN_VSCODE", "open vs code"),
        ("OPEN_CALCULATOR", "open calculator"),
        ("OPEN_NOTEPAD", "open notepad"),
        ("OPEN_STUDY_FOLDER", "open study folder"),
        ("STUDENT_SEARCH_TOPIC", "search topic neural networks"),
        ("STUDENT_EDU_YOUTUBE", "open youtube educational videos"),
        ("CREATE_STUDY_NOTE", "create a study note"),
        ("READ_DOCUMENT", "read report.pdf"),
        ("SET_STUDY_REMINDER", "remind me to study in 25 minutes"),
        ("GET_DATE_TIME", "what is the current date and time"),
    ]),
    ("Web", [
        ("OPEN_GOOGLE", "open google"),
        ("SEARCH_GOOGLE", "search google for python"),
        ("OPEN_YOUTUBE", "open youtube"),
        ("SEARCH_YOUTUBE", "search youtube for lo fi beats"),
        ("OPEN_GMAIL", "open gmail"),
        ("OPEN_CHATGPT", "open chatgpt"),
        ("OPEN_WEBSITE", "open github"),
        ("WEB_SEARCH_INFO", "search the web for space news"),
        ("OPEN_URL", "open url https://example.com"),
        ("SEARCH_AND_SUMMARIZE", "search and summarize bert nlp"),
    ]),
    ("Desktop", [
        ("OPEN_APP", "open chrome"),
        ("CLOSE_APP", "close notepad"),
        ("OPEN_FILE_EXPLORER", "open file explorer"),
        ("CREATE_FOLDER", "create folder demo"),
        ("CREATE_TEXT_FILE", "create text file notes.txt"),
        ("TAKE_SCREENSHOT", "take a screenshot"),
        ("ADJUST_VOLUME", "increase volume"),
        ("LOCK_COMPUTER", "lock the computer"),
        ("OPEN_FILE_OR_DIR", "open directory desktop"),
        ("GUI_AUTOMATION", "scroll down"),
    ]),
]

PHASES = [(None, "Ready"), ("listen", "Listening"), ("transcribe", "Transcribing"), ("understand", "Understanding"), ("run", "Running")]

SETTINGS = [
    ("Speech recognition", [
        ("whisper_model", "Whisper model"), ("whisper_compute_type", "Compute type"),
        ("whisper_record_duration", "Longest recording, seconds"),
    ]),
    ("Applications", [
        ("vscode_path", "VS Code"), ("notion_path", "Notion"), ("winword_path", "Word"), ("chrome_path", "Chrome"),
    ]),
    ("Folders", [
        ("project_folder", "Projects"), ("study_folder", "Study"),
        ("assignment_folder", "Assignments"), ("downloads_folder", "Downloads"),
    ]),
    ("Web addresses", [
        ("lms_url", "Classroom"), ("docs_url", "Documentation"), ("scholar_url", "Scholar"), ("youtube_url", "YouTube"),
        ("gmail_url", "Gmail"), ("chatgpt_url", "ChatGPT"), ("google_url", "Google"),
    ]),
]


def _duration(seconds: int) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds // 60} min"


def _day_name(iso: str) -> str:
    try:
        day = datetime.fromisoformat(iso).date()
    except ValueError:
        return "Earlier"
    today = datetime.now().date()
    if day == today:
        return "Today"
    if day == today - timedelta(days=1):
        return "Yesterday"
    return f"{day.day} {day:%B %Y}"


class IAWOSApp(ctk.CTk):
    """Main IAWOS desktop window."""

    def __init__(self, asr=None, nlp=None, classifier=None, orchestrator=None,
                 config: dict | None = None, config_path: str | None = None,
                 load_language=None, load_voice=None):
        super().__init__()
        # Models that are still loading behind the window
        self.language_loading, self.voice_loading = load_language is not None, load_voice is not None
        self.waiting_command = None             # (text, input type) sent before BERT was ready
        self.asr = asr
        self.nlp = nlp
        self.classifier = classifier
        self.orchestrator = orchestrator
        self.config_data = config or (
            getattr(orchestrator.engine, "config", {})
            if orchestrator and getattr(orchestrator, "engine", None) else {}
        )
        self.config_path = config_path or os.path.join(PROJECT_ROOT, "config.json")

        # What the dashboard shows. Kept here so it survives a visit to another page.
        self.listening = False
        self.transcribing = False
        self.mic_open = False                   # sound is really arriving
        self.current_page = "dashboard"
        self.phase = None
        self.outcome = ""
        self.transcript = ""
        self.reply = ""
        self.last_intent = None                 # (intent, confidence, method)
        self.last_step_results = []
        self.last_workflow_status = {}
        self.last_bert_latency_ms = self._load_bert_metrics().get("avg_inference_latency_ms")

        ctk.set_appearance_mode("light")
        init_fonts(self)
        self.title("IAWOS: Intelligent Academic Workflow Orchestration System")
        self.configure(fg_color=COLORS["page"])
        self._place_window()
        try:
            self.iconbitmap(icon_path())
        except Exception:
            pass
        paint_titlebar(self)

        self._build_status_strip()
        self._build_navigation()
        self.page_host = None                   # the frame of the page on screen
        self.kept_pages = {}                    # the two heaviest pages stay built, so returning is instant

        self._set_page("dashboard")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(1000, self._tick_session)
        self.after(30000, self._tick_stats)
        if self.language_loading or self.voice_loading:
            self._set_status("Loading the language and voice models")
            self.after(100, lambda: self._load_models(load_language, load_voice))

    # ── Loading the models behind the window ─────────────────────────────────
    def _load_models(self, load_language, load_voice):
        def run():
            # One after the other: importing both libraries at once can clash
            for load, finished in ((load_language, self._language_loaded), (load_voice, self._voice_loaded)):
                if load is None:
                    continue
                try:
                    result = load()
                except Exception as e:
                    print(f"[Models] Loading failed: {e}")
                    result = None
                try:
                    self.after(0, lambda finished=finished, result=result: finished(result))
                except (RuntimeError, tk.TclError):
                    return                      # the window was closed meanwhile

        threading.Thread(target=run, daemon=True).start()

    def _language_loaded(self, result):
        self.nlp, self.classifier = result or (None, None)
        self.language_loading = False
        self._show_loading_progress()
        if self.waiting_command:
            (text, input_type), self.waiting_command = self.waiting_command, None
            self._process_command(text, input_type)

    def _voice_loaded(self, asr):
        self.asr = asr
        self.voice_loading = False
        self._show_loading_progress()

    def _show_loading_progress(self):
        self.runtime_label.configure(text=self._runtime_text())
        if self.phase is None and not self.outcome and not self.waiting_command:
            self._set_status("Ready to type, voice is still loading" if self.voice_loading else "Ready")

    def _place_window(self):
        scale = self._get_window_scaling()
        screen_w, screen_h = self.winfo_screenwidth() / scale, self.winfo_screenheight() / scale
        w, h = int(min(1360, screen_w - 40)), int(min(860, screen_h - 100))
        self.minsize(min(1280, w), min(640, h))
        x, y = int((screen_w - w) / 2 * scale), int(max(0, (screen_h - h - 70) / 2) * scale)
        self.geometry(f"{w}x{h}+{x}+{y}")

    def _on_close(self):
        """End open sessions before the window goes away, so their times are real."""
        try:
            if self.asr is not None:
                self.asr.request_stop()
            if self.orchestrator:
                self.orchestrator.shutdown()
        finally:
            self.destroy()

    def _tick_stats(self):
        self._refresh_stats()
        self.after(30000, self._tick_stats)

    def _tick_session(self):
        self._refresh_session()
        self.after(1000, self._tick_session)

    def _focus_seconds(self, finished: int) -> int:
        """Finished focus time plus the session that is running now."""
        live = getattr(self.orchestrator, "active_focus_seconds", None)
        return int(finished) + (live() if live else 0)

    # ── Facts about the loaded models ────────────────────────────────────────
    def _load_bert_metrics(self) -> dict:
        try:
            with open(os.path.join(PROJECT_ROOT, "training", "results", "bert_metrics.json"), encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _model_text(self) -> str:
        if self.language_loading:
            return "Loading BERT"
        if self.classifier is None:
            return "No intent model loaded"
        if getattr(self.classifier, "bert_model", None) is not None:
            accuracy = self._load_bert_metrics().get("test_accuracy")
            return f"BERT, {accuracy * 100:.2f}% on the test set" if accuracy is not None else "BERT"
        mode = getattr(self.classifier, "mode", "none") or "none"
        return {"rf": "Random Forest"}.get(mode, "MiniLM semantic model" if "semantic" in mode else mode)

    def _runtime_text(self) -> str:
        whisper = f"Whisper {self.config_data.get('whisper_model', 'small.en')} " \
                  f"{str(self.config_data.get('whisper_compute_type', 'int8')).upper()}"
        if self.voice_loading:
            whisper = "Loading voice"
        elif self.asr is None or not self.asr.is_available:
            whisper = "Voice input off"
        speed = f", {self.last_bert_latency_ms:.0f} ms" if self.last_bert_latency_ms is not None else ""
        return f"{whisper}     {self._model_text()}{speed}"

    # ── Small building blocks ────────────────────────────────────────────────
    def _alive(self, name: str) -> bool:
        widget = getattr(self, name, None)
        return widget is not None and bool(widget.winfo_exists())

    def _text(self, parent, text="", font="body", color="text", **kw):
        kw.setdefault("anchor", "w")
        kw.setdefault("justify", "left")
        kw.setdefault("height", 0)
        return ctk.CTkLabel(parent, text=text, font=FONTS[font], text_color=COLORS[color], **kw)

    def _line(self, parent):
        """One-pixel divider. A plain Tk frame, because CustomTkinter does not draw one this thin."""
        return tk.Frame(parent, width=1, height=1, bg=COLORS["line"], bd=0, highlightthickness=0)

    def _rule(self, parent, pady=0):
        self._line(parent).pack(fill="x", pady=int(pady * self._get_window_scaling()))

    def _box(self, parent, **kw):
        return ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0, **kw)

    def _card(self, parent, kind="open", **pack):
        """A block of a page, as the box to put its content in.
        open: no background. tile: grey. black: the one block that matters most."""
        if kind == "open":
            box = self._box(parent)
            box.pack(**{"fill": "x", **pack})
            return box
        card = ctk.CTkFrame(parent, fg_color=COLORS["raised" if kind == "tile" else "black"], corner_radius=12)
        card.pack(**{"fill": "x", **pack})
        inner = self._box(card)
        inner.pack(fill="both", expand=True, padx=20, pady=18)
        return inner

    def _button(self, parent, text, command, kind="plain", width=92, height=36):
        looks = {
            "main":  dict(fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"], text_color=COLORS["on_accent"]),
            "plain": dict(fg_color=COLORS["raised"], hover_color=COLORS["raised_hover"], text_color=COLORS["text"]),
            "tile":  dict(fg_color=COLORS["raised_hover"], hover_color=COLORS["line"], text_color=COLORS["text"]),
            "black": dict(fg_color=COLORS["black_raised"], hover_color=COLORS["black_hover"],
                          text_color=COLORS["on_black"]),
            "quiet": dict(fg_color="transparent", hover_color=COLORS["raised_hover"], text_color=COLORS["muted"]),
            "delete": dict(fg_color="transparent", hover_color=COLORS["bad_hover"], text_color=COLORS["bad"]),
        }
        return ctk.CTkButton(parent, text=text, command=command, width=width, height=height, corner_radius=6,
                             font=FONTS["small_bold"], **looks[kind])

    def _entry(self, parent, placeholder="", height=40, **kw):
        look = dict(fg_color=COLORS["raised"], border_color=COLORS["raised"], border_width=2, corner_radius=6,
                    text_color=COLORS["text"], placeholder_text_color=COLORS["muted"], font=FONTS["body"])
        entry = ctk.CTkEntry(parent, placeholder_text=placeholder or None, height=height, **{**look, **kw})
        entry.bind("<FocusIn>", lambda _e: entry.configure(border_color=COLORS["accent"]), add="+")
        entry.bind("<FocusOut>", lambda _e: entry.configure(border_color=COLORS["raised"]), add="+")
        return entry

    def _checkbox(self, parent, text, done, command, font="body"):
        var = tk.BooleanVar(value=done)
        box = ctk.CTkCheckBox(
            parent, text=text, variable=var, command=lambda: command(var.get()), font=FONTS[font],
            text_color=COLORS["faint"] if done else COLORS["text"], fg_color=COLORS["muted"],
            hover_color=COLORS["raised_hover"], border_color=COLORS["muted"], checkmark_color=COLORS["on_accent"],
            checkbox_width=20, checkbox_height=20, corner_radius=4, border_width=2,
        )
        box._keep = var
        return box

    def _scroller(self, parent, **kw):
        frame = ctk.CTkScrollableFrame(
            parent, fg_color="transparent", corner_radius=0, scrollbar_button_color=COLORS["line"],
            scrollbar_button_hover_color=COLORS["faint"], **kw,
        )
        bar, behind = frame._scrollbar, surface(parent)

        def fit(first, last):       # no scrollbar when everything already fits
            fits = float(first) <= 0 and float(last) >= 1
            if fits != getattr(bar, "_fits", False):
                bar._fits = fits
                bar.configure(button_color=behind if fits else COLORS["line"],
                              button_hover_color=behind if fits else COLORS["faint"])
            bar.set(first, last)

        frame._parent_canvas.configure(yscrollcommand=fit)
        return frame

    # ── Shell ────────────────────────────────────────────────────────────────
    def _build_status_strip(self):
        strip = ctk.CTkFrame(self, height=32, fg_color=COLORS["page"], corner_radius=0)
        strip.pack(side="bottom", fill="x")
        strip.pack_propagate(False)
        self.status_label = self._text(strip, "Ready", "small", "muted")
        self.status_label.pack(side="left", padx=24)
        self.runtime_label = self._text(strip, self._runtime_text(), "small", "faint")
        self.runtime_label.pack(side="right", padx=24)

    def _build_navigation(self):
        nav = ctk.CTkFrame(self, width=204, fg_color=COLORS["page"], corner_radius=0)
        nav.pack(side="left", fill="y")
        nav.pack_propagate(False)
        self._text(nav, "IAWOS", "brand").pack(fill="x", padx=24, pady=(24, 26))

        self.nav_buttons, self.nav_marks = {}, {}
        for page_id, label in PAGES:
            if page_id is None:
                self._line(nav).pack(fill="x", padx=24, pady=14)
                continue
            row = self._box(nav, height=38)
            row.pack(fill="x", pady=1)
            row.pack_propagate(False)
            mark = ctk.CTkFrame(row, width=4, fg_color="transparent", corner_radius=0)
            mark.pack(side="left", fill="y", pady=7)
            button = ctk.CTkButton(
                row, text=label, anchor="w", font=FONTS["body"], corner_radius=6, fg_color="transparent",
                hover_color=COLORS["raised"], text_color=COLORS["muted"], command=lambda p=page_id: self._set_page(p),
            )
            button.pack(side="left", fill="both", expand=True, padx=(12, 12))
            self.nav_buttons[page_id], self.nav_marks[page_id] = button, mark

    def _set_page(self, page_id: str):
        self.current_page = page_id
        for pid, button in self.nav_buttons.items():
            here = pid == page_id
            button.configure(text_color=COLORS["text"] if here else COLORS["muted"],
                             font=FONTS["strong"] if here else FONTS["body"])
            self.nav_marks[pid].configure(fg_color=COLORS["accent"] if here else "transparent")
        if self.page_host is not None:
            if self.page_host in self.kept_pages.values():
                self.page_host.pack_forget()
            else:
                self.page_host.destroy()
        if page_id in self.kept_pages:
            self.page_host = self.kept_pages[page_id]
            self.page_host.pack(side="left", fill="both", expand=True)
            if page_id == "dashboard":
                self._refresh_dashboard()
            return
        self.page_host = ctk.CTkFrame(self, fg_color=COLORS["page"], corner_radius=0)
        self.page_host.pack(side="left", fill="both", expand=True)
        if page_id in ("dashboard", "workflows"):
            self.kept_pages[page_id] = self.page_host
        {
            "workflows": self._render_workflows_page, "commands": self._render_commands_page,
            "analytics": self._render_analytics_page, "tasks": self._render_tasks_page,
            "dataset": self._render_dataset_page, "survey": self._render_survey_page,
            "settings": self._render_settings_page,
        }.get(page_id, self._render_dashboard)()

    def _page(self, title: str, note: str = "", fixed=None):
        """Title, then a scrolling body. `fixed` builds a part that stays above the scroll."""
        head = self._box(self.page_host)
        head.pack(fill="x", padx=28, pady=(24, 14))
        self._text(head, title, "page").pack(side="left")
        if note:
            self._text(head, note, "small", "muted").pack(side="left", padx=(18, 0), pady=(9, 0))
        if fixed:
            fixed(self._card(self.page_host, padx=28, pady=(0, 16)))
        scroll = self._scroller(self.page_host)
        scroll.pack(fill="both", expand=True, padx=(28, 4), pady=(0, 8))
        body = self._box(scroll)
        body.pack(fill="both", expand=True, padx=(0, 10), pady=(0, 16))
        return body

    def _figures(self, parent, items):
        """A plain line of numbers with their names underneath."""
        row = self._box(parent)
        row.pack(fill="x")
        for value, name in items:
            cell = self._box(row)
            cell.pack(side="left", padx=(0, 52))
            self._text(cell, value, "figure", "on_black").pack(anchor="w")
            self._text(cell, name, "small", "on_black_muted").pack(anchor="w")

    # ── Dashboard ────────────────────────────────────────────────────────────
    def _render_dashboard(self):
        side = self._box(self.page_host, width=290)
        side.pack(side="right", fill="y", padx=(0, 28), pady=(24, 16))
        side.pack_propagate(False)
        main = self._box(self.page_host)
        main.pack(side="left", fill="both", expand=True, padx=(28, 28), pady=(24, 0))

        self._build_voice_stage(self._card(main))
        self._build_workflow_row(main)
        self._text(main, "Transcription log", "heading").pack(fill="x", pady=(0, 6))
        log_scroll = self._scroller(main, height=60)
        log_scroll.pack(fill="both", expand=True)
        self.log_box = CommandLog(log_scroll, row_height=30, clock_width=58, code_width=210)
        self.log_box.pack(fill="x", padx=(0, 8))

        self._build_session_panel(self._card(side, "black"))
        self._build_today(self._card(side, pady=(22, 0)))
        self._rule(side, pady=18)
        self._build_tasks_panel(self._card(side, fill="both", expand=True))

        self._refresh_dashboard()

    def _refresh_dashboard(self):
        self._refresh_voice()
        self._refresh_log()
        self._refresh_stats()
        self._refresh_session()
        self._refresh_task_list()

    def _build_voice_stage(self, main):
        track = self._box(main)
        track.pack(fill="x")
        self.phase_labels = {}
        for key, label in PHASES:
            self.phase_labels[key] = self._text(track, label, "small", "faint")
            self.phase_labels[key].pack(side="left", padx=(0, 20))
        self.intent_label = self._text(track, "", "code", "muted")
        self.intent_label.pack(side="right")

        self.transcript_label = self._text(main, "", "transcript")
        self.transcript_label.pack(fill="x", pady=(14, 4))
        self.reply_label = self._text(main, "", "body", "muted")
        self.reply_label.pack(fill="x")

        def fit(event):
            width = int(event.width / self._get_window_scaling()) - 8
            self.transcript_label.configure(wraplength=width)
            self.reply_label.configure(wraplength=min(width, 700))
        main.bind("<Configure>", fit)

        self.trace = VoiceTrace(main, height=104)
        self.trace.pack(fill="x", pady=(8, 10))

        bar = self._box(main)
        bar.pack(fill="x")
        self.mic_hover = False
        self.mic_button = ctk.CTkLabel(bar, text="", image=mic_image(), width=64, height=64, cursor="hand2")
        self.mic_button.bind("<Button-1>", lambda _e: self._toggle_listen())
        self.mic_button.bind("<Enter>", lambda _e: self._draw_mic(True))
        self.mic_button.bind("<Leave>", lambda _e: self._draw_mic(False))
        self.mic_button.pack(side="left", padx=(0, 14))
        self.text_input = self._entry(bar, "Type a command", height=52)
        self.text_input.pack(side="left", fill="x", expand=True)
        self.text_input.bind("<Return>", lambda _e: self._send_text_command())
        self._button(bar, "Run", self._send_text_command, width=84, height=52).pack(side="left", padx=(10, 0))

    def _build_workflow_row(self, main):
        row = self._box(main)
        row.pack(fill="x", pady=20)
        self.workflow_status_labels = {}
        for i, (intent, name, phrase, opens) in enumerate(WORKFLOWS):
            cell = ctk.CTkFrame(row, fg_color=COLORS["raised"], corner_radius=12)
            cell.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == len(WORKFLOWS) - 1 else 6))
            row.grid_columnconfigure(i, weight=1, uniform="wf")
            self._text(cell, name, "name").pack(fill="x", padx=12, pady=(12, 2))
            self._text(cell, f"“{phrase}”", "small", "muted").pack(fill="x", padx=12)
            status = self._text(cell, opens, "small", "faint")
            status.pack(fill="x", padx=12, pady=(2, 12))
            self.workflow_status_labels[intent] = (status, opens)
            self._make_clickable(cell, lambda p=phrase: self._run_phrase(p))
            self._show_workflow_status(intent)

    def _make_clickable(self, cell, command):
        def leave(_event):
            x, y = cell.winfo_pointerxy()
            inside = (cell.winfo_rootx() <= x < cell.winfo_rootx() + cell.winfo_width()
                      and cell.winfo_rooty() <= y < cell.winfo_rooty() + cell.winfo_height())
            if not inside:
                cell.configure(fg_color=COLORS["raised"])

        for widget in (cell, *cell.winfo_children()):
            widget.bind("<Button-1>", lambda _e: command())
            widget.bind("<Enter>", lambda _e: cell.configure(fg_color=COLORS["raised_hover"]))
            widget.bind("<Leave>", leave)
            widget.configure(cursor="hand2")

    def _build_session_panel(self, side):
        self.session_name = self._text(side, "", "heading", "on_black")
        self.session_name.pack(fill="x")
        self.session_clock = self._text(side, "", "clock")
        self.session_clock.pack(fill="x", pady=(2, 0))
        self.session_note = self._text(side, "", "small", "on_black_muted", wraplength=246)
        self.session_note.pack(fill="x")
        self.session_buttons = self._box(side)
        self._session_shown = None

    def _build_today(self, side):
        self._text(side, "Today", "heading").pack(fill="x", pady=(0, 6))
        self.stat_labels = {}
        for key, name in (("focus", "Focus time"), ("sessions", "Sessions"),
                          ("commands", "Commands"), ("confidence", "Average confidence")):
            row = self._box(side)
            row.pack(fill="x", pady=2)
            title = self._text(row, name, "body", "muted")
            title.pack(side="left")
            value = self._text(row, "", "figure_sm")
            value.pack(side="right")
            self.stat_labels[key] = (title, value)

    def _build_tasks_panel(self, side):
        head = self._box(side)
        head.pack(fill="x", pady=(0, 6))
        self._text(head, "Tasks", "heading").pack(side="left")
        self.task_count = self._text(head, "", "small", "muted")
        self.task_count.pack(side="right")
        self.new_task_input = self._entry(side, "Add a task and press Enter", font=FONTS["small"], height=38)
        self.new_task_input.pack(side="bottom", fill="x", pady=(8, 0))
        self.new_task_input.bind("<Return>", lambda _e: self._add_new_task())
        self.task_box = self._scroller(side, height=60)
        self.task_box.pack(fill="both", expand=True)

    # ── Dashboard refresh ────────────────────────────────────────────────────
    def _set_phase(self, phase: str | None, outcome: str = ""):
        """phase is a step in PHASES while something is happening, None when it has stopped."""
        self.phase, self.outcome = phase, outcome
        status = outcome or dict(PHASES)[phase]
        if phase == "run" and self.last_intent:
            status = f"Running {WORKFLOW_NAMES.get(self.last_intent[0], self.last_intent[0])}"
        self._set_status(status, failed=phase is None and outcome not in ("", "Done"))
        self._refresh_voice()

    def _refresh_voice(self):
        if not self._alive("transcript_label"):
            return
        for key, label in self.phase_labels.items():
            here = key == self.phase
            label.configure(text_color=COLORS["faint"] if not here else COLORS["accent"] if key else COLORS["text"])
        text = {"listen": "Speak now" if self.mic_open else "Starting microphone…",
                "transcribe": "Writing down what you said."}.get(self.phase) or self.transcript
        self.transcript_label.configure(text=text or "Say a command, or type one")
        reply = self.reply or ('Try “start study session” or “open github”.' if not self.transcript else "")
        if self.phase == "listen":
            reply = "It stops by itself when you finish, or click the button to stop." if self.mic_open else ""
        self.reply_label.configure(text="" if self.phase == "transcribe" else reply)
        if self.last_intent:
            intent, confidence, _ = self.last_intent
            self.intent_label.configure(text=f"{intent}  {confidence:.0%}")
        self._draw_mic(self.mic_hover)
        self.trace.show(getattr(self.asr, "levels", []), live=self.listening)

    def _draw_mic(self, hover: bool):
        self.mic_hover = hover
        state = "busy" if self.transcribing else "listening" if self.listening else "hover" if hover else "idle"
        self.mic_button.configure(image=mic_image(state))

    def _animate_trace(self):
        # The microphone needs up to a second to open; words said before that are lost
        if self.listening and not self.mic_open and getattr(self.asr, "is_recording", True):
            self.mic_open = True
            self._refresh_voice()
        if self.listening and self._alive("trace"):
            self.trace.show(getattr(self.asr, "levels", []), live=True)
        if self.listening:
            self.after(50, self._animate_trace)

    def _show_workflow_status(self, intent: str):
        entry = getattr(self, "workflow_status_labels", {}).get(intent)
        if entry and entry[0].winfo_exists():
            text, color = self.last_workflow_status.get(intent, (entry[1], "faint"))
            entry[0].configure(text=text, text_color=COLORS[color])

    def _refresh_log(self):
        if not self._alive("log_box"):
            return
        try:
            rows = db_mod.get_recent_commands(limit=30)
        except Exception:
            rows = []
        items = []
        for i, r in enumerate(rows):
            stamp = r["timestamp"] or ""
            clock = stamp[11:16] if _day_name(stamp) == "Today" else f"{stamp[8:10]}/{stamp[5:7]}"
            items.append(("row", clock, r["raw_text"], r["predicted_intent"],
                          f"{(r['confidence_score'] or 0) * 100:.0f}%"))
            if i == 0 and self.phase is None:
                items += [("step", s["success"], s["description"]) for s in self.last_step_results]
        self.log_box.show(items, "Commands you say or type are written down here.")

    def _refresh_stats(self):
        if not getattr(self, "stat_labels", None) or not self.stat_labels["focus"][1].winfo_exists():
            return
        try:
            stats = db_mod.get_today_stats()
        except Exception:
            return
        self.stat_labels["focus"][1].configure(text=_duration(self._focus_seconds(stats["focused_seconds_today"])))
        self.stat_labels["sessions"][1].configure(text=str(stats["sessions_today"]))
        self.stat_labels["commands"][1].configure(text=str(stats["commands_today"]))
        name, share = "Average confidence", stats["avg_confidence_today"]
        if stats["accuracy"] is not None:
            name, share = "Accuracy", stats["accuracy"]
        self.stat_labels["confidence"][0].configure(text=name)
        self.stat_labels["confidence"][1].configure(text=f"{share * 100:.0f}%" if share is not None else "none yet")

    def _session_now(self):
        """(name, paused, note, buttons) for the session that is running, or None."""
        o = self.orchestrator
        study = getattr(o, "study_state", "IDLE")
        intent = getattr(o, "current_intent", None)
        if intent:
            paused = bool(getattr(o, "current_paused", False))
            if intent == "BREAK_WORKFLOW" and study == "STUDY_PAUSED":
                return "Break", paused, "Your study session is waiting.", (
                    ("Back to studying", "resume study session"), ("End all", "end session"))
            return WORKFLOW_NAMES.get(intent, "Session"), paused, "", (
                ("Resume", "resume session") if paused else ("Pause", "pause session"), ("End", "end session"))
        if study in ("STUDY_ACTIVE", "STUDY_PAUSED"):
            paused = study == "STUDY_PAUSED"
            return "Study session", paused, "", (
                ("Resume", "resume study session") if paused else ("Pause", "pause study session"),
                ("Stop", "stop study session"))
        return None

    def _refresh_session(self):
        if not self._alive("session_name"):
            return
        now = self._session_now()
        if now != self._session_shown or now is None:
            self._session_shown = now
            for widget in self.session_buttons.winfo_children():
                widget.destroy()
            self.session_buttons.pack_forget()
            if now is None:
                done = getattr(self.orchestrator, "study_state", "IDLE") == "STUDY_COMPLETED"
                self.session_name.configure(text="No session running")
                self.session_clock.configure(text="00:00", text_color=COLORS["on_black_muted"])
                self.session_note.configure(
                    text="Your last study session is saved." if done else "Start one and its timer shows here.")
                return
            for i, (text, phrase) in enumerate(now[3]):
                self._button(self.session_buttons, text, lambda p=phrase: self._run_phrase(p, "button"),
                             "black" if i else "main", width=120).pack(side="left", padx=(0, 10))
            self.session_buttons.pack(fill="x", pady=(12, 0), after=self.session_note)
        name, paused, note, _ = now
        timer = getattr(getattr(self.orchestrator, "engine", None), "active_timer", None)
        seconds = timer["remaining"] if timer else self._focus_seconds(0)
        self.session_name.configure(text=name)
        self.session_clock.configure(text=f"{seconds // 60:02d}:{seconds % 60:02d}",
                                     text_color=COLORS["on_black_muted"] if paused else COLORS["on_black_accent"])
        state = "Paused" if paused else ("left on the timer" if timer else "focused so far")
        self.session_note.configure(text=f"{state}. {note}" if note else state)

    def _refresh_task_list(self):
        if not self._alive("task_box"):
            return
        for widget in self.task_box.winfo_children():
            widget.destroy()
        try:
            tasks = db_mod.get_tasks(include_completed=True)
        except Exception:
            tasks = []
        left = sum(1 for t in tasks if not t["completed"])
        self.task_count.configure(text=f"{left} to do" if tasks else "")
        if not tasks:
            self._text(self.task_box, "Nothing on the list.", "small", "muted").pack(fill="x", pady=4)
        for task in tasks[:20]:
            self._checkbox(self.task_box, task["description"], bool(task["completed"]),
                           lambda done, tid=task["task_id"]: self._toggle_task(tid, done), "small").pack(
                fill="x", pady=5)

    def _toggle_task(self, task_id: int, done: bool):
        try:
            db_mod.toggle_task(task_id, done)
        except Exception as e:
            self._set_status(f"Task not saved: {e}", failed=True)
        self._refresh_task_list()

    def _add_new_task(self):
        text = self.new_task_input.get().strip()
        if not text:
            return
        try:
            db_mod.add_task(text)
            self.new_task_input.delete(0, "end")
            self._refresh_task_list()
        except Exception as e:
            self._set_status(f"Task not saved: {e}", failed=True)

    # ── Workflows ────────────────────────────────────────────────────────────
    def _render_workflows_page(self):
        body = self._page("Workflows", "One sentence starts each of these. The 30 single commands are below.")
        registry = getattr(self.orchestrator, "registry", {}) if self.orchestrator else {}
        phrases = {intent: phrase for intent, _, phrase, _ in WORKFLOWS} | {"END_SESSION": "end session"}
        order = [i for i in phrases if i in registry] + sorted(set(registry) - set(phrases))
        for intent in order:
            row = self._card(body, "tile", pady=(0, 12))
            row.grid_columnconfigure(1, weight=1)
            left = self._box(row, width=250)
            left.grid(row=0, column=0, sticky="nw")
            self._text(left, WORKFLOW_NAMES.get(intent, intent), "heading", width=250).pack(anchor="w")
            if intent in phrases:
                self._text(left, f"“{phrases[intent]}”", "body", "muted").pack(anchor="w", pady=(3, 0))
            self._text(left, intent, "code", "faint").pack(anchor="w", pady=(3, 0))
            steps = self._box(row)
            steps.grid(row=0, column=1, sticky="nw")
            for n, step in enumerate(registry[intent].get("steps", []), start=1):
                self._text(steps, f"{n}.  {step['description']}", "body", "muted").pack(anchor="w", pady=1)
            self._button(row, "Run", lambda i=intent: self._dispatch_intent_directly(i), "tile").grid(
                row=0, column=2, sticky="ne")

        columns = self._box(body)
        columns.pack(fill="x", pady=(16, 0))
        for c, (title, items) in enumerate(COMMANDS):
            columns.grid_columnconfigure(c, weight=1, uniform="cmd")
            slot = self._box(columns)
            slot.grid(row=0, column=c, sticky="nsew", padx=(0, 0 if c == 2 else 32))
            column = self._card(slot, fill="both", expand=True)
            self._text(column, title, "heading").pack(fill="x", pady=(0, 8))
            for intent, example in items:
                row = self._box(column)
                row.pack(fill="x", pady=5)
                self._button(row, "Try", lambda ex=example: self._run_phrase(ex), width=48, height=30).pack(
                    side="right", padx=(8, 0))
                words = self._box(row)
                words.pack(side="left", fill="x", expand=True)
                self._text(words, example, "body").pack(fill="x")
                self._text(words, intent, "code", "faint").pack(fill="x")

    # ── Commands ─────────────────────────────────────────────────────────────
    def _render_commands_page(self):
        def search_bar(bar):
            nonlocal search
            search = self._entry(bar, "Search what was said, or an intent")
            search.pack(side="left", fill="x", expand=True, padx=(0, 10))
            self._button(bar, "Refresh", lambda: populate(), height=40).pack(side="right")

        search = None
        body = self._page("Commands", "The last 100, newest first", fixed=search_bar)
        log = CommandLog(body)
        log.pack(fill="x")

        def populate():
            try:
                rows = db_mod.get_recent_commands(limit=100)
            except Exception:
                rows = []
            wanted = search.get().strip().lower()
            if wanted:
                rows = [r for r in rows if wanted in r["raw_text"].lower() or wanted in r["predicted_intent"].lower()]
            items, last_day = [], None
            for r in rows:
                day = _day_name(r["timestamp"] or "")
                if day != last_day:
                    items.append(("day", day))
                    last_day = day
                items.append(("row", (r["timestamp"] or "")[11:16], r["raw_text"], r["predicted_intent"],
                              f"{(r['confidence_score'] or 0) * 100:.0f}%"))
            log.show(items, "No command matches that." if wanted else "No commands yet.")

        search.bind("<KeyRelease>", lambda _e: populate())
        populate()

    # ── Analytics ────────────────────────────────────────────────────────────
    def _render_analytics_page(self):
        body = self._page("Analytics")
        try:
            summary = db_mod.get_session_summary()
            stats = db_mod.get_today_stats()
            commands = len(db_mod.get_recent_commands(limit=100000))
            sessions = db_mod.get_recent_sessions(limit=100000)
            score = f"{db_mod.get_productivity_score():.2f}"
        except Exception as e:
            self._text(body, f"The database could not be read: {e}", color="bad").pack(fill="x")
            return
        focus = self._focus_seconds(
            sum(s["total_seconds"] for s in summary if s["workflow_type"] != "BREAK_WORKFLOW"))
        confidence = stats.get("avg_confidence_today")
        self._figures(self._card(body, "black"), [
            (_duration(focus), "focus time in total"),
            (str(sum(s["count"] for s in summary)), "sessions"),
            (str(commands), "commands"),
            (score, "productivity score"),
            (f"{confidence * 100:.0f}%" if confidence is not None else "none yet", "average confidence today"),
        ])

        today = datetime.now().date()
        per_day = Counter()
        for s in sessions:
            if s["workflow_type"] in WORKFLOW_NAMES and s["workflow_type"] not in ("BREAK_WORKFLOW", "END_SESSION"):
                per_day[(s["start_time"] or "")[:10]] += s["duration_seconds"] or 0
        per_day[today.isoformat()] = self._focus_seconds(per_day[today.isoformat()])
        days = [today - timedelta(days=n) for n in range(13, -1, -1)]
        card = self._card(body, pady=(24, 0))
        self._text(card, "Focus time, last 14 days", "heading").pack(fill="x", pady=(0, 4))
        if any(per_day[d.isoformat()] for d in days):
            DayColumns(card, [
                ("Today" if d == today else f"{d:%a} {d.day}", f"{d:%A} {d.day} {d:%B}", per_day[d.isoformat()] / 60)
                for d in days
            ]).pack(fill="x")
        else:
            self._text(card, "No focus time in the last 14 days.", color="muted").pack(fill="x")

        card = self._card(body, pady=(28, 0))
        self._text(card, "Sessions by type", "heading").pack(fill="x", pady=(0, 6))
        if summary:
            Bars(card, [
                (WORKFLOW_NAMES.get(s["workflow_type"], s["workflow_type"]), s["count"],
                 f"{s['count']} sessions, {_duration(int(s['total_seconds']))}") for s in summary
            ], value_width=190).pack(fill="x")
        else:
            self._text(card, "No sessions yet.", color="muted").pack(fill="x")

        try:
            with open(os.path.join(PROJECT_ROOT, "training", "results", "model_comparison.json"), encoding="utf-8") as f:
                comparison = json.load(f)
        except Exception:
            return
        # Only the main model. The comparison with the backups is in training/results.
        bert = comparison.get("bert")
        if not bert:
            return
        total = comparison.get("dataset", {}).get("test_samples", 205)
        card = self._card(body, pady=(28, 0))
        self._text(card, f"Model accuracy on {total} held-out commands", "heading").pack(fill="x", pady=(0, 6))
        Bars(card, [("BERT", bert["accuracy_mean"], f"{bert['accuracy_mean'] * 100:.2f}%")],
             maximum=1.0, value_width=190).pack(fill="x")

    # ── Tasks ────────────────────────────────────────────────────────────────
    def _render_tasks_page(self):
        def add_bar(bar):
            nonlocal entry
            entry = self._entry(bar, "Add a task")
            entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
            entry.bind("<Return>", lambda _e: add())
            self._button(bar, "Add task", lambda: add(), "main", height=40).pack(side="right")

        def add():
            text = entry.get().strip()
            if text:
                db_mod.add_task(text)
                entry.delete(0, "end")
                reload()

        def reload():
            for widget in card.winfo_children():
                widget.destroy()
            tasks = db_mod.get_tasks(include_completed=True)
            if not tasks:
                self._text(card, "Nothing on the list. Add your first task above.", color="muted").pack(fill="x", pady=8)
            for i, t in enumerate(tasks):
                if i:
                    self._rule(card)
                row = self._box(card)
                row.pack(fill="x")
                self._checkbox(row, t["description"], bool(t["completed"]),
                               lambda done, tid=t["task_id"]: (db_mod.toggle_task(tid, done), reload())).pack(
                    side="left", pady=12)
                self._button(row, "Delete", lambda tid=t["task_id"]: (db_mod.delete_task(tid), reload()),
                             "delete", width=70, height=30).pack(side="right")

        entry = None
        card = self._card(self._page("Task List", fixed=add_bar))
        reload()

    # ── Dataset ──────────────────────────────────────────────────────────────
    def _render_dataset_page(self):
        path = next((p for p in (os.path.join(PROJECT_ROOT, "data", n)
                                 for n in ("iawos_commands_v2.csv", "raw_commands.csv")) if os.path.exists(p)), None)
        body = self._page("Dataset", f"data/{os.path.basename(path)}" if path else "")
        if not path:
            self._text(body, "The training CSV is missing from the data folder.", color="bad").pack(fill="x")
            return
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        column = "intent" if rows and "intent" in rows[0] else "label"
        counts = Counter(r[column] for r in rows)
        self._figures(self._card(body, "black"), [
            (f"{len(rows):,}", "example commands"), (str(len(counts)), "intents"),
            (f"{len(rows) / max(len(counts), 1):.1f}", "examples per intent"),
        ])
        card = self._card(body, pady=(28, 0))
        self._text(card, "Examples for each intent", "heading").pack(fill="x", pady=(0, 6))
        Bars(card, [(name, n, str(n)) for name, n in counts.most_common()],
                  label_width=240, row_height=28, value_width=50).pack(fill="x")

    # ── Usability survey ─────────────────────────────────────────────────────
    def _render_survey_page(self):
        body = self._card(self._page("Usability Survey", "System Usability Scale. Answer after using the app for a while."))
        summary = self._text(body, "", "strong")
        summary.pack(fill="x", pady=(0, 14))

        def show_summary():
            n, mean = db_mod.get_sus_summary()
            people = "1 response" if n == 1 else f"{n} responses"
            summary.configure(text=f"{people}, average score {mean:.1f} out of 100" if n else "No responses yet")

        show_summary()
        table = self._box(body)
        table.pack(fill="x")
        table.grid_columnconfigure(0, weight=1)
        self._text(table, "strongly disagree", "small", "muted").grid(row=0, column=1, columnspan=2, sticky="w")
        self._text(table, "strongly agree", "small", "muted", anchor="e").grid(row=0, column=4, columnspan=2, sticky="e")
        answers = []
        for i, question in enumerate(SUS_QUESTIONS):
            self._line(table).grid(row=i * 2 + 1, column=0, columnspan=6, sticky="ew", pady=(6, 0))
            self._text(table, f"{i + 1}.  {question}", "body", wraplength=560).grid(
                row=i * 2 + 2, column=0, sticky="w", pady=(10, 4), padx=(0, 24))
            var = tk.IntVar(value=0)
            for v in range(1, 6):
                ctk.CTkRadioButton(
                    table, text=str(v), value=v, variable=var, width=56, font=FONTS["small"],
                    text_color=COLORS["muted"], fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
                    border_color=COLORS["muted"], radiobutton_width=20, radiobutton_height=20,
                    border_width_unchecked=2, border_width_checked=6,
                ).grid(row=i * 2 + 2, column=v, pady=(10, 4))
            answers.append(var)

        def submit():
            values = [v.get() for v in answers]
            if 0 in values:
                missing = values.count(0)
                message.configure(text=f"{missing} of the ten still need an answer.", text_color=COLORS["bad"])
                return
            score = db_mod.add_sus_response(values)
            for v in answers:
                v.set(0)
            show_summary()
            message.configure(text=f"Saved. This response scores {score:.1f} out of 100.", text_color=COLORS["text"])

        bottom = self._box(body)
        bottom.pack(fill="x", pady=(20, 0))
        self._button(bottom, "Submit", submit, "main", width=110, height=40).pack(side="right")
        message = self._text(bottom, "", "body")
        message.pack(side="right", padx=18)

    # ── Settings ─────────────────────────────────────────────────────────────
    def _render_settings_page(self):
        entries = {}

        def save_bar(bar):
            nonlocal message
            self._button(bar, "Save settings", lambda: save(), "main", width=130, height=40).pack(side="right")
            message = self._text(bar, "Saved to config.json. A new Whisper model loads the next time you open IAWOS.",
                                 "small", "muted")
            message.pack(side="left")

        def save():
            for key, entry in entries.items():
                self.config_data[key] = entry.get().strip()
            try:
                with open(self.config_path, "w", encoding="utf-8") as f:
                    json.dump(self.config_data, f, indent=2)
                for key in entries:
                    db_mod.set_user_config(key, self.config_data[key])
                if self.orchestrator and getattr(self.orchestrator, "engine", None):
                    self.orchestrator.engine.config = self.config_data
                self.runtime_label.configure(text=self._runtime_text())
                message.configure(text="Saved. A new Whisper model loads the next time you open IAWOS.",
                                  text_color=COLORS["text"])
            except Exception as e:
                message.configure(text=f"Not saved: {e}", text_color=COLORS["bad"])

        message = None
        body = self._page("Settings", fixed=save_bar)
        for title, fields in SETTINGS:
            group = self._card(body, pady=(0, 24))
            group.grid_columnconfigure(1, weight=1)
            self._text(group, title, "heading").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
            for n, (key, label) in enumerate(fields, start=1):
                self._text(group, label, "body", "muted", width=230).grid(row=n, column=0, sticky="w", pady=4)
                entry = self._entry(group, height=38)
                entry.insert(0, str(self.config_data.get(key, "")))
                entry.grid(row=n, column=1, sticky="ew", pady=4)
                entries[key] = entry

    # ── Voice and text pipeline ──────────────────────────────────────────────
    def _toggle_listen(self):
        if self.transcribing:
            return
        if self.listening:
            self._stop_listen()
            return
        if self.voice_loading:
            if self.phase is None:
                self.transcript, self.reply = "Voice is still loading", \
                    "Try the microphone again in a few seconds, or type a command."
                self._set_phase(None)
                self._set_status("Voice is still loading")
            return
        if self.asr is None or not self.asr.is_available:
            self.transcript, self.reply = "Voice input is off", \
                "The Whisper model did not load. You can still type commands."
            self._set_phase(None, "Voice input is off")
            return
        self.listening, self.mic_open = True, False
        self._set_phase("listen")
        self._animate_trace()

        def listen_thread():
            try:
                audio = self.asr.record_audio(int(self.config_data.get("whisper_record_duration", 6)))
                self.after(0, self._recording_finished)
                text = self.asr.transcribe(audio) if audio is not None else ""
                self.after(0, lambda: self._process_voice_result(text))
            except Exception as e:
                message = str(e)
                self.after(0, lambda: self._voice_error(message))

        threading.Thread(target=listen_thread, daemon=True).start()

    def _stop_listen(self):
        """End the recording early. What was said so far is still transcribed."""
        if self.asr is not None:
            self.asr.request_stop()

    def _recording_finished(self):
        self.listening, self.transcribing = False, True
        self._set_phase("transcribe")

    def _process_voice_result(self, raw_text: str):
        self.listening = self.transcribing = False
        if not raw_text or not raw_text.strip():
            self.transcript, self.reply = "I did not hear a command", "Click the microphone and try again."
            self._set_phase(None, "No command heard")
            return
        self._process_command(raw_text, input_type="voice")

    def _voice_error(self, error_msg: str):
        self.listening = self.transcribing = False
        self.transcript, self.reply = "The microphone did not work", error_msg
        self._set_phase(None, "Voice error")

    def _send_text_command(self):
        raw_text = self.text_input.get().strip()
        if raw_text:
            self.text_input.delete(0, "end")
            self._process_command(raw_text, input_type="text")

    def _run_phrase(self, phrase: str, input_type: str = "card"):
        if self.current_page != "dashboard":
            self._set_page("dashboard")
        self._process_command(phrase, input_type=input_type)

    def _dispatch_intent_directly(self, intent: str):
        if not self.orchestrator:
            return
        self._set_page("dashboard")
        phrase = intent.lower().replace("_", " ")
        self.transcript, self.reply, self.last_step_results = WORKFLOW_NAMES.get(intent, phrase), "", []
        self.last_intent = (intent, 1.0, "button")
        self._mark_workflow_running(intent)
        self._set_phase("run")

        def run():
            try:
                success, steps = self.orchestrator.dispatch(intent, 1.0, phrase)
                self.after(0, lambda: self._on_workflow_complete(intent, success, steps))
            except Exception as e:
                message = str(e)
                self.after(0, lambda: self._pipeline_error(message))

        threading.Thread(target=run, daemon=True).start()

    def _process_command(self, raw_text: str, input_type: str = "text"):
        self.transcript, self.reply, self.last_step_results = raw_text, "", []
        if self.language_loading:
            self.waiting_command = (raw_text, input_type)
            self.reply = "Still loading. This will run as soon as BERT is ready."
            self._set_phase("understand")
            return
        self._set_phase("understand")

        def pipeline_thread():
            try:
                t0 = time.perf_counter()
                if self.nlp:
                    normalized, embedding = self.nlp.process(raw_text)
                    entities = self.nlp.extract_entities(normalized, raw_text=raw_text)
                else:
                    from core.nlp import extract_entities, normalize_text
                    normalized = normalize_text(raw_text)
                    embedding = None
                    entities = extract_entities(normalized, raw_text=raw_text)

                intent, confidence, method = "UNKNOWN", 0.0, "none"
                if self.classifier:
                    intent, confidence, method = self.classifier.predict(normalized, embedding, return_method=True)
                    if "BERT" in method:
                        self.last_bert_latency_ms = (time.perf_counter() - t0) * 1000.0
                        self.after(0, lambda: self.runtime_label.configure(text=self._runtime_text()))
                self.after(0, lambda: self._intent_found(intent, confidence, method))

                success, steps = False, []
                if self.orchestrator:   # an unknown command is logged and answered there too
                    success, steps = self.orchestrator.dispatch(intent, confidence, raw_text, entities=entities)
                self.after(0, lambda: self._on_workflow_complete(intent, success, steps))
            except Exception as e:
                message = str(e)
                print(f"[{datetime.now():%H:%M:%S}] Pipeline error: {message}")
                self.after(0, lambda: self._pipeline_error(message))

        threading.Thread(target=pipeline_thread, daemon=True).start()

    def _intent_found(self, intent: str, confidence: float, method: str):
        self.last_intent = (intent, confidence, method)
        if intent != "UNKNOWN":
            self._mark_workflow_running(intent)
            self._set_phase("run")

    def _pipeline_error(self, message: str):
        self.reply = message
        self._set_phase(None, "Something went wrong")

    def _mark_workflow_running(self, intent: str):
        self.last_workflow_status[intent] = ("Running", "accent")
        self._show_workflow_status(intent)

    def _on_workflow_complete(self, intent: str, success: bool, step_results: list):
        steps = step_results or []
        failed = sum(1 for s in steps if not s["success"])
        self.last_workflow_status[intent] = (
            ("Done", "muted") if success else (f"{failed} of {len(steps)} steps failed", "bad"))
        self._show_workflow_status(intent)
        self.reply = (getattr(self.orchestrator, "last_response", "") or "") if self.orchestrator \
            else "Commands cannot run because the workflow engine did not load."
        self.last_step_results = steps if len(steps) > 1 else []
        outcome = "Done" if success else "Not understood" if intent == "UNKNOWN" else "Finished with a problem"
        self._set_phase(None, outcome)
        if self.last_intent and self.last_intent[2]:
            self._set_status(f"{outcome}, recognised by {self.last_intent[2]}", failed=not success)
        self._refresh_dashboard()

    def _set_status(self, text: str, failed: bool = False):
        self.status_label.configure(text=text, text_color=COLORS["bad"] if failed else COLORS["muted"])


def create_app(asr=None, nlp=None, classifier=None, orchestrator=None, config=None, config_path=None,
               load_language=None, load_voice=None):
    """Factory function to create the IAWOS app."""
    return IAWOSApp(asr=asr, nlp=nlp, classifier=classifier, orchestrator=orchestrator,
                    config=config, config_path=config_path,
                    load_language=load_language, load_voice=load_voice)
