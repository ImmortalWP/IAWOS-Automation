# gui/main_window.py — IAWOS Desktop GUI (Modern Dark-Mode Redesign)
# Centralized tokens & Pillow-rendered HiDPI icons live in ui/theme.py.
# All voice, BERT, workflow, SQLite, and threading logic is preserved unchanged.

import csv
import json
import os
import sys
import threading
import tkinter as tk
from collections import Counter
from datetime import datetime

import customtkinter as ctk

from database import db as db_mod
from ui.theme import COLORS, FONTS, get_app_icon, get_icon, get_mic_image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class IAWOSApp(ctk.CTk):
    """Main IAWOS Desktop Application Window."""

    def __init__(
        self,
        asr=None,
        nlp=None,
        classifier=None,
        orchestrator=None,
        config: dict | None = None,
        config_path: str | None = None,
    ):
        super().__init__()

        self.asr = asr
        self.nlp = nlp
        self.classifier = classifier
        self.orchestrator = orchestrator
        self.config_data = config or (
            getattr(orchestrator.engine, "config", {})
            if orchestrator and getattr(orchestrator, "engine", None)
            else {}
        )
        self.config_path = config_path or os.path.join(PROJECT_ROOT, "config.json")

        self.listening = False
        self.current_page = "dashboard"
        self.step_log_visible = False
        self.last_step_results = []
        self.last_step_intent = ""
        self.last_workflow_status = {}
        self.last_response_text = ""
        self.last_entities = {}
        self.tts_enabled = bool(self.config_data.get("tts_enabled", True))
        self.last_bert_latency_ms = self._load_default_bert_latency()

        # Window setup
        self.title("IAWOS — Intelligent Academic Workflow Orchestration System")
        self.geometry("1260x720")
        self.minsize(1200, 700)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.colors = COLORS
        self.configure(fg_color=COLORS["bg_base"])

        # Shell: Top bar -> Bottom status strip -> 3-column body
        self._build_topbar()
        self._build_bottom_status_bar()
        self._build_sidebar()
        self._build_right_panel()
        self._build_main_container()

        # Initial render & live DB bindings
        self._set_page("dashboard")
        self._refresh_stats()
        self._refresh_task_sidebar()
        self._refresh_study_state_badge()

    # ══════════════════════════════════════════════════════════
    # METADATA HELPERS
    # ══════════════════════════════════════════════════════════
    def _load_bert_metrics(self) -> dict:
        path = os.path.join(PROJECT_ROOT, "training", "results", "bert_metrics.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _load_default_bert_latency(self) -> float | None:
        m = self._load_bert_metrics()
        val = m.get("avg_inference_latency_ms")
        return float(val) if val is not None else None

    def _ai_pill_text(self) -> str:
        if self.classifier is None:
            return "AI: NONE"
        mode = getattr(self.classifier, "mode", "none") or "none"
        if getattr(self.classifier, "bert_model", None) is not None:
            m = self._load_bert_metrics()
            acc = m.get("test_accuracy")
            if acc is not None:
                return f"AI: BERT ({acc * 100:.2f}%)"
            return "AI: BERT"
        if "semantic" in mode:
            return "AI: SEMANTIC"
        if "rf" in mode:
            return "AI: RF"
        return f"AI: {mode.upper()}"

    def _runtime_status_text(self) -> str:
        asr_model = self.config_data.get("whisper_model", "small.en")
        compute = str(self.config_data.get("whisper_compute_type", "int8")).upper()
        asr_str = f"Faster-Whisper {asr_model} {compute}"
        lat_str = (
            f"BERT CPU: {self.last_bert_latency_ms:.1f} ms"
            if self.last_bert_latency_ms is not None
            else "BERT CPU: ready"
        )
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        os_name = "Windows" if sys.platform == "win32" else sys.platform.title()
        return f"System: Online   |   {asr_str}   |   {lat_str}   |   {os_name} (Python {py_ver})"

    def _card(self, parent, corner_radius: int = 12, border_color: str | None = None, fg_color: str | None = None):
        return ctk.CTkFrame(
            parent,
            fg_color=fg_color or COLORS["bg_card"],
            corner_radius=corner_radius,
            border_width=1,
            border_color=border_color or COLORS["border"],
        )

    # ══════════════════════════════════════════════════════════
    # TOP HEADER BAR (~64px)
    # ══════════════════════════════════════════════════════════
    def _build_topbar(self):
        topbar = ctk.CTkFrame(self, height=62, fg_color=COLORS["bg_shell"], corner_radius=0)
        topbar.pack(fill="x", side="top")
        topbar.pack_propagate(False)

        # Left: Gradient sparkle icon + Title + Subtitle
        icon_lbl = ctk.CTkLabel(topbar, text="", image=get_app_icon(36))
        icon_lbl.pack(side="left", padx=(18, 12), pady=12)

        title_col = ctk.CTkFrame(topbar, fg_color="transparent")
        title_col.pack(side="left", pady=10)
        ctk.CTkLabel(
            title_col, text="IAWOS", font=FONTS["app_title"],
            text_color=COLORS["text_primary"], anchor="w", height=20,
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_col,
            text="Intelligent Academic Workflow Orchestration System",
            font=FONTS["app_subtitle"],
            text_color=COLORS["text_secondary"],
            anchor="w", height=14,
        ).pack(anchor="w")

        # Right: Active View pill -> AI Model pill -> Study State pill -> Voice Reply switch
        self.status_pill_frame = ctk.CTkFrame(
            topbar, fg_color=COLORS["success_bg"], corner_radius=15,
            border_width=1, border_color=COLORS["success_border"], height=30,
        )
        self.status_pill_frame.pack(side="right", padx=(6, 18), pady=16)
        self.status_label = ctk.CTkLabel(
            self.status_pill_frame,
            text="● Viewing Dashboard",
            font=FONTS["pill"],
            text_color=COLORS["success"],
            padx=12,
        )
        self.status_label.pack(expand=True, pady=4)

        ai_pill = ctk.CTkFrame(
            topbar, fg_color=COLORS["ai_bg"], corner_radius=15,
            border_width=1, border_color=COLORS["ai_border"], height=30,
        )
        ai_pill.pack(side="right", padx=5, pady=16)
        self.ai_pill_label = ctk.CTkLabel(
            ai_pill, text=self._ai_pill_text(), font=FONTS["pill"],
            text_color=COLORS["ai_text"], padx=12,
        )
        self.ai_pill_label.pack(expand=True, pady=4)

        self.study_pill_frame = ctk.CTkFrame(
            topbar, fg_color=COLORS["warning_bg"], corner_radius=15,
            border_width=1, border_color=COLORS["warning_border"], height=30,
        )
        self.study_pill_frame.pack(side="right", padx=5, pady=16)
        self.study_state_pill = ctk.CTkLabel(
            self.study_pill_frame, text="● STUDY: IDLE", font=FONTS["pill"],
            text_color=COLORS["warning"], padx=12,
        )
        self.study_state_pill.pack(expand=True, pady=4)

        self.tts_switch = ctk.CTkSwitch(
            topbar,
            text="Voice Reply",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            progress_color=COLORS["accent"],
            fg_color=COLORS["border"],
            button_color="#FFFFFF",
            button_hover_color="#E2E8F0",
            width=40,
            command=self._toggle_tts,
        )
        if self.tts_enabled:
            self.tts_switch.select()
        self.tts_switch.pack(side="right", padx=(10, 12))

        ctk.CTkFrame(self, height=1, fg_color=COLORS["border"], corner_radius=0).pack(fill="x", side="top")

    # ══════════════════════════════════════════════════════════
    # BOTTOM STATUS STRIP (~28px)
    # ══════════════════════════════════════════════════════════
    def _build_bottom_status_bar(self):
        bar = ctk.CTkFrame(self, height=28, fg_color=COLORS["bg_status_bar"], corner_radius=0)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        ctk.CTkFrame(bar, height=1, fg_color=COLORS["border_status"], corner_radius=0).pack(fill="x", side="top")
        self.bottom_status_label = ctk.CTkLabel(
            bar, text=self._runtime_status_text(),
            font=FONTS["caption"], text_color=COLORS["text_muted"],
        )
        self.bottom_status_label.pack(expand=True)

    # ══════════════════════════════════════════════════════════
    # LEFT SIDEBAR (~220px)
    # ══════════════════════════════════════════════════════════
    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=216, fg_color=COLORS["bg_shell"], corner_radius=0)
        self.sidebar.pack(fill="y", side="left")
        self.sidebar.pack_propagate(False)

        sections = [
            ("NAVIGATION", [
                ("Dashboard", "dashboard", "home"),
                ("Workflows", "workflows", "workflows"),
                ("Commands", "commands", "terminal"),
                ("Analytics", "analytics", "analytics"),
            ]),
            ("TOOLS", [
                ("Task List", "tasks", "tasks"),
                ("Dataset", "dataset", "database"),
            ]),
            ("SYSTEM", [
                ("Settings", "settings", "settings"),
            ]),
        ]

        self.sidebar_buttons: dict[str, ctk.CTkButton] = {}
        self.sidebar_icon_names: dict[str, str] = {}

        for section_name, items in sections:
            ctk.CTkLabel(
                self.sidebar,
                text=section_name,
                font=FONTS["section_caps"],
                text_color=COLORS["text_muted"],
                anchor="w",
            ).pack(fill="x", padx=20, pady=(16, 6))

            for label, page_id, icon_name in items:
                self.sidebar_icon_names[page_id] = icon_name
                btn = ctk.CTkButton(
                    self.sidebar,
                    text=f"  {label}",
                    image=get_icon(icon_name, COLORS["text_secondary"], 16),
                    compound="left",
                    anchor="w",
                    font=FONTS["body"],
                    height=38,
                    corner_radius=10,
                    fg_color="transparent",
                    hover_color=COLORS["bg_card_hover"],
                    border_width=0,
                    border_color=COLORS["accent"],
                    text_color=COLORS["text_secondary"],
                    command=lambda p=page_id: self._set_page(p),
                )
                btn.pack(fill="x", padx=12, pady=2)
                self.sidebar_buttons[page_id] = btn

        # Bottom-anchored Quick Tip card
        tip_card = ctk.CTkFrame(
            self.sidebar,
            fg_color=COLORS["bg_tip"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border_tip"],
        )
        tip_card.pack(side="bottom", fill="x", padx=12, pady=14)

        tip_hdr = ctk.CTkFrame(tip_card, fg_color="transparent")
        tip_hdr.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(
            tip_hdr, text="", image=get_icon("bulb", "#FDE047", 14), width=16
        ).pack(side="left", padx=(0, 6))
        ctk.CTkLabel(
            tip_hdr, text="Quick Tip", font=FONTS["small_bold"],
            text_color=COLORS["text_primary"], anchor="w",
        ).pack(side="left")

        ctk.CTkLabel(
            tip_card,
            text='Say "start study session", "pause", or "stop study session".',
            font=FONTS["caption"],
            text_color=COLORS["text_secondary"],
            anchor="w",
            wraplength=168,
            justify="left",
        ).pack(fill="x", padx=12, pady=(0, 12))

        ctk.CTkFrame(self, width=1, fg_color=COLORS["border"], corner_radius=0).pack(fill="y", side="left")

    def _build_main_container(self):
        self.main_frame = ctk.CTkScrollableFrame(
            self,
            fg_color=COLORS["bg_base"],
            scrollbar_button_color=COLORS["border"],
            scrollbar_button_hover_color=COLORS["text_muted"],
        )
        self.main_frame.pack(fill="both", expand=True, side="left")

    def _clear_main_frame(self):
        for widget in self.main_frame.winfo_children():
            widget.destroy()
        self.step_log_visible = False

    def _set_page(self, page_id: str):
        self.current_page = page_id
        for pid, btn in self.sidebar_buttons.items():
            icon_name = self.sidebar_icon_names[pid]
            if pid == page_id:
                btn.configure(
                    fg_color=COLORS["bg_nav_active"],
                    border_width=1,
                    border_color=COLORS["accent"],
                    text_color=COLORS["text_primary"],
                    font=FONTS["body_bold"],
                    image=get_icon(icon_name, "#FFFFFF", 16),
                )
            else:
                btn.configure(
                    fg_color="transparent",
                    border_width=0,
                    text_color=COLORS["text_secondary"],
                    font=FONTS["body"],
                    image=get_icon(icon_name, COLORS["text_secondary"], 16),
                )

        self._clear_main_frame()
        builders = {
            "dashboard": self._render_dashboard,
            "workflows": self._render_workflows_page,
            "commands":  self._render_commands_page,
            "analytics": self._render_analytics_page,
            "tasks":     self._render_tasks_page,
            "dataset":   self._render_dataset_page,
            "settings":  self._render_settings_page,
        }
        builders.get(page_id, self._render_dashboard)()
        page_names = {
            "dashboard": "Dashboard", "workflows": "Workflows", "commands": "Commands",
            "analytics": "Analytics", "tasks": "Task List", "dataset": "Dataset", "settings": "Settings",
        }
        self._set_status(f"Viewing {page_names.get(page_id, page_id.title())}")

    # ══════════════════════════════════════════════════════════
    # PAGE: DASHBOARD
    # ══════════════════════════════════════════════════════════
    def _render_dashboard(self):
        pad_x = 18

        # ── 1. Voice & Command Center Hero Card ──
        hero = self._card(self.main_frame, corner_radius=14)
        hero.pack(fill="x", padx=pad_x, pady=(8, 6))

        ctk.CTkLabel(
            hero, text="Voice & Command Center", font=FONTS["section_title"],
            text_color=COLORS["text_primary"], anchor="w",
        ).pack(fill="x", padx=20, pady=(8, 1))
        ctk.CTkLabel(
            hero,
            text="Speak naturally or type any Student, Web, Desktop, or Workflow command.",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            anchor="w",
        ).pack(fill="x", padx=20, pady=(0, 2))

        # Centered glowing microphone button
        mic_state = "listening" if self.listening else "idle"
        self.mic_button = ctk.CTkButton(
            hero,
            text="",
            image=get_mic_image(mic_state, 68),
            width=72,
            height=72,
            fg_color="transparent",
            hover_color=COLORS["bg_card"],
            border_width=0,
            corner_radius=36,
            command=self._toggle_listen,
        )
        self.mic_button.pack(pady=(0, 1))
        self.mic_button.bind("<Enter>", lambda _e: self._set_mic_visual("listening" if self.listening else "hover"))
        self.mic_button.bind("<Leave>", lambda _e: self._set_mic_visual("listening" if self.listening else "idle"))

        self.mic_label = ctk.CTkLabel(
            hero,
            text="Listening... click to stop" if self.listening else "Click microphone to speak",
            font=FONTS["small"],
            text_color=COLORS["accent_cyan"] if self.listening else COLORS["text_secondary"],
        )
        self.mic_label.pack(pady=(0, 4))

        # Read-only transcript field with muted waveform icon
        self.transcript_frame = ctk.CTkFrame(
            hero, fg_color=COLORS["bg_field"], corner_radius=10,
            border_width=1, border_color=COLORS["border"], height=32,
        )
        self.transcript_frame.pack(fill="x", padx=20, pady=(0, 5))
        self.transcript_frame.pack_propagate(False)

        self.transcript_label = ctk.CTkLabel(
            self.transcript_frame, text="Waiting for voice or text command...",
            font=FONTS["body"], text_color=COLORS["text_secondary"], anchor="w",
        )
        self.transcript_label.pack(side="left", fill="x", expand=True, padx=(14, 6))
        ctk.CTkLabel(
            self.transcript_frame, text="", image=get_icon("waveform", COLORS["text_muted"], 16)
        ).pack(side="right", padx=12)

        # Read-only assistant response field with muted sparkle icon
        resp_frame = ctk.CTkFrame(
            hero, fg_color=COLORS["bg_field"], corner_radius=10,
            border_width=1, border_color=COLORS["border"], height=32,
        )
        resp_frame.pack(fill="x", padx=20, pady=(0, 5))
        resp_frame.pack_propagate(False)

        self.response_label = ctk.CTkLabel(
            resp_frame,
            text=self.last_response_text or "Assistant response will appear here.",
            font=FONTS["body"],
            text_color=COLORS["text_secondary"],
            anchor="w",
            wraplength=680,
            justify="left",
        )
        self.response_label.pack(side="left", fill="x", expand=True, padx=(14, 6))
        ctk.CTkLabel(
            resp_frame, text="", image=get_icon("sparkle", "#A78BFA", 16)
        ).pack(side="right", padx=12)

        # Command input row + Run button
        input_row = ctk.CTkFrame(hero, fg_color="transparent")
        input_row.pack(fill="x", padx=20, pady=(0, 10))
        input_row.grid_columnconfigure(0, weight=1)

        self.text_input = ctk.CTkEntry(
            input_row,
            placeholder_text='Type a command — e.g., "start study session" or "open github"',
            font=FONTS["body"],
            height=36,
            corner_radius=10,
            fg_color=COLORS["bg_field"],
            border_color=COLORS["border"],
            border_width=1,
            text_color=COLORS["text_primary"],
            placeholder_text_color=COLORS["text_muted"],
        )
        self.text_input.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.text_input.bind("<Return>", lambda _e: self._send_text_command())
        self.text_input.bind("<FocusIn>", lambda _e: self.text_input.configure(border_color=COLORS["accent"]))
        self.text_input.bind("<FocusOut>", lambda _e: self.text_input.configure(border_color=COLORS["border"]))

        ctk.CTkButton(
            input_row,
            text="▸ Run",
            width=108,
            height=36,
            corner_radius=10,
            font=FONTS["body_bold"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            text_color="#FFFFFF",
            command=self._send_text_command,
        ).grid(row=0, column=1)

        # ── 2. OVERVIEW KPI Section (4 equal-width cards) ──
        ctk.CTkLabel(
            self.main_frame, text="OVERVIEW", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"], anchor="w",
        ).pack(fill="x", padx=pad_x, pady=(2, 4))

        kpi_grid = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        kpi_grid.pack(fill="x", padx=pad_x, pady=(0, 6))

        try:
            today_stats = db_mod.get_today_stats()
            task_count = len(db_mod.get_tasks(include_completed=False))
        except Exception:
            today_stats = {"sessions_today": 0, "focused_seconds_today": 0, "commands_today": 0}
            task_count = 0

        sec = today_stats["focused_seconds_today"]
        focused_str = f"{sec / 3600:.1f}h" if sec >= 3600 else f"{sec // 60}m"

        kpi_specs = [
            ("Sessions Today", str(today_stats["sessions_today"]), "layers", "#818CF8", COLORS["icon_indigo_bg"]),
            ("Focused Time", focused_str, "timer", COLORS["accent_cyan"], COLORS["icon_cyan_bg"]),
            ("Commands Today", str(today_stats["commands_today"]), "chat", "#60A5FA", COLORS["icon_blue_bg"]),
            ("Pending Tasks", str(task_count), "check_fill", "#2DD4BF", COLORS["icon_teal_bg"]),
        ]
        self.dash_kpi_labels = {}
        for i, (label, val, icon_name, ic_color, ic_bg) in enumerate(kpi_specs):
            kc = self._card(kpi_grid, corner_radius=12)
            kc.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 6 if i < 3 else 0))
            kpi_grid.grid_columnconfigure(i, weight=1, uniform="kpi")

            top_r = ctk.CTkFrame(kc, fg_color="transparent")
            top_r.pack(fill="x", padx=12, pady=(7, 1))
            badge = ctk.CTkFrame(top_r, width=26, height=26, fg_color=ic_bg, corner_radius=7)
            badge.pack(side="left")
            badge.pack_propagate(False)
            ctk.CTkLabel(badge, text="", image=get_icon(icon_name, ic_color, 14)).pack(expand=True)

            val_lbl = ctk.CTkLabel(
                top_r, text=val, font=FONTS["kpi_value"], text_color=COLORS["text_primary"]
            )
            val_lbl.pack(side="right")
            self.dash_kpi_labels[label] = val_lbl

            ctk.CTkLabel(
                kc, text=label, font=FONTS["small"], text_color=COLORS["text_secondary"], anchor="w"
            ).pack(fill="x", padx=12, pady=(0, 7))

        # ── 3. QUICK WORKFLOWS Section (4 clickable cards, fully visible) ──
        ctk.CTkLabel(
            self.main_frame, text="QUICK WORKFLOWS", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"], anchor="w",
        ).pack(fill="x", padx=pad_x, pady=(2, 4))

        self.wf_grid = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.wf_grid.pack(fill="x", padx=pad_x, pady=(0, 10))

        workflows = [
            ("Study Session", "start study session", "study", "book", COLORS["wf_study"], COLORS["icon_indigo_bg"]),
            ("Coding Session", "start coding session", "code", "terminal", COLORS["wf_coding"], COLORS["icon_violet_bg"]),
            ("Assignment", "prepare assignment", "assign", "document", COLORS["wf_assignment"], COLORS["icon_amber_bg"]),
            ("Break", "take a break", "break", "coffee", COLORS["wf_break"], COLORS["icon_emerald_bg"]),
        ]

        self.wf_cards = {}
        self.wf_status_labels = {}

        for i, (name, cmd, key, icon_name, strip_color, ic_bg) in enumerate(workflows):
            card = self._card(self.wf_grid, corner_radius=12)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 6 if i < 3 else 0))
            self.wf_grid.grid_columnconfigure(i, weight=1, uniform="wf")

            # 3px colored top accent bar
            ctk.CTkFrame(card, height=3, fg_color=strip_color, corner_radius=2).pack(fill="x", padx=10, pady=(6, 4))

            ic_box = ctk.CTkFrame(card, width=28, height=28, fg_color=ic_bg, corner_radius=7)
            ic_box.pack(anchor="w", padx=12, pady=(0, 4))
            ic_box.pack_propagate(False)
            ctk.CTkLabel(ic_box, text="", image=get_icon(icon_name, strip_color, 15)).pack(expand=True)

            ctk.CTkLabel(
                card, text=name, font=FONTS["card_title"], text_color=COLORS["text_primary"], anchor="w"
            ).pack(fill="x", padx=12)
            ctk.CTkLabel(
                card, text=cmd, font=FONTS["caption"], text_color=COLORS["text_secondary"], anchor="w"
            ).pack(fill="x", padx=12, pady=(0, 1))

            status_text, status_color = self.last_workflow_status.get(key, ("● Idle", COLORS["text_muted"]))
            status_lbl = ctk.CTkLabel(
                card, text=status_text, font=FONTS["caption"], text_color=status_color, anchor="w"
            )
            status_lbl.pack(fill="x", padx=12, pady=(0, 6))
            self.wf_status_labels[key] = status_lbl

            def _bind_hover_click(widget, parent_card=card, k=key):
                widget.bind("<Button-1>", lambda _e, wk=k: self._trigger_workflow_by_key(wk))
                widget.bind("<Enter>", lambda _e, pc=parent_card: pc.configure(fg_color=COLORS["bg_card_hover"]))
                widget.bind("<Leave>", lambda _e, pc=parent_card: pc.configure(fg_color=COLORS["bg_card"]))
                try:
                    widget.configure(cursor="hand2")
                except Exception:
                    pass
                for ch in widget.winfo_children():
                    _bind_hover_click(ch, parent_card, k)

            _bind_hover_click(card)
            self.wf_cards[key] = card

        # ── 4. Study Session Control Bar (below fold on compact screens) ──
        ctrl_card = self._card(self.main_frame, corner_radius=12)
        ctrl_card.pack(fill="x", padx=pad_x, pady=(0, 10))
        ctrl_inner = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        ctrl_inner.pack(fill="x", padx=16, pady=10)

        ctk.CTkLabel(
            ctrl_inner, text="STUDY SESSION CONTROLS", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"],
        ).pack(side="left")

        ctk.CTkButton(
            ctrl_inner, text=" Stop Study", image=get_icon("stop", COLORS["error"], 12),
            compound="left", width=116, height=30, corner_radius=8, font=FONTS["small_bold"],
            fg_color=COLORS["error_bg"], hover_color="#3D1E25",
            text_color=COLORS["error"], border_width=1, border_color=COLORS["error_border"],
            command=lambda: self._process_command("stop study session", input_type="button"),
        ).pack(side="right", padx=(6, 0))

        ctk.CTkButton(
            ctrl_inner, text=" Resume", image=get_icon("play", COLORS["success"], 12),
            compound="left", width=102, height=30, corner_radius=8, font=FONTS["small_bold"],
            fg_color=COLORS["success_bg"], hover_color="#14382E",
            text_color=COLORS["success"], border_width=1, border_color=COLORS["success_border"],
            command=lambda: self._process_command("resume study session", input_type="button"),
        ).pack(side="right", padx=(6, 0))

        ctk.CTkButton(
            ctrl_inner, text=" Pause", image=get_icon("pause", COLORS["warning"], 12),
            compound="left", width=96, height=30, corner_radius=8, font=FONTS["small_bold"],
            fg_color=COLORS["warning_bg"], hover_color="#3A2D16",
            text_color=COLORS["warning"], border_width=1, border_color=COLORS["warning_border"],
            command=lambda: self._process_command("pause study session", input_type="button"),
        ).pack(side="right", padx=(6, 0))

        # ── Step Execution Log Card ──
        self.step_log_frame = self._card(self.main_frame, corner_radius=12)
        self.step_log_title = ctk.CTkLabel(
            self.step_log_frame, text="EXECUTION LOG", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"], anchor="w",
        )
        self.step_log_title.pack(fill="x", padx=16, pady=(12, 6))
        self.step_log_container = ctk.CTkFrame(self.step_log_frame, fg_color="transparent")
        self.step_log_container.pack(fill="x", padx=16, pady=(0, 12))

        if self.last_step_results:
            self._show_step_log(self.last_step_intent, self.last_step_results)

        # ── Recent Commands Card ──
        ctk.CTkLabel(
            self.main_frame, text="RECENT COMMANDS", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"], anchor="w",
        ).pack(fill="x", padx=pad_x, pady=(4, 6))

        history_card = self._card(self.main_frame, corner_radius=12)
        history_card.pack(fill="x", padx=pad_x, pady=(0, 18))
        self.history_container = ctk.CTkFrame(history_card, fg_color="transparent")
        self.history_container.pack(fill="x", padx=14, pady=12)
        self._refresh_recent_commands()

    def _set_mic_visual(self, state: str):
        if hasattr(self, "mic_button") and self.mic_button.winfo_exists():
            self.mic_button.configure(image=get_mic_image(state, 76))

    # ══════════════════════════════════════════════════════════
    # SECONDARY PAGES (Consistent Dark-Mode Theme)
    # ══════════════════════════════════════════════════════════
    def _page_header(self, title: str, subtitle: str):
        hdr = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(18, 12))
        ctk.CTkLabel(hdr, text=title, font=FONTS["page_title"], text_color=COLORS["text_primary"], anchor="w").pack(fill="x")
        ctk.CTkLabel(hdr, text=subtitle, font=FONTS["small"], text_color=COLORS["text_secondary"], anchor="w").pack(fill="x")

    def _empty_card(self, text: str):
        card = self._card(self.main_frame, corner_radius=12)
        card.pack(fill="x", padx=20, pady=6)
        ctk.CTkLabel(card, text=text, font=FONTS["body"], text_color=COLORS["text_muted"]).pack(pady=18)

    def _render_workflows_page(self):
        self._page_header("Workflows & Commands", "5 composite macro workflows + 30 Student, Web, and Desktop commands")
        registry = getattr(self.orchestrator, "registry", {}) if self.orchestrator else {}
        if registry:
            ctk.CTkLabel(
                self.main_frame, text="MACRO WORKFLOWS (JSON)", font=FONTS["section_caps"],
                text_color=COLORS["text_muted"], anchor="w",
            ).pack(fill="x", padx=20, pady=(4, 6))

            macro_grid = ctk.CTkFrame(self.main_frame, fg_color="transparent")
            macro_grid.pack(fill="x", padx=20, pady=(0, 10))
            for idx, (intent, wf) in enumerate(sorted(registry.items())):
                r, c = divmod(idx, 2)
                card = self._card(macro_grid, corner_radius=12)
                card.grid(row=r, column=c, sticky="nsew", padx=(0 if c == 0 else 6, 6 if c == 0 else 0), pady=5)
                macro_grid.grid_columnconfigure(c, weight=1, uniform="mwf")

                hdr = ctk.CTkFrame(card, fg_color="transparent")
                hdr.pack(fill="x", padx=14, pady=(12, 4))
                ctk.CTkLabel(hdr, text=intent, font=FONTS["mono_bold"], text_color=COLORS["ai_text"], anchor="w").pack(side="left")
                ctk.CTkButton(
                    hdr, text="▸ Run", width=68, height=28, corner_radius=8, font=FONTS["small_bold"],
                    fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"], text_color="#FFFFFF",
                    command=lambda i=intent: self._dispatch_intent_directly(i),
                ).pack(side="right")
                ctk.CTkLabel(
                    card, text=wf.get("description", ""), font=FONTS["small"],
                    text_color=COLORS["text_secondary"], anchor="w",
                ).pack(fill="x", padx=14, pady=(0, 12))

        categories = [
            ("STUDENT WORKFLOW (10 COMMANDS)", [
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
            ], COLORS["success"], COLORS["success_bg"], COLORS["success_border"]),
            ("WEB WORKFLOW (10 COMMANDS)", [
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
            ], COLORS["accent_cyan"], COLORS["icon_cyan_bg"], "#1E4566"),
            ("DESKTOP WORKFLOW (10 COMMANDS)", [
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
            ], COLORS["warning"], COLORS["warning_bg"], COLORS["warning_border"]),
        ]
        for title, items, fg, bg, bdr in categories:
            ctk.CTkLabel(
                self.main_frame, text=title, font=FONTS["section_caps"],
                text_color=fg, anchor="w",
            ).pack(fill="x", padx=20, pady=(12, 4))
            grid = ctk.CTkFrame(self.main_frame, fg_color="transparent")
            grid.pack(fill="x", padx=20, pady=(0, 6))
            for idx, (intent, example) in enumerate(items):
                r, c = divmod(idx, 2)
                card = self._card(grid, corner_radius=10)
                card.grid(row=r, column=c, sticky="nsew", padx=(0 if c == 0 else 6, 6 if c == 0 else 0), pady=4)
                grid.grid_columnconfigure(c, weight=1, uniform=f"cat_{title[:3]}")

                row = ctk.CTkFrame(card, fg_color="transparent")
                row.pack(fill="x", padx=12, pady=8)
                left = ctk.CTkFrame(row, fg_color="transparent")
                left.pack(side="left", fill="x", expand=True)
                ctk.CTkLabel(left, text=intent, font=FONTS["mono_bold"], text_color=COLORS["text_primary"], anchor="w").pack(fill="x")
                ctk.CTkLabel(left, text=f'"{example}"', font=FONTS["caption"], text_color=COLORS["text_muted"], anchor="w").pack(fill="x")
                ctk.CTkButton(
                    row, text="Try", width=50, height=26, corner_radius=7, font=FONTS["caption"],
                    fg_color=bg, hover_color=COLORS["bg_card_hover"], text_color=fg,
                    border_width=1, border_color=bdr,
                    command=lambda ex=example: self._run_example_from_page(ex),
                ).pack(side="right", padx=(6, 0))

    def _run_example_from_page(self, example_cmd: str):
        self._set_page("dashboard")
        if hasattr(self, "transcript_label") and self.transcript_label.winfo_exists():
            self.transcript_label.configure(text=f'"{example_cmd}"', text_color=COLORS["text_primary"])
        self._process_command(example_cmd, input_type="card")

    def _render_commands_page(self):
        self._page_header("Command History", "All logged voice and text commands stored in SQLite")
        search_card = self._card(self.main_frame, corner_radius=12)
        search_card.pack(fill="x", padx=20, pady=(0, 10))
        sr = ctk.CTkFrame(search_card, fg_color="transparent")
        sr.pack(fill="x", padx=14, pady=10)

        search_entry = ctk.CTkEntry(
            sr, placeholder_text="Filter by text or intent...", height=38, corner_radius=9,
            fg_color=COLORS["bg_field"], border_color=COLORS["border"],
            text_color=COLORS["text_primary"], placeholder_text_color=COLORS["text_muted"],
        )
        search_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

        container = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        container.pack(fill="x", padx=20, pady=(0, 18))

        def populate(q=""):
            for w in container.winfo_children():
                w.destroy()
            try:
                rows = db_mod.get_recent_commands(limit=100)
            except Exception:
                rows = []
            qt = q.strip().lower()
            if qt:
                rows = [r for r in rows if qt in r["raw_text"].lower() or qt in r["predicted_intent"].lower()]
            if not rows:
                self._empty_card("No matching commands found.")
                return
            for r in rows:
                card = self._card(container, corner_radius=10)
                card.pack(fill="x", pady=4)
                inner = ctk.CTkFrame(card, fg_color="transparent")
                inner.pack(fill="x", padx=14, pady=9)
                conf = int(round((r["confidence_score"] or 0.0) * 100))
                ts = (r["timestamp"] or "")[:19].replace("T", " ")

                left = ctk.CTkFrame(inner, fg_color="transparent")
                left.pack(side="left", fill="x", expand=True)
                ctk.CTkLabel(left, text=f'"{r["raw_text"]}"', font=FONTS["mono"], text_color=COLORS["text_primary"], anchor="w").pack(fill="x")
                ctk.CTkLabel(left, text=ts, font=FONTS["caption"], text_color=COLORS["text_muted"], anchor="w").pack(fill="x")

                is_hi = conf >= 75
                ctk.CTkLabel(
                    inner, text=f"{conf}%", font=FONTS["pill"],
                    text_color=COLORS["success"] if is_hi else COLORS["warning"],
                    fg_color=COLORS["success_bg"] if is_hi else COLORS["warning_bg"],
                    corner_radius=8, padx=9, pady=3,
                ).pack(side="right", padx=(6, 0))
                ctk.CTkLabel(
                    inner, text=r["predicted_intent"], font=FONTS["mono_bold"],
                    text_color=COLORS["ai_text"], fg_color=COLORS["ai_bg"],
                    corner_radius=8, padx=9, pady=3,
                ).pack(side="right")

        search_entry.bind("<KeyRelease>", lambda _e: populate(search_entry.get()))
        ctk.CTkButton(
            sr, text="Refresh", width=88, height=38, corner_radius=9, font=FONTS["body_bold"],
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"], text_color="#FFFFFF",
            command=lambda: populate(search_entry.get()),
        ).pack(side="right")
        populate()

    def _render_analytics_page(self):
        self._page_header("Analytics Dashboard", "Session history, focus time, and model evaluation metrics")
        try:
            summary = db_mod.get_session_summary()
            stats = db_mod.get_today_stats()
            recent_cmds = db_mod.get_recent_commands(limit=500)
        except Exception:
            summary, stats, recent_cmds = [], {}, []

        kpi_row = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        kpi_row.pack(fill="x", padx=20, pady=(0, 12))
        total_sessions = sum(s["count"] for s in summary)
        total_sec = sum(s["total_seconds"] for s in summary)
        focus_str = f"{total_sec / 3600:.1f} h" if total_sec >= 3600 else f"{total_sec / 60:.1f} min"
        avg_conf_str = f"{stats['avg_confidence_today'] * 100:.0f}%" if stats.get("avg_confidence_today") is not None else "—"

        for i, (lbl, val, ic, col, bg) in enumerate([
            ("Total Sessions", str(total_sessions), "layers", "#818CF8", COLORS["icon_indigo_bg"]),
            ("Total Focus Time", focus_str, "timer", COLORS["accent_cyan"], COLORS["icon_cyan_bg"]),
            ("Logged Commands", str(len(recent_cmds)), "chat", "#60A5FA", COLORS["icon_blue_bg"]),
            ("Today Avg Conf", avg_conf_str, "sparkle", COLORS["success"], COLORS["icon_emerald_bg"]),
        ]):
            c = self._card(kpi_row, corner_radius=12)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 6 if i < 3 else 0))
            kpi_row.grid_columnconfigure(i, weight=1, uniform="akpi")
            b = ctk.CTkFrame(c, width=32, height=32, fg_color=bg, corner_radius=8)
            b.pack(anchor="w", padx=14, pady=(12, 6))
            b.pack_propagate(False)
            ctk.CTkLabel(b, text="", image=get_icon(ic, col, 16)).pack(expand=True)
            ctk.CTkLabel(c, text=val, font=FONTS["kpi_value"], text_color=COLORS["text_primary"], anchor="w").pack(fill="x", padx=14)
            ctk.CTkLabel(c, text=lbl, font=FONTS["small"], text_color=COLORS["text_secondary"], anchor="w").pack(fill="x", padx=14, pady=(0, 12))

        wf_card = self._card(self.main_frame, corner_radius=12)
        wf_card.pack(fill="x", padx=20, pady=(0, 12))
        ctk.CTkLabel(
            wf_card, text="SESSIONS BY WORKFLOW TYPE", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"], anchor="w",
        ).pack(fill="x", padx=16, pady=(14, 8))
        if not summary:
            ctk.CTkLabel(wf_card, text="No session data yet.", font=FONTS["body"], text_color=COLORS["text_muted"]).pack(pady=12)
        else:
            max_cnt = max(s["count"] for s in summary) or 1
            for s in summary:
                row = ctk.CTkFrame(wf_card, fg_color=COLORS["bg_row"], corner_radius=8, border_width=1, border_color=COLORS["border_row"])
                row.pack(fill="x", padx=16, pady=3)
                ctk.CTkLabel(row, text=s["workflow_type"], width=185, anchor="w", font=FONTS["mono_bold"], text_color=COLORS["text_primary"]).pack(side="left", padx=10, pady=8)
                bar = ctk.CTkProgressBar(row, height=6, fg_color=COLORS["border"], progress_color=COLORS["accent"])
                bar.pack(side="left", fill="x", expand=True, padx=8)
                bar.set(s["count"] / max_cnt)
                ctk.CTkLabel(row, text=f"{s['count']} runs", width=70, anchor="e", font=FONTS["small"], text_color=COLORS["text_secondary"]).pack(side="right", padx=10)
        ctk.CTkFrame(wf_card, height=10, fg_color="transparent").pack()

        comp_path = os.path.join(PROJECT_ROOT, "training", "results", "model_comparison.json")
        if os.path.exists(comp_path):
            with open(comp_path, "r", encoding="utf-8") as f:
                comp = json.load(f)
            ctk.CTkLabel(
                self.main_frame, text="MODEL BENCHMARK (HELD-OUT TEST SET)",
                font=FONTS["section_caps"], text_color=COLORS["text_muted"], anchor="w",
            ).pack(fill="x", padx=20, pady=(4, 6))
            mg = ctk.CTkFrame(self.main_frame, fg_color="transparent")
            mg.pack(fill="x", padx=20, pady=(0, 18))
            col = 0
            for key, title, accent in [
                ("bert", f"BERT ({comp.get('bert', {}).get('model_name', 'bert-base-uncased')})", COLORS["accent"]),
                ("semantic_minilm", "Semantic (MiniLM + LogReg)", COLORS["success"]),
                ("rf_tfidf", "Random Forest (TF-IDF)", COLORS["wf_coding"]),
            ]:
                if key not in comp:
                    continue
                d = comp[key]
                total_n = comp.get("dataset", {}).get("test_samples", 205)
                mc = self._card(mg, corner_radius=12)
                mc.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 6 if col < 2 else 0))
                mg.grid_columnconfigure(col, weight=1, uniform="mcard")
                ctk.CTkFrame(mc, height=3, fg_color=accent, corner_radius=2).pack(fill="x", padx=12, pady=(12, 8))
                ctk.CTkLabel(mc, text=title, font=FONTS["card_title"], text_color=COLORS["text_primary"], anchor="w").pack(fill="x", padx=12)
                ctk.CTkLabel(mc, text=f"{d['accuracy_mean'] * 100:.2f}%", font=("Segoe UI", 22, "bold"), text_color=accent, anchor="w").pack(fill="x", padx=12, pady=(4, 2))
                ctk.CTkLabel(mc, text=f"Macro F1: {d['f1_macro_mean'] * 100:.2f}%  ·  Errors: {d['errors']}/{total_n}", font=FONTS["small"], text_color=COLORS["text_secondary"], anchor="w").pack(fill="x", padx=12, pady=(0, 12))
                col += 1

    def _render_tasks_page(self):
        self._page_header("Task List", "Manage your persistent SQLite academic tasks")
        add_card = self._card(self.main_frame, corner_radius=12)
        add_card.pack(fill="x", padx=20, pady=(0, 10))
        ai = ctk.CTkFrame(add_card, fg_color="transparent")
        ai.pack(fill="x", padx=14, pady=10)
        entry = ctk.CTkEntry(
            ai, placeholder_text="Add a new academic task...", height=38, corner_radius=9,
            fg_color=COLORS["bg_field"], border_color=COLORS["border"],
            text_color=COLORS["text_primary"], placeholder_text_color=COLORS["text_muted"],
        )
        entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

        container = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        container.pack(fill="x", padx=20, pady=(0, 18))

        def reload_tasks():
            for w in container.winfo_children():
                w.destroy()
            try:
                tasks = db_mod.get_tasks(include_completed=True)
            except Exception:
                tasks = []
            if not tasks:
                self._empty_card("No tasks yet. Add one above.")
                return
            for t in tasks:
                rc = self._card(container, corner_radius=10)
                rc.pack(fill="x", pady=4)
                var = tk.BooleanVar(value=bool(t["completed"]))

                def _on_toggle(tid=t["task_id"], v=var):
                    db_mod.toggle_task(tid, v.get())
                    self._refresh_task_sidebar()
                    reload_tasks()

                def _on_del(tid=t["task_id"]):
                    db_mod.delete_task(tid)
                    self._refresh_task_sidebar()
                    reload_tasks()

                ctk.CTkCheckBox(
                    rc, text=t["description"], variable=var, command=_on_toggle, font=FONTS["body"],
                    fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
                    border_color=COLORS["border_row"], checkmark_color="#FFFFFF",
                    text_color=COLORS["text_muted"] if t["completed"] else COLORS["text_primary"],
                ).pack(side="left", padx=14, pady=10)
                ctk.CTkButton(
                    rc, text="Delete", width=68, height=28, corner_radius=8, font=FONTS["small_bold"],
                    fg_color=COLORS["error_bg"], hover_color="#3D1E25", text_color=COLORS["error"],
                    border_width=1, border_color=COLORS["error_border"], command=_on_del,
                ).pack(side="right", padx=12)

        def _add():
            txt = entry.get().strip()
            if not txt:
                return
            db_mod.add_task(txt)
            entry.delete(0, "end")
            self._refresh_task_sidebar()
            reload_tasks()

        entry.bind("<Return>", lambda _e: _add())
        ctk.CTkButton(
            ai, text="+ Add Task", width=106, height=38, corner_radius=9, font=FONTS["body_bold"],
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"], text_color="#FFFFFF", command=_add,
        ).pack(side="right")
        reload_tasks()

    def _render_dataset_page(self):
        self._page_header("Training Dataset", "Overview of data/iawos_commands_v2.csv (36 intents)")
        csv_path = os.path.join(PROJECT_ROOT, "data", "iawos_commands_v2.csv")
        if not os.path.exists(csv_path):
            csv_path = os.path.join(PROJECT_ROOT, "data", "raw_commands.csv")
        if not os.path.exists(csv_path):
            self._empty_card("Training dataset CSV not found.")
            return
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        label_col = "intent" if rows and "intent" in rows[0] else "label"
        counts = Counter(r[label_col] for r in rows)

        kpi_row = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        kpi_row.pack(fill="x", padx=20, pady=(0, 10))
        for i, (lbl, val, acc) in enumerate([
            ("Total Samples", str(len(rows)), COLORS["accent"]),
            ("Intent Classes", str(len(counts)), COLORS["wf_coding"]),
            ("Avg per Intent", f"{len(rows) / max(len(counts), 1):.1f}", COLORS["success"]),
        ]):
            c = self._card(kpi_row, corner_radius=12)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 6 if i < 2 else 0))
            kpi_row.grid_columnconfigure(i, weight=1, uniform="dkpi")
            ctk.CTkLabel(c, text=val, font=FONTS["kpi_value"], text_color=acc, anchor="w").pack(fill="x", padx=14, pady=(12, 0))
            ctk.CTkLabel(c, text=lbl, font=FONTS["small"], text_color=COLORS["text_secondary"], anchor="w").pack(fill="x", padx=14, pady=(0, 12))

        card = self._card(self.main_frame, corner_radius=12)
        card.pack(fill="x", padx=20, pady=(0, 18))
        ctk.CTkLabel(card, text="INTENT DISTRIBUTION", font=FONTS["section_caps"], text_color=COLORS["text_muted"], anchor="w").pack(fill="x", padx=16, pady=(14, 8))
        max_c = max(counts.values()) if counts else 1
        for label, cnt in sorted(counts.items()):
            r = ctk.CTkFrame(card, fg_color=COLORS["bg_row"], corner_radius=8)
            r.pack(fill="x", padx=16, pady=2)
            ctk.CTkLabel(r, text=label, width=190, anchor="w", font=FONTS["mono_bold"], text_color=COLORS["text_primary"]).pack(side="left", padx=10, pady=6)
            bar = ctk.CTkProgressBar(r, height=6, fg_color=COLORS["border"], progress_color=COLORS["wf_coding"])
            bar.pack(side="left", fill="x", expand=True, padx=8)
            bar.set(cnt / max_c)
            ctk.CTkLabel(r, text=str(cnt), width=36, anchor="e", font=FONTS["small_bold"], text_color=COLORS["text_secondary"]).pack(side="right", padx=10)
        ctk.CTkFrame(card, height=10, fg_color="transparent").pack()

    def _render_settings_page(self):
        self._page_header("Settings", "Edit config.json paths, URLs, and Whisper model settings")
        groups = [
            ("SPEECH RECOGNITION", ["whisper_model", "whisper_compute_type", "whisper_record_duration"]),
            ("APPLICATION PATHS", ["vscode_path", "notion_path", "winword_path", "chrome_path"]),
            ("FOLDERS", ["project_folder", "study_folder", "assignment_folder", "downloads_folder"]),
            ("WEB URLS", ["lms_url", "docs_url", "scholar_url", "youtube_url", "gmail_url", "chatgpt_url", "google_url"]),
        ]
        entries = {}
        for g_title, keys in groups:
            card = self._card(self.main_frame, corner_radius=12)
            card.pack(fill="x", padx=20, pady=(0, 10))
            ctk.CTkLabel(card, text=g_title, font=FONTS["section_caps"], text_color=COLORS["ai_text"], anchor="w").pack(fill="x", padx=16, pady=(12, 6))
            for key in keys:
                row = ctk.CTkFrame(card, fg_color="transparent")
                row.pack(fill="x", padx=16, pady=4)
                ctk.CTkLabel(row, text=key, width=185, anchor="w", font=FONTS["mono_sm"], text_color=COLORS["text_secondary"]).pack(side="left")
                ent = ctk.CTkEntry(
                    row, height=34, corner_radius=8,
                    fg_color=COLORS["bg_field"], border_color=COLORS["border"],
                    text_color=COLORS["text_primary"],
                )
                ent.insert(0, str(self.config_data.get(key, "")))
                ent.pack(side="left", fill="x", expand=True)
                entries[key] = ent
            ctk.CTkFrame(card, height=8, fg_color="transparent").pack()

        save_card = self._card(self.main_frame, corner_radius=12)
        save_card.pack(fill="x", padx=20, pady=(0, 18))
        sr = ctk.CTkFrame(save_card, fg_color="transparent")
        sr.pack(fill="x", padx=16, pady=12)
        msg_lbl = ctk.CTkLabel(sr, text="Changes are saved to config.json.", font=FONTS["small"], text_color=COLORS["text_muted"])
        msg_lbl.pack(side="left")

        def _save():
            for k, ent in entries.items():
                self.config_data[k] = ent.get().strip()
            try:
                with open(self.config_path, "w", encoding="utf-8") as f:
                    json.dump(self.config_data, f, indent=2)
                if self.orchestrator and getattr(self.orchestrator, "engine", None):
                    self.orchestrator.engine.config = self.config_data
                if hasattr(self, "bottom_status_label") and self.bottom_status_label.winfo_exists():
                    self.bottom_status_label.configure(text=self._runtime_status_text())
                msg_lbl.configure(text="Saved to config.json (restart required to switch Whisper model).", text_color=COLORS["success"])
            except Exception as e:
                msg_lbl.configure(text=f"Save failed: {e}", text_color=COLORS["error"])

        ctk.CTkButton(
            sr, text="Save Settings", width=136, height=36, corner_radius=9, font=FONTS["body_bold"],
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"], text_color="#FFFFFF", command=_save,
        ).pack(side="right")

    # ══════════════════════════════════════════════════════════
    # RIGHT SIDEBAR (~260px)
    # ══════════════════════════════════════════════════════════
    def _build_right_panel(self):
        right = ctk.CTkFrame(self, width=260, fg_color=COLORS["bg_shell"], corner_radius=0)
        right.pack(fill="y", side="right")
        right.pack_propagate(False)

        ctk.CTkFrame(self, width=1, fg_color=COLORS["border"], corner_radius=0).pack(fill="y", side="right")

        # 1. LAST INTENT Card
        intent_card = self._card(right, corner_radius=12)
        intent_card.pack(fill="x", padx=14, pady=(14, 10))
        ctk.CTkLabel(
            intent_card, text="LAST INTENT", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"], anchor="w",
        ).pack(fill="x", padx=14, pady=(12, 8))

        self.intent_label = ctk.CTkLabel(
            intent_card, text="● None", font=FONTS["small_bold"],
            text_color=COLORS["text_secondary"], fg_color=COLORS["bg_row"],
            corner_radius=10, height=30,
        )
        self.intent_label.pack(fill="x", padx=14, pady=(0, 8))

        self.conf_bar = ctk.CTkProgressBar(
            intent_card, height=6, fg_color=COLORS["border"], progress_color=COLORS["accent"], corner_radius=3
        )
        self.conf_bar.pack(fill="x", padx=14, pady=(0, 6))
        self.conf_bar.set(0)

        meta_r = ctk.CTkFrame(intent_card, fg_color="transparent")
        meta_r.pack(fill="x", padx=14, pady=(0, 12))
        self.method_label = ctk.CTkLabel(
            meta_r, text="Confidence:", font=FONTS["caption"], text_color=COLORS["text_secondary"], anchor="w"
        )
        self.method_label.pack(side="left")
        self.conf_label = ctk.CTkLabel(
            meta_r, text="0%", font=FONTS["small_bold"], text_color=COLORS["text_primary"], anchor="e"
        )
        self.conf_label.pack(side="right")

        # 2. TODAY'S SNAPSHOT Card (2x2 grid)
        snap_card = self._card(right, corner_radius=12)
        snap_card.pack(fill="x", padx=14, pady=(0, 10))
        ctk.CTkLabel(
            snap_card, text="TODAY'S SNAPSHOT", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"], anchor="w",
        ).pack(fill="x", padx=14, pady=(12, 8))

        sg = ctk.CTkFrame(snap_card, fg_color="transparent")
        sg.pack(fill="x", padx=12, pady=(0, 12))
        self.stat_sessions = self._stat_card(sg, "0", "Sessions", 0, 0)
        self.stat_focused = self._stat_card(sg, "0m", "Focused", 0, 1)
        self.stat_commands = self._stat_card(sg, "0", "Commands", 1, 0)
        self.stat_accuracy, self.stat_accuracy_desc = self._stat_card_with_desc(sg, "—", "Avg Conf", 1, 1)
        sg.grid_columnconfigure(0, weight=1, uniform="snap")
        sg.grid_columnconfigure(1, weight=1, uniform="snap")

        # 3. QUICK TASKS Card (expands to fill remaining height; input pinned at bottom)
        task_card = self._card(right, corner_radius=12)
        task_card.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        ctk.CTkLabel(
            task_card, text="QUICK TASKS", font=FONTS["section_caps"],
            text_color=COLORS["text_muted"], anchor="w",
        ).pack(fill="x", padx=14, pady=(10, 4))

        # Pack bottom input row BEFORE scrollable frame so it is never pushed off-screen
        add_frame = ctk.CTkFrame(task_card, fg_color="transparent")
        add_frame.pack(side="bottom", fill="x", padx=12, pady=(6, 10))
        self.new_task_input = ctk.CTkEntry(
            add_frame, placeholder_text="Add task...", font=FONTS["small"], height=34,
            corner_radius=8, fg_color=COLORS["bg_field"], border_color=COLORS["border"],
            text_color=COLORS["text_primary"], placeholder_text_color=COLORS["text_muted"],
        )
        self.new_task_input.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.new_task_input.bind("<Return>", lambda _e: self._add_new_task())

        ctk.CTkButton(
            add_frame, text="", image=get_icon("plus", "#FFFFFF", 15),
            width=34, height=34, corner_radius=8,
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
            command=self._add_new_task,
        ).pack(side="right")

        self.task_container = ctk.CTkScrollableFrame(
            task_card, fg_color="transparent", scrollbar_button_color=COLORS["border"]
        )
        self.task_container.pack(fill="both", expand=True, padx=8, pady=(0, 2))

    def _stat_card(self, parent, value: str, label: str, row: int, col: int):
        val_lbl, _ = self._stat_card_with_desc(parent, value, label, row, col)
        return val_lbl

    def _stat_card_with_desc(self, parent, value: str, label: str, row: int, col: int):
        card = ctk.CTkFrame(
            parent, fg_color=COLORS["bg_row"], corner_radius=9,
            border_width=1, border_color=COLORS["border_row"], height=56,
        )
        card.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else 4, 4 if col == 0 else 0), pady=(0 if row == 0 else 4, 4 if row == 0 else 0))
        card.pack_propagate(False)
        val_lbl = ctk.CTkLabel(card, text=value, font=FONTS["kpi_value_sm"], text_color=COLORS["text_primary"])
        val_lbl.pack(anchor="w", padx=10, pady=(8, 0))
        desc_lbl = ctk.CTkLabel(card, text=label, font=FONTS["caption"], text_color=COLORS["text_secondary"])
        desc_lbl.pack(anchor="w", padx=10)
        return val_lbl, desc_lbl

    # ══════════════════════════════════════════════════════════
    # DB-BACKED REFRESH HELPERS
    # ══════════════════════════════════════════════════════════
    def _refresh_study_state_badge(self):
        state = getattr(self.orchestrator, "study_state", "IDLE") if self.orchestrator else "IDLE"
        style_map = {
            "IDLE":            ("● STUDY: IDLE", COLORS["warning"], COLORS["warning_bg"], COLORS["warning_border"]),
            "STUDY_ACTIVE":    ("● STUDY: ACTIVE", COLORS["success"], COLORS["success_bg"], COLORS["success_border"]),
            "STUDY_PAUSED":    ("● STUDY: PAUSED", COLORS["accent_cyan"], COLORS["icon_cyan_bg"], "#1E4566"),
            "STUDY_COMPLETED": ("● STUDY: DONE", COLORS["ai_text"], COLORS["ai_bg"], COLORS["ai_border"]),
        }
        txt, fg, bg, bdr = style_map.get(state, style_map["IDLE"])
        if hasattr(self, "study_state_pill") and self.study_state_pill.winfo_exists():
            self.study_state_pill.configure(text=txt, text_color=fg)
            self.study_pill_frame.configure(fg_color=bg, border_color=bdr)

    def _refresh_task_sidebar(self):
        for w in self.task_container.winfo_children():
            w.destroy()
        try:
            tasks = db_mod.get_tasks(include_completed=True)
        except Exception:
            tasks = []

        if hasattr(self, "dash_kpi_labels") and "Pending Tasks" in self.dash_kpi_labels:
            lbl = self.dash_kpi_labels["Pending Tasks"]
            if lbl.winfo_exists():
                lbl.configure(text=str(sum(1 for t in tasks if not t["completed"])))

        if not tasks:
            ctk.CTkLabel(
                self.task_container,
                text="No tasks yet. Add one below.",
                font=FONTS["small"],
                text_color=COLORS["text_muted"],
                anchor="w",
            ).pack(fill="x", padx=8, pady=8)
            return

        for task in tasks[:20]:
            row = ctk.CTkFrame(
                self.task_container, fg_color=COLORS["bg_row"],
                corner_radius=9, border_width=1, border_color=COLORS["border_row"],
            )
            row.pack(fill="x", padx=2, pady=3)
            var = tk.BooleanVar(value=bool(task["completed"]))

            def _toggle(tid=task["task_id"], v=var):
                try:
                    db_mod.toggle_task(tid, v.get())
                except Exception:
                    pass
                self._refresh_task_sidebar()

            cb = ctk.CTkCheckBox(
                row, text=task["description"], variable=var, command=_toggle,
                font=FONTS["small"],
                text_color=COLORS["text_muted"] if task["completed"] else COLORS["text_primary"],
                fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
                border_color=COLORS["text_muted"], checkmark_color="#FFFFFF",
                checkbox_width=18, checkbox_height=18, corner_radius=5,
            )
            cb.pack(fill="x", padx=8, pady=8)

    def _add_new_task(self):
        text = self.new_task_input.get().strip()
        if not text:
            return
        try:
            db_mod.add_task(text)
            self.new_task_input.delete(0, "end")
            self._refresh_task_sidebar()
            if self.current_page == "tasks":
                self._set_page("tasks")
        except Exception as e:
            self._set_status(f"Task save error: {e}")

    def _refresh_recent_commands(self):
        if not hasattr(self, "history_container") or not self.history_container.winfo_exists():
            return
        for w in self.history_container.winfo_children():
            w.destroy()
        try:
            rows = db_mod.get_recent_commands(limit=8)
        except Exception:
            rows = []

        if not rows:
            ctk.CTkLabel(
                self.history_container, text="No commands recorded yet.",
                font=FONTS["small"], text_color=COLORS["text_muted"], anchor="w",
            ).pack(fill="x", pady=4)
            return

        for r in rows:
            item = ctk.CTkFrame(
                self.history_container, fg_color=COLORS["bg_row"],
                corner_radius=9, border_width=1, border_color=COLORS["border_row"],
            )
            item.pack(fill="x", pady=3)
            inner = ctk.CTkFrame(item, fg_color="transparent")
            inner.pack(fill="x", padx=12, pady=8)
            conf = int(round((r["confidence_score"] or 0.0) * 100))
            ts = (r["timestamp"] or "")[11:19]

            left = ctk.CTkFrame(inner, fg_color="transparent")
            left.pack(side="left", fill="x", expand=True)
            ctk.CTkLabel(left, text=f'"{r["raw_text"]}"', font=FONTS["mono"], text_color=COLORS["text_primary"], anchor="w").pack(fill="x")
            ctk.CTkLabel(left, text=ts, font=FONTS["caption"], text_color=COLORS["text_muted"], anchor="w").pack(fill="x")

            is_hi = conf >= 75
            ctk.CTkLabel(
                inner, text=f"{conf}%", font=FONTS["pill"],
                text_color=COLORS["success"] if is_hi else COLORS["warning"],
                fg_color=COLORS["success_bg"] if is_hi else COLORS["warning_bg"],
                corner_radius=8, padx=8, pady=2,
            ).pack(side="right", padx=(6, 0))
            ctk.CTkLabel(
                inner, text=r["predicted_intent"], font=FONTS["mono_bold"],
                text_color=COLORS["ai_text"], fg_color=COLORS["ai_bg"],
                corner_radius=8, padx=8, pady=2,
            ).pack(side="right")

    def _refresh_stats(self):
        try:
            stats = db_mod.get_today_stats()
            self.stat_sessions.configure(text=str(stats["sessions_today"]))
            self.stat_commands.configure(text=str(stats["commands_today"]))

            sec = stats["focused_seconds_today"]
            focused_str = f"{sec / 3600:.1f}h" if sec >= 3600 else f"{sec // 60}m"
            self.stat_focused.configure(text=focused_str)

            if hasattr(self, "dash_kpi_labels"):
                for k, v in [
                    ("Sessions Today", str(stats["sessions_today"])),
                    ("Focused Time", focused_str),
                    ("Commands Today", str(stats["commands_today"])),
                ]:
                    lbl = self.dash_kpi_labels.get(k)
                    if lbl is not None and lbl.winfo_exists():
                        lbl.configure(text=v)

            if stats["accuracy"] is not None:
                self.stat_accuracy.configure(text=f"{stats['accuracy'] * 100:.0f}%")
                self.stat_accuracy_desc.configure(text="Accuracy")
            elif stats["avg_confidence_today"] is not None:
                self.stat_accuracy.configure(text=f"{stats['avg_confidence_today'] * 100:.0f}%")
                self.stat_accuracy_desc.configure(text="Avg Conf")
            else:
                self.stat_accuracy.configure(text="—")
                self.stat_accuracy_desc.configure(text="Avg Conf")
        except Exception:
            pass

    # ══════════════════════════════════════════════════════════
    # VOICE & TEXT COMMAND PIPELINE (Unchanged Logic)
    # ══════════════════════════════════════════════════════════
    def _toggle_listen(self):
        if self.listening:
            self._stop_listen()
            return
        if self.asr is None or not self.asr.is_available:
            self._set_status("Voice not available")
            if hasattr(self, "transcript_label") and self.transcript_label.winfo_exists():
                self.transcript_label.configure(
                    text="Voice not available. Use text input or check Whisper model.",
                    text_color=COLORS["error"],
                )
            return

        self.listening = True
        self._set_mic_visual("listening")
        if hasattr(self, "mic_label") and self.mic_label.winfo_exists():
            self.mic_label.configure(text="Listening... click to stop", text_color=COLORS["accent_cyan"])
        if hasattr(self, "transcript_label") and self.transcript_label.winfo_exists():
            self.transcript_label.configure(text="Recording audio...", text_color=COLORS["accent_cyan"])
        self._set_status("Listening...")

        def listen_thread():
            try:
                raw_text = self.asr.listen_and_transcribe(
                    duration=int(self.config_data.get("whisper_record_duration", 6))
                )
                self.after(0, lambda rt=raw_text: self._process_voice_result(rt))
            except Exception as e:
                err_msg = str(e)
                self.after(0, lambda msg=err_msg: self._voice_error(msg))

        threading.Thread(target=listen_thread, daemon=True).start()

    def _stop_listen(self):
        self.listening = False
        if self.asr is not None:
            self.asr.request_stop()
        self._set_mic_visual("idle")
        if hasattr(self, "mic_label") and self.mic_label.winfo_exists():
            self.mic_label.configure(text="Click microphone to speak", text_color=COLORS["text_secondary"])

    def _process_voice_result(self, raw_text: str):
        self._stop_listen()
        if not raw_text or not raw_text.strip():
            if hasattr(self, "transcript_label") and self.transcript_label.winfo_exists():
                self.transcript_label.configure(text="No command detected. Try again.", text_color=COLORS["warning"])
            self._set_status("No command detected")
            return
        if hasattr(self, "transcript_label") and self.transcript_label.winfo_exists():
            self.transcript_label.configure(text=f'Recognized: "{raw_text}"', text_color=COLORS["text_primary"])
        self._set_status(f"Recognized: {raw_text}")
        self._process_command(raw_text, input_type="voice")

    def _voice_error(self, error_msg: str):
        self._stop_listen()
        if hasattr(self, "transcript_label") and self.transcript_label.winfo_exists():
            self.transcript_label.configure(text=f"Error: {error_msg}", text_color=COLORS["error"])
        self._set_status("Voice error")

    def _send_text_command(self):
        raw_text = self.text_input.get().strip()
        if not raw_text:
            return
        self.text_input.delete(0, "end")
        self.transcript_label.configure(text=f'"{raw_text}"', text_color=COLORS["text_primary"])
        self._process_command(raw_text, input_type="text")

    def _dispatch_intent_directly(self, intent: str):
        if not self.orchestrator:
            return
        self._set_status(f"Executing: {intent}...")

        def run():
            success, step_results = self.orchestrator.dispatch(intent, 1.0, intent.lower().replace("_", " "))
            self.after(0, lambda: self._on_workflow_complete(intent, 1.0, intent, success, step_results, "Manual"))

        threading.Thread(target=run, daemon=True).start()

    def _process_command(self, raw_text: str, input_type: str = "text"):
        self._set_status(f"Processing...")

        def pipeline_thread():
            import time as _time
            ts = datetime.now().strftime("%H:%M:%S")
            try:
                t0 = _time.perf_counter()
                if self.nlp:
                    normalized, embedding = self.nlp.process(raw_text)
                    entities = self.nlp.extract_entities(normalized, raw_text=raw_text)
                else:
                    from core.nlp import extract_entities, normalize_text
                    normalized = normalize_text(raw_text)
                    embedding = None
                    entities = extract_entities(normalized, raw_text=raw_text)

                if self.classifier:
                    intent, confidence, method = self.classifier.predict(
                        normalized, embedding, return_method=True
                    )
                    if "BERT" in method:
                        self.last_bert_latency_ms = (_time.perf_counter() - t0) * 1000.0
                        self.after(0, lambda: self.bottom_status_label.configure(text=self._runtime_status_text()))
                else:
                    intent, confidence, method = "UNKNOWN", 0.0, "none"

                self.after(0, lambda i=intent, c=confidence, m=method: self._update_intent_display(i, c, m))

                if intent == "UNKNOWN":
                    self.after(0, lambda: self._set_status("Unknown command"))
                    self.after(0, lambda rt=raw_text: self._show_unknown_transcript(rt))
                    return

                if self.orchestrator:
                    self.after(0, lambda i=intent: self._mark_workflow_running(i))
                    self.after(0, lambda i=intent: self._set_status(f"Running {i}"))
                    success, step_results = self.orchestrator.dispatch(
                        intent, confidence, raw_text, entities=entities
                    )
                    self.after(
                        0,
                        lambda i=intent, c=confidence, rt=raw_text, s=success, sr=step_results, m=method:
                        self._on_workflow_complete(i, c, rt, s, sr, m),
                    )
                else:
                    self.after(0, lambda i=intent: self._set_status(f"Intent: {i} (no orchestrator)"))
            except Exception as e:
                err_msg = str(e)
                print(f"[{ts}] Pipeline error: {err_msg}")
                self.after(0, lambda msg=err_msg: self._set_status(f"Error: {msg}"))

        threading.Thread(target=pipeline_thread, daemon=True).start()

    def _show_unknown_transcript(self, raw_text: str):
        if hasattr(self, "transcript_label") and self.transcript_label.winfo_exists():
            self.transcript_label.configure(
                text=f'Unknown command: "{raw_text}". Try: "start study session"',
                text_color=COLORS["warning"],
            )

    def _trigger_workflow_by_key(self, key: str):
        cmd_map = {
            "study": "start study session",
            "code": "start coding session",
            "assign": "prepare assignment",
            "break": "take a break",
        }
        cmd = cmd_map.get(key)
        if cmd:
            if hasattr(self, "transcript_label") and self.transcript_label.winfo_exists():
                self.transcript_label.configure(text=f'"{cmd}"', text_color=COLORS["text_primary"])
            self._process_command(cmd, input_type="card")

    # ══════════════════════════════════════════════════════════
    # UI UPDATES
    # ══════════════════════════════════════════════════════════
    def _update_intent_display(self, intent: str, confidence: float, method: str = ""):
        style_map = {
            "STUDY_WORKFLOW":       (COLORS["wf_study"], COLORS["icon_indigo_bg"]),
            "STOP_STUDY_SESSION":   (COLORS["error"], COLORS["error_bg"]),
            "PAUSE_STUDY_SESSION":  (COLORS["warning"], COLORS["warning_bg"]),
            "RESUME_STUDY_SESSION": (COLORS["success"], COLORS["success_bg"]),
            "CODING_WORKFLOW":      (COLORS["wf_coding"], COLORS["icon_violet_bg"]),
            "ASSIGNMENT_WORKFLOW":  (COLORS["warning"], COLORS["warning_bg"]),
            "BREAK_WORKFLOW":       (COLORS["success"], COLORS["success_bg"]),
        }
        fg, bg = style_map.get(intent, (COLORS["ai_text"], COLORS["ai_bg"]))
        self.intent_label.configure(text=f"● {intent}", text_color=fg, fg_color=bg)
        self.conf_bar.set(max(0.0, min(1.0, confidence)))
        self.conf_bar.configure(progress_color=fg)
        self.conf_label.configure(text=f"{confidence:.0%}")
        self.method_label.configure(text=f"via {method}" if method else "Confidence:")

    def _mark_workflow_running(self, intent: str):
        key = {"STUDY_WORKFLOW": "study", "CODING_WORKFLOW": "code", "ASSIGNMENT_WORKFLOW": "assign", "BREAK_WORKFLOW": "break"}.get(intent)
        if key:
            self.last_workflow_status[key] = ("● Running...", COLORS["accent_cyan"])
            if hasattr(self, "wf_status_labels") and key in self.wf_status_labels:
                if self.wf_status_labels[key].winfo_exists():
                    self.wf_status_labels[key].configure(text="● Running...", text_color=COLORS["accent_cyan"])

    def _on_workflow_complete(
        self, intent: str, confidence: float, raw_text: str, success: bool, step_results: list, method: str = ""
    ):
        key = {"STUDY_WORKFLOW": "study", "CODING_WORKFLOW": "code", "ASSIGNMENT_WORKFLOW": "assign", "BREAK_WORKFLOW": "break"}.get(intent)
        if key:
            txt = "● Completed" if success else "● Failed"
            col = COLORS["success"] if success else COLORS["error"]
            self.last_workflow_status[key] = (txt, col)
            if hasattr(self, "wf_status_labels") and key in self.wf_status_labels:
                if self.wf_status_labels[key].winfo_exists():
                    self.wf_status_labels[key].configure(text=txt, text_color=col)

        if self.orchestrator:
            self.last_response_text = getattr(self.orchestrator, "last_response", "") or ""
            if hasattr(self, "response_label") and self.response_label.winfo_exists() and self.last_response_text:
                self.response_label.configure(
                    text=self.last_response_text,
                    text_color=COLORS["success"] if success else COLORS["error"],
                )

        self.last_step_intent = intent
        self.last_step_results = step_results or []
        self._show_step_log(intent, self.last_step_results)
        self._refresh_stats()
        self._refresh_recent_commands()
        self._refresh_study_state_badge()
        self._set_status("Complete" if success else "Failed")

    def _toggle_tts(self):
        self.tts_enabled = bool(self.tts_switch.get())
        self.config_data["tts_enabled"] = self.tts_enabled
        if self.orchestrator and getattr(self.orchestrator, "tts", None) is not None:
            self.orchestrator.tts.set_enabled(self.tts_enabled)

    def _show_step_log(self, intent: str, step_results: list):
        if not step_results or not hasattr(self, "step_log_frame") or not self.step_log_frame.winfo_exists():
            return
        if not self.step_log_visible and hasattr(self, "wf_grid") and self.wf_grid.winfo_exists():
            self.step_log_frame.pack(fill="x", padx=18, pady=(0, 10), after=self.wf_grid)
            self.step_log_visible = True

        for w in self.step_log_container.winfo_children():
            w.destroy()
        self.step_log_title.configure(text=f"RESULT · {intent}")

        for res in step_results:
            ok = res["success"]
            sf = ctk.CTkFrame(
                self.step_log_container,
                fg_color=COLORS["success_bg"] if ok else COLORS["error_bg"],
                corner_radius=8, border_width=1,
                border_color=COLORS["success_border"] if ok else COLORS["error_border"],
            )
            sf.pack(fill="x", pady=2)
            ctk.CTkLabel(
                sf, text="✓" if ok else "✗", font=FONTS["small_bold"],
                text_color=COLORS["success"] if ok else COLORS["error"], width=24,
            ).pack(side="left", padx=(6, 0), pady=5)
            ctk.CTkLabel(
                sf, text=res["description"], font=FONTS["small"],
                text_color=COLORS["text_primary"] if ok else COLORS["error"], anchor="w",
            ).pack(side="left", fill="x", expand=True, padx=(2, 8), pady=5)

    def _set_status(self, text: str):
        if hasattr(self, "status_label") and self.status_label.winfo_exists():
            is_err = any(w in text.lower() for w in ("error", "fail", "unknown"))
            fg = COLORS["error"] if is_err else COLORS["success"]
            bg = COLORS["error_bg"] if is_err else COLORS["success_bg"]
            bdr = COLORS["error_border"] if is_err else COLORS["success_border"]
            self.status_label.configure(text=f"● {text}", text_color=fg)
            self.status_pill_frame.configure(fg_color=bg, border_color=bdr)


def create_app(asr=None, nlp=None, classifier=None, orchestrator=None, config=None, config_path=None):
    """Factory function to create the IAWOS app."""
    return IAWOSApp(
        asr=asr,
        nlp=nlp,
        classifier=classifier,
        orchestrator=orchestrator,
        config=config,
        config_path=config_path,
    )
