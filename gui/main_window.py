# gui/main_window.py — IAWOS Desktop GUI
# Modern dark-themed desktop interface using customtkinter
# Features: voice command, text input, workflow cards, step log, stats, task list

import customtkinter as ctk
import tkinter as tk
import threading
import time
from datetime import datetime


class IAWOSApp(ctk.CTk):
    """Main IAWOS Desktop Application Window."""

    def __init__(self, asr=None, nlp=None, classifier=None, orchestrator=None):
        super().__init__()

        # Pipeline modules (injected from main.py)
        self.asr = asr
        self.nlp = nlp
        self.classifier = classifier
        self.orchestrator = orchestrator

        # State
        self.listening = False
        self.session_count = 0
        self.command_count = 0

        # Window setup
        self.title("IAWOS — Intelligent Academic Workflow Orchestration System")
        self.geometry("1080x680")
        self.minsize(900, 600)

        # Theme
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Colors
        self.colors = {
            "bg_dark":      "#0f1117",
            "bg_panel":     "#181a20",
            "bg_card":      "#22252e",
            "border":       "#2a2d37",
            "text":         "#e4e6eb",
            "text_dim":     "#a0a4b0",
            "text_muted":   "#5f6370",
            "accent":       "#4e6bff",
            "accent_hover": "#5c78ff",
            "success":      "#2ecc71",
            "warning":      "#e2a03f",
            "purple":       "#a78bfa",
            "error":        "#ef4444",
        }

        self.configure(fg_color=self.colors["bg_dark"])

        # Build layout
        self._build_topbar()
        self._build_sidebar()
        self._build_main_area()
        self._build_right_panel()

        # Load initial stats
        self._refresh_stats()

    # ══════════════════════════════════════════════════════════
    # TOPBAR
    # ══════════════════════════════════════════════════════════
    def _build_topbar(self):
        topbar = ctk.CTkFrame(self, height=48, fg_color=self.colors["bg_panel"],
                              corner_radius=0)
        topbar.pack(fill="x", side="top")
        topbar.pack_propagate(False)

        # Logo
        logo = ctk.CTkLabel(topbar, text="IAWOS", font=("Inter", 14, "bold"),
                            text_color=self.colors["accent"])
        logo.pack(side="left", padx=(16, 8))

        # Title
        title = ctk.CTkLabel(topbar, text="Intelligent Academic Workflow Orchestration System",
                             font=("Inter", 11), text_color=self.colors["text_dim"])
        title.pack(side="left", padx=4)

        # Status
        self.status_label = ctk.CTkLabel(topbar, text="● System ready",
                                         font=("Inter", 11),
                                         text_color=self.colors["success"])
        self.status_label.pack(side="right", padx=16)

    # ══════════════════════════════════════════════════════════
    # SIDEBAR
    # ══════════════════════════════════════════════════════════
    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=200, fg_color=self.colors["bg_panel"],
                                    corner_radius=0)
        self.sidebar.pack(fill="y", side="left")
        self.sidebar.pack_propagate(False)

        sections = [
            ("NAVIGATION", [
                ("🏠  Dashboard", "dashboard"),
                ("🔀  Workflows", "workflows"),
                ("⌨️  Commands", "commands"),
                ("📊  Analytics", "analytics"),
            ]),
            ("TOOLS", [
                ("☑️  Task List", "tasks"),
                ("💾  Dataset", "dataset"),
            ]),
            ("SYSTEM", [
                ("⚙️  Settings", "settings"),
            ]),
        ]

        self.sidebar_buttons = {}

        for section_name, items in sections:
            # Section header
            header = ctk.CTkLabel(self.sidebar, text=section_name,
                                  font=("Inter", 9, "bold"),
                                  text_color=self.colors["text_muted"],
                                  anchor="w")
            header.pack(fill="x", padx=14, pady=(12, 4))

            for label, page_id in items:
                btn = ctk.CTkButton(
                    self.sidebar, text=label, anchor="w",
                    font=("Inter", 12), height=32,
                    fg_color="transparent",
                    hover_color=self.colors["bg_card"],
                    text_color=self.colors["text_dim"],
                    command=lambda p=page_id: self._set_page(p)
                )
                btn.pack(fill="x", padx=6, pady=1)
                self.sidebar_buttons[page_id] = btn

        # Set dashboard as active
        self.sidebar_buttons["dashboard"].configure(
            fg_color=self.colors["bg_card"],
            text_color=self.colors["accent"]
        )

    def _set_page(self, page_id):
        """Handle sidebar navigation."""
        for pid, btn in self.sidebar_buttons.items():
            if pid == page_id:
                btn.configure(fg_color=self.colors["bg_card"],
                              text_color=self.colors["accent"])
            else:
                btn.configure(fg_color="transparent",
                              text_color=self.colors["text_dim"])
        self._set_status(f"Navigated to {page_id}")

    # ══════════════════════════════════════════════════════════
    # MAIN CONTENT AREA
    # ══════════════════════════════════════════════════════════
    def _build_main_area(self):
        self.main_frame = ctk.CTkScrollableFrame(
            self, fg_color=self.colors["bg_dark"],
            scrollbar_button_color=self.colors["border"]
        )
        self.main_frame.pack(fill="both", expand=True, side="left")

        # ── Command Center ──
        cmd_center = ctk.CTkFrame(self.main_frame, fg_color=self.colors["bg_panel"],
                                  corner_radius=12, border_width=1,
                                  border_color=self.colors["border"])
        cmd_center.pack(fill="x", padx=16, pady=(16, 8))

        # Mic button
        mic_frame = ctk.CTkFrame(cmd_center, fg_color="transparent")
        mic_frame.pack(pady=(20, 8))

        self.mic_button = ctk.CTkButton(
            mic_frame, text="🎤", width=72, height=72,
            font=("Inter", 28),
            fg_color=self.colors["bg_card"],
            hover_color=self.colors["accent"],
            border_width=2, border_color=self.colors["border"],
            corner_radius=36,
            command=self._toggle_listen
        )
        self.mic_button.pack()

        self.mic_label = ctk.CTkLabel(cmd_center, text="Press to speak",
                                      font=("Inter", 11),
                                      text_color=self.colors["text_muted"])
        self.mic_label.pack(pady=(4, 8))

        # Transcript display
        self.transcript_frame = ctk.CTkFrame(cmd_center, fg_color=self.colors["bg_dark"],
                                             corner_radius=8, border_width=1,
                                             border_color=self.colors["border"],
                                             height=40)
        self.transcript_frame.pack(fill="x", padx=16, pady=(0, 8))
        self.transcript_frame.pack_propagate(False)

        self.transcript_label = ctk.CTkLabel(
            self.transcript_frame, text="Waiting for voice command...",
            font=("JetBrains Mono", 11),
            text_color=self.colors["text_muted"],
            anchor="w"
        )
        self.transcript_label.pack(fill="x", padx=12, pady=8)

        # Text input row
        input_frame = ctk.CTkFrame(cmd_center, fg_color="transparent")
        input_frame.pack(fill="x", padx=16, pady=(0, 16))

        self.text_input = ctk.CTkEntry(
            input_frame, placeholder_text='Type a command — "start coding session"',
            font=("Inter", 12), height=36,
            fg_color=self.colors["bg_card"],
            border_color=self.colors["border"],
            text_color=self.colors["text"]
        )
        self.text_input.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.text_input.bind("<Return>", lambda e: self._send_text_command())

        send_btn = ctk.CTkButton(
            input_frame, text="▶ Run", width=80, height=36,
            font=("Inter", 12, "bold"),
            fg_color=self.colors["accent"],
            hover_color=self.colors["accent_hover"],
            command=self._send_text_command
        )
        send_btn.pack(side="right")

        # ── Workflow Cards ──
        section_lbl = ctk.CTkLabel(self.main_frame, text="WORKFLOWS",
                                   font=("Inter", 10, "bold"),
                                   text_color=self.colors["text_muted"],
                                   anchor="w")
        section_lbl.pack(fill="x", padx=16, pady=(12, 6))

        wf_grid = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        wf_grid.pack(fill="x", padx=16, pady=(0, 8))

        workflows = [
            ("📖", "Study Session", '"start study session"', "study", self.colors["accent"]),
            ("💻", "Coding Session", '"start coding session"', "code", self.colors["purple"]),
            ("📝", "Assignment", '"prepare assignment"', "assign", self.colors["warning"]),
        ]

        self.wf_cards = {}
        self.wf_status_labels = {}

        for i, (icon, name, cmd, key, color) in enumerate(workflows):
            card = ctk.CTkFrame(wf_grid, fg_color=self.colors["bg_panel"],
                                corner_radius=12, border_width=1,
                                border_color=self.colors["border"])
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 4, 0), pady=0)

            wf_grid.grid_columnconfigure(i, weight=1)

            # Icon — use dark-tinted solid colors (tkinter doesn't support alpha)
            icon_bg_map = {
                "study":  "#1a2040",  # dark blue tint
                "code":   "#241d38",  # dark purple tint
                "assign": "#2e2518",  # dark amber tint
            }
            icon_frame = ctk.CTkFrame(card, width=36, height=36,
                                      fg_color=icon_bg_map.get(key, self.colors["bg_card"]),
                                      corner_radius=8)
            icon_frame.pack(anchor="w", padx=12, pady=(12, 6))
            icon_frame.pack_propagate(False)
            ctk.CTkLabel(icon_frame, text=icon, font=("Inter", 16)).pack(expand=True)

            # Name
            ctk.CTkLabel(card, text=name, font=("Inter", 12, "bold"),
                         text_color=self.colors["text"], anchor="w").pack(fill="x", padx=12)

            # Command hint
            ctk.CTkLabel(card, text=cmd, font=("JetBrains Mono", 9),
                         text_color=self.colors["text_muted"], anchor="w").pack(fill="x", padx=12, pady=(2, 4))

            # Status
            status_lbl = ctk.CTkLabel(card, text="● Idle", font=("Inter", 10),
                                      text_color=self.colors["text_muted"], anchor="w")
            status_lbl.pack(fill="x", padx=12, pady=(0, 12))
            self.wf_status_labels[key] = status_lbl

            # Click to trigger
            card.bind("<Button-1>", lambda e, k=key: self._trigger_workflow_by_key(k))
            for child in card.winfo_children():
                child.bind("<Button-1>", lambda e, k=key: self._trigger_workflow_by_key(k))

            self.wf_cards[key] = card

        # ── Step Execution Log ──
        self.step_log_frame = ctk.CTkFrame(self.main_frame, fg_color=self.colors["bg_panel"],
                                           corner_radius=12, border_width=1,
                                           border_color=self.colors["border"])
        # Hidden by default
        self.step_log_visible = False

        self.step_log_title = ctk.CTkLabel(self.step_log_frame, text="RUNNING WORKFLOW...",
                                           font=("Inter", 10, "bold"),
                                           text_color=self.colors["text_muted"],
                                           anchor="w")
        self.step_log_title.pack(fill="x", padx=14, pady=(12, 6))

        self.step_log_container = ctk.CTkFrame(self.step_log_frame, fg_color="transparent")
        self.step_log_container.pack(fill="x", padx=14, pady=(0, 12))

        # ── Command History ──
        hist_lbl = ctk.CTkLabel(self.main_frame, text="RECENT COMMANDS",
                                font=("Inter", 10, "bold"),
                                text_color=self.colors["text_muted"],
                                anchor="w")
        hist_lbl.pack(fill="x", padx=16, pady=(12, 6))

        self.history_frame = ctk.CTkFrame(self.main_frame, fg_color=self.colors["bg_panel"],
                                          corner_radius=12, border_width=1,
                                          border_color=self.colors["border"])
        self.history_frame.pack(fill="x", padx=16, pady=(0, 16))

        self.history_container = ctk.CTkFrame(self.history_frame, fg_color="transparent")
        self.history_container.pack(fill="x", padx=14, pady=10)

        self._add_history_item('"start study session"', "STUDY_WORKFLOW", 94)

    # ══════════════════════════════════════════════════════════
    # RIGHT PANEL
    # ══════════════════════════════════════════════════════════
    def _build_right_panel(self):
        right = ctk.CTkFrame(self, width=210, fg_color=self.colors["bg_panel"],
                              corner_radius=0)
        right.pack(fill="y", side="right")
        right.pack_propagate(False)

        # ── Last Intent ──
        self._panel_section(right, "LAST INTENT")
        self.intent_label = ctk.CTkLabel(right, text="⊘ None",
                                         font=("Inter", 11),
                                         text_color=self.colors["text_muted"],
                                         fg_color=self.colors["bg_dark"],
                                         corner_radius=12, height=28)
        self.intent_label.pack(fill="x", padx=12, pady=(0, 4))

        # Confidence bar
        self.conf_frame = ctk.CTkFrame(right, fg_color="transparent", height=24)
        self.conf_frame.pack(fill="x", padx=12, pady=(0, 8))

        self.conf_bar = ctk.CTkProgressBar(self.conf_frame, height=4,
                                            fg_color=self.colors["bg_dark"],
                                            progress_color=self.colors["accent"])
        self.conf_bar.pack(fill="x", pady=(0, 2))
        self.conf_bar.set(0)

        self.conf_label = ctk.CTkLabel(self.conf_frame, text="Confidence: 0%",
                                       font=("Inter", 9),
                                       text_color=self.colors["text_muted"])
        self.conf_label.pack(anchor="e")

        # ── Stats ──
        self._panel_section(right, "TODAY")

        stats_grid = ctk.CTkFrame(right, fg_color="transparent")
        stats_grid.pack(fill="x", padx=12, pady=(0, 8))

        self.stat_sessions = self._stat_card(stats_grid, "0", "Sessions", 0, 0)
        self.stat_focused = self._stat_card(stats_grid, "0.0h", "Focused", 0, 1)
        self.stat_commands = self._stat_card(stats_grid, "0", "Commands", 1, 0)
        self.stat_accuracy = self._stat_card(stats_grid, "—", "Accuracy", 1, 1)

        stats_grid.grid_columnconfigure(0, weight=1)
        stats_grid.grid_columnconfigure(1, weight=1)

        # ── Task List ──
        self._panel_section(right, "TASK LIST")

        self.task_container = ctk.CTkFrame(right, fg_color="transparent")
        self.task_container.pack(fill="x", padx=12, pady=(0, 8))

        # Default tasks
        default_tasks = [
            ("Review lecture notes", False),
            ("Complete assignment 3", False),
            ("Push to GitHub", True),
            ("Study for mid-term", False),
        ]
        self.task_vars = []
        for task_text, done in default_tasks:
            self._add_task_item(task_text, done)

        # Add task input
        add_frame = ctk.CTkFrame(right, fg_color="transparent")
        add_frame.pack(fill="x", padx=12, pady=(0, 12))

        self.new_task_input = ctk.CTkEntry(
            add_frame, placeholder_text="Add task...",
            font=("Inter", 10), height=28,
            fg_color=self.colors["bg_dark"],
            border_color=self.colors["border"]
        )
        self.new_task_input.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.new_task_input.bind("<Return>", lambda e: self._add_new_task())

        add_btn = ctk.CTkButton(
            add_frame, text="+", width=28, height=28,
            font=("Inter", 14),
            fg_color=self.colors["accent"],
            hover_color=self.colors["accent_hover"],
            command=self._add_new_task
        )
        add_btn.pack(side="right")

    # ══════════════════════════════════════════════════════════
    # HELPER UI BUILDERS
    # ══════════════════════════════════════════════════════════
    def _panel_section(self, parent, text):
        """Create a section header in the right panel."""
        lbl = ctk.CTkLabel(parent, text=text, font=("Inter", 9, "bold"),
                           text_color=self.colors["text_muted"], anchor="w")
        lbl.pack(fill="x", padx=12, pady=(14, 6))

    def _stat_card(self, parent, value, label, row, col):
        """Create a stat card in the grid."""
        card = ctk.CTkFrame(parent, fg_color=self.colors["bg_dark"],
                            corner_radius=8, height=52)
        card.grid(row=row, column=col, sticky="nsew",
                  padx=(0 if col == 0 else 3, 0),
                  pady=(0 if row == 0 else 3, 0))
        card.pack_propagate(False)

        val_lbl = ctk.CTkLabel(card, text=value, font=("Inter", 17, "bold"),
                               text_color=self.colors["text"])
        val_lbl.pack(anchor="w", padx=8, pady=(6, 0))

        desc_lbl = ctk.CTkLabel(card, text=label, font=("Inter", 9),
                                text_color=self.colors["text_muted"])
        desc_lbl.pack(anchor="w", padx=8)

        return val_lbl

    def _add_task_item(self, text, done=False):
        """Add a task checkbox to the task list."""
        var = tk.BooleanVar(value=done)
        cb = ctk.CTkCheckBox(
            self.task_container, text=text, variable=var,
            font=("Inter", 11),
            text_color=self.colors["text_muted"] if done else self.colors["text_dim"],
            fg_color=self.colors["accent"],
            hover_color=self.colors["accent_hover"],
            border_color=self.colors["border"],
            checkmark_color="white",
            height=24
        )
        cb.pack(fill="x", pady=2)
        self.task_vars.append((var, cb))

    def _add_new_task(self):
        """Add a new task from input."""
        text = self.new_task_input.get().strip()
        if text:
            self._add_task_item(text, False)
            self.new_task_input.delete(0, "end")

            # Save to database
            try:
                from database.db import get_connection
                conn = get_connection()
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO tasks (description, created_at) VALUES (?, ?)",
                    (text, datetime.now().isoformat())
                )
                conn.commit()
                conn.close()
            except Exception:
                pass

    def _add_history_item(self, cmd, intent, confidence):
        """Add a command to the history list."""
        item = ctk.CTkFrame(self.history_container, fg_color="transparent", height=36)
        item.pack(fill="x", pady=2)

        ctk.CTkLabel(item, text=cmd, font=("JetBrains Mono", 11),
                     text_color=self.colors["text"], anchor="w").pack(fill="x")
        ctk.CTkLabel(item, text=f"{intent}  ·  {confidence}% confidence  ·  just now",
                     font=("Inter", 9),
                     text_color=self.colors["text_muted"], anchor="w").pack(fill="x")

    # ══════════════════════════════════════════════════════════
    # ACTIONS
    # ══════════════════════════════════════════════════════════
    def _toggle_listen(self):
        """Toggle voice listening mode."""
        if self.listening:
            self._stop_listen()
            return

        if self.asr is None or not self.asr.is_available:
            self._set_status("Voice not available - Whisper model not loaded")
            self.transcript_label.configure(
                text="Voice not available. Use text input or check internet for Whisper download.",
                text_color=self.colors["error"])
            # #region agent log
            import json as _json, time as _time
            open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": "A", "location": "gui/main_window.py:_toggle_listen", "message": "Mic blocked: ASR unavailable", "data": {"asr_is_none": self.asr is None, "available": bool(self.asr and getattr(self.asr, "is_available", False))}, "timestamp": int(_time.time() * 1000)}) + "\n")
            # #endregion
            return

        self.listening = True
        self.mic_button.configure(fg_color=self.colors["accent"],
                                  border_color=self.colors["accent"],
                                  text="⏹")
        self.mic_label.configure(text="Listening...",
                                 text_color=self.colors["accent"])
        self.transcript_label.configure(text="🔴 Recording...",
                                        text_color=self.colors["accent"])
        self._set_status("Listening for command...")

        # Record in background thread
        def listen_thread():
            try:
                # #region agent log
                import json as _json, time as _time
                open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": "E", "location": "gui/main_window.py:listen_thread", "message": "Listen thread started", "data": {}, "timestamp": int(_time.time() * 1000)}) + "\n")
                # #endregion
                raw_text = self.asr.listen_and_transcribe(duration=6)
                self.after(0, lambda: self._process_voice_result(raw_text))
            except Exception as e:
                # #region agent log
                import json as _json, time as _time
                open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": "E", "location": "gui/main_window.py:listen_thread", "message": "Listen thread exception", "data": {"error": str(e), "error_type": type(e).__name__}, "timestamp": int(_time.time() * 1000)}) + "\n")
                # #endregion
                self.after(0, lambda: self._voice_error(str(e)))

        threading.Thread(target=listen_thread, daemon=True).start()

    def _stop_listen(self):
        """Stop listening mode and abort the recorder immediately."""
        self.listening = False
        if self.asr is not None:
            self.asr.request_stop()
        self.mic_button.configure(fg_color=self.colors["bg_card"],
                                  border_color=self.colors["border"],
                                  text="🎤")
        self.mic_label.configure(text="Press to speak",
                                 text_color=self.colors["text_muted"])

    def _process_voice_result(self, raw_text):
        """Process voice transcription result."""
        self._stop_listen()

        if not raw_text or not raw_text.strip():
            self.transcript_label.configure(text="No command detected. Try again.",
                                            text_color=self.colors["warning"])
            self._set_status("No command detected")
            # #region agent log
            import json as _json, time as _time
            open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": "C", "location": "gui/main_window.py:_process_voice_result", "message": "Empty transcript after listen", "data": {"raw_text": raw_text}, "timestamp": int(_time.time() * 1000)}) + "\n")
            # #endregion
            return

        self.transcript_label.configure(text=f'Recognized: "{raw_text}"',
                                        text_color=self.colors["text"])
        self._set_status(f"Recognized: {raw_text}")
        self._process_command(raw_text, input_type="voice")

    def _voice_error(self, error_msg):
        """Handle voice recording error."""
        self._stop_listen()
        self.transcript_label.configure(text=f"Error: {error_msg}",
                                        text_color=self.colors["error"])
        self._set_status("Voice error")

    def _send_text_command(self):
        """Process text command from input."""
        raw_text = self.text_input.get().strip()
        if not raw_text:
            return

        self.text_input.delete(0, "end")
        self.transcript_label.configure(text=f'"{raw_text}"',
                                        text_color=self.colors["text"])
        self._process_command(raw_text, input_type="text")

    def _process_command(self, raw_text, input_type="text"):
        """Full pipeline: NLP -> Classify -> Orchestrate with detailed logging."""
        self._set_status(f"Processing: {raw_text}")

        def pipeline_thread():
            from datetime import datetime
            ts = datetime.now().strftime("%H:%M:%S")

            try:
                # ── Stage 1: Preprocessing ──
                print(f"[{ts}] Input: {input_type.upper()}")
                print(f"[{ts}] Raw text: '{raw_text}'")

                if self.nlp:
                    normalized, embedding = self.nlp.process(raw_text)
                else:
                    normalized = raw_text.lower().strip()
                    embedding = None

                print(f"[{ts}] Normalized: '{normalized}'")

                # ── Stage 2: Classification ──
                if self.classifier:
                    intent, confidence = self.classifier.predict(normalized, embedding)
                else:
                    intent, confidence = "UNKNOWN", 0.0

                # Update UI intent display
                self.after(0, lambda: self._update_intent_display(intent, confidence))

                # #region agent log
                import json as _json, time as _time
                open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": "D", "location": "gui/main_window.py:_process_command", "message": "Voice/text classified", "data": {"input_type": input_type, "raw_text": raw_text, "normalized": normalized, "intent": intent, "confidence": confidence}, "timestamp": int(_time.time() * 1000)}) + "\n")
                # #endregion
                if intent == "UNKNOWN":
                    msg = f"Could not determine intent for: '{raw_text}'. Try rephrasing."
                    print(f"[{ts}] {msg}")
                    self.after(0, lambda: self._set_status(msg))
                    self.after(0, lambda: self.transcript_label.configure(
                        text=f"Unknown command: \"{raw_text}\". Try: 'start coding session'",
                        text_color=self.colors["warning"]
                    ))
                    return

                print(f"[{ts}] Intent: {intent} | Confidence: {confidence:.2f}")

                # ── Stage 3: Dispatch ──
                if self.orchestrator:
                    print(f"[{ts}] Dispatching workflow: {intent}")
                    self.after(0, lambda: self._set_status(f"Executing: {intent}..."))

                    success, step_results = self.orchestrator.dispatch(intent, confidence, raw_text)

                    print(f"[{ts}] Workflow {'completed' if success else 'failed'}")
                    self.after(0, lambda: self._on_workflow_complete(
                        intent, confidence, raw_text, success, step_results
                    ))
                else:
                    self.after(0, lambda: self._set_status(f"Intent: {intent} (no orchestrator)"))

            except Exception as e:
                print(f"[{ts}] Pipeline error: {e}")
                self.after(0, lambda: self._set_status(f"Error: {str(e)}"))

        threading.Thread(target=pipeline_thread, daemon=True).start()

    def _trigger_workflow_by_key(self, key):
        """Trigger a workflow by clicking its card."""
        cmd_map = {
            "study": "start study session",
            "code": "start coding session",
            "assign": "prepare assignment",
        }
        cmd = cmd_map.get(key, "")
        if cmd:
            self.transcript_label.configure(text=f'"{cmd}"',
                                            text_color=self.colors["text"])
            self._process_command(cmd)

    # ══════════════════════════════════════════════════════════
    # UI UPDATES
    # ══════════════════════════════════════════════════════════
    def _update_intent_display(self, intent, confidence):
        """Update the intent badge and confidence bar."""
        color_map = {
            "STUDY_WORKFLOW":      self.colors["accent"],
            "CODING_WORKFLOW":     self.colors["purple"],
            "ASSIGNMENT_WORKFLOW": self.colors["warning"],
            "BREAK_WORKFLOW":      self.colors["success"],
        }
        color = color_map.get(intent, self.colors["text_muted"])

        self.intent_label.configure(text=f"  {intent}", text_color=color)
        self.conf_bar.set(confidence)
        self.conf_label.configure(text=f"Confidence: {confidence:.0%}")

    def _on_workflow_complete(self, intent, confidence, raw_text, success, step_results):
        """Handle workflow completion — update UI."""
        # Update workflow card statuses
        wf_key_map = {
            "STUDY_WORKFLOW": "study",
            "CODING_WORKFLOW": "code",
            "ASSIGNMENT_WORKFLOW": "assign",
        }

        # Reset all cards
        for key, lbl in self.wf_status_labels.items():
            lbl.configure(text="● Idle", text_color=self.colors["text_muted"])

        # Show step log
        self._show_step_log(intent, step_results)

        # Update stats
        self.session_count += 1
        self.command_count += 1
        self.stat_sessions.configure(text=str(self.session_count))
        self.stat_commands.configure(text=str(self.command_count))

        # Add to history
        self._add_history_item(f'"{raw_text}"', intent, int(confidence * 100))

        status = "✓ Workflow complete" if success else "✗ Workflow failed"
        self._set_status(status)

    def _show_step_log(self, intent, step_results):
        """Display step execution results."""
        if not step_results:
            return

        # Show the log frame
        if not self.step_log_visible:
            self.step_log_frame.pack(fill="x", padx=16, pady=(0, 8),
                                     after=list(self.wf_cards.values())[-1].master)
            self.step_log_visible = True

        # Clear previous
        for widget in self.step_log_container.winfo_children():
            widget.destroy()

        self.step_log_title.configure(text=f"COMPLETED: {intent}")

        for result in step_results:
            step_frame = ctk.CTkFrame(self.step_log_container, fg_color="transparent",
                                      height=24)
            step_frame.pack(fill="x", pady=1)

            icon = "✓" if result["success"] else "✗"
            icon_color = self.colors["success"] if result["success"] else self.colors["error"]

            ctk.CTkLabel(step_frame, text=icon, font=("Inter", 11),
                         text_color=icon_color, width=20).pack(side="left")
            ctk.CTkLabel(step_frame, text=result["description"],
                         font=("Inter", 11),
                         text_color=self.colors["text"] if result["success"]
                         else self.colors["text_muted"],
                         anchor="w").pack(side="left", fill="x", expand=True)

    def _set_status(self, text):
        """Update the topbar status text."""
        self.status_label.configure(text=f"● {text}")

    def _refresh_stats(self):
        """Load stats from database."""
        try:
            from database.db import get_connection
            conn = get_connection()
            cur = conn.cursor()

            # Session count today
            today = datetime.now().strftime("%Y-%m-%d")
            cur.execute(
                "SELECT COUNT(*) FROM sessions WHERE start_time LIKE ?",
                (f"{today}%",)
            )
            self.session_count = cur.fetchone()[0]
            self.stat_sessions.configure(text=str(self.session_count))

            # Command count today
            cur.execute(
                "SELECT COUNT(*) FROM commands WHERE timestamp LIKE ?",
                (f"{today}%",)
            )
            self.command_count = cur.fetchone()[0]
            self.stat_commands.configure(text=str(self.command_count))

            conn.close()
        except Exception:
            pass


def create_app(asr=None, nlp=None, classifier=None, orchestrator=None):
    """Factory function to create the IAWOS app."""
    app = IAWOSApp(
        asr=asr,
        nlp=nlp,
        classifier=classifier,
        orchestrator=orchestrator
    )
    return app
