# ui/widgets.py - drawn widgets: the voice trace, bar charts and the command log.

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from ui.theme import COLORS, FONTS


def _rgb(hex_color: str) -> tuple[int, int, int]:
    return tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))


def surface(widget) -> str:
    """The colour behind a widget: the nearest parent that is not transparent."""
    while widget is not None:
        try:
            color = widget.cget("fg_color")
        except Exception:
            color = "transparent"
        if isinstance(color, str) and color != "transparent":
            return color
        widget = widget.master
    return COLORS["page"]


class _Drawn(tk.Canvas):
    """Canvas that redraws at its real pixel size and knows the display scaling."""

    def __init__(self, parent, height: int):
        self.scale_factor = ctk.ScalingTracker.get_widget_scaling(parent)
        super().__init__(parent, height=int(height * self.scale_factor), bg=surface(parent), highlightthickness=0, bd=0)
        self.bg_color = surface(parent)
        self.bind("<Configure>", lambda _e: self.redraw())

    def px(self, value: float) -> int:
        return int(round(value * self.scale_factor))

    def font(self, name: str) -> tuple:
        family, size = FONTS[name][:2]
        return (family, -self.px(size))

    def redraw(self):
        raise NotImplementedError


class VoiceTrace(_Drawn):
    """The voice as one line. Flat when idle, live while listening, kept after you stop."""

    POINTS = 64

    def __init__(self, parent, height: int = 104):
        self.levels: list[float] = []
        self.live = False
        self._photo = None
        super().__init__(parent, height)

    def show(self, levels, live: bool):
        self.levels = list(levels)[-self.POINTS:]
        self.live = live
        self.redraw()

    def redraw(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 20 or h < 20:
            return
        levels = [0.0] * (self.POINTS - len(self.levels)) + self.levels
        x = np.linspace(0, self.POINTS - 1, max(w // 3, 60))
        # Loudness sets how far the line swings; the swing itself is only a drawing
        envelope = np.clip(np.interp(x, np.arange(self.POINTS), levels) * 11, 0, 1)
        swing = np.sin(x * 2.3) * 0.72 + np.sin(x * 3.9 + 1.1) * 0.28
        y = h / 2 - envelope * swing * (h / 2 - self.px(8))
        points = [(px * 2, py * 2) for px, py in zip(np.linspace(self.px(3), w - self.px(3), len(x)), y)]

        big = Image.new("L", (w * 2, h * 2), 0)
        ImageDraw.Draw(big).line(points, fill=255, width=self.px(3.4) * 2, joint="curve")
        mask = big.resize((w, h), Image.BILINEAR)
        image = Image.new("RGB", (w, h), _rgb(self.bg_color))
        image.paste(_rgb(COLORS["accent"] if self.live else COLORS["muted"]), (0, 0, w, h), mask)
        self._photo = ImageTk.PhotoImage(image, master=self)
        self.delete("all")
        self.create_image(0, 0, image=self._photo, anchor="nw")


class Bars(_Drawn):
    """Horizontal bars with the name on the left and the value on the right."""

    def __init__(self, parent, rows: list[tuple[str, float, str]], label_width: int = 210,
                 row_height: int = 34, maximum: float | None = None, value_width: int = 150):
        self.rows, self.label_width, self.row_height = rows, label_width, row_height
        self.maximum = maximum or max((r[1] for r in rows), default=1) or 1
        self.value_width = value_width
        self._photo = None
        super().__init__(parent, row_height * len(rows))

    def redraw(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 50:
            return
        left, right, rh = self.px(self.label_width), w - self.px(self.value_width), self.px(self.row_height)
        thick = self.px(12)
        mask = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(mask)
        for i, (_, value, _) in enumerate(self.rows):
            mid = i * rh + rh // 2
            end = left + max(self.px(3), (right - left) * value / self.maximum)
            d.rounded_rectangle((left, mid - thick // 2, end, mid + thick // 2), radius=self.px(3), fill=255)
        image = Image.new("RGB", (w, h), _rgb(self.bg_color))
        image.paste(_rgb(COLORS["bar"]), (0, 0, w, h), mask)
        self._photo = ImageTk.PhotoImage(image, master=self)
        self.delete("all")
        self.create_image(0, 0, image=self._photo, anchor="nw")
        for i, (label, _, text) in enumerate(self.rows):
            mid = i * rh + rh // 2
            self.create_text(0, mid, text=label, anchor="w", fill=COLORS["muted"], font=self.font("body"))
            self.create_text(w - self.px(2), mid, text=text, anchor="e", fill=COLORS["text"], font=self.font("time"))


class DayColumns(_Drawn):
    """One column per day. The last one, today, is the strongest. Hover a day to read it."""

    def __init__(self, parent, days: list[tuple[str, str, float]], height: int = 190, unit: str = "min"):
        self.days, self.unit = days, unit      # (axis label, full label, value)
        self._photo = None
        self._hover = None
        super().__init__(parent, height)
        self.bind("<Motion>", self._on_move)
        self.bind("<Leave>", lambda _e: self._set_hover(None))

    def _on_move(self, event):
        self._set_hover(min(len(self.days) - 1, max(0, int(event.x / max(1, self.winfo_width()) * len(self.days)))))

    def _set_hover(self, index):
        if index != self._hover:
            self._hover = index
            self.redraw()

    def redraw(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 50 or not self.days:
            return
        base, top = h - self.px(28), self.px(26)
        slot = w / len(self.days)
        half = min(self.px(15), slot * 0.32)
        peak = max(d[2] for d in self.days) or 1
        image = Image.new("RGB", (w, h), _rgb(self.bg_color))
        tops = []
        for i, (_, _, value) in enumerate(self.days):
            mid = slot * i + slot / 2
            y = base - (base - top) * value / peak
            tops.append((mid, y))
            if value <= 0:
                continue
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).rounded_rectangle((mid - half, min(y, base - 2), mid + half, base),
                                                   radius=self.px(3), corners=(True, True, False, False), fill=255)
            today = i == len(self.days) - 1
            image.paste(_rgb(COLORS["accent"] if today else COLORS["past"]), (0, 0, w, h), mask)
        self._photo = ImageTk.PhotoImage(image, master=self)
        self.delete("all")
        self.create_image(0, 0, image=self._photo, anchor="nw")
        self.create_line(0, base, w, base, fill=COLORS["line"])
        for i, (label, _, _) in enumerate(self.days):
            self.create_text(slot * i + slot / 2, base + self.px(15), text=label, font=self.font("small"),
                             fill=COLORS["text"] if i == self._hover else COLORS["faint"])
        index = self._hover if self._hover is not None else max(range(len(tops)), key=lambda i: self.days[i][2])
        mid, y = tops[index]
        _, full, value = self.days[index]
        text = f"{value:.0f} {self.unit}" if self._hover is None else f"{full}: {value:.0f} {self.unit}"
        self.create_text(min(max(mid, self.px(80)), w - self.px(80)), y - self.px(12), text=text,
                         fill=COLORS["text"], font=self.font("time"))


class CommandLog(_Drawn):
    """Logged commands drawn as text, so 100 rows stay instant. Can group by day and list workflow steps."""

    HEIGHTS = {"day": 46, "step": 22, "row": 36, "empty": 36}

    def __init__(self, parent, row_height: int = 36, clock_width: int = 84, code_width: int = 290):
        self.items: list[tuple] = []
        self.heights = {**self.HEIGHTS, "row": row_height}
        self.clock_width, self.code_width = clock_width, code_width
        super().__init__(parent, 40)

    def show(self, items: list[tuple], empty: str):
        """items: ("day", name), ("row", clock, text, intent, confidence) or ("step", ok, text)."""
        self.items = items or [("empty", empty)]
        height = sum(self.heights[i[0]] for i in self.items) + 10
        self.configure(height=self.px(height))
        self.redraw()

    def _clip(self, text: str, width: int, name: str = "body") -> str:
        font = tkfont.Font(root=self, font=self.font(name))
        if font.measure(text) <= width:
            return text
        while text and font.measure(text + "…") > width:
            text = text[:-1]
        return text + "…"

    def redraw(self):
        w = self.winfo_width()
        if w < 50:
            return
        self.delete("all")
        y = 0
        code_x = w - self.px(self.code_width)
        for item in self.items:
            row_height = self.px(self.heights[item[0]])
            if item[0] == "day":
                self.create_text(0, y + self.px(26), text=item[1], anchor="w", fill=COLORS["text"], font=self.font("name"))
                y += row_height
                self.create_line(0, y - self.px(4), w, y - self.px(4), fill=COLORS["line"])
                continue
            mid = y + row_height // 2
            if item[0] == "empty":
                self.create_text(0, mid, text=item[1], anchor="w", fill=COLORS["muted"], font=self.font("body"))
            elif item[0] == "step":
                _, ok, text = item
                color, x = COLORS["muted"] if ok else COLORS["bad"], self.px(self.clock_width)
                self.create_text(0, mid, text="done" if ok else "failed", anchor="w", fill=color, font=self.font("small"))
                self.create_text(x, mid, text=self._clip(text, w - x, "small"), anchor="w", fill=color,
                                 font=self.font("small"))
            else:
                _, clock, text, intent, conf = item
                missed = intent in ("UNKNOWN", "LOW_CONFIDENCE")
                self.create_text(0, mid, text=clock, anchor="w", fill=COLORS["faint"], font=self.font("time"))
                self.create_text(self.px(self.clock_width), mid,
                                 text=self._clip(text, code_x - self.px(self.clock_width + 16)), anchor="w",
                                 fill=COLORS["text"], font=self.font("body"))
                self.create_text(code_x, mid, text="not understood" if missed else intent, anchor="w",
                                 fill=COLORS["bad"] if missed else COLORS["faint"], font=self.font("code"))
                self.create_text(w - self.px(2), mid, text=conf, anchor="e", fill=COLORS["muted"], font=self.font("time"))
            y += row_height
