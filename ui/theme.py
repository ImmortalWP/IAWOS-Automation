# ui/theme.py - colours, type and drawn assets for the IAWOS window.
# Black text on warm white, one red kept for the thing you act on or the thing that is
# live, and a single black card for the most important block of a page.
# Change COLORS to change the whole app.

from __future__ import annotations

import os
import sys
from tkinter import font as tkfont

import customtkinter as ctk
from PIL import Image, ImageDraw

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

COLORS = {
    "page":         "#FAF9F7",
    "raised":       "#ECEAE6",   # inputs, buttons and grey tiles
    "raised_hover": "#DFDCD6",   # also buttons that sit on a tile
    "line":         "#D9D6D0",

    "text":         "#191817",
    "muted":        "#55524E",   # secondary text
    "faint":        "#706C66",   # timestamps, codes, hints

    "accent":       "#D7263D",   # what you act on, or what is live
    "accent_hover": "#B81D32",
    "on_accent":    "#FFFFFF",
    "bad":          "#B3261E",   # something failed, or will delete
    "bad_hover":    "#F6DEDC",

    "black":        "#191817",   # the one solid card on a page
    "black_raised": "#3A3835",
    "black_hover":  "#4B4844",
    "on_black":     "#FFFFFF",
    "on_black_muted": "#C9C5BE",
    "on_black_accent": "#F2485D",

    "bar":          "#191817",
    "past":         "#B5B0A7",   # earlier days in a chart
}

FONTS: dict[str, tuple] = {}


def init_fonts(root) -> None:
    """Pick the fonts once a Tk root exists. Older Windows versions lack some of these."""
    have = set(tkfont.families(root))

    def first(*names):
        return next((n for n in names if n in have), "Segoe UI")

    head = first("Bahnschrift SemiBold", "Bahnschrift", "Segoe UI Semibold")
    figure = first("Bahnschrift", "Segoe UI")
    body = first("Segoe UI Variable Text", "Segoe UI")
    strong = first("Segoe UI Variable Text Semibold", "Segoe UI Semibold")
    mono = first("Cascadia Mono", "Consolas")

    FONTS.update({
        "brand":      (head, 27),
        "page":       (head, 30),
        "transcript": (head, 32),
        "heading":    (head, 18),
        "name":       (head, 16),
        "clock":      (figure, 46),
        "figure":     (figure, 30),
        "figure_sm":  (figure, 20),
        "time":       (figure, 14),
        "body":       (body, 15),
        "strong":     (strong, 15),
        "small":      (body, 13),
        "small_bold": (strong, 13),
        "code":       (mono, 12),
    })


# ── Drawn assets ─────────────────────────────────────────────────────────────
_CACHE: dict[tuple, ctk.CTkImage] = {}


def mic_image(state: str = "idle", size: int = 64) -> ctk.CTkImage:
    """The round voice button. state: idle, hover, listening (stop square) or busy."""
    key = ("mic", state, size)
    if key not in _CACHE:
        s = 384
        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        ink = COLORS["on_accent"]
        face = {"hover": COLORS["accent_hover"], "busy": COLORS["muted"]}.get(state, COLORS["accent"])
        d.ellipse((2, 2, s - 2, s - 2), fill=face)
        if state == "listening":
            d.rounded_rectangle((138, 138, 246, 246), radius=14, fill=ink)
        else:
            d.rounded_rectangle((162, 98, 222, 206), radius=30, fill=ink)
            d.arc((132, 132, 252, 242), start=0, end=180, fill=ink, width=16)
            d.line((192, 238, 192, 272), fill=ink, width=16)
            d.line((158, 274, 226, 274), fill=ink, width=16)
        img = img.resize((size * 2, size * 2), Image.LANCZOS)
        _CACHE[key] = ctk.CTkImage(light_image=img, dark_image=img, size=(size, size))
    return _CACHE[key]


def icon_path() -> str:
    """Window icon: a voice trace on red. Drawn once, then kept as a file."""
    path = os.path.join(ASSET_DIR, "iawos.ico")
    if not os.path.exists(path):
        os.makedirs(ASSET_DIR, exist_ok=True)
        s = 512
        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((8, 8, s - 8, s - 8), radius=84, fill=COLORS["accent"])
        pts = [(70, 270), (140, 270), (195, 130), (262, 400), (322, 190), (366, 270), (442, 270)]
        d.line(pts, fill=COLORS["on_accent"], width=44, joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse((x - 22, y - 22, x + 22, y + 22), fill=COLORS["on_accent"])
        img.save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (256, 256)])
    return path


def paint_titlebar(window) -> None:
    """Match the Windows 11 title bar to the menu. Older versions ignore this."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        def ref(hex_color):
            r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
            return ctypes.c_int(r | g << 8 | b << 16)

        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        for attribute, color in ((35, COLORS["page"]), (36, COLORS["muted"])):
            value = ref(color)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value), 4)
    except Exception:
        pass
