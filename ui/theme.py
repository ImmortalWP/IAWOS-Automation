# ui/theme.py — Centralized Dark-Mode Design Tokens & Cached Pillow Assets
# All icons, glow halos, and gradient badges are rendered with Pillow at high
# supersampling resolution and cached as CTkImage instances for crisp HiDPI display.

from __future__ import annotations

import math
from typing import Tuple

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFilter

# ══════════════════════════════════════════════════════════════
# DARK-MODE COLOR TOKENS
# ══════════════════════════════════════════════════════════════
COLORS = {
    "bg_base":         "#0D101B",  # Window background / workspace canvas
    "bg_shell":        "#121624",  # Top bar & left/right sidebars
    "bg_card":         "#181D2E",  # Primary card surface
    "bg_card_hover":   "#1E2538",  # Elevated / hover card surface
    "bg_field":        "#111522",  # Input / read-only field surface
    "bg_row":          "#1E2436",  # Task row / nested card row
    "bg_tip":          "#171C30",  # Quick tip card surface
    "bg_status_bar":   "#0F1320",  # Bottom runtime status strip
    "bg_nav_active":   "#252A4A",  # Active sidebar nav pill

    "border":          "#262D42",  # Subtle card / control border
    "border_row":      "#2B334B",  # Task row border
    "border_tip":      "#2D325A",  # Quick tip border
    "border_status":   "#1E2538",  # Bottom status hairline

    "accent":          "#5B5EF7",  # Primary Indigo
    "accent_hover":    "#6D6FF9",  # Primary Indigo hover
    "accent_violet":   "#7C3AED",  # Secondary Violet
    "accent_cyan":     "#38BDF8",  # Glow / Highlight Cyan

    "success":         "#10B981",  # Emerald text / dot
    "success_bg":      "#0F2922",  # Emerald pill background
    "success_border":  "#1B4D3E",  # Emerald pill border

    "warning":         "#F59E0B",  # Amber text / dot
    "warning_bg":      "#2A2112",  # Amber pill background
    "warning_border":  "#523B18",  # Amber pill border

    "ai_text":         "#A5B4FC",  # Muted Indigo AI pill text
    "ai_bg":           "#1B2038",  # AI pill background
    "ai_border":       "#373E63",  # AI pill border

    "error":           "#EF4444",  # Alert Red
    "error_bg":        "#2D161B",
    "error_border":    "#5C2630",

    "text_primary":    "#F1F5F9",
    "text_secondary":  "#94A3B8",
    "text_muted":      "#64748B",

    # Quick Workflow accent strips
    "wf_study":        "#5B6EF5",
    "wf_coding":       "#A855F7",
    "wf_assignment":   "#F59E0B",
    "wf_break":        "#10B981",

    # Soft icon box backgrounds (dark tinted solid colors)
    "icon_indigo_bg":  "#1E2447",
    "icon_cyan_bg":    "#132A3E",
    "icon_blue_bg":    "#172540",
    "icon_teal_bg":    "#122C2A",
    "icon_violet_bg":  "#2A1E45",
    "icon_amber_bg":   "#312412",
    "icon_emerald_bg": "#112D24",
}

# ══════════════════════════════════════════════════════════════
# TYPOGRAPHY
# ══════════════════════════════════════════════════════════════
FONT_FAMILY = "Segoe UI"
MONO_FAMILY = "Consolas"

FONTS = {
    "app_title":     (FONT_FAMILY, 16, "bold"),
    "app_subtitle":  (FONT_FAMILY, 10),
    "section_title": (FONT_FAMILY, 18, "bold"),
    "page_title":    (FONT_FAMILY, 20, "bold"),
    "section_caps":  (FONT_FAMILY, 10, "bold"),
    "card_title":    (FONT_FAMILY, 12, "bold"),
    "kpi_value":     (FONT_FAMILY, 21, "bold"),
    "kpi_value_sm":  (FONT_FAMILY, 16, "bold"),
    "body":          (FONT_FAMILY, 12),
    "body_bold":     (FONT_FAMILY, 12, "bold"),
    "small":         (FONT_FAMILY, 11),
    "small_bold":    (FONT_FAMILY, 11, "bold"),
    "caption":       (FONT_FAMILY, 10),
    "mono":          (MONO_FAMILY, 11),
    "mono_sm":       (MONO_FAMILY, 10),
    "mono_bold":     (MONO_FAMILY, 10, "bold"),
    "pill":          (FONT_FAMILY, 10, "bold"),
}

# Keep references alive so Tkinter never garbage-collects images
_IMAGE_CACHE: dict[tuple, ctk.CTkImage] = {}


def _hex_to_rgb(hx: str) -> Tuple[int, int, int]:
    hx = hx.lstrip("#")
    return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _make_diagonal_gradient(size: int, c_start: str, c_end: str) -> Image.Image:
    s1, s2 = _hex_to_rgb(c_start), _hex_to_rgb(c_end)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = img.load()
    denom = max(1, (size - 1) * 2)
    for y in range(size):
        for x in range(size):
            r, g, b = _lerp_color(s1, s2, (x + y) / denom)
            px[x, y] = (r, g, b, 255)
    return img


def _draw_four_point_sparkle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r_outer: float, r_inner: float, fill):
    pts = []
    for i in range(8):
        angle = i * math.pi / 4.0 - math.pi / 2.0
        rad = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + math.cos(angle) * rad, cy + math.sin(angle) * rad))
    draw.polygon(pts, fill=fill)


# ══════════════════════════════════════════════════════════════
# HERO / BRAND ASSETS (Cached CTkImage)
# ══════════════════════════════════════════════════════════════
def get_app_icon(size: int = 36) -> ctk.CTkImage:
    """Rounded-square indigo-to-violet gradient icon with white 4-point sparkle."""
    key = ("app_icon", size)
    if key in _IMAGE_CACHE:
        return _IMAGE_CACHE[key]

    hi = size * 3
    grad = _make_diagonal_gradient(hi, "#5B5EF7", "#8B5CF6")
    mask = Image.new("L", (hi, hi), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, hi - 1, hi - 1), radius=int(hi * 0.26), fill=255)

    out = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    out.paste(grad, (0, 0), mask)

    d = ImageDraw.Draw(out)
    # Main sparkle
    _draw_four_point_sparkle(d, hi * 0.46, hi * 0.50, hi * 0.26, hi * 0.08, (255, 255, 255, 255))
    # Tiny secondary sparkle
    _draw_four_point_sparkle(d, hi * 0.72, hi * 0.28, hi * 0.09, hi * 0.03, (230, 235, 255, 240))

    final = out.resize((size * 2, size * 2), Image.LANCZOS)
    ctk_img = ctk.CTkImage(light_image=final, dark_image=final, size=(size, size))
    _IMAGE_CACHE[key] = ctk_img
    return ctk_img


def get_mic_image(state: str = "idle", outer_size: int = 94) -> ctk.CTkImage:
    """Circular microphone button with concentric soft purple/indigo/cyan glow rings."""
    key = ("mic", state, outer_size)
    if key in _IMAGE_CACHE:
        return _IMAGE_CACHE[key]

    hi = outer_size * 3
    cx = cy = hi // 2
    img = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))

    # Concentric glow halo layer
    glow = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    if state == "listening":
        ring_colors = [
            (0.46, (56, 189, 248, 75)),
            (0.40, (91, 94, 247, 130)),
            (0.34, (124, 58, 237, 165)),
        ]
        grad_a, grad_b = "#38BDF8", "#6D28D9"
    elif state == "hover":
        ring_colors = [
            (0.46, (91, 94, 247, 65)),
            (0.40, (124, 58, 237, 105)),
            (0.35, (56, 189, 248, 135)),
        ]
        grad_a, grad_b = "#818CF8", "#38BDF8"
    else:  # idle
        ring_colors = [
            (0.46, (76, 81, 191, 45)),
            (0.40, (99, 102, 241, 75)),
            (0.34, (124, 58, 237, 105)),
        ]
        grad_a, grad_b = "#7C3AED", "#38BDF8"

    for frac, rgba in ring_colors:
        r = int(hi * frac)
        gd.ellipse((cx - r, cy - r, cx + r, cy + r), outline=rgba, width=max(2, int(hi * 0.015)))

    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(1, int(hi * 0.012))))
    img.alpha_composite(glow)

    # Crisp thin outer ring lines
    rd = ImageDraw.Draw(img)
    for frac, alpha in [(0.45, 70), (0.39, 105)]:
        r = int(hi * frac)
        rd.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(148, 163, 255, alpha), width=max(1, hi // 140))

    # Inner gradient circle
    inner_r = int(hi * 0.30)
    inner_d = inner_r * 2
    grad = _make_diagonal_gradient(inner_d, grad_a, grad_b)
    mask = Image.new("L", (inner_d, inner_d), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, inner_d - 1, inner_d - 1), fill=255)
    img.paste(grad, (cx - inner_r, cy - inner_r), mask)

    # Crisp inner white-ish rim
    rd.ellipse((cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r),
               outline=(255, 255, 255, 110), width=max(2, hi // 100))

    # Minimal white microphone icon (or stop square while listening)
    white = (255, 255, 255, 255)
    lw = max(3, int(hi * 0.022))
    if state == "listening":
        sq = int(hi * 0.095)
        rd.rounded_rectangle((cx - sq, cy - sq, cx + sq, cy + sq), radius=int(sq * 0.25), fill=white)
    else:
        mw = int(hi * 0.060)
        mh = int(hi * 0.115)
        rd.rounded_rectangle((cx - mw, cy - mh, cx + mw, cy + int(mh * 0.45)), radius=mw, outline=white, width=lw)
        arc_r = int(hi * 0.105)
        rd.arc((cx - arc_r, cy - int(arc_r * 0.85), cx + arc_r, cy + int(arc_r * 0.95)),
               start=0, end=180, fill=white, width=lw)
        stem_top = cy + int(arc_r * 0.92)
        stem_bot = cy + int(hi * 0.155)
        rd.line((cx, stem_top, cx, stem_bot), fill=white, width=lw)
        base_w = int(hi * 0.072)
        rd.line((cx - base_w, stem_bot, cx + base_w, stem_bot), fill=white, width=lw)

    final = img.resize((outer_size * 2, outer_size * 2), Image.LANCZOS)
    ctk_img = ctk.CTkImage(light_image=final, dark_image=final, size=(outer_size, outer_size))
    _IMAGE_CACHE[key] = ctk_img
    return ctk_img


# ══════════════════════════════════════════════════════════════
# CRISP VECTOR-STYLE ICONS (4× supersampled)
# ══════════════════════════════════════════════════════════════
def get_icon(name: str, color: str = "#94A3B8", size: int = 16) -> ctk.CTkImage:
    """Render a minimal line-art icon with Pillow and cache it as a CTkImage."""
    key = ("icon", name, color, size)
    if key in _IMAGE_CACHE:
        return _IMAGE_CACHE[key]

    s = max(64, size * 4)
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rgb = _hex_to_rgb(color) + (255,)
    lw = max(3, int(s * 0.085))
    pad = int(s * 0.16)
    cx = cy = s // 2

    if name == "home":
        d.line([(pad, int(s * 0.48)), (cx, pad), (s - pad, int(s * 0.48))], fill=rgb, width=lw, joint="curve")
        d.line([(int(s * 0.24), int(s * 0.43)), (int(s * 0.24), s - pad),
                (s - int(s * 0.24), s - pad), (s - int(s * 0.24), int(s * 0.43))], fill=rgb, width=lw, joint="curve")
        d.rectangle((int(s * 0.42), int(s * 0.58), int(s * 0.58), s - pad), outline=rgb, width=max(2, lw - 1))

    elif name == "workflows":
        r = int(s * 0.11)
        d.ellipse((pad, pad, pad + 2 * r, pad + 2 * r), outline=rgb, width=lw)
        d.ellipse((s - pad - 2 * r, s - pad - 2 * r, s - pad, s - pad), outline=rgb, width=lw)
        d.ellipse((s - pad - 2 * r, pad, s - pad, pad + 2 * r), outline=rgb, width=lw)
        d.line((pad + 2 * r, pad + r, s - pad - 2 * r, pad + r), fill=rgb, width=lw)
        d.line((pad + r, pad + 2 * r, pad + r, int(s * 0.62)), fill=rgb, width=lw)
        d.line((pad + r, int(s * 0.62), s - pad - 2 * r, s - pad - r), fill=rgb, width=lw)

    elif name == "terminal":
        d.rounded_rectangle((pad, int(s * 0.2), s - pad, int(s * 0.8)), radius=int(s * 0.1), outline=rgb, width=lw)
        d.line([(int(s * 0.29), int(s * 0.40)), (int(s * 0.43), int(s * 0.50)), (int(s * 0.29), int(s * 0.60))],
               fill=rgb, width=lw, joint="curve")
        d.line((int(s * 0.51), int(s * 0.60), int(s * 0.69), int(s * 0.60)), fill=rgb, width=lw)

    elif name == "analytics":
        d.rounded_rectangle((pad, pad, s - pad, s - pad), radius=int(s * 0.12), outline=rgb, width=lw)
        b_y = s - int(s * 0.28)
        d.line((int(s * 0.34), b_y, int(s * 0.34), int(s * 0.52)), fill=rgb, width=lw)
        d.line((cx, b_y, cx, int(s * 0.34)), fill=rgb, width=lw)
        d.line((int(s * 0.66), b_y, int(s * 0.66), int(s * 0.44)), fill=rgb, width=lw)

    elif name == "tasks":
        d.rounded_rectangle((pad, pad, s - pad, s - pad), radius=int(s * 0.14), outline=rgb, width=lw)
        d.line([(int(s * 0.32), int(s * 0.52)), (int(s * 0.45), int(s * 0.65)), (int(s * 0.69), int(s * 0.37))],
               fill=rgb, width=lw, joint="curve")

    elif name == "database":
        d.ellipse((pad, pad, s - pad, int(s * 0.36)), outline=rgb, width=lw)
        d.line((pad, int(s * 0.26), pad, int(s * 0.74)), fill=rgb, width=lw)
        d.line((s - pad, int(s * 0.26), s - pad, int(s * 0.74)), fill=rgb, width=lw)
        d.arc((pad, int(s * 0.40), s - pad, int(s * 0.60)), start=0, end=180, fill=rgb, width=lw)
        d.arc((pad, int(s * 0.64), s - pad, int(s * 0.84)), start=0, end=180, fill=rgb, width=lw)

    elif name == "settings":
        r_out = int(s * 0.28)
        r_in = int(s * 0.12)
        d.ellipse((cx - r_out, cy - r_out, cx + r_out, cy + r_out), outline=rgb, width=lw)
        d.ellipse((cx - r_in, cy - r_in, cx + r_in, cy + r_in), outline=rgb, width=lw)
        for i in range(8):
            ang = i * math.pi / 4.0
            x1 = cx + math.cos(ang) * (r_out - 2)
            y1 = cy + math.sin(ang) * (r_out - 2)
            x2 = cx + math.cos(ang) * (s * 0.40)
            y2 = cy + math.sin(ang) * (s * 0.40)
            d.line((x1, y1, x2, y2), fill=rgb, width=lw)

    elif name == "bulb":
        r = int(s * 0.24)
        d.ellipse((cx - r, int(s * 0.16), cx + r, int(s * 0.16) + 2 * r), outline=rgb, width=lw)
        d.line((int(s * 0.40), int(s * 0.72), int(s * 0.60), int(s * 0.72)), fill=rgb, width=lw)
        d.line((int(s * 0.43), int(s * 0.83), int(s * 0.57), int(s * 0.83)), fill=rgb, width=lw)

    elif name == "waveform":
        heights = [0.14, 0.30, 0.50, 0.34, 0.22, 0.42, 0.18]
        xs = [int(s * (0.20 + i * 0.10)) for i in range(len(heights))]
        for x, h in zip(xs, heights):
            half = int(s * h * 0.5)
            d.line((x, cy - half, x, cy + half), fill=rgb, width=max(2, lw - 1))

    elif name == "sparkle":
        _draw_four_point_sparkle(d, cx, cy, s * 0.34, s * 0.10, rgb)

    elif name == "layers":
        d.polygon([(cx, int(s * 0.20)), (s - pad, int(s * 0.38)), (cx, int(s * 0.56)), (pad, int(s * 0.38))],
                  outline=rgb, width=lw)
        d.line([(pad, int(s * 0.54)), (cx, int(s * 0.72)), (s - pad, int(s * 0.54))], fill=rgb, width=lw)
        d.line([(pad, int(s * 0.68)), (cx, int(s * 0.86)), (s - pad, int(s * 0.68))], fill=rgb, width=lw)

    elif name == "timer":
        r = int(s * 0.28)
        d.ellipse((cx - r, int(s * 0.26), cx + r, int(s * 0.26) + 2 * r), outline=rgb, width=lw)
        d.line((int(s * 0.40), int(s * 0.14), int(s * 0.60), int(s * 0.14)), fill=rgb, width=lw)
        d.line((cx, int(s * 0.14), cx, int(s * 0.26)), fill=rgb, width=lw)
        d.line([(cx, int(s * 0.54)), (cx, int(s * 0.38))], fill=rgb, width=lw)
        d.line([(cx, int(s * 0.54)), (int(s * 0.62), int(s * 0.62))], fill=rgb, width=lw)

    elif name == "chat":
        d.rounded_rectangle((pad, int(s * 0.20), s - pad, int(s * 0.68)), radius=int(s * 0.14), outline=rgb, width=lw)
        d.line([(int(s * 0.34), int(s * 0.68)), (int(s * 0.28), int(s * 0.84)), (int(s * 0.50), int(s * 0.68))],
               fill=rgb, width=lw, joint="curve")

    elif name == "book":
        d.rounded_rectangle((int(s * 0.18), int(s * 0.20), cx, int(s * 0.78)), radius=int(s * 0.05), outline=rgb, width=lw)
        d.rounded_rectangle((cx, int(s * 0.20), int(s * 0.82), int(s * 0.78)), radius=int(s * 0.05), outline=rgb, width=lw)

    elif name == "document":
        d.polygon([
            (int(s * 0.24), pad), (int(s * 0.62), pad), (int(s * 0.76), int(s * 0.32)),
            (int(s * 0.76), s - pad), (int(s * 0.24), s - pad)
        ], outline=rgb, width=lw)
        d.line((int(s * 0.36), int(s * 0.48), int(s * 0.64), int(s * 0.48)), fill=rgb, width=lw)
        d.line((int(s * 0.36), int(s * 0.64), int(s * 0.58), int(s * 0.64)), fill=rgb, width=lw)

    elif name == "coffee":
        d.rounded_rectangle((int(s * 0.20), int(s * 0.38), int(s * 0.68), int(s * 0.78)),
                            radius=int(s * 0.08), outline=rgb, width=lw)
        d.arc((int(s * 0.58), int(s * 0.44), int(s * 0.82), int(s * 0.68)), start=-90, end=90, fill=rgb, width=lw)
        d.line((int(s * 0.34), int(s * 0.20), int(s * 0.34), int(s * 0.31)), fill=rgb, width=max(2, lw - 1))
        d.line((int(s * 0.50), int(s * 0.18), int(s * 0.50), int(s * 0.31)), fill=rgb, width=max(2, lw - 1))

    elif name == "pause":
        d.rounded_rectangle((int(s * 0.28), int(s * 0.22), int(s * 0.42), int(s * 0.78)), radius=3, fill=rgb)
        d.rounded_rectangle((int(s * 0.58), int(s * 0.22), int(s * 0.72), int(s * 0.78)), radius=3, fill=rgb)

    elif name == "play":
        d.polygon([(int(s * 0.30), int(s * 0.20)), (int(s * 0.78), cy), (int(s * 0.30), int(s * 0.80))], fill=rgb)

    elif name == "stop":
        d.rounded_rectangle((int(s * 0.24), int(s * 0.24), int(s * 0.76), int(s * 0.76)), radius=int(s * 0.08), fill=rgb)

    elif name == "plus":
        d.line((cx, pad, cx, s - pad), fill=rgb, width=lw)
        d.line((pad, cy, s - pad, cy), fill=rgb, width=lw)

    elif name == "check_fill":
        d.rounded_rectangle((pad, pad, s - pad, s - pad), radius=int(s * 0.16), fill=rgb)
        d.line([(int(s * 0.31), int(s * 0.51)), (int(s * 0.45), int(s * 0.65)), (int(s * 0.70), int(s * 0.36))],
               fill=(13, 16, 27, 255), width=max(3, lw), joint="curve")

    else:
        d.ellipse((pad, pad, s - pad, s - pad), outline=rgb, width=lw)

    final = img.resize((size * 2, size * 2), Image.LANCZOS)
    ctk_img = ctk.CTkImage(light_image=final, dark_image=final, size=(size, size))
    _IMAGE_CACHE[key] = ctk_img
    return ctk_img
