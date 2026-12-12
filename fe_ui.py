"""Shared theme, image viewer and background tasks for FEPortMaker."""
from __future__ import annotations

import math
import os
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

ERROR_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "error.log")


def log_error(text: str) -> None:
    """Append a timestamped entry to error.log (never raises)."""
    try:
        with open(ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n{text}\n")
    except Exception:
        pass


# Navy/violet palettes (after the attached finance-app reference: slate-navy
# surfaces, darker cards, vivid violet pills). "dark" is the reference look;
# "light" is its soft lavender counterpart. BG/PANEL/FIELD/... below are bound at
# import from the active palette (fe_settings.json "theme", default light) because
# other modules do `from fe_ui import BG ...`; set_theme() rewrites those module
# globals too and recolours live widgets, so switching needs no restart.
THEMES = {
    "light": {
        "BG": "#e6e9ff", "PANEL": "#ffffff", "FIELD": "#dde1ff", "HOVER": "#c7ccff",
        "BORDER": "#b9c0f5", "FG": "#141736", "MUTED": "#5b6391", "ACCENT": "#7c3aed",
        "CANVAS_BG": "#141830", "CHECK_A": (196, 200, 216), "CHECK_B": (232, 234, 244),
        "CARD": "#ffffff", "TRACK": "#dde1ff", "SEG_SEL": "#ffffff",
        "GREEN": "#0bb07b", "RED": "#e11d48", "WARN": "#b45309",
        "PRESSED": "#6d28d9", "DISABLED_FG": "#b6bad9", "ACCENT_HI": "#8b5cf6",
    },
    "dark": {
        "BG": "#232946", "PANEL": "#171a33", "FIELD": "#252b52", "HOVER": "#323a6b",
        "BORDER": "#3d4678", "FG": "#ffffff", "MUTED": "#a5b0e0", "ACCENT": "#8b5cf6",
        "CANVAS_BG": "#101225", "CHECK_A": (86, 94, 140), "CHECK_B": (58, 64, 104),
        "CARD": "#171a33", "TRACK": "#252b52", "SEG_SEL": "#3b4373",
        "GREEN": "#2ee6a8", "RED": "#ff5c7a", "WARN": "#ffc24d",
        "PRESSED": "#7c4dff", "DISABLED_FG": "#6b74a3", "ACCENT_HI": "#a78bfa",
    },
}


def _initial_theme() -> str:
    try:
        import json
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fe_settings.json")
        with open(path, "r", encoding="utf-8") as f:
            mode = json.load(f).get("theme")
        if mode in THEMES:
            return mode
    except Exception:
        pass
    return "light"


THEME = _initial_theme()
_PAL = THEMES[THEME]
BG = _PAL["BG"]
PANEL = _PAL["PANEL"]
FIELD = _PAL["FIELD"]
HOVER = _PAL["HOVER"]
BORDER = _PAL["BORDER"]
FG = _PAL["FG"]
MUTED = _PAL["MUTED"]
ACCENT = _PAL["ACCENT"]
CANVAS_BG = _PAL["CANVAS_BG"]
CHECK_A = _PAL["CHECK_A"]
CHECK_B = _PAL["CHECK_B"]
CARD = _PAL["CARD"]
TRACK = _PAL["TRACK"]
SEG_SEL = _PAL["SEG_SEL"]
GREEN = _PAL["GREEN"]
RED = _PAL["RED"]
WARN = _PAL["WARN"]
PRESSED = _PAL["PRESSED"]
DISABLED_FG = _PAL["DISABLED_FG"]
ACCENT_HI = _PAL["ACCENT_HI"]
MONO = ("Consolas", 10)
FONT_FAMILY = "Segoe UI" if sys.platform == "win32" else ("SF Pro Text" if sys.platform == "darwin" else "DejaVu Sans")
FONT = (FONT_FAMILY, 10)
FONT_BOLD = (FONT_FAMILY, 10, "bold")
FONT_SMALL = (FONT_FAMILY, 9)
FONT_SEMIBOLD = (FONT_FAMILY, 10, "bold")

try:                                            # nicer modern widgets when available (requirements.txt)
    import customtkinter as _ctk
    try:
        _theme_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ctk_ios_theme.json")
        _ctk.set_default_color_theme(_theme_path if os.path.isfile(_theme_path) else "blue")
    except Exception:
        try:
            _ctk.set_default_color_theme("blue")
        except Exception:
            pass
    try:
        _ctk.set_appearance_mode(THEME)
    except Exception:
        pass
except Exception:                               # pragma: no cover - package missing, legacy widgets below
    _ctk = None


def hex_of(c) -> str:
    return "#%02x%02x%02x" % (int(c[0]), int(c[1]), int(c[2]))


def ensure_rgba(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[2] == 4:
        return np.ascontiguousarray(a, dtype=np.uint8)
    if a.ndim == 2:
        a = np.dstack([a, a, a])
    alpha = np.full(a.shape[:2] + (1,), 255, np.uint8)
    return np.ascontiguousarray(np.concatenate([a[..., :3].astype(np.uint8), alpha], 2))


def apply_theme(r: tk.Misc, mode: str | None = None) -> None:
    """Apply an iOS-style clam ttk theme (mode 'light'/'dark', default the active one)."""
    pal = THEMES.get(mode or THEME, THEMES["light"])
    bg, panel, field = pal["BG"], pal["PANEL"], pal["FIELD"]
    hover, border, fg = pal["HOVER"], pal["BORDER"], pal["FG"]
    muted, accent = pal["MUTED"], pal["ACCENT"]
    r.configure(bg=bg)
    s = ttk.Style(r)
    s.theme_use("clam")
    s.configure(".", background=panel, foreground=fg, fieldbackground=field, bordercolor=border,
                lightcolor=panel, darkcolor=panel, troughcolor=field, focuscolor=accent,
                selectbackground=accent, selectforeground="#ffffff", insertcolor=fg, arrowcolor=fg,
                font=FONT)
    s.map(".", foreground=[("disabled", pal["DISABLED_FG"])])
    s.configure("TFrame", background=panel)
    s.configure("Bar.TFrame", background=bg)
    s.configure("TLabel", background=panel, foreground=fg, font=FONT)
    s.configure("Bar.TLabel", background=bg, foreground=fg, font=FONT)
    s.configure("Status.TLabel", background=bg, foreground=muted, font=FONT_SMALL)
    s.configure("Header.TLabel", background=panel, foreground=muted, font=(FONT_FAMILY, 9, "bold"))
    s.configure("Title.TLabel", background=panel, foreground=fg, font=(FONT_FAMILY, 13, "bold"))
    s.configure("Caption.TLabel", background=panel, foreground=muted, font=FONT_SMALL)
    s.configure("TButton", background=field, foreground=fg, padding=(10, 4), bordercolor=border, font=FONT_SEMIBOLD)
    s.map("TButton", background=[("pressed", pal["PRESSED"]), ("active", hover), ("disabled", panel)])
    s.configure("Accent.TButton", background=accent, foreground="#ffffff", font=FONT_SEMIBOLD)
    s.map("Accent.TButton", background=[("pressed", pal["PRESSED"]), ("active", pal["PRESSED"])],
          foreground=[("disabled", pal["DISABLED_FG"])])
    s.configure("Toolbutton", background=field, foreground=fg, padding=(8, 3), font=FONT_SEMIBOLD)
    s.map("Toolbutton", background=[("selected", accent), ("active", hover)],
          foreground=[("selected", "#ffffff")])
    s.configure("TNotebook", background=bg, borderwidth=0, tabmargins=(6, 4, 6, 0))
    s.configure("TNotebook.Tab", background=field, foreground=muted, padding=(16, 5), borderwidth=0,
                font=(FONT_FAMILY, 10, "bold"))
    s.map("TNotebook.Tab", background=[("selected", pal["SEG_SEL"]), ("active", hover)],
          foreground=[("selected", fg), ("active", fg)])
    s.configure("TCombobox", fieldbackground=FIELD, background=FIELD, foreground=FG, arrowcolor=FG)
    s.map("TCombobox", fieldbackground=[("readonly", FIELD), ("disabled", PANEL)],
          foreground=[("readonly", FG)], selectbackground=[("readonly", FIELD)],
          selectforeground=[("readonly", FG)], background=[("active", HOVER)])
    s.configure("TSpinbox", fieldbackground=FIELD, background=FIELD, foreground=FG, arrowcolor=FG)
    s.map("TSpinbox", fieldbackground=[("disabled", PANEL)], background=[("active", HOVER)])
    s.configure("TCheckbutton", background=PANEL, foreground=FG)
    s.map("TCheckbutton", background=[("active", PANEL)],
          indicatorbackground=[("selected", ACCENT), ("!selected", FIELD)])
    s.configure("TLabelframe", background=PANEL, bordercolor=BORDER)
    s.configure("TLabelframe.Label", background=PANEL, foreground=MUTED)
    s.configure("Horizontal.TScale", background=FIELD, troughcolor=BG)
    s.configure("Vertical.TScrollbar", background=FIELD, troughcolor=PANEL, arrowcolor=FG)
    s.configure("TPanedwindow", background=BG)
    s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=FIELD)
    s.configure("TSeparator", background=BORDER)
    for opt, val in (("background", FIELD), ("foreground", FG), ("selectBackground", ACCENT),
                     ("selectForeground", "#ffffff")):
        r.option_add(f"*TCombobox*Listbox.{opt}", val)


def apply_dark_theme(r: tk.Misc) -> None:
    """Back-compat alias: apply the dark iOS palette."""
    apply_theme(r, "dark")


_APP_MODULES = ("fe_ui", "fe_app", "fe_preview", "nb3_tab", "fe_help", "fe_editing")


def _mapped(mapping: dict, value):
    if isinstance(value, str):
        return mapping.get(value.lower(), value)
    return value


# Priority when several palette roles share one hex (e.g. light PANEL/SEG_SEL are
# both white): the first role wins, SEG_SEL/TRACK only fill in unclaimed colours.
_PALETTE_PRIORITY = ("PANEL", "BG", "FIELD", "FG", "MUTED", "BORDER", "HOVER", "CANVAS_BG",
                     "ACCENT", "WARN", "GREEN", "RED", "CARD", "TRACK", "SEG_SEL", "PRESSED", "DISABLED_FG")


def _palette_mapping(old: dict, new: dict) -> dict:
    mapping = {}
    for k in _PALETTE_PRIORITY:
        v = old.get(k)
        if isinstance(v, str) and v.lower() not in mapping:
            mapping[v.lower()] = new[k]
    return mapping


def _recolor_tree(root, mapping: dict) -> None:
    """Recolour live plain-Tk widgets from the old palette to the new one and
    redraw custom controls/canvases. ttk widgets follow the styles instead."""
    stack = [root]
    while stack:
        w = stack.pop()
        try:
            children = list(w.winfo_children())
        except Exception:
            children = []
        try:
            cls = w.winfo_class()
        except Exception:
            cls = ""
        is_ttk = len(cls) > 1 and cls[0] == "T" and cls[1].isupper()   # TFrame/TLabel/... (not Text/Toplevel)
        if not is_ttk:                                   # plain tk widgets only
            for opt in ("bg", "fg", "selectbackground", "insertbackground",
                        "highlightbackground", "activebackground"):
                try:
                    val = w.cget(opt)
                except Exception:
                    continue
                new = _mapped(mapping, val)
                if new != val:
                    try:
                        w.configure(**{opt: new})
                    except Exception:
                        pass
            if cls == "Text":
                for tag in w.tag_names():
                    for opt in ("foreground", "background"):
                        try:
                            val = w.tag_cget(tag, opt)
                        except Exception:
                            continue
                        new = _mapped(mapping, val)
                        if new != val:
                            try:
                                w.tag_configure(tag, **{opt: new})
                            except Exception:
                                pass
            if cls == "Canvas":
                for item in w.find_all():
                    for opt in ("fill", "outline"):
                        try:
                            val = w.itemcget(item, opt)
                        except Exception:
                            continue
                        new = _mapped(mapping, val)
                        if new != val:
                            try:
                                w.itemconfigure(item, **{opt: new})
                            except Exception:
                                pass
        for hook in ("_redraw", "request_render"):
            fn = getattr(w, hook, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        stack.extend(children)


def set_theme(root, mode: str) -> bool:
    """Switch theme live: update palette globals everywhere, restyle ttk, and
    recolour/redraw existing widgets. Returns False for a no-op."""
    global THEME, _PAL
    if mode not in THEMES or mode == THEME:
        return False
    old, new = _PAL, THEMES[mode]
    THEME, _PAL = mode, new
    for k, v in new.items():
        globals()[k] = v
    for name in _APP_MODULES:                            # modules that did `from fe_ui import BG ...`
        mod = sys.modules.get(name)
        if mod is None:
            continue
        for k, v in new.items():
            if hasattr(mod, k):
                setattr(mod, k, v)
        if hasattr(mod, "THEME"):
            mod.THEME = mode
    mapping = _palette_mapping(old, new)
    if _ctk is not None:
        try:
            _ctk.set_appearance_mode(mode)      # CTk widgets recolour themselves
        except Exception:
            pass
    apply_theme(root, mode)
    _recolor_tree(root, mapping)
    return True


# --------------------------------------------------------------------------
# iOS-style custom controls (ttk/clam has no rounded corners, so these draw
# pill faces with PIL and use transparent label corners)
# --------------------------------------------------------------------------
def _rgb(hexcol: str) -> tuple:
    h = hexcol.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def pill_image(width: int, height: int, fill: str):
    """Anti-aliased rounded-rect (pill) PIL image with transparent corners."""
    from PIL import Image, ImageDraw
    ss = 4
    im = Image.new("RGBA", (max(1, width) * ss, max(1, height) * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = min(width, height) * ss // 2
    d.rounded_rectangle([0, 0, width * ss - 1, height * ss - 1], radius=r, fill=_rgb(fill) + (255,))
    return im.resize((width, height), Image.LANCZOS)


def _text_width(text: str, font) -> int:
    from tkinter import font as tkfont
    try:
        return tkfont.Font(font=font).measure(text)
    except Exception:
        return len(text) * 8


def _parent_bg(master) -> str:
    """Best-effort background colour of a parent widget (ttk style lookup first)."""
    try:
        style = master.cget("style")
        val = ttk.Style(master).lookup(style, "background")
        if val:
            return val
    except Exception:
        pass
    try:
        return master.cget("bg") or PANEL
    except Exception:
        return PANEL


class _LegacyPillButton(tk.Label):
    """iOS pill button: drop-in for ttk.Button(text=, command=, style=, width=).

    style 'Accent.TButton' -> filled system-blue; anything else -> tertiary fill.
    Supports .state(['disabled']) / .state(['!disabled']), .invoke() and
    .configure(text=...) like ttk.
    """

    def __init__(self, master, text: str = "", command=None, style=None, width=None, **_kw):
        self._text = text or ""
        self._command = command
        self._accent = style == "Accent.TButton"
        self._small = style == "Small.TButton"
        self._width_chars = width
        self._disabled = False
        self._hover = False
        self._pressed = False
        super().__init__(master, bg=_parent_bg(master), font=FONT_SEMIBOLD,
                         cursor="hand2" if _kw.get("cursor") is None else _kw.get("cursor"))
        self._h = 22 if self._small else 30
        self._redraw()
        self.bind("<Enter>", lambda e: (setattr(self, "_hover", True), self._redraw()))
        self.bind("<Leave>", lambda e: (setattr(self, "_hover", False), setattr(self, "_pressed", False), self._redraw()))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)

    def _size(self):
        tw = _text_width(self._text, FONT_SEMIBOLD)
        if self._width_chars:
            tw = max(tw, self._width_chars * _text_width("0", FONT_SEMIBOLD))
        return max(28, tw + (16 if self._small else 28)), self._h

    def _fill_fg(self):
        pal = _PAL
        if self._disabled:
            return (pal["TRACK"], pal["DISABLED_FG"]) if not self._accent else (pal["HOVER"], "#ffffff")
        if self._pressed:
            return (pal["PRESSED"], "#ffffff") if self._accent else (pal["HOVER"], pal["FG"])
        if self._accent:
            return (pal["ACCENT"], "#ffffff")
        return (pal["HOVER"] if self._hover else pal["TRACK"], pal["FG"])

    def _redraw(self):
        fill, fg = self._fill_fg()
        w, h = self._size()
        im = pill_image(w, h, fill)
        self._photo = ImageTk.PhotoImage(im)
        tk.Label.configure(self, image=self._photo, text=self._text, fg=fg, compound="center")

    def _press(self, _e=None):
        if not self._disabled:
            self._pressed = True
            self._redraw()

    def _release(self, _e=None):
        was = self._pressed
        self._pressed = False
        self._redraw()
        if was and not self._disabled and self._hover:
            self.invoke()

    def invoke(self):
        if not self._disabled and self._command is not None:
            return self._command()

    def state(self, spec=None):
        if spec is None:
            return ("disabled",) if self._disabled else ()
        if "disabled" in spec:
            self._disabled = True
        elif "!disabled" in spec:
            self._disabled = False
        self._redraw()

    def configure(self, cnf=None, **kw):  # noqa: A003 - mirrors ttk configure(text=)
        if cnf is None:
            cnf = {}
        if isinstance(cnf, dict):
            kw = {**cnf, **kw}
        if "text" in kw:
            self._text = kw.pop("text") or ""
        if "command" in kw:
            self._command = kw.pop("command")
        super().configure(**kw)
        if self._text is not None:
            self._redraw()
        return ""

    config = configure


class _LegacySwitch(ttk.Frame):
    """iOS switch (green when on) with a text label: drop-in for ttk.Checkbutton.

    style containing 'Engine' makes the label bold and uses the accent colour when on.
    """

    def __init__(self, master, text: str = "", variable=None, command=None, style=None, **_kw):
        super().__init__(master, style="TFrame")
        self._command = command
        self._engine = bool(style and "Engine" in style)
        self.variable = variable if variable is not None else tk.BooleanVar(value=False)
        self._disabled = False
        self._img_lbl = tk.Label(self, bg=PANEL, cursor="hand2", highlightthickness=0, bd=0)
        self._img_lbl.pack(side="left")
        self._txt = ttk.Label(self, text=text, font=FONT_BOLD if self._engine else FONT)
        self._txt.pack(side="left", padx=(6, 0))
        for w in (self._img_lbl, self._txt):
            w.bind("<ButtonPress-1>", lambda e: self._toggle())
        self.variable.trace_add("write", lambda *_: self._redraw())
        self._redraw()

    def _switch_image(self, on):
        from PIL import Image, ImageDraw
        w, h, ss = 51, 31, 4
        im = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        track = _PAL["DISABLED_FG"] if self._disabled else (_PAL["ACCENT"] if on else _PAL["TRACK"])
        d.rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=h * ss // 2, fill=_rgb(track) + (255,))
        knob = 27 * ss
        x = (w - 2 - 27) * ss if on else 2 * ss
        d.ellipse([x + 3 * ss // 2, ss * 1, x + 3 * ss // 2 + knob - ss, ss * 1 + knob - ss], fill=(0, 0, 0, 60))
        d.ellipse([x, ss // 2, x + knob, ss // 2 + knob], fill=(255, 255, 255, 255))
        return im.resize((w, h), Image.LANCZOS)

    def _redraw(self):
        on = bool(self.variable.get())
        self._photo = ImageTk.PhotoImage(self._switch_image(on))
        self._img_lbl.configure(image=self._photo)
        self._txt.configure(foreground=_PAL["MUTED"] if self._disabled else _PAL["FG"])

    def _toggle(self):
        if self._disabled:
            return
        self.variable.set(not bool(self.variable.get()))
        if self._command is not None:
            self._command()

    def invoke(self):
        self._toggle()

    def state(self, spec=None):
        if spec is None:
            return ("disabled",) if self._disabled else ()
        if "disabled" in spec:
            self._disabled = True
        elif "!disabled" in spec:
            self._disabled = False
        self._redraw()


class _LegacySegmentedControl(ttk.Frame):
    """iOS segmented control: a TRACK-coloured track with a pill segment per value.

    Values may be plain labels or (display, value) pairs."""

    def __init__(self, master, values, variable=None, command=None, **_kw):
        super().__init__(master, style="TFrame")
        self._pairs = [(v, v) if not isinstance(v, tuple) else v for v in values]
        self.values = [val for _disp, val in self._pairs]
        self.variable = variable if variable is not None else tk.StringVar(
            value=self.values[0] if self.values else "")
        self._command = command
        self._segs = []
        track = tk.Frame(self, bg=TRACK, highlightthickness=0, bd=0)
        track.pack(padx=2, pady=2)
        self._track = track
        for disp, val in self._pairs:
            lbl = tk.Label(track, bg=TRACK, font=FONT_SEMIBOLD, cursor="hand2", highlightthickness=0, bd=0)
            lbl.pack(side="left", padx=1, pady=2)
            lbl.bind("<ButtonPress-1>", lambda e, v=val: self.set(v))
            self._segs.append((disp, val, lbl))
        self.variable.trace_add("write", lambda *_: self._redraw())
        self._redraw()

    def _redraw(self):
        cur = self.variable.get()
        for disp, val, lbl in self._segs:
            sel = val == cur
            w = max(44, _text_width(str(disp), FONT_SEMIBOLD) + 24)
            im = pill_image(w, 24, SEG_SEL if sel else TRACK)
            lbl._photo = ImageTk.PhotoImage(im)
            lbl.configure(image=lbl._photo, text=str(disp), compound="center",
                          foreground=FG if sel else MUTED)

    def set(self, value):
        if self.variable.get() != value:
            self.variable.set(value)
        self._redraw()
        if self._command is not None:
            self._command()

    def get(self):
        return self.variable.get()


def _ctk_bg(master) -> tuple:
    """(light, dark) parent background for CTk transparent corners."""
    role = "PANEL"
    try:
        if "Bar" in str(master.cget("style")):
            role = "BG"
    except Exception:
        pass
    return (THEMES["light"][role], THEMES["dark"][role])


def _ctk_pair(key: str) -> tuple:
    return (THEMES["light"][key], THEMES["dark"][key])


def _state_shim(widget: tk.Misc, spec=None):
    """ttk-style state(['disabled']) shim for CTk widgets."""
    if spec is None:
        cur = getattr(widget, "_state", "normal")
        return ("disabled",) if str(cur) == tk.DISABLED else ()
    if "disabled" in spec:
        widget.configure(state="disabled")
    elif "!disabled" in spec:
        widget.configure(state="normal")


if _ctk is not None:                            # preferred: CustomTkinter widgets, same public API
    class PillButton(_ctk.CTkButton):
        """PillButton(text=, command=, style=, width=) backed by CTkButton."""

        def __init__(self, master, text: str = "", command=None, style=None, width=None, **_kw):
            accent = style == "Accent.TButton"
            small = style == "Small.TButton"
            tw = _text_width(text or "", FONT_SEMIBOLD) + (16 if small else 28)
            if width:
                tw = max(tw, int(width) * _text_width("0", FONT_SEMIBOLD) + (16 if small else 28))
            kw = dict(text=text or "", command=command, width=max(28, tw), height=22 if small else 30,
                      corner_radius=15, font=FONT_SEMIBOLD, bg_color=_ctk_bg(master),
                      text_color=("#ffffff", "#ffffff") if accent else _ctk_pair("FG"),
                      text_color_disabled=_ctk_pair("DISABLED_FG"))
            if accent:
                kw.update(fg_color=_ctk_pair("ACCENT"), hover_color=_ctk_pair("PRESSED"))
            else:
                kw.update(fg_color=_ctk_pair("TRACK"), hover_color=_ctk_pair("HOVER"))
            super().__init__(master, **kw)

        def state(self, spec=None):
            return _state_shim(self, spec)

        def _redraw(self):                      # theme walker hook; CTk appearance mode handles colours
            pass

    class Switch(_ctk.CTkSwitch):
        """Switch(text=, variable=, command=, style=) backed by CTkSwitch."""

        def __init__(self, master, text: str = "", variable=None, command=None, style=None, **_kw):
            self.variable = variable if variable is not None else tk.BooleanVar(value=False)
            engine = bool(style and "Engine" in style)
            kw = dict(text=text, variable=self.variable, command=command, onvalue=1, offvalue=0,
                      font=FONT_BOLD if engine else FONT, bg_color=_ctk_bg(master),
                      text_color=_ctk_pair("FG"), text_color_disabled=_ctk_pair("DISABLED_FG"))
            if engine:
                kw["progress_color"] = _ctk_pair("ACCENT")
            super().__init__(master, **kw)

        def state(self, spec=None):
            return _state_shim(self, spec)

        def invoke(self):
            self.toggle()

        def _redraw(self):
            pass

    class SegmentedControl(_ctk.CTkSegmentedButton):
        """SegmentedControl(values, variable, command) backed by CTkSegmentedButton.

        Values may be plain labels or (display, value) pairs."""

        def __init__(self, master, values, variable=None, command=None, **_kw):
            self._pairs = [(v, v) if not isinstance(v, tuple) else v for v in values]
            self.values = [val for _d, val in self._pairs]
            self._to_disp = {val: disp for disp, val in self._pairs}
            self._to_val = {disp: val for disp, val in self._pairs}
            self.variable = variable if variable is not None else tk.StringVar(
                value=self.values[0] if self.values else "")
            self._user_command = command
            self._command = command  # CTk overwrites this in super().__init__; restored below
            self._syncing = False
            cur = self._to_disp.get(self.variable.get(), self._pairs[0][0] if self._pairs else "")
            self._disp_var = tk.StringVar(value=cur)
            super().__init__(master, values=[d for d, _v in self._pairs], variable=self._disp_var,
                             command=self._on_ctk, font=FONT_SEMIBOLD, bg_color=_ctk_bg(master),
                             height=28, corner_radius=15)
            self.variable.trace_add("write", lambda *_: self._sync_from_user())

        def _on_ctk(self, disp=None):
            if self._syncing:
                return
            val = self._to_val.get(disp if disp is not None else self._disp_var.get())
            if val is None:
                return
            if self.variable.get() != val:
                self.variable.set(val)          # trace syncs the CTk selection back
            if self._user_command is not None:
                self._user_command()

        def _sync_from_user(self, *_a):
            if self._syncing:
                return
            disp = self._to_disp.get(self.variable.get())
            if disp is not None and disp != self._disp_var.get():
                self._syncing = True
                try:
                    super().set(disp)
                finally:
                    self._syncing = False

        def set(self, value, from_variable_callback: bool = False, from_button_callback: bool = False):
            # CTkSegmentedButton calls set() internally with these flags; delegate
            # those to CTk (its command callback then reaches _on_ctk exactly once).
            if from_variable_callback or from_button_callback:
                return super().set(value, from_variable_callback=from_variable_callback,
                                   from_button_callback=from_button_callback)
            if self.variable.get() != value:
                self.variable.set(value)
            else:
                self._sync_from_user()
            if self._user_command is not None:
                self._user_command()

        def get(self):
            return self.variable.get()

        def _redraw(self):                      # colours follow CTk appearance mode; re-sync selection
            self._syncing = True
            try:
                disp = self._to_disp.get(self.variable.get())
                if disp is not None:
                    super().set(disp)
            finally:
                self._syncing = False
else:                                           # dependency missing: hand-drawn PIL widgets above
    PillButton = _LegacyPillButton
    Switch = _LegacySwitch
    SegmentedControl = _LegacySegmentedControl


def tab_icon(kind: str, color: str):
    """32x32 glyph icon drawn with PIL (filled shapes, transparent bg).

    Monochrome in `color`; 'play' knocks its triangle out to transparent so the
    tile background shows through. Kinds: wand, eraser, play, pause, folder,
    save, undo, redo."""
    from PIL import Image, ImageDraw
    import math
    ss = 4
    S = 32 * ss
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    col = _rgb(color) + (255,)
    clear = (0, 0, 0, 0)
    def P(x, y):
        return (x * ss, y * ss)
    if kind == "play":
        d.rounded_rectangle([4 * ss, 4 * ss, 28 * ss - 1, 28 * ss - 1], radius=8 * ss, fill=col)
        d.polygon([P(13, 10), P(13, 22), P(23, 16)], fill=clear)
    elif kind == "min":
        d.line([P(7, 16), P(25, 16)], fill=col, width=4 * ss)
    elif kind == "max":
        d.rounded_rectangle([8 * ss, 8 * ss, 24 * ss, 24 * ss], radius=3 * ss, outline=col, width=3 * ss)
    elif kind == "restore":
        d.rounded_rectangle([6 * ss, 6 * ss, 19 * ss, 19 * ss], radius=3 * ss, outline=col, width=3 * ss)
        d.rounded_rectangle([13 * ss, 13 * ss, 26 * ss, 26 * ss], radius=3 * ss, outline=col, width=3 * ss)
    elif kind == "close":
        d.line([P(9, 9), P(23, 23)], fill=col, width=4 * ss)
        d.line([P(23, 9), P(9, 23)], fill=col, width=4 * ss)
    elif kind == "pause":
        d.rounded_rectangle([8 * ss, 7 * ss, 14 * ss, 25 * ss], radius=3 * ss, fill=col)
        d.rounded_rectangle([18 * ss, 7 * ss, 24 * ss, 25 * ss], radius=3 * ss, fill=col)
    elif kind == "eraser":
        d.polygon([P(8, 18), P(13, 9), P(22, 9), P(27, 17), P(22, 24), P(12, 24)], fill=col)
        d.line([P(10, 16), P(25, 16)], fill=clear, width=4 * ss)
    elif kind == "folder":
        d.polygon([P(4, 10), P(11, 10), P(13, 13), P(28, 13), P(28, 24), P(4, 24)],
                  outline=col, width=3 * ss)
    elif kind == "save":
        d.line([P(16, 5), P(16, 19)], fill=col, width=3 * ss)
        d.polygon([P(10, 15), P(22, 15), P(16, 24)], fill=col)
        d.line([P(5, 27), P(27, 27)], fill=col, width=3 * ss)
    elif kind in ("undo", "redo"):
        flip = kind == "redo"
        def M(x, y):
            return P(32 - x if flip else x, y)
        d.arc([7 * ss, 7 * ss, 25 * ss, 25 * ss], start=200 if not flip else 210,
              end=520 if not flip else 170, fill=col, width=3 * ss)
        if not flip:
            d.polygon([P(4, 14), P(12, 11), P(10, 19)], fill=col)
        else:
            d.polygon([P(28, 14), P(20, 11), P(22, 19)], fill=col)
    else:                                           # wand (default)
        d.polygon([P(5, 27), P(19, 13), P(21, 15), P(8, 28)], fill=col)
        cx, cy = 22 * ss, 9 * ss
        pts = []
        for i in range(8):
            r = (6 if i % 2 == 0 else 2.4) * ss
            a = math.pi / 2 + i * math.pi / 4
            pts.append((cx + r * math.cos(a), cy - r * math.sin(a)))
        d.polygon(pts, fill=col)
        d.line([P(7, 5), P(11, 5)], fill=col, width=2 * ss)
        d.line([P(9, 3), P(9, 7)], fill=col, width=2 * ss)
        d.ellipse([26 * ss, 16 * ss, 29 * ss, 19 * ss], fill=col)
        d.ellipse([4 * ss, 12 * ss, 6 * ss, 14 * ss], fill=col)
    return im.resize((32, 32), Image.LANCZOS)


class IconTabBar(ttk.Frame):
    """Icon-tile tab switcher: a TRACK-coloured track of pill tiles, each with an
    icon over a small label. Clicking a tile sets the variable and calls
    command(value); setting the variable programmatically only redraws."""

    def __init__(self, master, items, variable=None, command=None, **_kw):
        super().__init__(master, style="TFrame")
        self._items = list(items)                 # [(value, label, icon_kind)]
        self.variable = variable if variable is not None else tk.StringVar(
            value=self._items[0][0] if self._items else "")
        self._command = command
        self._track = tk.Frame(self, bg=BG, highlightthickness=0, bd=0)
        self._track.pack(padx=2, pady=2)
        self._tiles = []
        for value, label, icon in self._items:
            w = max(84, _text_width(label, FONT_BOLD) + 20)   # pill must contain its label
            cv = tk.Canvas(self._track, width=w, height=54, bg=BG, highlightthickness=0, bd=0,
                           cursor="hand2")
            cv.pack(side="left", padx=2, pady=2)
            cv.bind("<ButtonPress-1>", lambda e, v=value: self._activate(v))
            self._tiles.append((value, label, icon, cv, w))
        self.variable.trace_add("write", lambda *_: self._redraw())
        self._redraw()

    def _activate(self, value):
        if self.variable.get() != value:
            self.variable.set(value)
            if self._command is not None:
                self._command(value)

    def _redraw(self):
        cur = self.variable.get()
        for value, label, icon, cv, w in self._tiles:
            sel = value == cur
            fill = SEG_SEL if sel else TRACK
            fg = FG if sel else MUTED
            cv.delete("all")
            cv._photo = ImageTk.PhotoImage(pill_image(w, 54, fill))
            cv._icon = ImageTk.PhotoImage(tab_icon(icon, fg))
            cv.create_image(w // 2, 27, image=cv._photo)
            cv.create_image(w // 2, 18, image=cv._icon)
            cv.create_text(w // 2, 45, text=label, fill=fg, font=FONT_BOLD if sel else FONT_SMALL)

    def get(self):
        return self.variable.get()


class Disclosure(ttk.Frame):
    """Collapsible section for secondary options: a clickable header row
    (▸/▾ + title) and a body that is packed only while open."""

    def __init__(self, master, title: str, open: bool = False, **kw):
        super().__init__(master, style="TFrame", **kw)
        self._open = bool(open)
        self._title = title
        self._hdr = ttk.Label(self, text="", style="Header.TLabel", cursor="hand2")
        self._hdr.pack(side="top", anchor="w")
        self.body = ttk.Frame(self, style="TFrame")
        if self._open:
            self.body.pack(side="top", fill="x")
        self._hdr.bind("<ButtonPress-1>", lambda e: self.toggle())
        self._sync_hdr()

    def _sync_hdr(self):
        self._hdr.configure(text=("▾ " if self._open else "▸ ") + self._title)

    def toggle(self) -> bool:
        self._open = not self._open
        if self._open:
            self.body.pack(side="top", fill="x")
        else:
            self.body.pack_forget()
        self._sync_hdr()
        return self._open

    def is_open(self) -> bool:
        return self._open


class Worker:
    """Runs callables on daemon threads; delivers results on the Tk thread via polling."""

    def __init__(self, root: tk.Misc, on_error):
        self.root = root
        self.q: queue.Queue = queue.Queue()
        self.active = 0
        self.on_error = on_error
        self.after_callback = None  # called after each delivered result
        self.root.after(30, self._poll)

    def submit(self, fn, on_done, on_error=None) -> None:
        self.active += 1

        def run():
            try:
                self.q.put((on_done, fn(), None, on_error))
            except BaseException as e:  # delivered to the Tk thread
                self.q.put((None, None, (e, traceback.format_exc()), on_error))

        threading.Thread(target=run, daemon=True).start()

    def _poll(self) -> None:
        try:
            while True:
                on_done, res, err, on_error = self.q.get_nowait()
                self.active -= 1
                try:
                    if err is None:
                        on_done(res)
                    elif on_error is not None:
                        on_error(err)
                    else:
                        self.on_error(err)
                except Exception:
                    self.root.report_callback_exception(*sys.exc_info())
                if self.after_callback is not None:
                    self.after_callback()
        except queue.Empty:
            pass
        try:
            self.root.after(30, self._poll)
        except tk.TclError:
            pass


# --------------------------------------------------------------------------
# ZoomView
# --------------------------------------------------------------------------
class ZoomView(ttk.Frame):
    """Canvas showing an RGBA array with zoom-at-cursor, panning and a checkerboard."""

    LEVELS = [1 / 16, 1 / 12, 1 / 8, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 1, 1.5, 2, 3, 4, 5, 6, 8,
              10, 12, 16, 20, 24, 32, 40, 48, 64]

    def __init__(self, master, app, title: str):
        super().__init__(master)
        self.app = app
        self.title_var = tk.StringVar(value=title)
        ttk.Label(self, textvariable=self.title_var, style="Header.TLabel").pack(side="top", anchor="w", padx=4, pady=(2, 2))
        self.canvas = tk.Canvas(self, bg=CANVAS_BG, highlightthickness=1, highlightbackground=BORDER,
                                highlightcolor=ACCENT, cursor="crosshair")
        self.canvas.pack(side="top", fill="both", expand=True)
        self.arr: np.ndarray | None = None
        self.zoom = 1.0
        self.ox = 0.0  # image x at canvas left edge
        self.oy = 0.0
        self._photo = None
        self._pan_start = None
        self._need_fit = False
        self._render_pending = False
        self._placed = None  # (x0, y0, xmap, ymap, sx0, sy0) of the last render
        self.placeholder = "Open an image (Ctrl+O)"
        c = self.canvas
        c.bind("<Configure>", self._on_configure)
        c.bind("<MouseWheel>", self._on_wheel)
        c.bind("<Button-4>", lambda e: self._wheel_step(e, 1))
        c.bind("<Button-5>", lambda e: self._wheel_step(e, -1))
        for b in ("2", "3"):
            c.bind(f"<ButtonPress-{b}>", self._pan_begin)
            c.bind(f"<B{b}-Motion>", self._pan_move)
            c.bind(f"<ButtonRelease-{b}>", self._pan_end)
        c.bind("<ButtonPress-1>", self._left_press)
        c.bind("<B1-Motion>", self._left_motion)
        c.bind("<ButtonRelease-1>", self._pan_end)
        c.bind("<Motion>", self._on_motion)
        c.bind("<Leave>", lambda e: self.app.on_hover(self, None, None))

    # ---- public ----
    def set_image(self, arr: np.ndarray | None, fit: bool = False) -> None:
        old = None if self.arr is None else self.arr.shape[:2]
        self.arr = arr
        if arr is not None and (fit or old != arr.shape[:2]):
            self.fit()
        else:
            self.request_render()

    def image_size(self):
        return None if self.arr is None else self.arr.shape[:2]

    def fit(self, notify: bool = True) -> None:
        if self.arr is None:
            self.request_render()
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 4 or ch < 4:
            self._need_fit = True
            return
        self._need_fit = False
        h, w = self.arr.shape[:2]
        z = min(cw / w, ch / h) * 0.96
        if z >= 1:
            z = float(math.floor(z))
        self.zoom = max(self.LEVELS[0], min(self.LEVELS[-1], z))
        self.ox = (w - cw / self.zoom) / 2
        self.oy = (h - ch / self.zoom) / 2
        self.request_render()
        if notify:
            self.app.on_view_change(self)

    def copy_view(self, other: "ZoomView") -> None:
        self.zoom, self.ox, self.oy = other.zoom, other.ox, other.oy
        self._need_fit = False
        self.request_render()

    def canvas_to_image(self, sx: float, sy: float):
        """Image pixel under canvas point - exactly the pixel render() drew there."""
        p = self._placed
        if p is not None and self.arr is not None:
            x0, y0, xmap, ymap, sx0, sy0 = p
            cx, cy = int(math.floor(sx)) - sx0, int(math.floor(sy)) - sy0
            if 0 <= cx < len(xmap) and 0 <= cy < len(ymap):
                return x0 + int(xmap[cx]), y0 + int(ymap[cy])
        return int(math.floor(self.ox + sx / self.zoom)), int(math.floor(self.oy + sy / self.zoom))

    def request_render(self) -> None:
        if not self._render_pending:
            self._render_pending = True
            self.after_idle(self.render)

    def render(self) -> None:
        self._render_pending = False
        c = self.canvas
        c.delete("all")
        self._placed = None
        cw, ch = c.winfo_width(), c.winfo_height()
        if self.arr is None:
            c.create_text(cw // 2, ch // 2, text=self.placeholder, fill=MUTED, font=("Segoe UI", 11))
            self._photo = None
            return
        h, w = self.arr.shape[:2]
        z = self.zoom
        x0, y0 = max(0, int(math.floor(self.ox))), max(0, int(math.floor(self.oy)))
        x1, y1 = min(w, int(math.ceil(self.ox + cw / z))), min(h, int(math.ceil(self.oy + ch / z)))
        if x1 <= x0 or y1 <= y0:
            self._photo = None
            return
        sx0, sy0 = int(round((x0 - self.ox) * z)), int(round((y0 - self.oy) * z))
        sx1, sy1 = int(round((x1 - self.ox) * z)), int(round((y1 - self.oy) * z))
        tw, th = max(1, sx1 - sx0), max(1, sy1 - sy0)
        crop = self.arr[y0:y1, x0:x1]
        im = Image.fromarray(np.ascontiguousarray(crop), "RGBA").resize((tw, th), Image.NEAREST)
        if crop[..., 3].min() < 255:
            xs = (np.arange(tw) + sx0) // 8
            ys = (np.arange(th) + sy0) // 8
            m = ((ys[:, None] + xs[None, :]) & 1).astype(np.uint8)
            lut = np.array([CHECK_A + (255,), CHECK_B + (255,)], np.uint8)
            im = Image.alpha_composite(Image.fromarray(lut[m], "RGBA"), im)
        self._photo = ImageTk.PhotoImage(im.convert("RGB"))
        c.create_image(sx0, sy0, anchor="nw", image=self._photo)
        # record which source column/row PIL drew at each screen column/row
        xmap = np.asarray(Image.fromarray(np.arange(x1 - x0, dtype=np.int32)[None, :], "I")
                          .resize((tw, 1), Image.NEAREST))[0]
        ymap = np.asarray(Image.fromarray(np.arange(y1 - y0, dtype=np.int32)[None, :], "I")
                          .resize((th, 1), Image.NEAREST))[0]
        self._placed = (x0, y0, xmap, ymap, sx0, sy0)

    # ---- events ----
    def _on_configure(self, _e) -> None:
        if self._need_fit:
            self.fit()
        else:
            self.request_render()

    def _clamp(self) -> None:
        if self.arr is None:
            return
        h, w = self.arr.shape[:2]
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        m = 32 / self.zoom
        self.ox = min(max(self.ox, -cw / self.zoom + m), w - m)
        self.oy = min(max(self.oy, -ch / self.zoom + m), h - m)

    def _on_wheel(self, e) -> None:
        self._wheel_step(e, 1 if e.delta > 0 else -1)

    def _wheel_step(self, e, direction: int) -> None:
        if self.arr is None:
            return
        z = self.zoom
        if direction > 0:
            cands = [l for l in self.LEVELS if l > z * 1.001]
            nz = cands[0] if cands else z
        else:
            cands = [l for l in self.LEVELS if l < z / 1.001]
            nz = cands[-1] if cands else z
        if nz == z:
            return
        ix, iy = self.ox + e.x / z, self.oy + e.y / z
        self.zoom = nz
        self.ox, self.oy = ix - e.x / nz, iy - e.y / nz
        self._clamp()
        self.request_render()
        self.app.on_view_change(self)
        self._on_motion(e)

    def _pan_begin(self, e) -> None:
        self._pan_start = (e.x, e.y, self.ox, self.oy)
        self.canvas.configure(cursor="fleur")

    def _pan_move(self, e) -> None:
        if not self._pan_start:
            return
        x, y, ox, oy = self._pan_start
        self.ox = ox - (e.x - x) / self.zoom
        self.oy = oy - (e.y - y) / self.zoom
        self._clamp()
        self.request_render()
        self.app.on_view_change(self)

    def _pan_end(self, _e) -> None:
        self._pan_start = None
        self.canvas.configure(cursor="fleur" if self.app.space_down else "crosshair")

    def _left_press(self, e) -> None:
        self.canvas.focus_set()
        if self.app.space_down:
            self._pan_begin(e)
            return
        if self.arr is None:
            return
        ix, iy = self.canvas_to_image(e.x, e.y)
        h, w = self.arr.shape[:2]
        if 0 <= ix < w and 0 <= iy < h:
            self.app.on_pick(self, ix, iy, e.state)

    def _left_motion(self, e) -> None:
        if self._pan_start:
            self._pan_move(e)

    def _on_motion(self, e) -> None:
        if self.arr is None:
            return
        ix, iy = self.canvas_to_image(e.x, e.y)
        h, w = self.arr.shape[:2]
        if 0 <= ix < w and 0 <= iy < h:
            self.app.on_hover(self, ix, iy)
        else:
            self.app.on_hover(self, None, None)
