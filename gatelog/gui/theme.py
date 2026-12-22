"""Colours, fonts and sizes used by every page: concrete, asphalt and barrier red."""
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

CONCRETE, PANEL, ASPHALT, RAIL = "#E3E5E1", "#F8F8F5", "#23282D", "#30373D"
INK, MUTED, LINE = "#1C2024", "#5F666B", "#C6C9C3"
RED, GREEN, AMBER, BLUE = "#C2312A", "#1E7446", "#9A6200", "#2B5F8F"
PLATE_BLACK, PLATE_WHITE = "#121316", "#F4F4F0"

SIGN, TEXT, MONO = "Bahnschrift", "Segoe UI", "Consolas"  # Bahnschrift is the road-sign typeface
_scale = 1.0


def setup(root):
    """Pick fonts that exist on this PC and style the ttk widgets."""
    global SIGN, TEXT, MONO, _scale
    _scale = max(1.0, root.winfo_fpixels("1i") / 96)
    families = set(tkfont.families(root))
    SIGN = SIGN if SIGN in families else "Arial"
    TEXT = TEXT if TEXT in families else "Arial"
    MONO = MONO if MONO in families else "Courier New"
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=PANEL, foreground=INK, font=(TEXT, 10))
    style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=INK, borderwidth=0,
                    rowheight=px(26), font=(TEXT, 10))
    style.configure("Treeview.Heading", background=CONCRETE, foreground=MUTED, font=(TEXT, 9), relief="flat", padding=px(4))
    style.map("Treeview", background=[("selected", ASPHALT)], foreground=[("selected", PLATE_WHITE)])
    style.map("Treeview.Heading", background=[("active", LINE)])
    style.configure("TScrollbar", background=LINE, troughcolor=PANEL, bordercolor=PANEL, arrowcolor=MUTED, relief="flat")
    style.configure("Horizontal.TProgressbar", background=GREEN, troughcolor=CONCRETE, bordercolor=CONCRETE,
                    lightcolor=GREEN, darkcolor=GREEN)


def px(n):
    """Sizes are designed at 100% screen scaling."""
    return int(round(n * _scale))


def label(parent, text="", size=10, color=INK, bold=False, sign=False, **options):
    return tk.Label(parent, text=text, bg=options.pop("bg", parent.cget("bg")), fg=color,
                    font=(SIGN if sign else TEXT, size, "bold" if bold else "normal"), **options)


def button(parent, text, command, kind="plain"):
    back, front, over = {"plain": ("#DDE0DB", INK, LINE), "primary": (GREEN, "#FFFFFF", "#175C37"),
                         "dark": (ASPHALT, PLATE_WHITE, RAIL)}[kind]
    b = tk.Button(parent, text=text, command=command, bg=back, fg=front, activebackground=over, activeforeground=front,
                  disabledforeground="#9BA09F", relief="flat", bd=0, cursor="hand2", padx=px(14), pady=px(6),
                  font=(TEXT, 10, "bold" if kind == "primary" else "normal"), highlightthickness=px(2),
                  highlightbackground=back, highlightcolor=BLUE)
    b.bind("<Return>", lambda event: b.invoke())
    return b
