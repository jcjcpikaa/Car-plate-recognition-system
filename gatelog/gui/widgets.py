"""Reusable parts of the window: picture view, number plate, boom barrier, tables and bars."""
import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

from .. import checks
from ..imaging import to_uint8
from . import theme
from .theme import label, px


class PictureView(tk.Canvas):
    """Shows an array or PIL picture as large as it fits, with outlines drawn on top."""

    def __init__(self, parent, empty="", on_click=None, sharp=False, **options):
        super().__init__(parent, bg=options.pop("bg", "#D5D8D3"), highlightthickness=0, width=px(options.pop("width", 200)),
                         height=px(options.pop("height", 130)), **options)
        self.empty, self.on_click, self.sharp = empty, on_click, sharp
        self.picture = self.photo = None
        self.outlines, self.origin, self.zoom = [], (0, 0), 1.0
        self.bind("<Configure>", lambda event: self.draw())
        if on_click:
            self.configure(cursor="crosshair")
            self.bind("<Button-1>", self._click)

    def show(self, picture, outlines=()):
        """outlines: list of (points, colour, line width) in picture coordinates."""
        if isinstance(picture, np.ndarray):
            if picture.dtype == bool:
                picture = np.where(picture, 255, 0).astype(np.uint8)
            picture = Image.fromarray(picture)
        self.picture, self.outlines = picture, list(outlines)
        self.draw()

    def draw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 5 or h < 5:
            return
        if self.picture is None:
            self.create_text(w / 2, h / 2, text=self.empty, fill=theme.MUTED, width=w - px(30), justify="center",
                             font=(theme.TEXT, 11))
            return
        self.zoom = min(w / self.picture.width, h / self.picture.height)
        size = (max(1, round(self.picture.width * self.zoom)), max(1, round(self.picture.height * self.zoom)))
        self.origin = ((w - size[0]) / 2, (h - size[1]) / 2)
        how = Image.Resampling.NEAREST if self.sharp and self.zoom > 1 else Image.Resampling.BICUBIC if self.zoom > 1 \
            else Image.Resampling.LANCZOS
        self.photo = ImageTk.PhotoImage(self.picture.resize(size, how))
        self.create_image(*self.origin, image=self.photo, anchor="nw")
        for points, colour, width in self.outlines:
            flat = [v for x, y in points for v in (self.origin[0] + x * self.zoom, self.origin[1] + y * self.zoom)]
            self.create_polygon(flat, outline=colour, fill="", width=px(width))

    def _click(self, event):
        if self.picture is None:
            return
        x, y = int((event.x - self.origin[0]) / self.zoom), int((event.y - self.origin[1]) / self.zoom)
        if 0 <= x < self.picture.width and 0 <= y < self.picture.height:
            self.on_click(x, y)


class Panel(tk.Frame):
    """A light panel with an optional heading."""

    def __init__(self, parent, title=None, **options):
        super().__init__(parent, bg=theme.PANEL, highlightbackground=theme.LINE, highlightthickness=1, **options)
        if title:
            label(self, title, 11, sign=True).pack(anchor="w", padx=px(14), pady=(px(10), px(4)))


class Figure(Panel):
    """A picture with its heading and one line of explanation."""

    def __init__(self, parent, title, sharp=False, on_click=None):
        super().__init__(parent, title)
        self.caption = label(self, "", 9, theme.MUTED, anchor="w", justify="left")
        self.caption.pack(side="bottom", fill="x", padx=px(14), pady=(px(4), px(8)))
        self.view = PictureView(self, sharp=sharp, on_click=on_click)
        self.view.pack(fill="both", expand=True, padx=px(10))
        self.bind("<Configure>", lambda event: self.caption.config(wraplength=max(px(120), event.width - px(30))))

    def show(self, picture, caption="", outlines=()):
        self.caption.config(text=caption)
        self.view.show(picture, outlines)


class PlateSign(tk.Canvas):
    """The plate number drawn as a Malaysian number plate."""

    def __init__(self, parent, height=92):
        super().__init__(parent, bg=parent.cget("bg"), highlightthickness=0, height=px(height))
        self.text, self.state_colour = "", theme.LINE
        self.bind("<Configure>", lambda event: self.draw())

    def show(self, text, colour=None):
        self.text, self.state_colour = text, colour or theme.LINE
        self.draw()

    def draw(self):
        self.delete("all")
        w, h, m = self.winfo_width(), self.winfo_height(), px(3)
        self.create_rectangle(m, m, w - m, h - m, fill=theme.PLATE_BLACK if self.text else theme.CONCRETE,
                              outline=self.state_colour, width=px(3))
        size = 34
        while size > 12 and self._width(size) > w - px(40):
            size -= 2
        self.create_text(w / 2, h / 2, text=self.text or "No plate", fill=theme.PLATE_WHITE if self.text else theme.MUTED,
                         font=(theme.SIGN, size if self.text else 16, "bold" if self.text else "normal"))

    def _width(self, size):
        item = self.create_text(0, 0, text=self.text, font=(theme.SIGN, size, "bold"))
        box = self.bbox(item)
        self.delete(item)
        return box[2] - box[0] if box else 0


class Barrier(tk.Canvas):
    """The boom barrier. It lifts when a car is logged and comes down again by itself."""
    OPEN_ANGLE, STEP, HOLD = 66, 4, 2600

    def __init__(self, parent, height=168):
        super().__init__(parent, bg="#DADDD8", highlightthickness=0, height=px(height))
        self.angle, self.target, self.message, self._job = 0.0, 0, "Barrier closed", None
        self.bind("<Configure>", lambda event: self.draw())

    def raise_arm(self, message="Barrier open"):
        self.message, self.target = message, self.OPEN_ANGLE
        self._move(True)

    def _move(self, then_close):
        if self._job:
            self.after_cancel(self._job)
            self._job = None
        if abs(self.angle - self.target) > 0.1:
            self.angle += max(-self.STEP, min(self.STEP, self.target - self.angle))
            self.draw()
            self._job = self.after(16, lambda: self._move(then_close))
        elif then_close:
            self._job = self.after(self.HOLD, self._close)

    def _close(self):
        self.message, self.target = "Barrier closed", 0
        self._move(False)

    def draw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        ground = h - px(16)
        self.create_rectangle(0, ground, w, h, fill=theme.ASPHALT, outline="")
        for x in range(px(14), w, px(46)):
            self.create_rectangle(x, ground + px(7), x + px(24), ground + px(10), fill="#E8E6DC", outline="")
        post_x, pivot_y = px(40), ground - px(36)
        opened = self.angle > 5
        self.create_rectangle(post_x - px(15), pivot_y - px(12), post_x + px(15), ground, fill=theme.RAIL, outline="")
        self.create_oval(post_x - px(5), pivot_y + px(10), post_x + px(5), pivot_y + px(20),
                         fill="#3DBB76" if opened else "#E2483F", outline="")
        length, a, half = w - post_x - px(70), math.radians(self.angle), px(5)
        length = min(length, (pivot_y - px(8)) / max(math.sin(a), 0.05)) if opened else length
        dx, dy = math.cos(a), -math.sin(a)
        stripes = 9
        for i in range(stripes):
            s, e = length * i / stripes, length * (i + 1) / stripes
            points = []
            for along, side in ((s, -1), (e, -1), (e, 1), (s, 1)):
                points += [post_x + dx * along - dy * half * side, pivot_y + dy * along + dx * half * side]
            self.create_polygon(points, fill=theme.RED if i % 2 == 0 else "#FFFFFF", outline="")
        self.create_oval(post_x - px(8), pivot_y - px(8), post_x + px(8), pivot_y + px(8), fill=theme.ASPHALT, outline="")
        self.create_text(w - px(12), px(14), text=self.message, anchor="ne", fill=theme.GREEN if opened else theme.MUTED,
                         font=(theme.SIGN, 12))


class ReadingStrip(tk.Canvas):
    """The black-and-white plate with a box around every character, then every character with what it could
    be: "0 60%, 6 39%". The chosen one is green."""

    def __init__(self, parent, height=118):
        super().__init__(parent, bg=theme.CONCRETE, highlightthickness=0, height=px(height))
        self.columns, self.glyphs, self.cut, self.boxes, self.photos = [], [], None, [], []
        self.bind("<Configure>", lambda event: self.draw())

    def show(self, result):
        self.columns, self.glyphs, self.cut, self.boxes = [], [], None, []
        if result:
            self.cut, self.boxes = checks.cut_picture(result)
            if result.plate:
                self.columns = [(c.text, checks.shortlist(c)) for c in result.plate.reading.characters]
                self.glyphs = result.plate.glyphs
        self.draw()

    def draw(self):
        self.delete("all")
        self.photos = []  # Tkinter shows a picture only as long as someone keeps it
        w, h, m = self.winfo_width(), self.winfo_height(), px(8)
        if w < 50:
            return
        left = int(0.36 * w)
        self.create_text(m, m, text="Segmentation", anchor="nw", fill=theme.MUTED, font=(theme.TEXT, 9))
        self.create_text(left + m, m, text="What every character could be", anchor="nw", fill=theme.MUTED, font=(theme.TEXT, 9))
        top = px(28)
        if self.cut is not None:
            zoom = min((left - 2 * m) / self.cut.shape[1], (h - top - m) / self.cut.shape[0])
            y = top + (h - top - m - zoom * self.cut.shape[0]) / 2
            self._picture(np.where(self.cut, 255, 0).astype(np.uint8), zoom, m, y, "nw")
            for x0, y0, x1, y1 in self.boxes:
                self.create_rectangle(m + zoom * x0, y + zoom * y0, m + zoom * x1, y + zoom * y1, outline=theme.RED, width=px(1))
        if not self.columns:
            return
        step = min(px(76), (w - left - m) / len(self.columns))
        for number, ((char, choices), glyph) in enumerate(zip(self.columns, self.glyphs)):
            middle = left + step * (number + 0.5)
            self._picture(to_uint8(glyph * 255), min(px(34) / glyph.shape[0], (step - px(6)) / glyph.shape[1]), middle, top, "n")
            for line, (name, percent) in enumerate(choices):
                self.create_text(middle, top + px(38) + line * px(15), text=f"{name} {percent}%", anchor="n",
                                 fill=theme.GREEN if name == char else theme.INK, font=(theme.TEXT, 9, "bold" if name == char else "normal"))

    def _picture(self, array, zoom, x, y, anchor):
        size = (max(1, round(array.shape[1] * zoom)), max(1, round(array.shape[0] * zoom)))
        self.photos.append(ImageTk.PhotoImage(Image.fromarray(array).resize(size, Image.Resampling.BILINEAR)))
        self.create_image(x, y, image=self.photos[-1], anchor=anchor)


class Table(tk.Frame):
    """A simple table. columns: (heading, width, alignment)."""

    def __init__(self, parent, columns, rows=6, on_select=None):
        super().__init__(parent, bg=theme.PANEL)
        self.tree = ttk.Treeview(self, columns=list(range(len(columns))), show="headings", height=rows, selectmode="browse")
        for i, (heading, width, align) in enumerate(columns):
            self.tree.heading(i, text=heading, anchor=align)
            self.tree.column(i, width=px(width), minwidth=px(40), anchor=align)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=self._scrolled)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.tag_configure("good", foreground=theme.GREEN)
        self.tree.tag_configure("bad", foreground=theme.RED)
        self.tree.tag_configure("quiet", foreground=theme.MUTED)
        if on_select:
            self.tree.bind("<<TreeviewSelect>>", lambda event: self.tree.selection() and
                           on_select(self.tree.index(self.tree.selection()[0])))

    def _scrolled(self, first, last):
        """Show the scrollbar only when the rows do not fit."""
        if float(first) <= 0 and float(last) >= 1:
            self.bar.grid_remove()
        else:
            self.bar.grid(row=0, column=1, sticky="ns")
        self.bar.set(first, last)

    def fill(self, rows, tags=None):
        self.tree.delete(*self.tree.get_children())
        for i, row in enumerate(rows):
            self.tree.insert("", "end", values=[" " + str(v) if v not in ("", None) else "" for v in row],
                             tags=(tags[i],) if tags and tags[i] else ())


class Bars(tk.Canvas):
    """Horizontal bars for percentages: (name, value, highlighted)."""

    def __init__(self, parent, height=230):
        super().__init__(parent, bg=theme.PANEL, highlightthickness=0, height=px(height))
        self.rows = []
        self.bind("<Configure>", lambda event: self.draw())

    def show(self, rows):
        self.rows = rows
        self.draw()

    def draw(self):
        self.delete("all")
        if not self.rows:
            return
        w, name_width, value_width = self.winfo_width(), px(150), px(62)
        step = self.winfo_height() / len(self.rows)
        full = w - name_width - value_width - px(10)
        for i, (name, value, strong) in enumerate(self.rows):
            y = step * (i + 0.5)
            self.create_text(px(4), y, text=name, anchor="w", fill=theme.INK, font=(theme.TEXT, 10))
            self.create_rectangle(name_width, y - px(6), name_width + full, y + px(6), fill=theme.CONCRETE, outline="")
            self.create_rectangle(name_width, y - px(6), name_width + full * value / 100, y + px(6),
                                  fill=theme.GREEN if strong else theme.BLUE, outline="")
            self.create_text(w - px(4), y, text=f"{value:.1f} %", anchor="e", fill=theme.INK, font=(theme.TEXT, 10))


def histogram_picture(gray, threshold=None, width=512, height=200):
    """Histogram as a picture; the threshold is a red line."""
    counts = np.bincount(gray.ravel(), minlength=256).astype(float)
    top = np.sort(counts)[-4] or 1  # a few very tall peaks must not flatten the rest
    bars = np.minimum(counts / top, 1) * (height - 8)
    picture = np.full((height, 256, 3), 248, np.uint8)
    picture[np.arange(height)[:, None] >= height - bars[None, :]] = (70, 78, 85)
    picture = np.repeat(picture, width // 256, axis=1)
    if threshold is not None:
        x = int(round(threshold * (width // 256)))
        picture[:, max(0, x - 1):x + 2] = (194, 49, 42)
    return picture
