"""Page 2 - Steps: what each of the five modules did to the current photo, and a summary of the reading."""
import math
import tkinter as tk

import numpy as np

from .. import checks
from ..evaluation import load_targets
from ..features import DIRECTIONS, describe, feature_names, resize_character
from ..imaging import to_uint8
from ..pipeline import GateReader
from ..recognition import HIDDEN
from ..segmentation import MIN_GAP
from . import theme
from .theme import button, label, px
from .widgets import Figure, Panel, PictureView, Table, histogram_picture

MODULES = ["a  Enhancement", "b  Colour", "c  Segmentation", "d  Features", "e  Recognition", "Summary"]


class StepsPage(tk.Frame):
    title = "Steps"

    def __init__(self, parent, app):
        super().__init__(parent, bg=theme.CONCRETE)
        self.app, self.result = app, None
        self.use_enhancement, self.use_colour = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        bar = tk.Frame(self, bg=theme.CONCRETE)
        bar.pack(fill="x", padx=px(16), pady=(px(16), px(10)))
        self.tabs = []
        for number, name in enumerate(MODULES):
            tab = tk.Button(bar, text=name, command=lambda n=number: self.choose(n), relief="flat", bd=0, cursor="hand2",
                            font=(theme.SIGN, 12), padx=px(16), pady=px(8), highlightthickness=px(2),
                            highlightbackground=theme.CONCRETE, highlightcolor=theme.BLUE)
            tab.pack(side="left", padx=(0, px(6)))
            self.tabs.append(tab)
        self.trial = label(self, "", 10, theme.AMBER, anchor="w")
        self.body = tk.Frame(self, bg=theme.CONCRETE)
        self.body.pack(fill="both", expand=True, padx=px(16), pady=(0, px(16)))
        views = (EnhancementView, ColourView, SegmentationView, FeaturesView, RecognitionView)
        self.views = [view(self.body) for view in views] + [SummaryView(self.body, self)]
        self.again = self.views[-1].again
        self.empty = label(self.body, "Open a photo on the Gate page first. This page then shows what every step did to it.",
                           12, theme.MUTED)
        self.current = 0
        self.choose(0)

    def choose(self, number):
        self.current = number
        for i, tab in enumerate(self.tabs):
            on = i == number
            tab.config(bg=theme.ASPHALT if on else theme.PANEL, fg=theme.PLATE_WHITE if on else theme.INK,
                       activebackground=theme.RAIL if on else theme.LINE, activeforeground=theme.PLATE_WHITE if on else theme.INK)
        for view in self.views:
            view.pack_forget()
        self.empty.pack_forget()
        if self.result is None:
            self.empty.pack(pady=px(120))
            return
        self.views[number].pack(fill="both", expand=True)
        self.views[number].show(self.result)

    def show(self, result, path=None):
        """A new photo is always read with every module."""
        self.use_enhancement.set(True)
        self.use_colour.set(True)
        self.trial.pack_forget()
        self.result = result
        self.choose(self.current)

    def read_again(self):
        """Read the same photo with only the chosen modules. The Gate page keeps the normal reading, so a
        trial can never end up in the log."""
        reader = GateReader(self.app.reader.recognizer)
        reader.use_enhancement, reader.use_colour = self.use_enhancement.get(), self.use_colour.get()
        self.result = reader.read_file(self.app.path)
        without = [name for name, used in (("enhancement", reader.use_enhancement), ("the colour check", reader.use_colour)) if not used]
        self.trial.pack_forget()
        if without:
            self.trial.config(text=f"Trial: read without {' and '.join(without)}. The Gate page keeps the normal reading.")
            self.trial.pack(fill="x", padx=px(18), pady=(0, px(8)), before=self.body)
        self.choose(self.current)


class View(tk.Frame):
    """Pictures on the left, what happened and why on the right."""
    figures = ()     # headings
    columns = 2
    side_width = 330

    def __init__(self, parent):
        super().__init__(parent, bg=theme.CONCRETE)
        self.side = Panel(self, width=px(self.side_width))
        self.side.pack(side="right", fill="y", padx=(px(12), 0))
        self.side.pack_propagate(False)
        self.grid_area = tk.Frame(self, bg=theme.CONCRETE)
        self.grid_area.pack(side="left", fill="both", expand=True)
        self.shown = []
        for i, title in enumerate(self.figures):
            figure = Figure(self.grid_area, title)
            figure.grid(row=i // self.columns, column=i % self.columns, sticky="nsew", padx=px(4), pady=px(4))
            self.shown.append(figure)
        for c in range(self.columns):
            self.grid_area.columnconfigure(c, weight=1, uniform="c")
        for r in range(-(-len(self.figures) // self.columns)):
            self.grid_area.rowconfigure(r, weight=1, uniform="r")
        self.build_side()

    def heading(self, text):
        label(self.side, text, 12, sign=True).pack(anchor="w", padx=px(14), pady=(px(14), px(4)))

    def paragraph(self, text=""):
        p = label(self.side, text, 10, justify="left", anchor="w", wraplength=px(self.side_width - 32))
        p.pack(fill="x", padx=px(14), pady=(0, px(4)))
        return p

    def build_side(self):
        pass

    def show(self, result):
        raise NotImplementedError


class EnhancementView(View):
    figures = ("Grayscale photo", "After enhancement", "Histogram before", "Histogram after")

    def build_side(self):
        self.heading("Steps chosen for this photo")
        self.steps = self.paragraph()
        self.heading("Measured change")
        self.table = Table(self.side, [("Measure", 88, "w"), ("Before", 66, "e"), ("After", 66, "e"), ("Change", 76, "e")], rows=5)
        self.table.pack(fill="x", padx=px(12))
        self.heading("How to read it")
        self.paragraph("Brightness is the mean grey level and contrast is the standard deviation. Noise is the typical "
                       "distance of a pixel from the median of its neighbours. Sharpness is the average change between "
                       "neighbouring pixels. Entropy is 0 for one flat grey and 8 when all 256 grey levels are used equally.")

    def show(self, result):
        e = result.enhancement
        self.steps.config(text="\n\n".join(f"{i}. {name}\n{reason[0].upper()}{reason[1:]}."
                                          for i, (name, reason) in enumerate(e.steps, 1)) or "None: enhancement is switched off.")
        measured = [(k.capitalize(), e.before[k], e.after[k]) for k in e.before]
        measured.append(("Entropy", checks.entropy(result.gray), checks.entropy(e.image)))
        change = lambda before, after: f"{round(100 * (after - before) / before):+d} %".replace("+0 ", "0 ") if before else "-"
        self.table.fill([(name, f"{before:.1f}", f"{after:.1f}", change(before, after)) for name, before, after in measured])
        before, after, hist_before, hist_after = self.shown
        before.show(result.gray, "Y = 0.299R + 0.587G + 0.114B")
        after.show(e.image, "This picture goes to segmentation.")
        hist_before.show(histogram_picture(result.gray), "Dark on the left, bright on the right.")
        hist_after.show(histogram_picture(e.image), "A wider spread means more contrast.")


class ColourView(View):
    figures = ("Photo", "Hue H", "Saturation S", "Value V", "Neutral pixels kept", "Plate in colour")
    columns = 3
    side_width = 300

    def build_side(self):
        self.heading("Why HSV")
        self.paragraph("A Malaysian plate is white on black, or black on white for a taxi. Both are nearly colourless, so S is "
                       "low whatever the lighting. In RGB the same test needs three limits that all move with the light.")
        self.heading("What it removes")
        self.removed = self.paragraph()
        self.heading("Plate colour check")
        self.check = self.paragraph()

    def show(self, result):
        c = result.colour
        photo, hue, saturation, value, kept, plate = self.shown
        photo.show(result.rgb)
        hue.show(to_uint8(c.hsv[..., 0] / 360 * 255), "0 to 360 degrees shown as black to white. Not used, because a plate is colourless.")
        plate.show(checks.plate_picture(result), "Cut out and levelled." if result.plate else "")
        saturation.show(to_uint8(c.hsv[..., 1] * 255), "White = strong colour, black = colourless.")
        value.show(to_uint8(c.hsv[..., 2] * 255), "V = max(R, G, B).")
        kept.show(c.overlay, "Coloured pixels are darkened; characters cannot be there.")
        self.removed.config(text=f"{100 - 100 * c.neutral.mean():.1f} % of the pixels are too colourful to be part of a plate "
                                 "(S above 0.45). Segmentation ignores them.")
        if result.plate:
            gap = result.plate.source[-1].gap
            self.check.config(text=f"The dark side of the plate is {100 * gap:.0f} % darker than the bright side. A row needs at "
                                   f"least {100 * MIN_GAP:.0f} %. This is what rejects badges on the car body.")
        else:
            self.check.config(text="No row of characters had plate colours around it.")


class SegmentationView(View):
    figures = ("Stage 1: rows that look like a plate", "Stage 1: local threshold", "Stage 2: straightened plate",
               "Stage 2: basic global threshold")

    def build_side(self):
        self.heading("Two thresholds")
        self.paragraph("The whole scene is lit unevenly, so stage 1 uses a local threshold T(x, y). Inside the plate the light is "
                       "even, so stage 2 needs only one global T.")
        self.heading("Plate histogram")
        self.histogram = PictureView(self.side, height=120, bg=theme.PANEL)
        self.histogram.pack(fill="x", padx=px(12))
        self.threshold = self.paragraph()
        self.updates = Table(self.side, [("T", 60, "e"), ("Mean above", 86, "e"), ("Mean below", 86, "e"), ("New T", 64, "e")], rows=3)
        self.updates.pack(fill="x", padx=px(12))
        self.heading("Regions and cuts")
        self.regions = self.paragraph()

    def show(self, result):
        from ..segmentation import local_threshold
        rows, local, plate_view, binary_view = self.shown
        chosen = [id(r) for r in result.plate.source] if result.plate else []
        outlines = []
        read = result.plate.source if result.plate else []  # may be wider than the candidate it was found from
        for row in [*(r for r in result.candidates if id(r) not in chosen), *read]:
            x0, y0, x1, y1 = (int(v) for v in row.box)
            outlines.append(([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "#35C27A" if id(row) in chosen else "#F0A31C", 2))
        rows.show(result.enhancement.image, f"{len(result.candidates)} candidate rows. The green one was read as the plate.", outlines)
        white = result.plate.source[-1].white_on_black if result.plate else True
        mask = local_threshold(result.enhancement.image, white) & result.colour.neutral
        local.show(mask, "T(x, y) = local mean " + ("+ d, for white characters" if white else "- d, for black characters")
                   + ". d = the local standard deviation, at least 10.")
        if not result.plate:
            plate_view.show(None)
            binary_view.show(None)
            self.histogram.show(None)
            self.updates.fill([])
            self.threshold.config(text="")
            self.regions.config(text="No plate was separated.")
            return
        plate = result.plate.rows
        width = max(r.gray.shape[1] for r in plate)
        pad = lambda a: np.pad(a, ((2, 2), (0, width - a.shape[1])))
        plate_view.show(np.vstack([pad(r.gray) for r in plate]), "Levelled and made upright, with characters 48 pixels tall.")
        outlines, top = [], 2
        for r in plate:
            for x0, y0, x1, y1 in r.boxes:
                outlines.append(([(x0, y0 + top), (x1, y0 + top), (x1, y1 + top), (x0, y1 + top)], theme.RED, 2))
            top += r.gray.shape[0] + 4
        binary_view.show(np.vstack([pad(r.binary) for r in plate]), "Every red box is one character, cut in the way that reads best.", outlines)
        main = plate[-1]
        self.histogram.show(histogram_picture(main.gray, main.threshold))
        self.updates.fill([[f"{v:.1f}" for v in update] for update in checks.threshold_updates(main)])
        stricter = "" if abs(main.threshold - main.tried[-1]) < 0.05 else (
            f" A stricter T = {main.threshold:.1f} was used, because it separates the characters better. Red line = this T.")
        self.threshold.config(text=f"T = {main.tried[-1]:.1f}, found after {len(main.tried) - 1} updates from the mean grey level "
                                   f"{main.tried[0]:.1f}. " + (stricter or "Red line = T."))
        self.regions.config(text="Region growing with 8-connectivity joins the pixels, and regions that belong to the frame are left "
                                 f"out. The row can be cut in {sum(len(r.cuts) for r in plate)} places. "
                                 f"{sum(len(r.pieces) for r in plate)} pieces have the size of a character and were all tried.")


class FeaturesView(View):
    side_width = 300

    def build_side(self):
        top = Panel(self.grid_area, "Characters on this plate: choose one")
        top.pack(fill="x", padx=px(4), pady=px(4))
        self.strip = tk.Frame(top, bg=theme.PANEL)
        self.strip.pack(fill="x", padx=px(12), pady=(0, px(12)))
        everything = Panel(self.grid_area, "Region descriptors of every character")
        everything.pack(side="bottom", fill="x", padx=px(4), pady=px(4))
        names = ("Area", "Perimeter", "Compactness", "Elongation", "Width/height", "Holes")
        self.all = Table(everything, [("Character", 80, "w")] + [(name, 88, "e") for name in names], rows=4)
        self.all.pack(fill="x", padx=px(12), pady=(0, px(10)))
        pictures = tk.Frame(self.grid_area, bg=theme.CONCRETE)
        pictures.pack(fill="both", expand=True)
        self.shown = [Figure(pictures, title, sharp=True) for title in ("Resized character", "Area in a 4 x 4 grid")]
        for i, figure in enumerate(self.shown):
            figure.grid(row=0, column=i, sticky="nsew", padx=px(4), pady=px(4))
        arrows = Panel(pictures, "Gradient directions")
        arrows.grid(row=0, column=2, sticky="nsew", padx=px(4), pady=px(4))
        self.arrows = tk.Canvas(arrows, bg="#D5D8D3", highlightthickness=0, width=px(200), height=px(130))
        self.arrows.pack(fill="both", expand=True, padx=px(10))
        self.arrows.bind("<Configure>", lambda event: self.draw_arrows())
        label(arrows, "Longer line = stronger edges.", 9, theme.MUTED).pack(anchor="w", padx=px(14), pady=(px(4), px(8)))
        for c in range(3):
            pictures.columnconfigure(c, weight=1, uniform="c")
        pictures.rowconfigure(0, weight=1)
        self.heading("Region descriptors")
        self.region = Table(self.side, [("Descriptor", 130, "w"), ("Value", 90, "e")], rows=6)
        self.region.pack(fill="x", padx=px(12))
        self.heading("Normalized central moments")
        self.moments = Table(self.side, [("Moment", 130, "w"), ("Value", 90, "e")], rows=7)
        self.moments.pack(fill="x", padx=px(12), pady=(0, px(10)))
        self.histograms, self.result, self.chosen = None, None, 0

    def show(self, result):
        if result is not self.result:
            self.result, self.chosen = result, 0
        for child in self.strip.winfo_children():
            child.destroy()
        glyphs = result.plate.glyphs if result.plate else []
        for i, char in enumerate(result.text if glyphs else ""):
            on = i == self.chosen
            tk.Button(self.strip, text=char, command=lambda n=i: self.pick(n), font=(theme.SIGN, 20, "bold"), width=2, relief="flat",
                      bd=0, cursor="hand2", bg=theme.PLATE_BLACK if on else theme.CONCRETE, fg=theme.PLATE_WHITE if on else theme.INK,
                      highlightthickness=px(2), highlightbackground=theme.PANEL, highlightcolor=theme.BLUE).pack(side="left", padx=(0, px(6)))
        if not glyphs:
            label(self.strip, "No characters were cut out of this photo.", 11, theme.MUTED).pack(anchor="w")
            for figure in self.shown:
                figure.show(None)
            for table in (self.region, self.moments, self.all):
                table.fill([])
            self.histograms = None
            self.draw_arrows()
            return
        described = [describe(glyph) for glyph in glyphs]
        d = described[self.chosen]
        self.all.fill([(char, *(f"{v:.2f}" if isinstance(v, float) else v for v in one["region"].values()))
                       for char, one in zip(result.text, described)])
        self.shown[0].show(to_uint8(d["picture"] * 255), "32 x 24 pixels, so every character can be compared.")
        self.shown[1].show(to_uint8(np.kron(d["grid"], np.ones((8, 6))) * 255), "White = full of character, black = empty.")
        self.region.fill([(k.capitalize(), f"{v:.2f}" if isinstance(v, float) else v) for k, v in d["region"].items()])
        self.moments.fill([(k, f"{v:.4f}") for k, v in d["moments"].items()])
        self.histograms = d["orientation"]
        self.draw_arrows()

    def pick(self, number):
        self.chosen = number
        self.show(self.result)

    def draw_arrows(self):
        c = self.arrows
        c.delete("all")
        if self.histograms is None:
            return
        w, h = c.winfo_width(), c.winfo_height()
        size = min(w - px(4), (h - px(4)) * 0.75)  # the picture is 24 wide and 32 tall
        cell_w, cell_h = size / 4, size / 3
        left, top = (w - size) / 2, (h - 4 * cell_h) / 2
        peak = self.histograms.max() or 1
        for r in range(4):
            for col in range(4):
                x, y = left + (col + 0.5) * cell_w, top + (r + 0.5) * cell_h
                c.create_rectangle(x - cell_w / 2, y - cell_h / 2, x + cell_w / 2, y + cell_h / 2, outline="#B4B9B2", fill=theme.PANEL)
                for k in range(DIRECTIONS):
                    length = 0.46 * cell_w * self.histograms[r, col, k] / peak
                    a = math.radians(k * 360 / DIRECTIONS)
                    c.create_line(x, y, x + length * math.cos(a), y + length * math.sin(a), fill=theme.RED, width=px(2))


class RecognitionView(View):
    side_width = 330

    def build_side(self):
        self.strip = Figure(self.grid_area, "Characters read")
        self.strip.view.configure(height=px(120))
        self.strip.pack(fill="x", padx=px(4), pady=px(4))
        panel = Panel(self.grid_area, "What every character could be")
        panel.pack(fill="both", expand=True, padx=px(4), pady=px(4))
        self.table = Table(panel, [("Read as", 80, "w"), ("Most likely", 120, "w"), ("Second", 120, "w"), ("Third", 120, "w")], rows=10)
        self.table.pack(fill="both", expand=True, padx=px(12), pady=(0, px(12)))
        self.heading("Reading")
        self.free = self.paragraph()
        self.final = self.paragraph()
        self.heading("Neural network")
        self.paragraph(f"Input layer: the {sum(map(len, feature_names().values()))} features. Hidden layer: {HIDDEN} neurons. Output layer: "
                       "one neuron for every class. The outputs become percentages that add up to 100 %. The weights were learned "
                       "from training characters with backpropagation.")
        self.heading("Cuts and plate format")
        self.paragraph("The way of cutting whose pieces read best together is kept: 1 to 4 letters, then 1 to 4 digits, and sometimes "
                       "one more letter. The format decides between look-alikes such as B and 8. I and O are used only in plates with "
                       "four letters, such as UITM; elsewhere these shapes are 1 and 0.")

    def show(self, result):
        if not result.plate:
            self.table.fill([])
            self.strip.show(None)
            self.free.config(text="No plate to read.")
            self.final.config(text="")
            return
        reading = result.plate.reading
        space = np.zeros((32, 8))
        pictures = [part for glyph in result.plate.glyphs for part in (resize_character(glyph), space)][:-1]
        self.strip.show(to_uint8(np.pad(np.hstack(pictures), 4) * 255), "The resized pictures. Their features enter the network.")
        rows = []
        for c in reading.characters:
            could_be = [f"{name}   {percent} %" for name, percent in checks.percentages(c)][:3]
            rows.append((c.text, *could_be, *[""] * (3 - len(could_be))))
        self.table.fill(rows, ["bad" if c.chance < checks.CHECK_BELOW else "" for c in reading.characters])
        self.free.config(text=f"Most likely classes only: {reading.free_text}")
        self.final.config(text=f"With the plate format: {reading.spaced}" + ("" if reading.valid else
                          ". This is not the standard format, so the guard is asked to check it."))


class SummaryView(View):
    """The whole reading at a glance: the decision, measured against target, and the time of every module."""
    figures = ("Photo", "Plate cut out and levelled")
    columns = 1
    side_width = 400

    def __init__(self, parent, page):
        self.page = page
        super().__init__(parent)
        self.grid_area.rowconfigure(0, weight=3, uniform="r")

    def build_side(self):
        self.build_trial()
        self.decision = label(self.side, "", 14, sign=True, anchor="w")
        self.decision.pack(fill="x", padx=px(14), pady=(px(12), 0))
        self.heading("This photo against target")
        self.checks = Table(self.side, [("Check", 150, "w"), ("Measured", 90, "e"), ("Target", 90, "e"), ("Met", 45, "e")], rows=6)
        self.checks.pack(fill="x", padx=px(12))
        self.heading("Time of every module")
        self.times = Table(self.side, [("Module", 260, "w"), ("Time", 90, "e")], rows=7)
        self.times.pack(fill="both", padx=px(12))

    def build_trial(self):
        """At the bottom, so the button stays in view in a small window."""
        row = tk.Frame(self.side, bg=theme.PANEL)
        row.pack(side="bottom", fill="x", padx=px(12), pady=px(10))
        label(self.side, "Try without a module", 12, sign=True).pack(side="bottom", anchor="w", padx=px(14))
        for text, value in (("Enhancement", self.page.use_enhancement), ("Colour check", self.page.use_colour)):
            tk.Checkbutton(row, text=text, variable=value, bg=theme.PANEL, fg=theme.INK, activebackground=theme.PANEL,
                           selectcolor="#FFFFFF", font=(theme.TEXT, 10)).pack(side="left")
        self.again = button(row, "Read again", self.page.read_again, "dark")
        self.again.pack(side="right")

    def show(self, result):
        photo, plate = self.shown
        outlines = [(corners, "#35C27A" if checks.sure(result) else "#F0A31C", 3) for corners in result.plate.outline()] if result.plate else []
        photo.show(result.rgb, "Green = sure, orange = to be checked by the guard." if result.plate else "No plate was found.", outlines)
        plate.show(checks.plate_picture(result), f"Read as {result.plate.reading.spaced}" if result.plate else "")
        self.decision.config(text=checks.decision(result, self.page.app.logbook))
        limit = next((c["target"] for c in load_targets()["criteria"] if c["measure"] == "average time"), 2)
        rows = checks.photo_checks(result, limit)
        self.checks.fill([(*row[:3], "Yes" if row[3] else "No") for row in rows], ["good" if row[3] else "bad" for row in rows])
        self.times.fill([(name, f"{seconds:.2f} s") for name, seconds in checks.module_times(result)])
