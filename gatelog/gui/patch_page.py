"""Page 4 - Patch: pick a small patch for the report's manual segmentation calculation.

The project brief asks for the histogram, threshold and binary matrix by hand, with no AI and no code.
This page therefore shows only the grey levels first. The program's own answer is for the comparison
afterwards, so it stays hidden until the button is pressed.
"""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np

from .. import patch as patch_files
from ..segmentation import global_threshold
from . import theme
from .theme import button, label, px
from .widgets import Figure, Panel


class Matrix(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=theme.PANEL)

    def fill(self, values, shade=None):
        for child in self.winfo_children():
            child.destroy()
        for r, row in enumerate(values):
            for c, value in enumerate(row):
                level = int(value if shade is None else shade[r][c])
                tk.Label(self, text=str(value), width=5, font=(theme.MONO, 12), bg=f"#{level:02x}{level:02x}{level:02x}",
                         fg="#FFFFFF" if level < 128 else theme.INK, pady=px(4)).grid(row=r, column=c, padx=1, pady=1)


class PatchPage(tk.Frame):
    title = "Patch"

    def __init__(self, parent, app):
        super().__init__(parent, bg=theme.CONCRETE)
        self.app, self.result, self.corner, self.patch = app, None, (0, 0), None
        self.size = tk.IntVar(value=5)
        side = Panel(self, "Grey levels of the patch", width=px(430))
        side.pack(side="right", fill="y", padx=(0, px(16)), pady=px(16))
        side.pack_propagate(False)
        self.figure = Figure(self, "Plate at its real pixels: click where the patch should be", sharp=True, on_click=self.pick)
        self.figure.pack(side="left", fill="both", expand=True, padx=px(16), pady=px(16))

        row = tk.Frame(side, bg=theme.PANEL)
        row.pack(fill="x", padx=px(14))
        for n in (4, 5):
            tk.Radiobutton(row, text=f"{n} x {n}", value=n, variable=self.size, command=self.refresh, bg=theme.PANEL, fg=theme.INK,
                           activebackground=theme.PANEL, selectcolor="#FFFFFF", font=(theme.TEXT, 10)).pack(side="left", padx=(0, px(12)))
        self.place = label(side, "", 10, theme.MUTED, anchor="w", justify="left", wraplength=px(400))
        self.place.pack(fill="x", padx=px(14), pady=px(6))
        self.levels = Matrix(side)
        self.levels.pack(anchor="w", padx=px(14))
        label(side, "Work out the histogram, the threshold and the binary matrix by hand first. The brief allows no AI and no code "
                    "for that part.", 10, anchor="w", justify="left", wraplength=px(400)).pack(fill="x", padx=px(14), pady=px(12))
        actions = tk.Frame(side, bg=theme.PANEL)
        actions.pack(fill="x", padx=px(14))
        self.reveal = button(actions, "Compare with the program", self.compare, "dark")
        self.reveal.pack(side="left")
        self.save_button = button(actions, "Save patch", self.save)
        self.save_button.pack(side="left", padx=px(8))
        self.answer = label(side, "", 10, anchor="w", justify="left", wraplength=px(400))
        self.answer.pack(fill="x", padx=px(14), pady=(px(12), px(6)))
        self.binary = Matrix(side)
        self.binary.pack(anchor="w", padx=px(14))
        self.show(None)

    def show(self, result, path=None):
        self.result = result
        for control in (self.reveal, self.save_button):
            control.config(state="normal" if result else "disabled")
        self.levels.fill([])
        self.hide_answer()
        if result is None:
            self.place.config(text="Open a photo on the Gate page first.")
            return
        h, w = result.gray.shape
        if result.plate:
            box = np.array([p for corners in result.plate.outline() for p in corners])
            x0, y0 = np.maximum(box.min(axis=0).astype(int) - 4, 0)
            x1, y1 = np.minimum(box.max(axis=0).astype(int) + 5, (w, h))
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        self.area = (int(x0), int(y0), int(x1), int(y1))
        # start on a character edge, where a threshold has something to separate
        n = 5
        region = result.enhancement.image[y0:y1, x0:x1].astype(float)
        spread = [(region[r:r + n, c:c + n].std(), c, r) for r in range(0, region.shape[0] - n, 3) for c in range(0, region.shape[1] - n, 3)]
        _, c, r = max(spread, default=(0, 0, 0))
        self.corner = (int(x0) + c, int(y0) + r)
        self.refresh()

    def pick(self, x, y):
        n = self.size.get()
        self.corner = (self.area[0] + x - n // 2, self.area[1] + y - n // 2)
        self.refresh()

    def refresh(self):
        if self.result is None:
            return
        n, image = self.size.get(), self.result.enhancement.image
        x = int(np.clip(self.corner[0], 0, image.shape[1] - n))
        y = int(np.clip(self.corner[1], 0, image.shape[0] - n))
        self.corner, self.patch = (x, y), image[y:y + n, x:x + n]
        x0, y0, x1, y1 = self.area
        a, b = x - x0, y - y0
        self.figure.show(image[y0:y1, x0:x1], "The enhanced grayscale picture that the segmentation module receives.",
                         [([(a, b), (a + n, b), (a + n, b + n), (a, b + n)], theme.RED, 2)])
        self.place.config(text=f"Photo {self.app.path.name}, columns {x} to {x + n - 1}, rows {y} to {y + n - 1}")
        self.levels.fill(self.patch.tolist())
        self.hide_answer()

    def hide_answer(self):
        self.shown_threshold = None  # the saved file has the program's answer only after it was shown
        self.answer.config(text="")
        self.binary.fill([])

    def compare(self):
        t, _ = global_threshold(self.patch)
        self.shown_threshold = t
        text = f"The program's basic global threshold on this patch is T = {t:.2f}. Pixels above T become 1."
        if self.result.plate:
            whole = self.result.plate.rows[-1].tried[-1]
            text += (f"\n\nWhen it reads the plate it uses T = {whole:.1f}, worked out from the whole plate area, so some pixels "
                     "of the patch can end up on the other side.")
        self.answer.config(text=text)
        ones = (self.patch > t).astype(int)
        self.binary.fill(ones.tolist(), np.where(ones, 245, 20))

    def save(self):
        """Three files for the report: the grey levels as text, the patch enlarged, and its place on the plate."""
        path = filedialog.asksaveasfilename(title="Save the patch for the report", defaultextension=".txt", initialfile="patch.txt",
                                            filetypes=[("Text file", "*.txt")])
        if not path:
            return
        path = Path(path)
        plate, levels = (path.with_name(f"{path.stem}_{name}.png") for name in ("plate", "levels"))
        try:
            path.write_text(patch_files.patch_text(self.app.path.name, self.corner, self.patch, self.shown_threshold), encoding="utf-8")
            patch_files.plate_with_patch(self.result.enhancement.image, self.area, self.corner, len(self.patch)).save(plate)
            patch_files.levels_picture(self.patch).save(levels)
        except OSError as error:
            messagebox.showerror("Patch not saved", str(error))
            return
        messagebox.showinfo("Patch saved", f"Saved {path.name}, {plate.name} and {levels.name}.\nThe rest of the plate is hidden in the picture.")
