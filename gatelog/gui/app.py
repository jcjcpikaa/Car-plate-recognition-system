"""The main window: a rail with the five pages, and the photo they all share."""
import ctypes
from pathlib import Path
import threading
import tkinter as tk
from tkinter import messagebox

from ..evaluation import load_targets
from ..logbook import Logbook
from ..pipeline import GateReader
from ..recognition import DATA
from . import theme
from .gate_page import GatePage
from .patch_page import PatchPage
from .phone_page import PhonePage
from .results_page import ResultsPage
from .steps_page import StepsPage
from .theme import label, px

ROOT = Path(__file__).resolve().parent.parent.parent


class App(tk.Tk):
    def __init__(self, photo=None):
        super().__init__()
        theme.setup(self)
        self.title("GateLog")
        width, height = min(px(1380), self.winfo_screenwidth() - 40), min(px(860), self.winfo_screenheight() - 90)
        self.geometry(f"{width}x{height}+20+10")
        self.minsize(min(px(1160), width), min(px(700), height))
        self.configure(bg=theme.CONCRETE)
        self.reader = self.result = self.path = self._load_error = None
        self.logbook, self.data = Logbook(), DATA

        rail = tk.Frame(self, bg=theme.ASPHALT, width=px(150))
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)
        label(rail, "GateLog", 20, theme.PLATE_WHITE, sign=True, bold=True).pack(anchor="w", padx=px(18), pady=(px(20), px(2)))
        label(rail, "Visitor plates", 10, "#A9B0B4").pack(anchor="w", padx=px(18))
        client = self.client_text(load_targets())
        label(rail, client, 9, theme.PLATE_WHITE if client else "#A9B0B4", wraplength=px(120), justify="left").pack(
            anchor="w", padx=px(18), pady=(px(6), px(18)))
        self.area = tk.Frame(self, bg=theme.CONCRETE)
        self.area.pack(side="left", fill="both", expand=True)
        self.pages = [page(self.area, self) for page in (GatePage, StepsPage, ResultsPage, PatchPage, PhonePage)]
        self.tabs = []
        for number, page in enumerate(self.pages):
            tab = tk.Button(rail, text=page.title, command=lambda n=number: self.open_page(n), anchor="w", relief="flat", bd=0,
                            cursor="hand2", font=(theme.SIGN, 14), padx=px(18), pady=px(10), activebackground=theme.RAIL,
                            activeforeground=theme.PLATE_WHITE, highlightthickness=px(2), highlightbackground=theme.ASPHALT,
                            highlightcolor="#8FB4D3")
            tab.pack(fill="x")
            self.tabs.append(tab)
        self.loading = label(rail, "Loading characters…", 9, "#A9B0B4", wraplength=px(120), justify="left")
        self.loading.pack(side="bottom", anchor="w", padx=px(18), pady=px(18))
        self.open_page(0)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._first_photo = Path(photo) if photo else None
        threading.Thread(target=self._load_reader, daemon=True).start()
        self.after(80, self._wait_for_reader)

    # ----- start-up: the training characters load beside the window -----
    def _load_reader(self):
        try:
            self.reader = GateReader()
        except Exception as error:  # shown to the user by _wait_for_reader
            self._load_error = error

    def _wait_for_reader(self):
        if self._load_error:
            self.loading.config(text="")
            messagebox.showerror("GateLog cannot start reading", str(self._load_error))
        elif self.reader is None:
            self.after(80, self._wait_for_reader)
        else:
            self.loading.config(text="")
            if self._first_photo:
                self.open_photo(self._first_photo)

    def ready(self):
        if self.reader is None:
            messagebox.showinfo("Still loading", "The training characters are still loading. Try again in a few seconds.")
        return self.reader is not None

    # ----- shared by the pages -----
    @staticmethod
    def client_text(targets):
        """The client's name and gate from data/targets.json, once they are filled in."""
        client = targets.get("client", {})
        return "\n".join(text for text in (client.get("organisation", ""), client.get("site", "")) if text)

    def start_folder(self):
        for name in ("dataset", "dataset_public", "dataset_simulated"):
            folder = ROOT / name
            if folder.is_dir() and any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in folder.iterdir()):
                return folder
        return ROOT / "dataset"

    def open_page(self, number):
        if number and self.pages[0].camera:
            self.pages[0].switch_camera()  # the camera is only on while its picture is shown
        for i, (tab, page) in enumerate(zip(self.tabs, self.pages)):
            on = i == number
            tab.config(bg=theme.CONCRETE if on else theme.ASPHALT, fg=theme.INK if on else theme.PLATE_WHITE)
            page.pack_forget()
        self.pages[number].pack(fill="both", expand=True)

    def close(self):
        self.pages[0].close_camera()
        self.pages[-1].stop()
        self.destroy()

    def open_photo(self, path):
        """Read one photo and show it on the Gate page."""
        self.pages[0].load([Path(path)], log=False)
        self.open_page(0)

    def set_result(self, result, path):
        self.result, self.path = result, path
        for page in self.pages:
            page.show(result, path)


def run(photo=None):
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled screens
    except (AttributeError, OSError):
        pass
    App(photo).mainloop()
