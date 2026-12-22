"""The windows opened from the Gate page: the visitor log, the registered cars and the learned plates."""
import os
import tkinter as tk
from tkinter import messagebox

from .. import learning
from ..evaluation import forget_plate
from ..recognition import space_plate
from . import theme
from .theme import button, label, px
from .widgets import Panel, Table


class RecordWindow(tk.Toplevel):
    """A table of records. One can be chosen and deleted, after a question."""

    def __init__(self, page, title, size, columns):
        super().__init__(page, bg=theme.CONCRETE)
        self.page, self.book = page, page.app.logbook
        self.items, self.chosen = [], None
        self.title(f"GateLog - {title}")
        self.geometry(f"{px(size[0])}x{px(size[1])}+{page.winfo_rootx() + px(40)}+{page.winfo_rooty() + px(40)}")
        self.minsize(px(420), px(260))
        panel = Panel(self, title)
        panel.pack(fill="both", expand=True, padx=px(14), pady=px(14))
        self.foot = tk.Frame(panel, bg=theme.PANEL)
        self.foot.pack(side="bottom", fill="x", padx=px(12), pady=px(10))
        self.note = label(self.foot, "", 10, theme.MUTED, anchor="w", justify="left")
        self.note.pack(side="left")
        self.delete = button(self.foot, "Delete", self.delete_chosen)
        self.delete.pack(side="right")
        self.top = tk.Frame(panel, bg=theme.PANEL)
        self.top.pack(fill="x", padx=px(12))
        self.table = Table(panel, columns, rows=8, on_select=self.choose)
        self.table.pack(fill="both", expand=True, padx=px(12))
        self.table.tree.bind("<Delete>", lambda event: self.delete.invoke())
        self.bind("<Escape>", lambda event: self.destroy())
        self.refresh()

    def show(self, items, rows, note, tags=None):
        self.items, self.chosen = items, None
        self.table.fill(rows, tags)
        self.note.config(text=note)
        self.delete.config(state="disabled")

    def choose(self, row):
        self.chosen = self.items[row]
        self.delete.config(state="normal")

    def delete_chosen(self):
        if not messagebox.askyesno("Delete", self.question(self.chosen), icon="warning", parent=self):
            return
        try:
            self.remove(self.chosen)
        except OSError:
            messagebox.showerror("Not deleted", f"{self.file_name} is open in another program. Close it and try again.", parent=self)
            return
        self.refresh()


class LogWindow(RecordWindow):
    file_name = "visitor_log.csv"

    def __init__(self, page):
        super().__init__(page, "Visitor log", (980, 520), [
            ("Date", 95, "w"), ("Time", 80, "w"), ("Plate", 110, "w"), ("Type", 90, "w"), ("Holder", 130, "w"),
            ("Certainty", 75, "w"), ("Corrected", 80, "w"), ("Photo", 230, "w")])

    def refresh(self):
        if not hasattr(self, "excel"):
            self.excel = button(self.foot, "Open in Excel", self.open_file)
            self.excel.pack(side="right", padx=px(8))
        rows = self.book.entries(limit=None)
        self.show(rows, rows, f"{len(rows)} logged, newest first. Close the file in Excel before you log the next car." if rows
                  else "No cars logged yet.", ["good" if r[3] == "Registered" else "" for r in rows])
        self.excel.config(state="normal" if rows else "disabled")

    def question(self, visit):
        return f"Delete the visit of {visit[2]} on {visit[0]} at {visit[1]} from the log?\n\nThis cannot be undone."

    def remove(self, visit):
        self.book.delete_entry(visit)
        self.page.refresh_log()

    def open_file(self):
        try:
            os.startfile(self.book.log_path)
        except (AttributeError, OSError):
            messagebox.showerror("Cannot open the file", f"Open it yourself from this place:\n{self.book.log_path}", parent=self)


class RegisteredWindow(RecordWindow):
    file_name = "registered.csv"

    def __init__(self, page):
        super().__init__(page, "Registered cars", (520, 440), [("Plate", 140, "w"), ("Holder", 280, "w")])

    def refresh(self):
        cars = sorted(self.book.registered.items())
        self.show(cars, [(space_plate(plate), self.book.holder(plate)) for plate, _ in cars],
                  "Choose a car to delete it." if cars else "None yet. Use Register this car on the Gate page.")

    def question(self, car):
        holder = self.book.holder(car[0])
        name = space_plate(car[0]) + (f" ({holder})" if holder else "")
        return f"Delete {name} from the registered cars?\n\nIt will count as a visitor from now on. Its past visits stay in the log."

    def remove(self, car):
        self.book.unregister(car[0])
        self.page.show_kind()


class LearnedWindow(RecordWindow):
    """The photos whose characters were learned. Deleting one takes its characters out again."""
    file_name = learning.FILE

    def __init__(self, page):
        super().__init__(page, "Learned plates", (600, 440), [("Plate", 130, "w"), ("Photo", 280, "w"), ("Characters", 100, "e")])

    def refresh(self):
        if not hasattr(self, "search_text"):
            self.build_search()
        self.learned = learning.photos(self.page.app.data)
        self.show_found()

    def build_search(self):
        self.search_text = tk.StringVar(self)
        label(self.top, "Search plate or photo", 10, theme.MUTED).pack(side="left", padx=(0, px(8)), pady=(0, px(8)))
        self.search = tk.Entry(self.top, textvariable=self.search_text, font=(theme.TEXT, 11), bg="#FFFFFF", fg=theme.INK, relief="flat",
                               highlightthickness=px(1), highlightbackground=theme.LINE, highlightcolor=theme.BLUE)
        self.search.pack(side="left", fill="x", expand=True, ipady=px(3), pady=(0, px(8)))
        self.search_text.trace_add("write", lambda *_: self.show_found())
        self.after_idle(self.search.focus_set)

    def show_found(self):
        found = learning.search(self.learned, self.search_text.get())
        if not self.learned:
            note = "None yet. Correct the number on the Gate page, then use Learn this plate."
        elif self.search_text.get().strip():
            note = f"{len(found)} of {len(self.learned)} photos found."
        else:
            note = f"{len(self.learned)} photos. Choose one to take its characters out again."
        self.show(found, [(space_plate(p.plate), p.photo, p.count) for p in found], note)

    def question(self, item):
        return f"Take the {item.count} characters of {space_plate(item.plate)} out of the training characters?"

    def remove(self, item):
        forget_plate(self.page.app.reader, item, self.page.app.data)
