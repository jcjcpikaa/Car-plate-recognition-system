"""Page 3 - Results: measured against the client's targets on a labelled folder of photos."""
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .. import evaluation
from ..recognition import space_plate
from . import theme
from .theme import button, label, px
from .widgets import Bars, Panel, Table


def show_value(value, unit):
    return "no photos" if value is None else f"{value:.2f} s" if unit == "s" else f"{value:.1f} %"


class ResultsPage(tk.Frame):
    title = "Results"

    def __init__(self, parent, app):
        super().__init__(parent, bg=theme.CONCRETE)
        self.app, self.folder, self.report = app, app.start_folder(), None
        self.messages, self.busy = queue.Queue(), False

        bar = Panel(self)
        bar.pack(fill="x", padx=px(16), pady=(px(16), px(8)))
        tools = tk.Frame(bar, bg=theme.PANEL)
        tools.pack(fill="x", padx=px(12), pady=px(10))
        self.controls = [button(tools, "Choose folder", self.choose_folder), button(tools, "Run test", self.run_test, "primary"),
                         button(tools, "Compare features", self.compare), button(tools, "Learn from training photos", self.learn),
                         button(tools, "Save results", self.save)]
        for control in self.controls:
            control.pack(side="left", padx=(0, px(8)))
        self.switches = [tk.BooleanVar(value=True), tk.BooleanVar(value=True)]
        for text, value in zip(("Enhancement", "Colour check"), self.switches):
            switch = tk.Checkbutton(tools, text=text, variable=value, bg=theme.PANEL, fg=theme.INK, activebackground=theme.PANEL,
                                    selectcolor="#FFFFFF", font=(theme.TEXT, 10))
            switch.pack(side="right", padx=(px(8), 0))
            self.controls.append(switch)
        label(tools, "Use", 10, theme.MUTED).pack(side="right")
        self.folder_label = label(bar, "", 10, theme.MUTED, anchor="w")
        self.folder_label.pack(fill="x", padx=px(14), pady=(0, px(4)))
        self.progress = ttk.Progressbar(bar, mode="determinate", style="Horizontal.TProgressbar")
        self.progress.pack(fill="x", padx=px(14), pady=(0, px(12)))

        body = tk.Frame(self, bg=theme.CONCRETE)
        body.pack(fill="both", expand=True, padx=px(16), pady=(0, px(16)))
        body.columnconfigure((0, 1), weight=1, uniform="half")
        body.rowconfigure((0, 1), weight=1, uniform="row")

        targets = Panel(body, "Measured against target")
        targets.grid(row=0, column=0, sticky="nsew", padx=(0, px(8)), pady=(0, px(8)))
        self.target_note = label(targets, "", 9, theme.AMBER, anchor="w", justify="left", wraplength=px(520))
        self.target_note.pack(fill="x", padx=px(14))
        self.target_table = Table(targets, [("Success criterion", 222, "w"), ("Measured", 72, "e"), ("Target", 68, "e"),
                                            ("Met", 42, "e")], rows=4)
        self.target_table.pack(fill="both", expand=True, padx=px(12), pady=px(8))

        conditions = Panel(body, "By condition")
        conditions.grid(row=0, column=1, sticky="nsew", pady=(0, px(8)))
        self.condition_note = label(conditions, "", 9, theme.AMBER, anchor="w")
        self.condition_note.pack(fill="x", padx=px(14))
        self.condition_table = Table(conditions, [("Condition", 96, "w"), ("Photos", 48, "e"), ("Plates right", 76, "e"),
                                                  ("False plates", 78, "e"), ("Char. precision", 90, "e"),
                                                  ("Char. recall", 72, "e")], rows=6)
        self.condition_table.pack(fill="both", expand=True, padx=px(12), pady=px(8))

        mistakes = Panel(body, "Plates read wrong: click one to see why")
        mistakes.grid(row=1, column=0, sticky="nsew", padx=(0, px(8)))
        self.every_photo = tk.BooleanVar(value=False)
        tk.Checkbutton(mistakes, text="Show every photo", variable=self.every_photo, command=self.fill_photos, bg=theme.PANEL, fg=theme.INK,
                       activebackground=theme.PANEL, selectcolor="#FFFFFF", font=(theme.TEXT, 10)).place(relx=1, x=-px(12), y=px(6), anchor="ne")
        self.mistake_table = Table(mistakes, [("Photo", 126, "w"), ("True plate", 68, "w"), ("Read as", 68, "w"), ("Condition", 78, "w"),
                                              ("Characters", 66, "e"), ("Time", 48, "e")], rows=6, on_select=self.open_mistake)
        self.mistake_table.pack(fill="both", expand=True, padx=px(12), pady=px(8))

        compare = Panel(body, "Character accuracy with and without each feature group")
        compare.grid(row=1, column=1, sticky="nsew")
        self.compare_note = label(compare, "Run a test, then choose Compare features.", 10, theme.MUTED, anchor="w")
        self.compare_note.pack(fill="x", padx=px(14))
        self.bars = Bars(compare)
        self.bars.pack(fill="both", expand=True, padx=px(12), pady=px(8))
        self.set_folder(self.folder)
        self.show_targets()

    def show(self, result, path=None):
        pass

    # ----- folder and targets -----
    def set_folder(self, folder):
        self.folder = Path(folder)
        try:
            photos, problems = evaluation.load_dataset(self.folder)
        except FileNotFoundError as error:
            self.folder_label.config(text=str(error), fg=theme.AMBER)
            return
        test = sum(p.use == "test" for p in photos)
        text = f"{self.folder}   {test} test photos, {len(photos) - test} training photos"
        learned = evaluation.learned_characters(self.app.data)
        if learned:
            text += f"   {learned} characters learned from client photos"
        simulated = (self.folder / "SIMULATED.txt").exists()
        if simulated:
            text += "   Simulated scenes: for trying the program only, not evidence for the report."
        self.folder_label.config(text=text + (f"   {len(problems)} rows have a problem: {problems[0]}" if problems else ""),
                                 fg=theme.AMBER if problems or simulated else theme.MUTED)

    def choose_folder(self):
        folder = filedialog.askdirectory(title="Choose a dataset folder with labels.csv", initialdir=self.folder)
        if folder:
            self.set_folder(folder)

    def show_targets(self):
        targets = evaluation.load_targets()
        self.target_note.config(text="" if targets.get("status") == "approved" else
                                "Example targets. Put your client's success criteria in data/targets.json.")
        if self.report is None:
            self.target_table.fill([(c["name"], "not tested", show_value(c["target"], c["unit"]), "") for c in targets["criteria"]])
            return
        rows, tags = [], []
        for item, value, met in evaluation.check_targets(self.report, targets):
            rows.append((item["name"], show_value(value, item["unit"]), show_value(item["target"], item["unit"]),
                         "" if met is None else "Yes" if met else "No"))
            tags.append("" if met is None else "good" if met else "bad")
        extra = self.photo_count_row() + self.barrier_rows()
        self.target_table.fill(rows + [row for row, _ in extra], tags + [tag for _, tag in extra])

    def photo_count_row(self):
        """The rubric asks for at least 20 photos, and at least 10 of them in a hard condition."""
        outcomes = self.report.outcomes
        hard = sum(o.photo.difficulty == "hard" for o in outcomes)
        met = len(outcomes) >= 20 and hard >= 10
        return [(("Photos tested (hard ones)", f"{len(outcomes)} ({hard})", "20 (10)", "Yes" if met else "No"), "good" if met else "bad")]

    def barrier_rows(self):
        """Would the registered cars be recognised, and no visitor be taken for one of them?"""
        b = self.report.barrier
        cars = b["TP"] + b["FN"]
        rows = [(("Registered cars recognised", f"{b['TP']} of {cars}" if cars else "none here", "", ""), ""),
                (("Visitors taken for a registered car", b["FP"], "0", "No" if b["FP"] else "Yes"), "bad" if b["FP"] else "good")]
        if cars:
            rows += [((f"Barrier {name}", show_value(b[name], "%") if b[name] is not None else "-", "", ""), "")
                     for name in ("accuracy", "precision", "recall", "F1")]
        return rows

    # ----- long jobs run beside the window, so it stays usable -----
    def start(self, job, finished):
        if self.busy or not self.app.ready():
            return
        self.busy = True
        for control in self.controls:
            control.config(state="disabled")
        step = lambda done, total, name: self.messages.put(("progress", done, total, name))

        def work():
            try:
                self.messages.put(("done", finished, job(step)))
            except Exception as error:  # shown to the user below
                self.messages.put(("failed", error))
        threading.Thread(target=work, daemon=True).start()
        self.after(60, self.listen)

    def listen(self):
        while not self.messages.empty():
            kind, *rest = self.messages.get()
            if kind == "progress":
                done, total, name = rest
                self.progress.config(maximum=total, value=done)
                self.folder_label.config(text=f"{done} of {total}   {name}", fg=theme.MUTED)
                continue
            self.busy = False
            self.progress.config(value=0)
            for control in self.controls:
                control.config(state="normal")
            self.set_folder(self.folder)
            if kind == "failed":
                messagebox.showerror("The job stopped", str(rest[0]))
            else:
                rest[0](rest[1])
        if self.busy:
            self.after(60, self.listen)

    def run_test(self):
        folder, reader, registered = self.folder, self.app.reader, self.app.logbook.registered
        on = [value.get() for value in self.switches]

        def job(step):
            reader.use_enhancement, reader.use_colour = on
            try:
                return evaluation.run_test(reader, folder, step, registered)
            finally:
                reader.use_enhancement = reader.use_colour = True
        self.without = [name for name, used in zip(("enhancement", "the colour check"), on) if not used]
        self.start(job, self.show_report)

    def show_report(self, report):
        if not report.outcomes:
            messagebox.showinfo("No test photos", "labels.csv has no photos marked test.")
            return
        self.report = report
        self.show_targets()
        self.condition_note.config(text=f"Tested without {' and '.join(self.without)}." if self.without else "")
        rows = [("All photos", report.overall)] + sorted(report.by("condition").items())
        percent = lambda v: "-" if v is None else f"{v:.1f} %"
        self.condition_table.fill([(name, m["photos"], percent(m["plate accuracy"]), m["false plates"],
                                    percent(m["character precision"]),
                                    percent(m["character recall"])) for name, m in rows])
        self.fill_photos()
        self.bars.show([])
        self.compare_note.config(text="Choose Compare features to measure each group on these photos.")

    def fill_photos(self):
        """The plates that were read wrong, or every photo of the test."""
        if self.report is None:
            return
        self.listed = [o for o in self.report.outcomes if self.every_photo.get() or not o.right]
        self.mistake_table.fill([(o.photo.path.name, space_plate(o.photo.plate) or "no plate", space_plate(o.read) or "nothing",
                                  o.photo.condition, "-" if o.character_accuracy is None else f"{o.character_accuracy:.0f} %",
                                  f"{o.seconds:.2f} s") for o in self.listed],
                                ["good" if o.right else "bad" for o in self.listed] if self.every_photo.get() else None)

    def open_mistake(self, number):
        if not self.busy:
            self.app.open_photo(self.listed[number].photo.path)

    def compare(self):
        if self.report is None:
            messagebox.showinfo("Run a test first", "The comparison uses the characters cut out during the test.")
            return
        self.start(lambda step: evaluation.compare_features(self.app.reader, self.report), self.show_comparison)

    def show_comparison(self, answer):
        rows, count = answer
        self.report.features = rows
        self.bars.show([(name, value, name == "All features") for name, value in rows])
        self.compare_note.config(text=f"{count} characters from the test photos." if count else "No usable characters in this test.")

    def learn(self):
        folder = self.folder
        self.start(lambda step: evaluation.learn(self.app.reader, folder, step, self.app.data), self.learned)

    def learned(self, answer):
        count, used, skipped = answer
        if not count:
            messagebox.showinfo("Nothing learned", "No photo marked train could be used. Mark some rows train in labels.csv; the "
                                                   "program must find as many characters as the label has.")
            return
        text = f"Learned {count} characters from {used} photos."
        if skipped:
            text += f"\nNot used, because the characters could not all be cut out: {', '.join(skipped[:6])}" + ("…" if len(skipped) > 6 else "")
        messagebox.showinfo("Training set updated", text + "\nRun the test again to see the effect.")

    def save(self):
        if self.report is None:
            messagebox.showinfo("Run a test first", "There are no results to save yet.")
            return
        path = filedialog.asksaveasfilename(title="Save the results", defaultextension=".csv", initialfile="test_results.csv",
                                            filetypes=[("CSV file", "*.csv")])
        if path:
            self.report.save(path)
