"""Page 1 - Gate: read a car, check the number, log it and lift the barrier."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

from .. import camera, checks, live
from ..evaluation import PHOTO_TYPES, clean_plate, learn_plate
from ..logbook import mask_plate
from ..recognition import space_plate
from . import theme
from .records import LearnedWindow, LogWindow, RegisteredWindow
from .theme import button, label, px
from .widgets import Barrier, Panel, PictureView, PlateSign, ReadingStrip, Table

EMPTY = "Open a photo from the gate, or a folder of photos. Or use the camera."
HOW_TO_AIM = "Keep still: the picture is taken by itself when the number is sure."


class GatePage(tk.Frame):
    title = "Gate"

    def __init__(self, parent, app):
        super().__init__(parent, bg=theme.CONCRETE)
        self.app, self.photos, self.position = app, [], -1
        self.camera = self.last_frame = self.live_job = None
        self.live = self.last_result = None  # reads the camera pictures; its newest reading on the screen
        self.outlines = []
        self.log_window = self.registered_window = self.learned_window = None
        self.logged = ""  # the number that was logged automatically for this photo

        side = tk.Frame(self, bg=theme.CONCRETE, width=px(410))
        side.pack(side="right", fill="y", padx=(0, px(16)), pady=px(16))
        side.pack_propagate(False)
        main = Panel(self)
        main.pack(side="left", fill="both", expand=True, padx=px(16), pady=px(16))

        tools = tk.Frame(main, bg=theme.PANEL)
        tools.pack(fill="x", padx=px(12), pady=px(10))
        button(tools, "Open photo", self.open_photo, "dark").pack(side="left")
        button(tools, "Open folder", self.open_folder).pack(side="left", padx=px(8))
        self.camera_button = button(tools, "Use camera", self.switch_camera)
        self.camera_button.pack(side="left", padx=(0, px(8)))
        self.back = button(tools, "Previous", lambda: self.step(-1))
        self.next = button(tools, "Next car", lambda: self.step(1))
        self.back.pack(side="left")
        self.next.pack(side="left", padx=px(8))
        self.file_label = label(tools, "", 10, theme.MUTED, anchor="e")
        self.file_label.pack(side="right", fill="x")
        self.view = PictureView(main, EMPTY, width=600, height=400)
        under = tk.Frame(main, bg=theme.PANEL)
        under.pack(side="bottom", fill="x", padx=px(12), pady=px(10))
        self.strip = ReadingStrip(main)
        self.strip.pack(side="bottom", fill="x", padx=px(12), pady=(px(8), 0))
        self.view.pack(fill="both", expand=True, padx=px(12))
        self.speed_label = label(under, "", 10, theme.MUTED)
        self.speed_label.pack(side="left")
        self.mask_button = button(under, "Save masked copy for report", self.save_masked)
        self.mask_button.pack(side="right")
        self.capture_button = button(under, "Capture", self.capture, "primary")  # shown while the camera is on

        card = Panel(side)
        card.pack(fill="x")
        self.barrier = Barrier(card, height=138)
        self.barrier.pack(fill="x")
        self.sign = PlateSign(card)
        self.sign.pack(fill="x", padx=px(14), pady=(px(14), px(6)))
        self.status = label(card, "Waiting for a car", 13, sign=True, anchor="w")
        self.status.pack(fill="x", padx=px(14))
        self.detail = label(card, "", 10, theme.MUTED, anchor="w", justify="left", wraplength=px(370))
        self.detail.pack(fill="x", padx=px(14), pady=(px(2), px(8)))
        row = tk.Frame(card, bg=theme.PANEL)
        row.pack(fill="x", padx=px(14))
        above = tk.Frame(row, bg=theme.PANEL)
        above.pack(fill="x")
        label(above, "Correct the number if needed", 9, theme.MUTED).pack(side="left")
        self.automatic = tk.BooleanVar(value=False)
        tk.Checkbutton(above, text="Log sure cars automatically", variable=self.automatic, bg=theme.PANEL, fg=theme.INK, bd=0,
                       activebackground=theme.PANEL, selectcolor="#FFFFFF", font=(theme.TEXT, 9)).pack(side="right")
        self.entry_text = tk.StringVar()
        self.entry = tk.Entry(row, textvariable=self.entry_text, font=(theme.SIGN, 16), bg="#FFFFFF", fg=theme.INK, relief="flat",
                              highlightthickness=px(2), highlightbackground=theme.LINE, highlightcolor=theme.BLUE)
        self.entry.pack(fill="x", ipady=px(4))
        self.entry.bind("<Return>", lambda event: self.log_entry())
        actions = tk.Frame(card, bg=theme.PANEL)
        actions.pack(fill="x", padx=px(14), pady=px(12))
        self.log_button = button(actions, "Log and lift barrier", self.log_entry, "primary")
        self.log_button.pack(side="left")
        self.register_button = button(actions, "Register this car", self.register)
        self.register_button.pack(side="right")
        training = tk.Frame(card, bg=theme.PANEL)
        training.pack(fill="x", padx=px(14), pady=(0, px(12)))
        self.learn_button = button(training, "Learn this plate", self.learn)
        self.learn_button.pack(side="left")
        self.learned_button = button(training, "Learned plates", self.open_learned)
        self.learned_button.pack(side="right")

        book = Panel(side)
        book.pack(fill="both", expand=True, pady=(px(12), 0))
        head = tk.Frame(book, bg=theme.PANEL)
        head.pack(fill="x", padx=px(10), pady=px(8))
        label(head, "Visitor log", 11, sign=True).pack(side="left", padx=px(4))
        self.registered_button = button(head, "Registered cars", self.open_registered)
        self.registered_button.pack(side="right")
        self.log_window_button = button(head, "Open log", self.open_log)
        self.log_window_button.pack(side="right", padx=px(8))
        self.log_table = Table(book, [("Plate", 110, "w"), ("Time", 130, "w"), ("Type", 90, "w")], rows=5)
        self.log_table.pack(fill="both", expand=True, padx=px(10), pady=(0, px(10)))
        self.refresh_log()
        self.show(None)

    # ----- opening photos -----
    def open_photo(self):
        path = filedialog.askopenfilename(title="Choose a gate photo", filetypes=[
            ("Photos", " ".join("*" + t for t in sorted(PHOTO_TYPES))), ("All files", "*.*")])
        if path:
            self.load([Path(path)])

    def open_folder(self):
        folder = filedialog.askdirectory(title="Choose a folder of gate photos", initialdir=self.app.start_folder())
        if folder:
            photos = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in PHOTO_TYPES)
            if photos:
                self.load(photos)
            else:
                messagebox.showinfo("No photos", "That folder has no photos. Choose one with .jpg or .png files.")

    def load(self, photos, position=0, log=True):
        """log=False: only look at the photo again, for example from the Results page."""
        self.close_camera()
        self.photos, self.position = photos, position
        self.read_current(log)

    def step(self, change):
        if 0 <= self.position + change < len(self.photos):
            self.position += change
            self.read_current()

    def read_current(self, log=True):
        path = self.photos[self.position]
        if not self.app.ready():
            return
        self.file_label.config(text=f"Reading {path.name}…")
        self.update_idletasks()
        try:
            result = self.app.reader.read_file(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot open photo", f"{path.name} could not be read as a picture.\n{error}")
            self.file_label.config(text="")
            return
        self.app.set_result(result, path)
        if log and self.automatic.get() and checks.sure(result) and self.log_entry():
            self.logged = result.text
            self.detail.config(text="Logged automatically. Correct the number and log again only if it is wrong.")

    # ----- camera -----
    def switch_camera(self):
        if self.camera:
            self.close_camera()
            self.show(self.app.result, self.app.path)
        elif self.app.ready():
            self.camera, self.last_frame, self.last_result, self.outlines = camera.Camera(), None, None, []
            self.live = live.LiveReader(self.app.reader, self.camera)
            self.show(None)
            self.view.empty = "Starting the camera…"
            self.view.show(None)
            self.file_label.config(text="")
            self.speed_label.config(text=HOW_TO_AIM)
            self.status.config(text="Looking for a plate", fg=theme.INK)
            self.detail.config(text="")
            self.camera_button.config(text="Close camera")
            self.mask_button.pack_forget()
            self.capture_button.config(state="disabled")
            self.capture_button.pack(side="right", before=self.speed_label)  # before: the button gets its space first
            self.show_live()

    def show_live(self):
        if self.camera is None:
            return
        problem = self.camera.error or self.live.error
        if problem:
            self.switch_camera()
            messagebox.showerror("Camera", problem)
            return
        if self.live.result is not self.last_result:
            self.last_result = self.live.result
            self.show_live_reading(self.last_result)
        if self.live.confirmed is not None:
            self.capture(self.live.confirmed)
            return
        frame = self.camera.frame
        if frame is not None and frame is not self.last_frame:
            if self.last_frame is None:
                self.capture_button.config(state="normal")
                self.capture_button.focus_set()  # Space takes the picture
            self.last_frame = frame
            self.view.show(frame, self.outlines)
        self.live_job = self.after(30, self.show_live)

    def show_live_reading(self, result):
        """The border, the characters, the number and its percentages, while the camera is on."""
        self.strip.show(result)
        self.outlines = []
        if result.plate is None:
            self.sign.show("")
            self.status.config(text="Looking for a plate", fg=theme.INK)
            self.detail.config(text="")
            return
        sure = checks.sure(result)
        colour = "#35C27A" if sure else "#F0A31C"
        zoom = self.last_frame.shape[1] / result.rgb.shape[1] if self.last_frame is not None else 1  # a smaller copy was read
        self.outlines = [([(x * zoom, y * zoom) for x, y in corners], colour, width) for corners, width in
                         [(c, 3) for c in result.plate.outline()] + [(c, 1) for c in result.plate.character_outlines()]]
        self.sign.show(result.plate.reading.spaced, theme.GREEN if sure else theme.AMBER)
        self.status.config(text=f"Same number {self.live.same.count} of {live.SAME_READINGS} times" if sure else "Not sure yet",
                           fg=theme.GREEN if sure else theme.AMBER)
        self.detail.config(text=f"Certainty {result.confidence:.2f} (0 to 1).")

    def capture(self, frame=None):
        """Keep one picture as a photo and read it like any other: the picture that confirmed the number, or
        the one on screen when the button is pressed."""
        frame = self.last_frame if frame is None else frame
        self.close_camera()
        try:
            path = camera.save_capture(frame)
        except OSError as error:
            self.show(self.app.result, self.app.path)
            messagebox.showerror("Picture not saved", f"The picture could not be saved in the captures folder.\n{error}")
            return
        self.load([path])

    def close_camera(self):
        if self.camera is None:
            return
        if self.live_job:
            self.after_cancel(self.live_job)
        self.live.close()
        self.camera.close()
        self.camera = self.live = self.live_job = None
        self.camera_button.config(text="Use camera")
        self.capture_button.pack_forget()
        self.mask_button.pack(side="right", before=self.speed_label)
        self.speed_label.config(text="")
        self.view.empty = EMPTY
        self.view.show(None)

    # ----- showing a reading -----
    def show(self, result, path=None):
        self.logged = ""
        self.strip.show(result)
        for control in (self.log_button, self.register_button, self.learn_button, self.mask_button, self.entry):
            control.config(state="normal" if result else "disabled")
        self.back.config(state="normal" if self.position > 0 else "disabled")
        self.next.config(state="normal" if self.position < len(self.photos) - 1 else "disabled")
        if result is None:
            self.entry_text.set("")
            self.sign.show("")
            return
        count = f"   {self.position + 1} of {len(self.photos)}" if len(self.photos) > 1 else ""
        self.file_label.config(text=path.name + count)
        self.speed_label.config(text=f"Read in {result.seconds:.2f} s")
        if result.plate is None:
            self.view.show(result.rgb)
            self.sign.show("")
            self.entry_text.set("")
            self.status.config(text="No plate found", fg=theme.RED)
            self.detail.config(text="Type the number by hand to log this car.")
            for control in (self.mask_button, self.learn_button):
                control.config(state="disabled")
            self.entry.focus_set()
            return
        reading = result.plate.reading
        sure = checks.sure(result)
        colour = theme.GREEN if sure else theme.AMBER
        outlines = [(c, "#35C27A" if sure else "#F0A31C", 3) for c in result.plate.outline()]
        self.view.show(result.rgb, outlines)
        self.sign.show(reading.spaced, colour)
        self.entry_text.set(reading.spaced)
        self.status.config(fg=colour)
        self.show_kind()
        if not reading.valid:
            advice = "This does not follow the standard plate format. Check it against the photo."
        elif not sure:
            advice = "Some characters look alike. Check the number against the photo."
        else:
            advice = "Standard plate format."
        self.entry.focus_set()  # Enter logs the car
        self.entry.icursor("end")
        self.detail.config(text=f"{advice}  Certainty {reading.confidence:.2f} (0 to 1).")

    def show_kind(self):
        """Visitor, or registered and to whom."""
        if self.app.result and self.app.result.plate and not self.camera:
            kind, holder = self.app.logbook.lookup(self.app.result.text)
            self.status.config(text=f"Registered: {holder}" if holder else kind)

    # ----- actions -----
    def log_entry(self):
        """Write the car in the log and lift the barrier. Returns True when it was logged."""
        result, plate = self.app.result, clean_plate(self.entry_text.get())
        if result is None or (plate and plate == self.logged):
            return
        if not plate:
            messagebox.showinfo("No number", "Type the plate number first.")
            return
        corrected = plate != result.text
        try:
            entry = self.app.logbook.add(plate, result.confidence, corrected, self.app.path.name)
        except OSError:
            messagebox.showerror("Log not saved", "visitor_log.csv is open in another program. Close it and try again.")
            return
        self.refresh_log()
        self.barrier.raise_arm(f"{entry[2]} logged")
        return True

    def register(self):
        plate = clean_plate(self.entry_text.get())
        if not plate:
            return
        holder = simpledialog.askstring("Register this car", f"Who does {space_plate(plate)} belong to?", parent=self)
        if holder is None:
            return
        unit = simpledialog.askstring("Register this car", "Unit or block? (leave empty if there is none)", parent=self)
        if unit is None:
            return
        try:
            self.app.logbook.register(plate, holder, unit)
        except OSError:
            messagebox.showerror("Not saved", "registered.csv is open in another program. Close it and try again.")
            return
        kind, holder = self.app.logbook.lookup(plate)
        self.status.config(text=f"{kind}: {holder}" if holder else kind, fg=theme.GREEN)
        if is_open(self.registered_window):
            self.registered_window.refresh()

    def learn(self):
        """Teach the program the characters of this photo, with the number in the box as the truth."""
        result, plate = self.app.result, clean_plate(self.entry_text.get())
        if self.app.pages[2].busy:
            messagebox.showinfo("A test is running", "Wait until the job on the Results page is finished.")
            return
        if not plate or not messagebox.askyesno("Learn this plate", f"Is {space_plate(plate)} exactly what the plate shows?\n\nIts "
                                                f"{len(plate)} characters will be used to read the next cars."):
            return
        before = self.detail.cget("text")
        self.detail.config(text="Learning the characters. This takes a few seconds.")
        self.update_idletasks()
        try:
            count = learn_plate(self.app.reader, result, plate, self.app.path, self.app.data)
        except (ValueError, OSError) as problem:
            self.detail.config(text=before)
            messagebox.showinfo("Not learned", str(problem))
            return
        self.detail.config(text=f"Learned {count} characters. Learned plates shows them and can take them out again.")
        if is_open(self.learned_window):
            self.learned_window.refresh()

    def open_learned(self):
        if not self.app.ready():
            return
        if not is_open(self.learned_window):
            self.learned_window = LearnedWindow(self)
        self.learned_window.lift()
        self.learned_window.focus_set()

    def open_log(self):
        if not is_open(self.log_window):
            self.log_window = LogWindow(self)
        self.log_window.lift()
        self.log_window.focus_set()

    def open_registered(self):
        if not is_open(self.registered_window):
            self.registered_window = RegisteredWindow(self)
        self.registered_window.lift()
        self.registered_window.focus_set()

    def save_masked(self):
        path = filedialog.asksaveasfilename(title="Save a copy with the plate hidden", defaultextension=".png",
                                            initialfile=self.app.path.stem + "_masked.png", filetypes=[("PNG picture", "*.png")])
        if path:
            mask_plate(self.app.result).save(path)
            self.speed_label.config(text=f"Saved {Path(path).name}. Check that no plate or face is visible.")

    def refresh_log(self):
        rows = self.app.logbook.entries()
        self.log_table.fill([(r[2], f"{r[0][5:]}  {r[1][:5]}", r[3]) for r in rows],
                            ["good" if r[3] == "Registered" else "" for r in rows])
        if is_open(self.log_window):
            self.log_window.refresh()


def is_open(window):
    return window is not None and bool(window.winfo_exists())
