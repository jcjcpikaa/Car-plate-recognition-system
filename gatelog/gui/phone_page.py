"""Page 5 - Phone: use a phone as the camera of the gate. gatelog/phone.py talks to the phone."""
from concurrent.futures import Future
from concurrent.futures import TimeoutError as TooLate
import queue
import threading
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from .. import checks, phone, power
from . import theme
from .theme import button, label, px
from .widgets import Figure, Panel, PlateSign, ReadingStrip

LOOK_EVERY = 40         # milliseconds between two looks at what the phone asked
NETWORK_EVERY = 75      # after so many looks (3 seconds): is the laptop still in the same network?
MOST_WAIT = 20          # seconds a phone waits for the window
STEPS = ("Connect the phone and this laptop to the same Wi-Fi. If the page does not open there, turn on the phone's hotspot, "
         "connect the laptop to it, and press Start again.",
         "Press Start. If Windows asks about the network, choose Allow.",
         "Scan the code with the phone's camera and open the link.",
         "The phone warns about the connection, because GateLog made its own certificate. Android: Advanced, then Proceed. "
         "iPhone: Show Details, then visit this website.")


class PhonePage(tk.Frame):
    title = "Phone"
    host, port = phone.EVERYWHERE, phone.PORT

    def __init__(self, parent, app):
        super().__init__(parent, bg=theme.CONCRETE)
        self.app, self.server, self.code_picture = app, None, None
        self.jobs, self.looks, self.starting, self.moved = queue.Queue(), 0, False, False
        side = Panel(self, "Use a phone as the camera", width=px(400))
        side.pack(side="right", fill="y", padx=(0, px(16)), pady=px(16))
        side.pack_propagate(False)
        for number, text in enumerate(STEPS, 1):
            row = tk.Frame(side, bg=theme.PANEL)
            row.pack(fill="x", padx=px(14), pady=(0, px(5)))
            label(row, str(number), 12, sign=True, anchor="n", width=2).pack(side="left", anchor="n")
            label(row, text, 9, anchor="w", justify="left", wraplength=px(335)).pack(side="left", fill="x")
        self.switch = button(side, "Start", self.switch_connection, "primary")
        self.switch.pack(fill="x", padx=px(14), pady=(px(4), px(8)))
        self.status = label(side, "", 11, sign=True, anchor="w", justify="left", wraplength=px(370))
        self.status.pack(fill="x", padx=px(14))
        self.address = tk.StringVar()
        self.address_box = tk.Entry(side, textvariable=self.address, state="readonly", font=(theme.TEXT, 9), relief="flat", bd=0,
                                    readonlybackground=theme.PANEL, fg=theme.INK, highlightthickness=0)  # can be copied
        self.address_box.pack(fill="x", padx=px(14), pady=(px(2), px(6)))
        self.code = tk.Canvas(side, bg=theme.PANEL, highlightthickness=0)
        self.code.pack(fill="both", expand=True, padx=px(14), pady=(0, px(12)))
        self.code.bind("<Configure>", lambda event: self.draw_code())

        left = tk.Frame(self, bg=theme.CONCRETE)
        left.pack(side="left", fill="both", expand=True, padx=px(16), pady=px(16))
        self.sign = PlateSign(left, height=80)
        self.sign.pack(side="bottom", fill="x")
        self.strip = ReadingStrip(left)
        self.strip.pack(side="bottom", fill="x", pady=px(8))
        self.figure = Figure(left, "Last photo from the phone")
        self.figure.view.empty = "Photos taken with the phone appear here."
        self.figure.pack(fill="both", expand=True)
        self.squares = None

    def show(self, result, path=None):
        """This page shows only what came from the phone."""

    # ----- the connection -----
    def switch_connection(self):
        if self.server:
            self.stop()
        elif not self.starting and self.app.ready():
            self.starting = True
            self.switch.config(state="disabled")
            self.say("Starting…")
            made = Future()
            threading.Thread(target=self.make_server, args=(made,), daemon=True).start()  # the certificate takes a second
            self.after(LOOK_EVERY, lambda: self.wait_for_server(made))

    def make_server(self, made):
        try:
            made.set_result(phone.PhoneServer(lambda: self.app.reader, self.app.logbook, self.photo_came, self.car_logged,
                                              self.in_window, host=self.host, port=self.port))
        except Exception as problem:  # shown by wait_for_server
            made.set_exception(problem)

    def wait_for_server(self, made):
        if not made.done():
            self.after(LOOK_EVERY, lambda: self.wait_for_server(made))
            return
        self.starting = False
        self.switch.config(state="normal")
        if made.exception():
            self.say(str(made.exception()), theme.RED)
            return
        self.server = made.result()
        power.full_speed()
        power.keep_awake(True)
        self.switch.config(text="Stop")
        self.app.loading.config(text="Phone connection is on")
        self.address.set(self.server.address)
        self.squares = phone.qr_code(self.server.address)
        self.draw_code()
        self.looks = 0
        self.look()

    def stop(self):
        if self.server is None:
            return
        server, self.server = self.server, None
        server.close()
        power.keep_awake(False)
        self.switch.config(text="Start")
        self.app.loading.config(text="")
        self.address.set("")
        self.squares = None
        self.draw_code()
        self.say("")

    def say(self, text, colour=theme.INK):
        self.status.config(text=text, fg=colour)

    def draw_code(self):
        """The QR code in whole pixels, so every square stays sharp."""
        self.code.delete("all")
        self.code_picture = None
        if self.squares is None:
            return
        squares = np.pad(self.squares, 2, constant_values=255)
        zoom = max(1, min(self.code.winfo_width(), self.code.winfo_height()) // len(squares))
        self.code_picture = ImageTk.PhotoImage(Image.fromarray(np.kron(squares, np.ones((zoom, zoom), np.uint8))))
        self.code.create_image(self.code.winfo_width() // 2, 0, image=self.code_picture, anchor="n")

    # ----- what the phones ask; these three run in the thread of the phone -----
    def in_window(self, job):
        """Let the window do the job and wait for its answer: the log and the pages belong to the window."""
        answer = Future()
        self.jobs.put((job, answer))
        try:
            return answer.result(MOST_WAIT)
        except TooLate:
            answer.cancel()  # so it is not done later, when the phone already heard that it failed
            raise phone.PhoneError("The GateLog window on the laptop is busy. Try again.", 503) from None

    # ----- in the window -----
    def look(self):
        """Do what the phones asked for, again and again while the connection is on."""
        if self.server is None:
            return
        while not self.jobs.empty():
            job, answer = self.jobs.get()
            if not answer.set_running_or_notify_cancel():
                continue
            try:
                answer.set_result(job())
            except Exception as problem:  # the phone hears about it
                answer.set_exception(problem)
        if self.looks % NETWORK_EVERY == 0:
            self.moved = self.server.moved()
        self.show_state()
        self.looks += 1
        self.after(LOOK_EVERY, self.look)

    def show_state(self):
        count = len(self.server.phones)
        if self.moved:
            self.say("The laptop changed its network, so this code no longer works. Press Stop, then Start.", theme.RED)
            return
        text = "Waiting for a phone" if not count else "Phone connected" if count == 1 else f"{count} phones connected"
        if not self.server.secure:
            text += ". Only Take photo works there, because Windows made no certificate."
        self.say(text, theme.GREEN if count else theme.INK)

    def photo_came(self, result, path):
        sure = checks.sure(result)
        outlines = [(c, "#35C27A" if sure else "#F0A31C", 3) for c in result.plate.outline()] if result.plate else []
        self.figure.show(result.rgb, f"{path.name}, read in {result.seconds:.1f} s. The other pages show this photo too.", outlines)
        self.strip.show(result)
        self.sign.show(result.plate.reading.spaced if result.plate else "", theme.GREEN if sure else theme.AMBER)
        gate = self.app.pages[0]
        if gate.camera is None:  # the laptop's own camera is not interrupted
            gate.photos, gate.position = [path], 0
            self.app.set_result(result, path)

    def car_logged(self, entry):
        gate = self.app.pages[0]
        gate.refresh_log()
        gate.barrier.raise_arm(f"{entry[2]} logged")
