"""Reads the pictures of the camera while they come in, so the window or the phone can show the plate live.

Every reading runs all five modules, exactly like a photo. One picture can be blurred, so a number only
counts as confirmed when several pictures in a row give the same sure number.
"""
import threading

import numpy as np
from PIL import Image

from . import checks

SAME_READINGS = 3
SMALL = 800  # a copy this wide is read first, in about 60 % of the time


class SameNumber:
    """Counts how many pictures in a row gave the same sure number."""

    def __init__(self):
        self.text, self.count = "", 0

    def add(self, result):
        """Returns True when the number is confirmed."""
        if not checks.sure(result):
            self.text, self.count = "", 0
        elif result.text == self.text:
            self.count += 1
        else:
            self.text, self.count = result.text, 1
        return self.count >= SAME_READINGS


def shrink(frame):
    height, width = frame.shape[:2]
    if width <= SMALL:
        return frame
    return np.asarray(Image.fromarray(frame).resize((SMALL, round(height * SMALL / width)), Image.Resampling.BOX))


class Watch:
    """Reads the pictures of one camera, one after the other, until a number is confirmed."""

    def __init__(self, reader):
        self.reader, self.same, self.small = reader, SameNumber(), True

    def read(self, frame):
        """Returns (result, True when the number is confirmed)."""
        result = self.reader.read(shrink(frame) if self.small else frame, tries=1)
        self.small = result.plate is not None or not self.small  # nothing found: look at the full picture next time
        return result, self.same.add(result)


class LiveReader:
    """Reads the newest picture of the PC's camera again and again, beside the window."""

    def __init__(self, reader, camera):
        self.watch, self.camera = Watch(reader), camera
        self.same = self.watch.same
        self.result = self.confirmed = None  # the newest reading; the picture that confirmed the number
        self.error = ""
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last = None
        while not self._stop.is_set() and self.confirmed is None:
            frame = self.camera.frame
            if frame is None or frame is last:
                self._stop.wait(0.01)
                continue
            last = frame
            try:
                result, confirmed = self.watch.read(frame)
            except Exception as error:  # shown to the user by the Gate page
                self.error = f"The camera picture could not be read.\n{error}"
                return
            self.result = result
            if confirmed:
                self.confirmed = frame

    def close(self):
        self._stop.set()  # a reading that is still running ends by itself and is not used
