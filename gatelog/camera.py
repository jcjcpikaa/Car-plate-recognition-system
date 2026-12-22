"""The PC's camera: hold up a phone photo of a plate, or point the camera at a car.

OpenCV is used only to get pictures out of the camera. The five modules still do all the processing.
"""
from datetime import datetime
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image

CAPTURES = Path(__file__).resolve().parent.parent / "captures"
WIDTH, HEIGHT = 1280, 720  # the size GateLog works at (imaging.MAX_SIDE)


class CameraError(Exception):
    """A camera problem, worded for the person at the gate."""


def open_webcam():
    try:
        import cv2
    except ImportError:
        raise CameraError("The camera needs OpenCV. Run this once, then start GateLog again:\n\n"
                          "py -3 -m pip install opencv-python-headless") from None
    device = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    device.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    device.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not device.isOpened():
        device.release()
        raise CameraError("The camera could not be opened. Close other programs that use it, such as Teams or Zoom, and check "
                          "that Windows Settings > Privacy & security > Camera lets desktop apps use it.")
    return device


class Camera:
    """Keeps the newest picture ready. A camera is slow to answer, so it runs beside the window."""

    def __init__(self, open_device=None):
        self.frame, self.error = None, ""  # frame: H x W x 3 uint8 RGB, replaced by each new picture
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(open_device or open_webcam,), daemon=True)
        self._thread.start()

    def _run(self, open_device):
        try:
            device = open_device()
        except CameraError as error:
            self.error = str(error)
            return
        try:
            while not self._stop.is_set():
                good, bgr = device.read()
                if not good:
                    self.error = "The camera stopped sending pictures. Check that it is connected, then try again."
                    return
                self.frame = np.ascontiguousarray(bgr[:, :, ::-1])  # OpenCV gives blue, green, red
        finally:
            device.release()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)


def save_capture(rgb, folder=None, source="camera"):
    """Save the picture like any other gate photo and return its path. source: "camera" or "phone"."""
    folder = Path(folder or CAPTURES)
    folder.mkdir(exist_ok=True)
    name, number = f"{source}_{datetime.now():%Y%m%d_%H%M%S}", 1
    path = folder / f"{name}.jpg"
    while path.exists():  # two pictures in one second
        number += 1
        path = folder / f"{name}_{number}.jpg"
    Image.fromarray(rgb).save(path, quality=95)
    return path
