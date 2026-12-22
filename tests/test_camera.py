"""Checks for the camera. A pretend camera is used, so no webcam is needed."""
import gc
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gatelog import camera  # noqa: E402
from gatelog.imaging import load_image  # noqa: E402
from gatelog.logbook import Logbook  # noqa: E402
from gatelog.pipeline import GateReader  # noqa: E402


class PretendDevice:
    """Gives the same picture again and again, in OpenCV's blue-green-red order."""

    def __init__(self, rgb, good_frames=None):
        self.bgr, self.left, self.released = rgb[:, :, ::-1].copy(), good_frames, False

    def read(self):
        time.sleep(1 / 30)  # like a real camera, 30 pictures a second
        if self.left is not None:
            self.left -= 1
            if self.left < 0:
                return False, None
        return True, self.bgr

    def release(self):
        self.released = True


def wait_for(condition, seconds=5, between=lambda: None):
    end = time.perf_counter() + seconds
    while not condition() and time.perf_counter() < end:
        between()
        time.sleep(0.01)
    return condition()


class CameraTests(unittest.TestCase):
    def test_gives_red_as_red_and_lets_the_camera_go(self):
        red = np.zeros((4, 6, 3), np.uint8)
        red[:, :, 0] = 200
        device = PretendDevice(red)
        cam = camera.Camera(lambda: device)
        self.assertTrue(wait_for(lambda: cam.frame is not None))
        np.testing.assert_array_equal(cam.frame, red)
        cam.close()
        self.assertTrue(device.released)
        self.assertEqual(cam.error, "")

    def test_camera_that_cannot_open_gives_a_message(self):
        def fail():
            raise camera.CameraError("in use")
        cam = camera.Camera(fail)
        self.assertTrue(wait_for(lambda: cam.error))
        self.assertEqual(cam.error, "in use")
        cam.close()

    def test_camera_unplugged_while_running_gives_a_message(self):
        device = PretendDevice(np.zeros((4, 6, 3), np.uint8), good_frames=3)
        cam = camera.Camera(lambda: device)
        self.assertTrue(wait_for(lambda: cam.error))
        self.assertTrue(wait_for(lambda: device.released))
        cam.close()

    def test_saved_picture_can_be_opened_again(self):
        with tempfile.TemporaryDirectory() as folder:
            path = camera.save_capture(np.full((40, 60, 3), 90, np.uint8), Path(folder) / "captures")
            rgb, size = load_image(path)
        self.assertEqual(size, (60, 40))
        self.assertAlmostEqual(float(rgb.mean()), 90, delta=2)


class CameraWindowTest(unittest.TestCase):
    """The camera buttons on the Gate page."""

    def setUp(self):
        import tkinter as tk
        from make_test_scenes import make_scene
        from gatelog.gui import app as gui
        picture, self.text = make_scene("day", np.random.default_rng(4))
        self.scene = np.asarray(picture)
        self.live_scene = np.full_like(self.scene, 120)  # no car, so the camera waits
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        folder = Path(self.folder.name)
        for patch in (mock.patch.object(gui, "Logbook", lambda: Logbook(folder)), mock.patch.object(camera, "CAPTURES", folder / "captures"),
                      mock.patch.object(camera, "open_webcam", self.open_pretend)):
            patch.start()
            self.addCleanup(patch.stop)
        try:
            self.window = gui.App()
        except tk.TclError as error:
            self.skipTest(f"no screen: {error}")
        self.problems = []
        self.window.report_callback_exception = lambda *error: self.problems.append(error)
        self.window.reader = GateReader()
        self.gate = self.window.pages[0]

    def tearDown(self):
        self.gate.close_camera()
        self.window.destroy()
        self.window = self.gate = None
        gc.collect()  # here, so Python does not clean up the old window later, inside the reading thread

    def open_pretend(self):
        self.device = PretendDevice(self.live_scene)
        return self.device

    def wait_for_picture(self):
        self.assertTrue(wait_for(lambda: self.gate.capture_button.cget("state") == "normal", between=self.window.update))

    def test_live_view_shows_the_plate_then_captures_by_itself(self):
        self.live_scene = self.scene
        seen = []

        def look():
            self.window.update()
            if self.gate.camera and self.gate.last_result is not None:
                seen.append((self.gate.sign.text.replace(" ", ""), len(self.gate.view.outlines), len(self.gate.strip.columns)))
        self.gate.camera_button.invoke()
        self.assertTrue(wait_for(lambda: self.gate.camera is None, seconds=30, between=look))
        self.assertIn((self.text, 1 + len(self.text), len(self.text)), seen)  # the plate, its border and characters, the percentages
        self.window.update()
        self.assertEqual(self.window.result.text, self.text)
        self.assertTrue(self.device.released)
        self.assertEqual([p.name for p in (Path(self.folder.name) / "captures").iterdir()], [self.window.path.name])
        self.assertEqual(self.gate.log_button.cget("state"), "normal")
        self.assertEqual(self.problems, [])

    def test_the_capture_button_is_in_view_in_the_smallest_window(self):
        self.window.geometry("{}x{}".format(*self.window.minsize()))
        self.gate.camera_button.invoke()
        self.wait_for_picture()
        self.window.update()
        self.assertTrue(self.gate.capture_button.winfo_ismapped())

    def test_a_picture_without_a_plate_is_never_captured(self):
        self.gate.camera_button.invoke()
        self.assertTrue(wait_for(lambda: self.gate.last_result is not None, seconds=20, between=self.window.update))
        first = self.gate.last_result
        self.assertTrue(wait_for(lambda: self.gate.last_result is not first, seconds=20, between=self.window.update))
        self.assertIsNotNone(self.gate.camera)
        self.assertEqual(self.gate.sign.text, "")
        self.assertFalse((Path(self.folder.name) / "captures").exists())

    def test_capture_reads_the_plate_and_closes_the_camera(self):
        self.live_scene = self.scene
        self.gate.camera_button.invoke()
        self.wait_for_picture()
        self.gate.capture_button.invoke()
        self.window.update()
        self.assertEqual(self.window.result.text, self.text)
        self.assertTrue(self.device.released)
        self.assertIsNone(self.gate.camera)
        self.assertEqual([p.name for p in (Path(self.folder.name) / "captures").iterdir()], [self.window.path.name])
        self.gate.log_button.invoke()
        self.assertEqual(self.window.logbook.entries()[0][7], self.window.path.name)
        self.assertEqual(self.problems, [])

    def test_leaving_the_gate_page_or_opening_a_photo_closes_the_camera(self):
        path = Path(self.folder.name) / "photo.png"
        camera.Image.fromarray(self.scene).save(path)
        for leave in (lambda: self.window.open_page(1), lambda: self.window.open_photo(path), self.gate.camera_button.invoke):
            self.window.open_page(0)
            self.gate.camera_button.invoke()
            self.wait_for_picture()
            leave()
            self.window.update()
            self.assertIsNone(self.gate.camera)
            self.assertTrue(self.device.released)
        self.assertEqual(self.problems, [])

    def test_closing_without_a_capture_brings_the_last_car_back(self):
        path = Path(self.folder.name) / "photo.png"
        camera.Image.fromarray(self.scene).save(path)
        self.window.open_photo(path)
        self.gate.camera_button.invoke()
        self.wait_for_picture()
        self.assertEqual(self.gate.log_button.cget("state"), "disabled")  # no car to log while the camera is live
        self.gate.camera_button.invoke()
        self.assertEqual(self.gate.log_button.cget("state"), "normal")
        self.assertEqual(self.gate.file_label.cget("text"), "photo.png")

    def test_problem_is_shown_and_the_page_still_works(self):
        def fail():
            raise camera.CameraError("in use")
        with mock.patch.object(camera, "open_webcam", fail), mock.patch("gatelog.gui.gate_page.messagebox.showerror") as shown:
            self.gate.camera_button.invoke()
            self.assertTrue(wait_for(lambda: shown.called, between=self.window.update))
        self.assertIsNone(self.gate.camera)
        self.assertEqual(self.gate.camera_button.cget("text"), "Use camera")


if __name__ == "__main__":
    unittest.main()
