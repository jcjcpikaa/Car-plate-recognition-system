"""Checks for the phone: the connection, what the phone gets back, and the Phone page.
No phone is needed: the test sends pictures the way the phone's page does. Everything stays on this PC (127.0.0.1)."""
import gc
import io
import json
import os
from pathlib import Path
import ssl
import sys
import tempfile
import threading
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from gatelog import camera, live, phone, power  # noqa: E402
from gatelog.imaging import load_image  # noqa: E402
from gatelog.logbook import Logbook  # noqa: E402
from gatelog.pipeline import GateReader  # noqa: E402
from make_test_scenes import make_scene  # noqa: E402
from test_camera import wait_for  # noqa: E402

READER = GateReader()
SCENE, PLATE = make_scene("day", np.random.default_rng(4))


def jpeg(picture, **options):
    file = io.BytesIO()
    picture.convert("RGB").save(file, "JPEG", quality=95, **options)
    return file.getvalue()


class ServerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.book = Logbook(self.folder)
        self.shown, self.logged = [], []
        self.server = phone.PhoneServer(lambda: READER, self.book, on_photo=lambda *seen: self.shown.append(seen),
                                        on_log=self.logged.append, captures=self.folder / "captures", host="127.0.0.1", port=0, secure=False)
        self.addCleanup(self.server.close)

    def send(self, action, body=None, who="one", address=None):
        url = f"{address or self.server.address}{action}{'&' if '?' in action else '?'}phone={who}"
        try:
            with urlopen(Request(url, data=body), timeout=30) as answer:
                return json.loads(answer.read())
        except HTTPError as problem:
            with problem:
                return {"status": problem.code, **json.loads(problem.read() or b"{}")}

    def test_the_page_is_only_given_to_someone_with_the_code(self):
        with urlopen(self.server.address) as answer:
            self.assertIn("text/html", answer.headers["Content-Type"])
            self.assertIn(b"GateLog", answer.read())
        self.assertIn(self.server.code, self.server.address)
        self.assertGreaterEqual(len(self.server.code), 8)
        wrong = self.server.address.replace(self.server.code, "x" * len(self.server.code))
        for action in ("visits", "photo", "live", "log"):
            self.assertEqual(self.send(action, None if action == "visits" else b"x", address=wrong)["status"], 404)
        self.assertEqual(self.shown, [])

    def test_two_starts_never_have_the_same_code(self):
        other = phone.PhoneServer(lambda: READER, self.book, host="127.0.0.1", port=0, secure=False)
        self.addCleanup(other.close)
        self.assertNotEqual(other.code, self.server.code)

    def test_a_live_picture_gives_border_number_percentages_and_segmentation(self):
        got = self.send("live", jpeg(SCENE))
        self.assertEqual(got["text"], PLATE)
        self.assertTrue(got["sure"])
        self.assertEqual(got["same"], 1)
        self.assertFalse(got["confirmed"])
        self.assertEqual(len(got["border"][0]), 4)
        self.assertEqual(len(got["characters"]), len(PLATE))
        for corners in got["border"]:
            self.assertTrue(all(0 <= x <= 1 and 0 <= y <= 1 for x, y in corners))
        for char, one in zip(PLATE, got["characters"]):
            self.assertEqual(one["text"], char)
            self.assertIn(char, [name for name, _ in one["could_be"]])
            self.assertEqual(len(one["box"]), 4)
        self.assertTrue(got["cut"]["picture"].startswith("data:image/png;base64,"))

    def test_three_same_live_readings_confirm_and_a_new_start_counts_again(self):
        answers = [self.send("live", jpeg(SCENE)) for _ in range(live.SAME_READINGS)]
        self.assertEqual([a["confirmed"] for a in answers], [False, False, True])
        self.assertEqual(self.send("live?start=1", jpeg(SCENE))["same"], 1)

    def test_two_phones_do_not_count_together(self):
        self.send("live", jpeg(SCENE), who="one")
        self.assertEqual(self.send("live", jpeg(SCENE), who="two")["same"], 1)
        self.assertEqual(self.send("live", jpeg(SCENE), who="one")["same"], 2)

    def test_a_photo_is_saved_read_in_full_and_shown_on_the_laptop(self):
        self.book.register(PLATE, "Aina", "A-3-6")
        got = self.send("photo", jpeg(SCENE))
        self.assertEqual(got["text"], PLATE)
        self.assertEqual((got["kind"], got["holder"]), ("Registered", "Aina, A-3-6"))
        (result, path), = self.shown
        self.assertEqual((result.text, path.name), (PLATE, got["photo"]))
        self.assertTrue(path.name.startswith("phone_"))
        self.assertEqual(READER.read_file(path).text, PLATE)  # the laptop reads the saved file the same way

    def test_the_saved_photo_is_upright_and_has_no_place_or_owner(self):
        turned = SCENE.transpose(Image.Transpose.ROTATE_90)
        details = Image.Exif()
        details[0x0112] = 6                              # "turn this picture 90 degrees", as phones write it
        details[0x010F] = "PhoneMaker"
        details.get_ifd(0x8825)[1] = "N"                 # GPS
        self.assertEqual(self.send("photo", jpeg(turned, exif=details))["text"], PLATE)
        with Image.open(self.shown[0][1]) as saved:
            self.assertEqual(saved.size, SCENE.size)
            self.assertEqual(dict(saved.getexif()), {})

    def test_two_photos_in_the_same_second_are_both_kept(self):
        for _ in range(2):
            self.send("photo", jpeg(SCENE.resize((320, 180))))
        self.assertEqual(len({path for _, path in self.shown}), 2)
        self.assertEqual(len(list((self.folder / "captures").iterdir())), 2)

    def test_logging_writes_the_corrected_number(self):
        name = self.send("photo", jpeg(SCENE))["photo"]
        got = self.send("log", json.dumps({"plate": "wxy 12"}).encode())
        self.assertEqual(got["entry"]["plate"], "WXY 12")
        entry, = self.book.entries()
        self.assertEqual((entry[2], entry[6], entry[7]), ("WXY 12", "yes", name))
        self.assertEqual(self.logged, [entry])
        self.assertEqual([v["plate"] for v in self.send("visits")["visits"]], ["WXY 12"])

    def test_problems_are_explained(self):
        self.assertIn("photo first", self.send("log", b'{"plate": "WXY12"}')["error"])
        self.assertIn("picture", self.send("photo", b"this is no picture")["error"])
        self.assertIn("picture", self.send("live", b"")["error"])
        self.send("photo", jpeg(SCENE))
        self.assertIn("Type the plate number", self.send("log", b'{"plate": " "}')["error"])
        self.assertEqual(self.send("log", b"not json")["status"], 400)
        with mock.patch.object(self.book, "add", side_effect=PermissionError):
            self.assertIn("open in another program", self.send("log", b'{"plate": "WXY12"}')["error"])
        self.assertEqual(self.book.entries(), [])
        self.assertEqual(self.send("nothing", b"x")["status"], 404)

    def test_a_file_that_is_far_too_large_is_refused(self):
        with mock.patch.object(phone, "MOST_BYTES", 100):
            self.assertEqual(self.send("photo", b"x" * 101)["status"], 413)

    def test_a_phone_that_comes_while_the_characters_load_is_told_to_wait(self):
        with mock.patch.object(self.server, "get_reader", lambda: None):
            self.assertIn("loading", self.send("live", jpeg(SCENE))["error"])

    def test_after_closing_nobody_is_served(self):
        address = self.server.address
        self.server.close()
        with self.assertRaises(OSError):
            urlopen(address, timeout=3)

    def test_a_phone_that_is_still_connected_is_not_served_after_closing(self):
        import http.client
        line = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)  # stays open, like a browser's
        self.addCleanup(line.close)
        line.request("GET", f"/{self.server.code}/visits?phone=one")
        with line.getresponse() as answer:
            self.assertEqual(answer.status, 200)
            answer.read()
        self.server.close()
        line.request("POST", f"/{self.server.code}/photo?phone=one", jpeg(SCENE))
        with line.getresponse() as answer:
            self.assertEqual(answer.status, 404)
        self.assertEqual(self.shown, [])

    def test_the_laptop_knows_how_many_phones_there_are(self):
        self.assertEqual(len(self.server.phones), 0)
        self.send("visits", who="one")
        self.send("visits", who="one")
        self.send("visits", who="two")
        self.assertEqual(len(self.server.phones), 2)


class SecureTests(unittest.TestCase):
    """Phones give the camera only to secure pages (https)."""

    @unittest.skipUnless(sys.platform == "win32", "Windows makes the certificate")
    def test_the_connection_is_encrypted_and_no_key_is_left_behind(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tempfile, "tempdir", folder):
            server = phone.PhoneServer(lambda: READER, Logbook(folder), host="127.0.0.1", port=0)
            self.addCleanup(server.close)
            self.assertEqual(list(Path(folder).iterdir()), [])
        self.assertTrue(server.secure)
        self.assertTrue(server.address.startswith("https://127.0.0.1:"))
        trust = ssl.create_default_context(cadata=server.certificate)  # accept only this very certificate, for this address
        with urlopen(server.address, context=trust, timeout=10) as answer:
            self.assertIn(b"GateLog", answer.read())

    def test_without_a_certificate_the_page_still_works_for_photos(self):
        with mock.patch.object(phone, "make_certificate", side_effect=OSError):
            server = phone.PhoneServer(lambda: READER, None, host="127.0.0.1", port=0)
        self.addCleanup(server.close)
        self.assertFalse(server.secure)
        self.assertTrue(server.address.startswith("http://"))

    @unittest.skipUnless(sys.platform == "win32", "Windows makes the certificate")
    def test_a_silent_visitor_does_not_block_the_others(self):
        import socket
        server = phone.PhoneServer(lambda: READER, None, host="127.0.0.1", port=0)
        self.addCleanup(server.close)
        with socket.create_connection(("127.0.0.1", server.port)):  # connects and says nothing, as browsers sometimes do
            trust = ssl.create_default_context(cadata=server.certificate)
            with urlopen(server.address, context=trust, timeout=5) as answer:
                self.assertEqual(answer.status, 200)


class WindowTests(unittest.TestCase):
    """The Phone page of the window."""

    def setUp(self):
        import tkinter as tk
        from gatelog.gui import app as gui
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.book = Logbook(self.folder)
        for patch in (mock.patch.object(gui, "Logbook", lambda: self.book), mock.patch.object(camera, "CAPTURES", self.folder / "captures"),
                      mock.patch.object(phone, "make_certificate", side_effect=OSError)):  # SecureTests looks at the certificate
            patch.start()
            self.addCleanup(patch.stop)
        try:
            self.window = gui.App()
        except tk.TclError as error:
            self.skipTest(f"no screen: {error}")
        self.problems = []
        self.window.report_callback_exception = lambda *error: self.problems.append(error)
        self.window.reader = READER
        self.gate, self.page = self.window.pages[0], self.window.pages[-1]
        self.page.host, self.page.port = "127.0.0.1", 0  # only this PC, so Windows does not ask about the network

    def tearDown(self):
        if self.window:
            self.window.close()
        self.window = self.gate = self.page = None
        gc.collect()  # here, so Python does not clean up the old window later, inside another thread
        self.assertEqual(self.problems, [])

    def start(self):
        self.page.switch.invoke()
        self.assertTrue(wait_for(lambda: self.page.server is not None, between=self.window.update))
        self.window.update()

    def send(self, action, body=None):
        """Ask like a phone does, while the window goes on."""
        got = []

        def ask():
            try:
                with urlopen(Request(f"{self.page.server.address}{action}?phone=one", data=body), timeout=30) as answer:
                    got.append(json.loads(answer.read()))
            except HTTPError as problem:
                with problem:
                    got.append(json.loads(problem.read()))
        threading.Thread(target=ask, daemon=True).start()
        self.assertTrue(wait_for(lambda: got, seconds=30, between=self.window.update))
        self.window.update()
        return got[0]

    def test_start_shows_the_address_and_stop_ends_it(self):
        self.assertEqual(self.page.title, "Phone")
        self.assertEqual(self.page.address.get(), "")
        self.start()
        address = self.page.server.address
        self.assertEqual(self.page.address.get(), address)
        self.assertIsNotNone(self.page.code_picture)
        self.assertEqual(self.page.switch.cget("text"), "Stop")
        self.page.switch.invoke()
        self.assertIsNone(self.page.server)
        self.assertEqual((self.page.address.get(), self.page.switch.cget("text")), ("", "Start"))
        self.assertIsNone(self.page.code_picture)
        with self.assertRaises(OSError):
            urlopen(address, timeout=3)

    def test_a_phone_photo_is_shown_on_every_page_and_can_be_logged(self):
        self.start()
        got = self.send("photo", jpeg(SCENE))
        self.assertEqual(got["text"], PLATE)
        self.assertEqual((self.window.result.text, self.window.path.name), (PLATE, got["photo"]))
        self.assertEqual(self.gate.entry_text.get().replace(" ", ""), PLATE)
        self.assertEqual(self.page.sign.text.replace(" ", ""), PLATE)
        self.send("log", json.dumps({"plate": PLATE}).encode())
        self.assertEqual(len(self.book.entries()), 1)
        self.assertEqual(len(self.gate.log_table.tree.get_children()), 1)
        self.assertIn("logged", self.gate.barrier.message)

    def test_a_phone_photo_does_not_disturb_the_laptops_own_camera(self):
        self.start()
        self.gate.camera = opened = mock.Mock()
        try:
            self.send("photo", jpeg(SCENE))
            self.assertIs(self.gate.camera, opened)
            self.assertIsNone(self.window.result)
            self.assertEqual(self.page.sign.text.replace(" ", ""), PLATE)
        finally:
            self.gate.camera = None

    def test_the_page_says_when_a_phone_is_connected_and_when_the_network_changed(self):
        self.start()
        self.assertIn("Waiting", self.page.status.cget("text"))
        self.send("visits")
        self.assertTrue(wait_for(lambda: "connected" in self.page.status.cget("text"), between=self.window.update))
        self.page.server.follows_network = True  # as when the address was found by itself
        with mock.patch.object(phone, "main_address", return_value="10.1.2.3"):
            self.assertTrue(wait_for(lambda: "network" in self.page.status.cget("text"), between=self.window.update))

    def test_without_a_network_it_says_what_to_do(self):
        self.page.host = phone.EVERYWHERE
        with mock.patch.object(phone, "addresses", return_value=[]):
            self.page.switch.invoke()
            self.assertTrue(wait_for(lambda: "Wi-Fi" in self.page.status.cget("text"), between=self.window.update))
        self.assertIsNone(self.page.server)
        self.assertEqual(self.page.switch.cget("text"), "Start")

    def test_closing_the_window_ends_the_connection(self):
        self.start()
        address = self.page.server.address
        self.window.close()
        self.window = None
        with self.assertRaises(OSError):
            urlopen(address, timeout=3)


class PowerTests(unittest.TestCase):
    """While someone walks around with the phone, nobody touches the laptop."""

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_windows_accepts_full_speed_and_staying_awake(self):
        self.assertTrue(power.full_speed())
        self.assertTrue(power.keep_awake(True))
        self.assertTrue(power.keep_awake(False))

    def test_other_systems_simply_go_on(self):
        with mock.patch.object(power, "kernel", return_value=None):
            self.assertFalse(power.full_speed())
            self.assertFalse(power.keep_awake(True))


class AddressTests(unittest.TestCase):
    def test_the_qr_code_holds_the_address(self):
        import cv2
        address = "https://192.168.43.17:8443/Ab3dEf9hJk/"
        code = phone.qr_code(address)
        self.assertEqual(code.dtype, np.uint8)
        self.assertEqual(cv2.QRCodeDetector().detectAndDecode(np.kron(code, np.ones((8, 8), np.uint8)))[0], address)

    def test_addresses_that_a_phone_cannot_reach_are_left_out(self):
        found = ("laptop", [], ["169.254.1.2", "127.0.0.1", "192.168.0.7"])
        with mock.patch.object(phone, "main_address", return_value=""), mock.patch.object(phone.socket, "gethostbyname_ex", return_value=found):
            self.assertEqual(phone.addresses(), ["192.168.0.7"])
        with mock.patch.object(phone, "main_address", return_value="10.0.0.5"), \
                mock.patch.object(phone.socket, "gethostbyname_ex", return_value=found):
            self.assertEqual(phone.addresses(), ["10.0.0.5", "192.168.0.7"])


if __name__ == "__main__":
    unittest.main()
