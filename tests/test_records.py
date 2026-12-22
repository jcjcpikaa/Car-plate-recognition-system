"""Checks for the visitor log window and the registered cars window. They use a temporary folder, never your real log."""
from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gatelog.logbook import Logbook  # noqa: E402
from gatelog.pipeline import GateReader  # noqa: E402


class RegisteredTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.book = Logbook(self.folder)
        self.book.register("WMT 313", "Unit 4")
        self.book.register("ABC 12", "Unit 9")

    def test_deleted_car_stays_deleted_and_is_a_visitor_again(self):
        self.book.unregister("wmt 313")
        for book in (self.book, Logbook(self.folder)):
            self.assertEqual(book.registered, {"ABC12": "Unit 9"})
            self.assertEqual(book.lookup("WMT 313"), ("Visitor", ""))

    def test_deleting_does_not_change_past_visits(self):
        self.book.add("WMT 313", 0.8, False, "a.jpg", datetime(2026, 12, 22, 8, 30))
        self.book.unregister("WMT 313")
        self.assertEqual(self.book.entries()[0][3:5], ["Registered", "Unit 4"])

    def test_list_is_unchanged_when_the_file_cannot_be_saved(self):
        with mock.patch("builtins.open", side_effect=PermissionError):
            with self.assertRaises(OSError):
                self.book.unregister("WMT 313")
            with self.assertRaises(OSError):
                self.book.register("NEW 1", "Unit 1")
        self.assertEqual(sorted(self.book.registered), ["ABC12", "WMT313"])


class LogTests(unittest.TestCase):
    def test_deleting_one_visit_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as folder:
            book = Logbook(folder)
            for minute in (1, 2, 3):
                book.add("ABC 12", 0.5, False, f"{minute}.jpg", datetime(2026, 12, 1, 8, minute))
            book.delete_entry(book.entries()[1])
            self.assertEqual([r[7] for r in Logbook(folder).entries()], ["3.jpg", "1.jpg"])
            book.delete_entry(["not", "there"])  # already gone: nothing happens
            self.assertEqual(len(book.entries()), 2)
            book.add("ABC 12", 0.5, False, "4.jpg", datetime(2026, 12, 1, 8, 4))
            self.assertEqual(len(book.entries()), 3)


class RecordWindowTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from make_test_scenes import make_scene
        from gatelog.gui import app as gui
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.book = Logbook(folder.name)
        with mock.patch.object(gui, "Logbook", lambda: self.book):
            try:
                self.window = gui.App()
            except tk.TclError as error:
                self.skipTest(f"no screen: {error}")
        self.addCleanup(self.window.destroy)
        self.problems = []
        self.window.report_callback_exception = lambda *error: self.problems.append(error)
        self.window.reader = GateReader()
        self.gate = self.window.pages[0]
        picture, self.plate = make_scene("day", np.random.default_rng(4))
        self.photo = Path(folder.name) / "car.png"
        picture.save(self.photo)

    def rows(self, table):
        return [[str(v).strip() for v in table.tree.item(i, "values")] for i in table.tree.get_children()]

    def test_log_window_shows_every_column_and_follows_new_cars(self):
        self.book.add("ABC 12", 0.5, True, "a.jpg", datetime(2026, 12, 1, 8, 30))
        self.gate.log_window_button.invoke()
        shown = self.gate.log_window
        self.assertEqual(self.rows(shown.table), [["2026-12-01", "08:30:00", "ABC 12", "Visitor", "", "0.50", "yes", "a.jpg"]])
        self.gate.load([self.photo])
        self.gate.log_button.invoke()
        self.assertEqual([r[7] for r in self.rows(shown.table)], ["car.png", "a.jpg"])
        self.gate.log_window_button.invoke()
        self.assertIs(self.gate.log_window, shown)  # one window, not a second copy
        shown.destroy()
        self.gate.log_window_button.invoke()
        self.assertIsNot(self.gate.log_window, shown)
        self.assertEqual(self.problems, [])

    def test_deleting_a_visit_updates_both_lists(self):
        self.book.add("ABC 12", 0.5, True, "a.jpg", datetime(2026, 12, 1, 8, 30))
        self.book.add("XYZ 9", 0.5, True, "b.jpg", datetime(2026, 12, 1, 8, 31))
        self.gate.log_window_button.invoke()
        shown = self.gate.log_window
        self.assertEqual(shown.delete.cget("state"), "disabled")
        shown.table.tree.selection_set(shown.table.tree.get_children()[1])
        self.window.update()
        with mock.patch("gatelog.gui.records.messagebox.askyesno", return_value=False):
            shown.delete.invoke()
        self.assertEqual(len(self.book.entries()), 2)
        with mock.patch("gatelog.gui.records.messagebox.askyesno", return_value=True) as asked:
            shown.delete.invoke()
        self.assertIn("ABC 12", asked.call_args.args[1])
        self.assertEqual([r[2] for r in self.rows(shown.table)], ["XYZ 9"])
        self.assertEqual([r[0] for r in self.rows(self.gate.log_table)], ["XYZ 9"])
        self.assertEqual(self.problems, [])

    def test_file_open_in_excel_gives_a_message(self):
        self.book.register("ABC 12", "Unit 9")
        self.gate.registered_button.invoke()
        shown = self.gate.registered_window
        shown.table.tree.selection_set(shown.table.tree.get_children()[0])
        self.window.update()
        with mock.patch("gatelog.gui.records.messagebox.askyesno", return_value=True), \
                mock.patch("gatelog.gui.records.messagebox.showerror") as told, \
                mock.patch.object(self.book, "_save_registered", side_effect=PermissionError):
            shown.delete.invoke()
        self.assertIn("registered.csv", told.call_args.args[1])
        self.assertEqual(len(self.rows(shown.table)), 1)

    def test_excel_button(self):
        self.gate.log_window_button.invoke()
        self.assertEqual(self.gate.log_window.excel.cget("state"), "disabled")  # there is no file yet
        self.gate.load([self.photo])
        self.gate.log_button.invoke()
        with mock.patch("gatelog.gui.records.os.startfile", create=True) as opened:
            self.gate.log_window.excel.invoke()
        opened.assert_called_once_with(self.book.log_path)

    def test_delete_asks_first_and_updates_the_car_on_screen(self):
        self.book.register(self.plate, "Unit 4")
        self.book.register("ABC 12", "Unit 9")
        self.gate.load([self.photo])
        self.assertEqual(self.gate.status.cget("text"), "Registered: Unit 4")
        self.gate.registered_button.invoke()
        shown = self.gate.registered_window
        self.assertEqual(shown.delete.cget("state"), "disabled")
        row = [r[0].replace(" ", "") for r in self.rows(shown.table)].index(self.plate)
        shown.table.tree.selection_set(shown.table.tree.get_children()[row])
        self.window.update()
        self.assertEqual(shown.delete.cget("state"), "normal")
        with mock.patch("gatelog.gui.records.messagebox.askyesno", return_value=False):
            shown.delete.invoke()
        self.assertEqual(len(self.book.registered), 2)
        with mock.patch("gatelog.gui.records.messagebox.askyesno", return_value=True) as asked:
            shown.delete.invoke()
        self.assertIn("Unit 4", asked.call_args.args[1])
        self.assertEqual(self.book.registered, {"ABC12": "Unit 9"})
        self.assertEqual(self.rows(shown.table), [["ABC 12", "Unit 9"]])
        self.assertEqual(shown.delete.cget("state"), "disabled")
        self.assertEqual(self.gate.status.cget("text"), "Visitor")
        self.assertEqual(self.problems, [])

    def test_newly_registered_car_appears_in_the_open_window(self):
        self.gate.registered_button.invoke()
        self.gate.load([self.photo])
        with mock.patch("gatelog.gui.gate_page.simpledialog.askstring", side_effect=["Unit 7", ""]):
            self.gate.register_button.invoke()
        self.assertEqual([r[1] for r in self.rows(self.gate.registered_window.table)], ["Unit 7"])


if __name__ == "__main__":
    unittest.main()
