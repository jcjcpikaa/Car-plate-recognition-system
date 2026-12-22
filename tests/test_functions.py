"""Checks for the functions around the algorithm: photo checks, learning one plate, labels from photo names,
the barrier check, the unit of a registered car and the saved patch. Everything is written to temporary folders."""
import csv
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gatelog import checks, evaluation, learning, patch  # noqa: E402
from gatelog.logbook import Logbook  # noqa: E402
from gatelog.pipeline import GateReader  # noqa: E402
from gatelog.recognition import DATA, Character  # noqa: E402
from gatelog.training import COPIES, load_recognizer  # noqa: E402
from make_test_scenes import make_scene  # noqa: E402

READER = GateReader()
ROWS = 1 + COPIES  # every learned character is kept once as it is and a few times blurred


def temporary(test):
    folder = tempfile.TemporaryDirectory()
    test.addCleanup(folder.cleanup)
    return Path(folder.name)


def scene(folder, name="car.png", condition="day", seed=4):
    picture, plate = make_scene(condition, np.random.default_rng(seed))
    picture.save(folder / name)
    return folder / name, plate


def outcome(plate, read, condition="day", difficulty="easy"):
    photo = evaluation.Photo(Path(f"{plate}.jpg"), plate, condition, difficulty, "test")
    return evaluation.Outcome(photo, read, 0.5, 0.5, evaluation.align(plate, read))


class PhotoCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            path, cls.plate = scene(Path(folder))
            cls.result = READER.read_file(path)
            cls.nothing = READER.read(np.zeros((120, 160, 3), np.uint8))

    def test_decision(self):
        book = Logbook(temporary(self))
        self.assertEqual(checks.decision(self.result, book), "Visitor: log the car")
        book.register(self.plate, "Unit 4")
        self.assertEqual(checks.decision(self.result, book), "Registered: open the barrier")
        self.assertEqual(checks.decision(self.nothing, book), "No plate read: the guard checks the car")

    def test_unsure_reading_goes_to_the_guard_even_for_a_registered_car(self):
        book = Logbook(temporary(self))
        book.register(self.plate, "Unit 4")
        with mock.patch.object(self.result.plate.reading, "confidence", 0.1):
            self.assertEqual(checks.decision(self.result, book), "Not sure: the guard checks the number")

    def test_checks_compare_measured_with_target(self):
        rows = {name: (target, met) for name, _, target, met in checks.photo_checks(self.result, 2)}
        self.assertEqual(rows["Plate found"], ("yes", True))
        self.assertEqual(rows["Standard plate format"], ("yes", True))
        self.assertEqual(rows["Reading time"][0], "at most 2 s")
        slow = {name: met for name, _, _, met in checks.photo_checks(self.result, 0.0001)}
        self.assertFalse(slow["Reading time"])

    def test_checks_without_a_plate(self):
        rows = {name: met for name, _, _, met in checks.photo_checks(self.nothing, 2)}
        self.assertFalse(rows["Plate found"])
        self.assertFalse(rows["Standard plate format"])

    def test_module_times_add_up_to_the_total(self):
        for result in (self.result, self.nothing):
            *parts, total = checks.module_times(result)
            self.assertEqual(total, ("Total", result.seconds))
            self.assertAlmostEqual(sum(seconds for _, seconds in parts), result.seconds, places=6)

    def test_percentages_of_a_character_that_could_be_two_things(self):
        self.assertEqual(checks.percentages(Character("0", [("0", 0.604), ("6", 0.391), ("8", 0.005)], 0.6)), [("0", 60), ("6", 39)])
        # the plate format can choose a class that is not the most likely one: it is always listed
        self.assertEqual(checks.percentages(Character("8", [("B", 0.99), ("8", 0.004)], 0.9)), [("B", 99), ("8", 0)])

    def test_entropy(self):
        self.assertEqual(checks.entropy(np.full((4, 4), 7, np.uint8)), 0)
        self.assertAlmostEqual(checks.entropy(np.array([[0, 255], [255, 0]], np.uint8)), 1)
        self.assertAlmostEqual(checks.entropy(np.arange(256, dtype=np.uint8).reshape(16, 16)), 8)

    def test_threshold_updates_show_how_t_was_found(self):
        row = self.result.plate.rows[-1]
        updates = checks.threshold_updates(row)
        self.assertEqual(len(updates), len(row.tried) - 1)
        self.assertAlmostEqual(updates[0][0], row.tried[0])
        for (t, above, below, new), wanted in zip(updates, row.tried[1:]):
            self.assertAlmostEqual(new, (above + below) / 2)
            self.assertAlmostEqual(new, wanted, places=6)
            self.assertGreater(above, t)
            self.assertLessEqual(below, t)

    def test_plate_picture_is_the_level_plate_in_colour(self):
        picture = checks.plate_picture(self.result)
        self.assertEqual(picture.shape, (*self.result.plate.rows[0].gray.shape, 3))
        gray = picture.astype(float) @ [0.299, 0.587, 0.114]
        same = np.corrcoef(gray.ravel(), self.result.plate.rows[0].gray.ravel())[0, 1]
        self.assertGreater(same, 0.9)
        self.assertIsNone(checks.plate_picture(self.nothing))


class PhotoNameTests(unittest.TestCase):
    def setUp(self):
        self.folder = temporary(self)

    def files(self, *names):
        for name in names:
            (self.folder / name).touch()

    def test_plate_and_condition_come_from_the_name(self):
        self.files("JRX7088_normal.jpg", "wxy1234a_night_2.png", "BKL88.jpg", "VBN7_rain_train.jpg")
        photos, problems = evaluation.load_dataset(self.folder)
        self.assertEqual([(p.plate, p.condition, p.difficulty, p.use) for p in photos], [
            ("BKL88", "normal", "easy", "test"), ("JRX7088", "normal", "easy", "test"),
            ("VBN7", "rain", "hard", "train"), ("WXY1234A", "night", "hard", "test")])
        self.assertEqual(problems, [])

    def test_a_name_that_is_not_a_plate_is_reported(self):
        self.files("JRX7088_day.jpg", "IMG_1234.jpg", "IMG1234.jpg", "20260113_211214.jpg", "gate.jpg")
        photos, problems = evaluation.load_dataset(self.folder)
        self.assertEqual([p.plate for p in photos], ["JRX7088"])
        self.assertEqual(len(problems), 4)

    def test_labels_file_is_used_when_it_has_rows(self):
        self.files("JRX7088_day.jpg")
        (self.folder / "labels.csv").write_text("file,plate,condition,difficulty,use\nJRX7088_day.jpg,ABC1,day,easy,test\n")
        self.assertEqual([p.plate for p in evaluation.load_dataset(self.folder)[0]], ["ABC1"])

    def test_empty_labels_file_falls_back_to_the_names(self):
        self.files("JRX7088_day.jpg")
        (self.folder / "labels.csv").write_text("file,plate,condition,difficulty,use\n")
        self.assertEqual([p.plate for p in evaluation.load_dataset(self.folder)[0]], ["JRX7088"])

    def test_folder_without_labels_and_names_is_refused(self):
        self.files("IMG_1.jpg")
        with self.assertRaises(FileNotFoundError):
            evaluation.load_dataset(self.folder)


class BarrierTests(unittest.TestCase):
    # one registered car read right, one read wrong, one visitor taken for a registered car, two visitors
    registered = {"ABC12": "", "WMT313": ""}
    outcomes = [outcome("ABC12", "ABC12"), outcome("WMT313", "WMT318", "night", "hard"), outcome("ABC13", "ABC12"),
                outcome("XYZ9", "XYZ9"), outcome("JKL5", "")]

    def test_counts_and_measures(self):
        b = evaluation.barrier(self.outcomes, self.registered)
        self.assertEqual([b[k] for k in ("TP", "FP", "FN", "TN")], [1, 1, 1, 2])
        self.assertAlmostEqual(b["accuracy"], 60)
        self.assertAlmostEqual(b["precision"], 50)
        self.assertAlmostEqual(b["recall"], 50)
        self.assertAlmostEqual(b["F1"], 50)

    def test_no_registered_car_gives_no_recall(self):
        b = evaluation.barrier(self.outcomes, {})
        self.assertIsNone(b["recall"])
        self.assertIsNone(b["precision"])
        self.assertIsNone(b["F1"])
        self.assertEqual(b["accuracy"], 100)

    def test_character_accuracy_of_one_photo(self):
        self.assertEqual(outcome("WMT313", "WMT313").character_accuracy, 100)
        self.assertAlmostEqual(outcome("WMT313", "WMT318").character_accuracy, 100 * 5 / 6)
        self.assertEqual(outcome("WMT313", "").character_accuracy, 0)
        self.assertEqual(outcome("A1", "XYZ9999").character_accuracy, 0)

    def test_saved_file_has_conditions_barrier_and_features(self):
        report = evaluation.Report(self.outcomes, [], self.registered)
        report.features = [("All features", 97.5)]
        path = temporary(self) / "results.csv"
        report.save(path)
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))
        self.assertIn(["night", "1", "0.00"], rows)
        self.assertIn(["barrier FP", "1"], rows)
        self.assertIn(["barrier precision", "50.00"], rows)
        self.assertIn(["All features", "97.50"], rows)

    def test_a_test_run_knows_the_registered_cars(self):
        folder = temporary(self)
        _, plate = scene(folder, "a.png")
        (folder / "a.png").rename(folder / f"{plate}_day.png")
        report = evaluation.run_test(READER, folder, registered={plate: "Unit 4"})
        self.assertEqual(report.barrier["TP"], 1)


class UnitTests(unittest.TestCase):
    def test_unit_is_saved_and_shown_with_the_holder(self):
        folder = temporary(self)
        Logbook(folder).register("JRX 7088", "Aina", "A-3-6")
        book = Logbook(folder)
        self.assertEqual(book.lookup("JRX7088"), ("Registered", "Aina, A-3-6"))
        self.assertEqual(book.units, {"JRX7088": "A-3-6"})
        book.register("ABC 1", "", "B-1")
        self.assertEqual(book.lookup("ABC1"), ("Registered", "B-1"))
        book.unregister("JRX 7088")
        self.assertEqual(Logbook(folder).units, {"ABC1": "B-1"})

    def test_a_list_saved_by_the_earlier_version_still_opens(self):
        folder = temporary(self)
        (folder / "registered.csv").write_text("plate,holder\nABC12,Unit 9\n")
        self.assertEqual(Logbook(folder).lookup("ABC 12"), ("Registered", "Unit 9"))


def copy_training(folder):
    folder.mkdir(exist_ok=True)
    for name in ("characters.npz", "public_characters.npz", "feature_cache.npz"):
        if (DATA / name).exists():
            shutil.copy(DATA / name, folder)
    return folder


class LearnOnePlateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)
        cls.path, cls.plate = scene(cls.folder)
        cls.result = READER.read_file(cls.path)

    def setUp(self):
        self.data = copy_training(temporary(self) / "data")
        self.reader = GateReader(load_recognizer(self.data))
        self.before = len(self.reader.recognizer.labels)

    def learn(self, plate=None, path=None):
        return evaluation.learn_plate(self.reader, self.result, plate or self.plate, path or self.path, self.data)

    def test_characters_are_added_with_the_true_number(self):
        self.assertEqual(self.learn(), len(self.plate))
        self.assertEqual(len(self.reader.recognizer.labels), self.before + ROWS * len(self.plate))
        self.assertEqual(self.reader.read_file(self.path).text, self.plate)
        self.assertEqual([(p.plate, p.photo, p.count) for p in learning.photos(self.data)], [(self.plate, "car.png", len(self.plate))])

    def test_result_is_the_same_as_loading_everything_again(self):
        self.learn()
        again = load_recognizer(self.data)
        self.assertEqual(self.reader.recognizer.labels.tolist(), again.labels.tolist())
        np.testing.assert_allclose(self.reader.recognizer.raw, again.raw, atol=1e-5)

    def test_i_and_o_are_learned_as_the_shapes_1_and_0_from_plates_with_four_letters(self):
        text = "I" + self.plate[1:3] + "O" + self.plate[4:]  # pretend that the plate has these letters
        self.learn(text)
        self.assertEqual([s.label for s in learning.load(self.data / learning.FILE)], list("1" + self.plate[1:3] + "0" + self.plate[4:]))
        self.assertEqual([p.plate for p in learning.photos(self.data)], [text])

    def test_the_same_photo_is_not_learned_twice(self):
        self.learn()
        self.learn()
        self.assertEqual(len(self.reader.recognizer.labels), self.before + ROWS * len(self.plate))

    def test_wrong_number_of_characters_is_refused(self):
        with self.assertRaisesRegex(ValueError, f"but {len(self.plate)} were cut out"):
            self.learn(self.plate + "9")
        self.assertEqual(learning.photos(self.data), [])

    def test_a_letter_that_is_never_on_a_plate_is_refused(self):
        with self.assertRaisesRegex(ValueError, "O"):
            self.learn("O" + self.plate[1:])

    def test_a_test_photo_is_refused(self):
        folder = temporary(self)
        photo = folder / f"{self.plate}_day.png"
        shutil.copy(self.path, photo)
        with self.assertRaisesRegex(ValueError, "test"):
            self.learn(path=photo)
        photo = photo.rename(folder / f"{self.plate}_day_train.png")
        self.assertEqual(self.learn(path=photo), len(self.plate))

    def test_forgetting_a_plate_takes_its_characters_away(self):
        self.learn()
        evaluation.forget_plate(self.reader, learning.photos(self.data)[0], self.data)
        self.assertEqual(learning.photos(self.data), [])
        self.assertEqual(len(self.reader.recognizer.labels), self.before)

    def test_learning_a_folder_keeps_the_plates_learned_one_by_one(self):
        self.learn()
        folder = temporary(self)
        _, plate = scene(folder, "b.png", seed=12)
        (folder / "b.png").rename(folder / f"{plate}_day_train.png")
        for _ in range(2):  # learning the folder again replaces its own characters only
            count, used, _ = evaluation.learn(self.reader, folder, data=self.data)
            self.assertEqual((count, used), (len(plate), 1))
        self.assertEqual(len(self.reader.recognizer.labels), self.before + ROWS * (len(self.plate) + len(plate)))


class PatchFileTests(unittest.TestCase):
    levels = np.arange(25, dtype=np.uint8).reshape(5, 5) * 10

    def test_text_has_the_grey_levels_but_no_working(self):
        text = patch.patch_text("car.png", (12, 30), self.levels)
        self.assertIn("columns 12 to 16", text)
        self.assertIn("240", text)
        self.assertNotIn("T =", text)

    def test_answer_is_added_only_after_it_was_shown(self):
        text = patch.patch_text("car.png", (12, 30), self.levels, 120.0)
        self.assertIn("T = 120.00", text)
        self.assertIn("0  0  0  0  0", text)

    def test_rest_of_the_plate_is_hidden_in_the_picture(self):
        rng = np.random.default_rng(1)
        image = rng.integers(0, 256, (120, 400), np.uint8)
        shown = np.asarray(patch.plate_with_patch(image, (0, 0, 400, 120), (200, 60), 5).convert("L")).astype(int)
        zoom = shown.shape[1] // 400
        small = shown[zoom // 2::zoom, zoom // 2::zoom]
        self.assertGreater(image[55:70, 20:120].std(), 60)
        self.assertLess(small[55:70, 20:120].std(), 20)
        np.testing.assert_array_equal(small[61:64, 201:204], image[61:64, 201:204])


class WindowTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from gatelog.gui import app as gui
        self.folder = temporary(self)
        self.book = Logbook(self.folder)
        with mock.patch.object(gui, "Logbook", lambda: self.book):
            try:
                self.window = gui.App()
            except tk.TclError as error:
                self.skipTest(f"no screen: {error}")
        self.addCleanup(self.window.destroy)
        self.problems = []
        self.window.report_callback_exception = lambda *error: self.problems.append(error)
        self.window.data = copy_training(self.folder / "data")
        self.window.reader = GateReader(READER.recognizer)
        self.gate, self.steps, self.results, self.patch = self.window.pages[:4]
        self.photo, self.plate = scene(self.folder)

    def tearDown(self):
        self.assertEqual(self.problems, [])

    def rows(self, table):
        return [[str(v).strip() for v in table.tree.item(i, "values")] for i in table.tree.get_children()]

    def wait(self, busy):
        import time
        end = time.perf_counter() + 40
        while busy() and time.perf_counter() < end:
            self.window.update()
            time.sleep(0.01)
        self.assertFalse(busy())

    # ----- Gate page -----
    def test_sure_cars_are_logged_automatically_only_when_switched_on(self):
        self.gate.load([self.photo])
        self.assertEqual(self.book.entries(), [])
        self.gate.automatic.set(True)
        self.gate.load([self.photo])
        self.assertEqual([r[2].replace(" ", "") for r in self.book.entries()], [self.plate])
        self.gate.log_button.invoke()  # the same number is not logged a second time by habit
        self.assertEqual(len(self.book.entries()), 1)

    def test_unsure_cars_wait_for_the_guard(self):
        self.gate.automatic.set(True)
        with mock.patch("gatelog.checks.CHECK_BELOW", 1.1):
            self.gate.load([self.photo])
        self.assertEqual(self.book.entries(), [])

    def test_photo_opened_from_the_results_is_not_logged(self):
        self.gate.automatic.set(True)
        self.window.open_photo(self.photo)
        self.assertEqual(self.book.entries(), [])

    def test_every_character_is_shown_with_its_percentages(self):
        self.gate.load([self.photo])
        self.window.update()
        self.assertEqual("".join(char for char, _ in self.gate.strip.columns), self.plate)
        for char, choices in self.gate.strip.columns:
            self.assertIn(char, [name for name, _ in choices])
            self.assertTrue(all(0 <= percent <= 100 for _, percent in choices))
        written = [self.gate.strip.itemcget(i, "text") for i in self.gate.strip.find_all() if self.gate.strip.type(i) == "text"]
        self.assertTrue(any(text.endswith("%") for text in written))
        self.gate.show(None)
        self.assertEqual(self.gate.strip.columns, [])

    def test_learned_plates_can_be_searched(self):
        glyph = np.ones((48, 20))
        samples = [learning.Sample(glyph, c, photo, plate) for plate, photo in
                   (("MBX5244", "20260113_211214.jpg"), ("WVC1820", "gate_a.jpg"), ("BKC8096", "gate_b.jpg")) for c in plate]
        learning.save(samples, self.window.data / learning.FILE)
        self.gate.learned_button.invoke()
        shown = self.gate.learned_window
        plates = lambda: [r[0] for r in self.rows(shown.table)]
        self.assertEqual(plates(), ["MBX 5244", "WVC 1820", "BKC 8096"])
        for typed, found in (("mbx 52", ["MBX 5244"]), ("82", ["WVC 1820"]), ("GATE_", ["WVC 1820", "BKC 8096"]), ("zzz", []),
                             ("", ["MBX 5244", "WVC 1820", "BKC 8096"])):
            shown.search_text.set(typed)
            self.assertEqual(plates(), found, typed)
        shown.search_text.set("bkc")
        shown.table.tree.selection_set(shown.table.tree.get_children()[0])
        self.window.update()
        with mock.patch("gatelog.gui.records.messagebox.askyesno", return_value=True) as asked:
            shown.delete.invoke()
        self.assertIn("BKC 8096", asked.call_args.args[1])  # the row that was found, not the first row of the whole list
        self.assertEqual([p.plate for p in learning.photos(self.window.data)], ["MBX5244", "WVC1820"])

    def test_registering_asks_for_the_unit(self):
        self.gate.load([self.photo])
        with mock.patch("gatelog.gui.gate_page.simpledialog.askstring", side_effect=["Aina", "A-3-6"]):
            self.gate.register_button.invoke()
        self.assertEqual(self.gate.status.cget("text"), "Registered: Aina, A-3-6")

    def test_learning_and_forgetting_a_plate(self):
        self.gate.load([self.photo])
        with mock.patch("gatelog.gui.gate_page.messagebox.askyesno", return_value=False):
            self.gate.learn_button.invoke()
        self.assertEqual(learning.photos(self.window.data), [])
        with mock.patch("gatelog.gui.gate_page.messagebox.askyesno", return_value=True) as asked:
            self.gate.learn_button.invoke()
        self.assertIn(str(len(self.plate)), asked.call_args.args[1])
        self.assertEqual(len(learning.photos(self.window.data)), 1)
        self.gate.learned_button.invoke()
        shown = self.gate.learned_window
        self.assertEqual(self.rows(shown.table)[0][1], "car.png")
        shown.table.tree.selection_set(shown.table.tree.get_children()[0])
        self.window.update()
        with mock.patch("gatelog.gui.records.messagebox.askyesno", return_value=True):
            shown.delete.invoke()
        self.assertEqual(self.rows(shown.table), [])

    def test_the_window_says_that_it_is_learning(self):
        self.gate.load([self.photo])
        seen = []
        with mock.patch("gatelog.gui.gate_page.messagebox.askyesno", return_value=True), \
                mock.patch("gatelog.gui.gate_page.learn_plate", side_effect=lambda *_: seen.append(self.gate.detail.cget("text")) or 6):
            self.gate.learn_button.invoke()
        self.assertEqual(seen, ["Learning the characters. This takes a few seconds."])
        self.assertIn("Learned 6 characters", self.gate.detail.cget("text"))

    def test_learning_the_wrong_number_gives_a_message(self):
        self.gate.load([self.photo])
        self.gate.entry_text.set("W 1")
        with mock.patch("gatelog.gui.gate_page.messagebox.showinfo") as told, \
                mock.patch("gatelog.gui.gate_page.messagebox.askyesno", return_value=True):
            self.gate.learn_button.invoke()
        self.assertIn("characters", told.call_args.args[1])

    def test_client_name_is_shown_when_it_is_filled_in(self):
        self.assertEqual(self.window.client_text({"client": {"organisation": "", "site": ""}}), "")
        self.assertEqual(self.window.client_text({"client": {"organisation": "Park A", "site": "Gate 1"}}), "Park A\nGate 1")
        self.assertEqual(self.window.client_text({}), "")

    # ----- Steps page -----
    def test_summary_shows_checks_times_and_decision(self):
        self.gate.load([self.photo])
        self.window.open_page(1)
        self.steps.choose(5)
        self.window.update()
        view = self.steps.views[5]
        self.assertEqual(self.rows(view.checks)[0][0], "Plate found")
        self.assertEqual(self.rows(view.times)[-1][0], "Total")
        self.assertEqual(view.decision.cget("text"), "Visitor: log the car")

    def test_reading_again_without_a_module_changes_only_the_steps_page(self):
        self.gate.load([self.photo])
        normal = self.window.result
        self.steps.use_enhancement.set(False)
        self.steps.again.invoke()
        self.assertEqual(self.steps.result.enhancement.steps, [])
        self.assertIs(self.window.result, normal)
        self.assertTrue(self.window.reader.use_enhancement)
        self.gate.load([self.photo])
        self.assertTrue(self.steps.use_enhancement.get())
        self.assertIs(self.steps.result, self.window.result)

    def test_steps_show_entropy_updates_and_all_characters(self):
        self.gate.load([self.photo])
        self.window.open_page(1)
        for step in range(5):
            self.steps.choose(step)
            self.window.update()
        self.assertIn("Entropy", [r[0] for r in self.rows(self.steps.views[0].table)])
        self.assertEqual(len(self.rows(self.steps.views[2].updates)), len(self.window.result.plate.rows[-1].tried) - 1)
        self.assertEqual("".join(r[0] for r in self.rows(self.steps.views[3].all)), self.plate)
        colours = [outline[1] for outline in self.steps.views[2].shown[0].view.outlines]
        self.assertEqual(colours.count("#35C27A"), 1)  # the row that was read is green
        read = self.rows(self.steps.views[4].table)
        self.assertEqual("".join(r[0] for r in read), self.plate)
        self.assertTrue(all(r[1].endswith("%") for r in read))
        self.assertIn(f"{len(self.window.result.plate.rows[-1].pieces)} pieces", self.steps.views[2].regions.cget("text"))

    def test_the_explanations_use_the_words_of_the_lecture_notes(self):
        def texts(widget):
            found = [str(widget.cget("text"))] if widget.winfo_class() == "Label" else []
            return found + [text for child in widget.winfo_children() for text in texts(child)]
        shown = " ".join(text for view in self.steps.views for text in texts(view))
        self.assertIn("Neural network", shown)
        self.assertNotRegex(shown, "(?i)bayes|covariance|likelihood|best path|PCA")

    # ----- Results page -----
    def test_results_list_every_photo_and_check_the_barrier(self):
        folder = self.folder / "photos"
        folder.mkdir()
        shutil.copy(self.photo, folder / f"{self.plate}_day.png")
        shutil.copy(self.photo, folder / "ABC12_night.png")  # a wrong label, so one reading counts as wrong
        self.book.register(self.plate, "Unit 4")
        self.results.set_folder(folder)
        self.results.run_test()
        self.wait(lambda: self.results.busy)
        self.assertEqual(len(self.rows(self.results.mistake_table)), 1)
        self.results.every_photo.set(True)
        self.results.fill_photos()
        self.assertEqual(len(self.rows(self.results.mistake_table)), 2)
        shown = {r[0]: r[1:] for r in self.rows(self.results.target_table)}
        self.assertEqual(shown["Photos tested (hard ones)"], ["2 (1)", "20 (10)", "No"])
        self.assertEqual(shown["Registered cars recognised"][0], "1 of 1")
        self.assertEqual(shown["Visitors taken for a registered car"], ["1", "0", "No"])

    # ----- Patch page -----
    def test_saving_a_patch_writes_three_files(self):
        self.gate.load([self.photo])
        target = self.folder / "patch.txt"
        with mock.patch("gatelog.gui.patch_page.filedialog.asksaveasfilename", return_value=str(target)), \
                mock.patch("gatelog.gui.patch_page.messagebox.showinfo"):
            self.patch.save_button.invoke()
            self.assertNotIn("T =", target.read_text(encoding="utf-8"))
            self.patch.reveal.invoke()
            self.patch.save_button.invoke()
        self.assertIn("T =", target.read_text(encoding="utf-8"))
        for name in ("patch_plate.png", "patch_levels.png"):
            with Image.open(self.folder / name) as picture:
                self.assertGreater(picture.width, 100)


if __name__ == "__main__":
    unittest.main()
