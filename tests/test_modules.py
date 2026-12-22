"""Checks for every module. Run from the GateLog folder: python -m unittest discover -s tests -v"""
from datetime import datetime
import os
from pathlib import Path
import csv
import sys
import tempfile
import unittest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gatelog import colour, enhancement, evaluation, features, imaging, segmentation  # noqa: E402
from gatelog.logbook import Logbook, mask_plate  # noqa: E402
from gatelog.pipeline import GateReader, is_plate  # noqa: E402
from gatelog.recognition import space_plate  # noqa: E402
from gatelog.training import COPIES, load_recognizer  # noqa: E402

RNG = np.random.default_rng(5)


class ImagingTests(unittest.TestCase):
    def test_local_mean_equals_a_mean_filter(self):
        image = RNG.integers(0, 256, (20, 30)).astype(np.uint8)
        expected = imaging.convolve(image, np.full((5, 5), 1 / 25))
        np.testing.assert_allclose(imaging.local_mean(image, 5), expected, atol=1e-3)

    def test_sobel_matches_the_lecture_example(self):
        # Chapter 7, slides 6 to 8: 4x4 image, pixels (1,1) and (1,2)
        image = np.array([[5, 10, 8, 9], [15, 60, 7, 8], [10, 21, 25, 10], [0, 0, 0, 0]], np.uint8)
        magnitude, _ = imaging.sobel(image)
        self.assertAlmostEqual(float(magnitude[1, 1]), 44.05, places=1)
        self.assertAlmostEqual(float(magnitude[1, 2]), 124.8, places=1)


class EnhancementTests(unittest.TestCase):
    def test_median_removes_a_single_noise_pixel(self):
        image = np.full((7, 7), 100, np.uint8)
        image[3, 3] = 255
        self.assertEqual(enhancement.median_filter(image)[3, 3], 100)

    def test_dim_photo_is_equalized_and_clear_photo_is_not(self):
        clear = RNG.integers(0, 256, (80, 80)).astype(np.uint8)
        clear = imaging.to_uint8(imaging.convolve(clear, imaging.gaussian_kernel(9, 3)) * 4 - 380)
        dim = (clear // 6).astype(np.uint8)
        names = lambda g: " ".join(name for name, _ in enhancement.enhance(g).steps)
        self.assertIn("Histogram equalization", names(dim))
        self.assertNotIn("Histogram equalization", names(clear))


class ColourTests(unittest.TestCase):
    def test_known_hsv_values(self):
        rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]], np.uint8)
        hsv = colour.rgb_to_hsv(rgb)
        np.testing.assert_allclose(hsv[0, :, 0], [0, 120, 240, 0])
        np.testing.assert_allclose(hsv[0, :, 1], [1, 1, 1, 0])

    def test_tail_light_is_not_neutral_but_white_and_black_are(self):
        rgb = np.array([[[200, 20, 20], [240, 240, 235], [18, 20, 26]]], np.uint8)
        self.assertEqual(colour.analyse(rgb).neutral.tolist(), [[False, True, True]])

    def test_plate_in_the_shadow_of_a_bright_lamp_is_accepted(self):
        value = np.full((100, 200), 12, np.uint8)      # a plate in the shadow
        value[:30] = 255                               # a lamp in the same photo
        characters = np.zeros(value.shape, bool)
        characters[60:80, 40:50] = characters[60:80, 60:70] = True
        value[characters] = 70
        hsv = colour.rgb_to_hsv(np.stack([value] * 3, axis=2))
        self.assertGreater(colour.background_is_plate(hsv, characters, (40, 60, 70, 80), True), segmentation.MIN_GAP)


class SegmentationTests(unittest.TestCase):
    def test_global_threshold_separates_two_levels(self):
        image = np.array([[20] * 6 + [200] * 2] * 4, np.uint8)
        t, tried = segmentation.global_threshold(image)
        self.assertAlmostEqual(t, 110)         # (20 + 200) / 2
        self.assertAlmostEqual(tried[0], 65)   # the mean grey level

    def test_region_growing_uses_8_connectivity(self):
        binary = np.zeros((6, 9), bool)
        binary[1, 1] = binary[2, 2] = binary[3, 1] = True  # joined at corners
        binary[1:4, 6] = True
        regions = segmentation.grow_regions(binary)
        self.assertEqual(sorted(regions.areas.tolist()), [3, 3])
        self.assertIn([1, 1, 3, 4], regions.boxes.tolist())

    def test_region_mask_gives_back_the_region(self):
        binary = RNG.random((40, 50)) > 0.6
        regions = segmentation.grow_regions(binary)
        np.testing.assert_array_equal(regions.mask(np.arange(len(regions.areas))), binary)


    def test_local_threshold_is_stricter_where_the_contrast_is_high(self):
        image = np.full((90, 90), 20, np.uint8)
        image[30:60, 32:40] = image[30:60, 44:52] = 240
        image[30:60, 40:44] = 110                      # blur between two bright characters
        binary = segmentation.local_threshold(image, True)
        self.assertTrue(binary[45, 36] and binary[45, 48])
        self.assertFalse(binary[45, 42])

    def test_slant_of_leaning_characters(self):
        ink = np.zeros((60, 260), bool)
        for y in range(60):
            for x in (60, 110, 160):                   # upright strokes that lean by 0.3 pixels per row
                ink[y, x + round(0.3 * (y - 30)):][:12] = True
        self.assertAlmostEqual(segmentation.best_slant(ink), 0.3, places=5)

    def test_brave_cut_separates_two_touching_characters(self):
        ink = np.zeros((48, 50), bool)
        ink[:, :22] = ink[:, 28:] = True
        ink[10:30, 22:28] = True                       # they touch over 20 of the 48 rows
        self.assertEqual(len(segmentation.split_wide(ink, (0, 0, 50, 48))), 1)
        self.assertEqual(len(segmentation.split_wide(ink, (0, 0, 50, 48), brave=True)), 2)


class FeatureTests(unittest.TestCase):
    def test_square_descriptors(self):
        square = np.ones((10, 10), bool)
        d = features.region_descriptors(square)
        self.assertEqual(features.perimeter(square), 36)
        self.assertAlmostEqual(d["compactness"], 36 ** 2 / 100)
        self.assertAlmostEqual(d["elongation"], 1.0)

    def test_holes(self):
        ring = np.ones((20, 14), bool)
        ring[5:15, 4:10] = False
        self.assertEqual(features.count_holes(ring), 1)
        self.assertEqual(features.count_holes(np.ones((20, 14), bool)), 0)

    def test_moments_ignore_position_and_size(self):
        shape = np.zeros((30, 24), bool)
        shape[2:28, 3:9] = shape[22:28, 3:20] = True  # an L
        small = features.moment_descriptors(shape)
        large = features.moment_descriptors(np.kron(shape, np.ones((3, 3), bool)))
        for name in small:
            self.assertAlmostEqual(small[name], large[name], places=2)

    def test_vector_length_matches_the_names(self):
        names = [n for group in features.feature_names().values() for n in group]
        self.assertEqual(len(features.feature_vector(np.ones((40, 20), bool))), len(names))


class RecognitionTests(unittest.TestCase):
    """The neural network and the best way to cut are checked in test_reading.py."""

    def test_spacing(self):
        self.assertEqual(space_plate("WMT313"), "WMT 313")


class EvaluationTests(unittest.TestCase):
    def test_align_finds_missed_extra_and_wrong_characters(self):
        self.assertEqual(evaluation.align("WMT313", "WT318"),
                         [("W", "W"), ("M", None), ("T", "T"), ("3", "3"), ("1", "1"), ("3", "8")])

    def test_measures(self):
        photo = lambda plate: evaluation.Photo(Path("x.jpg"), plate, "day", "easy", "test")
        outcome = lambda plate, read: evaluation.Outcome(photo(plate), read, 0.5, 1.0, evaluation.align(plate, read))
        m = evaluation.measures([outcome("AB12", "AB12"), outcome("CD34", "CD84"), outcome("EF56", ""), outcome("", "GH78")])
        self.assertAlmostEqual(m["plate accuracy"], 100 / 3)
        self.assertAlmostEqual(m["plate precision"], 200 / 3)  # 2 of 3 reported plates are real
        self.assertAlmostEqual(m["plate recall"], 200 / 3)     # 2 of 3 real plates were found
        self.assertAlmostEqual(m["character recall"], 100 * 7 / 12)
        self.assertEqual(m["false plates"], 1)

    def test_training_photos_are_not_tested(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a.jpg", "b.jpg"):
                (Path(folder) / name).write_bytes(b"x")
            with open(Path(folder) / "labels.csv", "w", newline="") as file:
                csv.writer(file).writerows([["file", "plate", "condition", "difficulty", "use"],
                                            ["a.jpg", "wmt 313", "day", "easy", "train"], ["b.jpg", "H 1", "", "", ""],
                                            ["missing.jpg", "A 1", "day", "easy", "test"]])
            photos, problems = evaluation.load_dataset(folder)
        self.assertEqual([(p.plate, p.use, p.condition) for p in photos], [("WMT313", "train", "day"), ("H1", "test", "not given")])
        self.assertEqual(len(problems), 1)


class ProgramTests(unittest.TestCase):
    """The whole program on simulated scenes."""

    @classmethod
    def setUpClass(cls):
        cls.reader = GateReader()

    def scene(self, condition, seed):
        from make_test_scenes import make_scene
        picture, text = make_scene(condition, np.random.default_rng(seed))
        return np.asarray(picture), text

    def test_reads_day_night_and_two_line_plates(self):
        for condition in ("day", "night", "angle", "taxi", "motorcycle"):
            rgb, text = self.scene(condition, 4)
            self.assertEqual(self.reader.read(rgb).text, text, condition)

    def test_reads_a_plate_seen_from_the_side(self):
        from PIL import Image
        rgb, text = self.scene("day", 4)
        h, w = rgb.shape[:2]
        leaning = Image.fromarray(rgb).transform((w, h), Image.Transform.AFFINE, (1, 0.4, -0.2 * h, 0, 1, 0), Image.Resampling.BICUBIC)
        self.assertEqual(self.reader.read(np.asarray(leaning)).text, text)

    def test_no_plate(self):
        rgb, _ = self.scene("no plate", 4)
        self.assertEqual(self.reader.read(rgb).text, "")

    def test_grille_and_badges_are_not_plates(self):
        self.assertTrue(is_plate("WMT313", 22))
        self.assertTrue(is_plate("PETRA26", 22))
        self.assertFalse(is_plate("T111", 10))     # bars of a grille earn few points
        self.assertFalse(is_plate("HYBR1D", 22))   # a badge: four letters, but no number after them

    def test_empty_picture_does_not_crash(self):
        self.assertIsNone(self.reader.read(np.zeros((120, 160, 3), np.uint8)).plate)

    def test_masked_photo_cannot_be_read(self):
        rgb, text = self.scene("day", 4)
        masked = np.asarray(mask_plate(self.reader.read(rgb)))
        self.assertNotEqual(self.reader.read(masked).text, text)

    def test_logbook(self):
        with tempfile.TemporaryDirectory() as folder:
            book = Logbook(folder)
            book.register("wmt 313", "Unit 4")
            book.add("WMT313", 0.8, False, "a.jpg", datetime(2026, 12, 16, 8, 30))
            book.add("ABC 12", 0.2, True, "b.jpg", datetime(2026, 12, 16, 8, 31))
            rows = Logbook(folder).entries()
        self.assertEqual(rows[0][2:4], ["ABC 12", "Visitor"])
        self.assertEqual(rows[1][1:5], ["08:30:00", "WMT 313", "Registered", "Unit 4"])


class LearningTest(unittest.TestCase):
    def test_learning_uses_only_training_photos(self):
        import shutil
        from make_test_scenes import make_scene
        from gatelog.recognition import DATA
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "data"
            data.mkdir()
            for name in ("characters.npz", "public_characters.npz"):
                if (DATA / name).exists():
                    shutil.copy(DATA / name, data)
            rows, rng = [["file", "plate", "condition", "difficulty", "use"]], np.random.default_rng(12)
            for number, use in enumerate(("train", "train", "test")):
                picture, text = make_scene("day", rng)
                picture.save(Path(folder) / f"{number}.png")
                rows.append([f"{number}.png", text, "day", "easy", use])
            rows[2][1] += "9"  # a wrong label: the number of characters does not match, so it is skipped
            with open(Path(folder) / "labels.csv", "w", newline="") as file:
                csv.writer(file).writerows(rows)
            reader = GateReader(load_recognizer(data))
            before = len(reader.recognizer.labels)
            count, used, skipped = evaluation.learn(reader, folder, data=data)
            self.assertEqual((count, used, skipped), (len(rows[1][1]), 1, ["1.png"]))
            self.assertEqual(len(reader.recognizer.labels), before + count * (1 + COPIES))
            self.assertEqual(reader.read_file(Path(folder) / "0.png").text, rows[1][1])
            self.assertEqual(len(evaluation.run_test(reader, folder).outcomes), 1)


class WindowTest(unittest.TestCase):
    def test_every_page_shows_a_photo_and_logging_works(self):
        import tkinter as tk
        from unittest import mock
        from make_test_scenes import make_scene
        from gatelog.gui import app as gui
        with tempfile.TemporaryDirectory() as folder:
            names = []
            for condition in ("day", "motorcycle", "no plate"):
                picture, _ = make_scene(condition, np.random.default_rng(4))
                names.append(Path(folder) / f"{condition}.png")
                picture.save(names[-1])
            with mock.patch.object(gui, "Logbook", lambda: Logbook(folder)):
                try:
                    window = gui.App()
                except tk.TclError as error:
                    self.skipTest(f"no screen: {error}")
            try:
                problems = []
                window.report_callback_exception = lambda *error: problems.append(error)
                window.reader = GateReader()
                gate, steps = window.pages[0], window.pages[1]
                for path in names:
                    gate.load([path])
                    for number in range(len(window.pages)):
                        window.open_page(number)
                        window.update()
                    for step in range(5):
                        steps.choose(step)
                        window.update()
                gate.load([names[0]])
                gate.log_button.invoke()
                window.pages[3].reveal.invoke()
                window.update()
                self.assertEqual(len(window.logbook.entries()), 1)
                self.assertEqual(problems, [])
            finally:
                window.destroy()


if __name__ == "__main__":
    unittest.main()
