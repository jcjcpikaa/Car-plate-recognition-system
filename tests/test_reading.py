"""Checks for the reading method: every possible cut, the neural network, and the best way to cut a row."""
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

from gatelog import features, recognition, segmentation, training  # noqa: E402
from gatelog.recognition import CLASSES, NOT_A_CHARACTER, Recognizer, best_path, read_text  # noqa: E402
from gatelog.segmentation import CHARACTER_HEIGHT, Piece, PlateRow  # noqa: E402


class GreyFeatureTests(unittest.TestCase):
    def test_a_grey_picture_and_its_binary_picture_have_the_same_region_descriptors(self):
        binary = np.zeros((40, 24), bool)
        binary[:, 8:16] = True
        grey = np.where(binary, 0.9, 0.2)
        self.assertEqual(features.describe(grey)["region"], features.describe(binary)["region"])

    def test_soft_edges_are_kept_in_the_grid(self):
        grey = np.full((40, 24), 0.4)
        grey[:, 8:16] = 1.0
        self.assertGreater(features.describe(grey)["grid"][0, 0], 0.3)
        self.assertEqual(features.describe(grey > 0.5)["grid"][0, 0], 0.0)


class CutTests(unittest.TestCase):
    def test_cuts_are_made_where_the_row_is_emptiest(self):
        levels = np.zeros((90, 200))
        levels[21:69, 40:60] = levels[21:69, 70:90] = 1.0
        levels[30:50, 60:70] = 1.0                       # the two characters touch here
        cuts, depth = segmentation.cut_columns(levels, 21, 69)
        self.assertTrue(any(58 <= x <= 72 for x in cuts))
        self.assertTrue(any(30 <= x <= 41 for x in cuts) and any(89 <= x <= 100 for x in cuts))  # both ends of the empty parts
        joined = min(cuts, key=lambda x: abs(x - 65))
        self.assertGreater(depth[cuts.index(joined)], 0.2)  # cutting through a character is known to be a bad cut

    def test_a_wide_gap_with_a_little_noise_is_still_cut_at_both_ends(self):
        levels = np.zeros((90, 260))
        levels[21:69, 40:60] = levels[21:69, 200:220] = 1.0
        levels[21:69, 60:130] = 0.03                     # one half of the gap is slightly brighter
        cuts, _ = segmentation.cut_columns(levels, 21, 69)
        self.assertTrue(any(60 <= x <= 64 for x in cuts))
        self.assertTrue(any(196 <= x <= 200 for x in cuts))

    def test_the_frame_is_cleared_but_the_tail_of_a_q_is_kept(self):
        levels = np.zeros((90, 200))
        levels[21:69, 50:80] = 1.0
        levels[69:81, 70:80] = 1.0                       # the tail of a Q, below the line
        levels[21:69, 110:140] = 1.0
        levels[69:90, 120:130] = levels[84:, 100:180] = 1.0  # a character that is joined to the frame
        kept = segmentation.keep_text_line(levels, (40, 21, 160, 69))
        self.assertEqual(kept[74, 75], 1.0)
        self.assertEqual(kept[80, 125], 0.0)
        self.assertEqual(kept[60, 125], 1.0)

    def test_a_leaning_character_is_not_sliced_by_the_cut(self):
        levels = np.zeros((90, 200))
        for y in range(21, 69):                          # two strokes that lean, 6 pixels apart
            shift = (68 - y) // 4
            levels[y, 60 + shift:70 + shift] = levels[y, 76 + shift:86 + shift] = 1.0
        box, glyph = segmentation.cut_out(levels, segmentation.region_shares(levels), 77, 110, 21, 69)
        self.assertEqual(box, (76, 21, 97, 69))
        self.assertEqual(int((glyph > 0.5).sum()), 480)  # all of the second stroke and nothing of the first

    def test_upright_characters_are_not_tilted(self):
        from PIL import Image, ImageDraw, ImageFont
        for text in ("MDH9250", "SA56V", "KV2308A", "BKC8096"):
            for size in (58, 62, 66):
                picture = Image.new("L", (400, 90), 0)
                ImageDraw.Draw(picture).text((10, 45), text, font=ImageFont.load_default(size), fill=255, anchor="lm")
                ink = np.asarray(picture.crop(picture.getbbox())) > 127
                self.assertLess(abs(segmentation.best_slant(ink)), 0.15, f"{text} {size}")

    def test_every_possible_character_of_a_plate_is_cut_out(self):
        from make_test_scenes import make_scene
        from gatelog import colour, enhancement, imaging
        picture, text = make_scene("day", np.random.default_rng(4))
        rgb = np.asarray(picture)
        image = enhancement.enhance(imaging.to_gray(rgb)).image
        row = segmentation.cut_row(image, segmentation.find_more(image, segmentation.locate_rows(image, colour.analyse(rgb))[0]))
        self.assertGreaterEqual(len(row.pieces), len(text))
        for piece in row.pieces:
            self.assertLess(piece.first, piece.last)
            self.assertEqual(piece.glyph.shape, (piece.box[3] - piece.box[1], piece.box[2] - piece.box[0]))
            self.assertTrue(0 <= piece.glyph.min() and piece.glyph.max() <= 1)


def cloud(rng, centre, n=60):
    return centre + rng.normal(0, 0.25, (n, len(centre)))


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        size = sum(len(names) for names in features.feature_names().values())
        cls.centres = {c: rng.normal(0, 1, size) for c in (*CLASSES, *NOT_A_CHARACTER)}
        vectors = np.concatenate([cloud(rng, centre) for centre in cls.centres.values()])
        cls.recognizer = Recognizer(vectors, np.repeat(list(cls.centres), 60))

    def test_percentages_add_up_to_one_and_the_right_class_is_highest(self):
        shares, likeness = self.recognizer.judge(np.array([self.centres["6"], self.centres["W"]]))
        np.testing.assert_allclose(shares.sum(axis=1), 1, atol=1e-6)
        self.assertEqual([CLASSES[i] for i in shares.argmax(axis=1)], ["6", "W"])
        self.assertTrue((likeness > 0).all())

    def test_between_two_classes_the_percentages_are_shared(self):
        steps = np.linspace(0, 1, 201)[:, None]
        shares, _ = self.recognizer.judge((1 - steps) * self.centres["6"] + steps * self.centres["0"])
        six, zero = shares[:, CLASSES.index("6")], shares[:, CLASSES.index("0")]
        self.assertGreater(six[0], 0.99)
        self.assertGreater(zero[-1], 0.99)
        self.assertGreater(np.minimum(six, zero).max(), 0.2)  # somewhere in between the program cannot tell

    def test_a_piece_of_grille_is_not_like_a_character(self):
        _, likeness = self.recognizer.judge(self.centres[NOT_A_CHARACTER[0]][None])
        self.assertLess(likeness[0], 0)

    def test_the_network_has_one_input_per_feature_and_one_output_per_class(self):
        extra = 1  # a constant 1 beside the features and beside the hidden neurons
        features_used = sum(len(names) for names in features.feature_names().values())
        self.assertEqual(self.recognizer.to_hidden.shape, (features_used + extra, recognition.HIDDEN))
        self.assertEqual(self.recognizer.to_output.shape, (recognition.HIDDEN + extra, len(CLASSES) + len(NOT_A_CHARACTER)))

    def test_learning_the_same_characters_again_gives_the_same_network(self):
        again = Recognizer(self.recognizer.raw, self.recognizer.labels)
        np.testing.assert_array_equal(again.to_output, self.recognizer.to_output)

    def test_more_learning_makes_fewer_mistakes(self):
        from unittest import mock
        rng = np.random.default_rng(5)
        vectors = np.concatenate([centre + rng.normal(0, 2.0, (20, len(centre))) for centre in self.centres.values()])  # hard to tell apart
        labels = np.repeat(list(self.centres), 20)
        real = np.isin(labels, list(CLASSES))
        with mock.patch.object(recognition, "ROUNDS", 1):
            short = Recognizer(vectors, labels).accuracy(vectors[real], labels[real])
        self.assertGreater(Recognizer(vectors, labels).accuracy(vectors[real], labels[real]), short + 0.05)

    def test_a_group_of_features_that_is_left_out_changes_nothing(self):
        alone = self.recognizer.with_groups(("region",))
        six = self.centres["6"][None]
        other = six.copy()
        other[:, features.group_slices()["orientation"]] += 5
        np.testing.assert_array_equal(alone.judge(six)[0], alone.judge(other)[0])
        self.assertAlmostEqual(alone.judge(six)[0].sum(), 1, places=6)


def plate_row(parts):
    """A row whose cuts are given: parts = (first cut, last cut, share of each class, likeness)."""
    last = max(p[1] for p in parts)
    cuts = [40 * i for i in range(last + 1)]
    pieces = [Piece(a, b, (cuts[a] + 4, 21, cuts[b] - 4, 69), np.ones((48, cuts[b] - cuts[a] - 8))) for a, b, _, _ in parts]
    shares = np.full((len(parts), len(CLASSES)), 1e-4)
    for row, (_, _, share, _) in zip(shares, parts):
        for char, value in share.items():
            row[CLASSES.index(char)] = value
    row = PlateRow(np.zeros((90, 40 * last)), 128.0, [128.0], np.zeros((90, 40 * last), bool), (1, 0, 0, 0, 1, 0), cuts,
                   [0.0] * (last + 1), [0.3] * last, [(0.0, 0.0)] * (last + 1), pieces)
    return row, shares, np.array([p[3] for p in parts], float)


def best(row, shares, likeness):
    paths = best_path(row, shares, likeness)
    score, chosen = max((paths[state] for state in paths if state[1]), key=lambda path: path[0])
    return read_text(chosen), [number for number, _ in chosen], score


class BestPathTests(unittest.TestCase):
    def characters(self, text, confused=None):
        parts = [(i, i + 1, {c: 0.95}, 5.0) for i, c in enumerate(text)]
        for position, char in (confused or {}).items():
            parts[position] = (position, position + 1, {text[position]: 0.45, char: 0.5}, 5.0)
        return parts

    def test_format_settles_look_alikes(self):
        self.assertEqual(best(*plate_row(self.characters("QAB4838E", {2: "8", 4: "B"})))[0], "QAB4838E")

    def test_only_some_series_end_with_a_letter(self):
        for text in ("PME918", "WGL3216"):            # the last digit looks slightly more like a B
            self.assertEqual(best(*plate_row(self.characters(text, {len(text) - 1: "B"})))[0], text)
        for text in ("WB4949B", "SK3010F", "QS7325Q", "KV2308A"):
            self.assertEqual(best(*plate_row(self.characters(text)))[0], text)

    def test_two_good_characters_beat_one_wide_piece(self):
        parts = self.characters("WMT313") + [(3, 5, {"8": 0.6}, 1.0)]
        text, chosen, _ = best(*plate_row(parts))
        self.assertEqual((text, chosen), ("WMT313", [0, 1, 2, 3, 4, 5]))

    def test_a_w_is_not_read_as_two_vs_after_two_letters(self):
        parts = self.characters("PQ") + [(2, 4, {"W": 0.95}, 5.0), (2, 3, {"V": 0.95}, 5.0), (3, 4, {"V": 0.95}, 5.0)]
        parts += [(i + 4, i + 5, {c: 0.95}, 5.0) for i, c in enumerate("165")]
        row, shares, likeness = plate_row(parts)
        row.depth[3] = 0.3  # the cut goes through the middle of the W: 0.29 to 0.43 of the height in pictures
        self.assertEqual(best(row, shares, likeness)[0], "PQW165")

    def test_a_poor_character_is_still_read_as_its_most_likely_class(self):
        parts = [(0, 1, {"M": 0.95}, 5.0), (1, 2, {"B": 0.95}, 5.0), (2, 3, {"X": 0.95}, 5.0), (3, 4, {"5": 0.95}, 5.0),
                 (4, 5, {"2": 0.99}, -9.0), (5, 6, {"4": 0.95}, 5.0), (6, 7, {"4": 0.95}, 5.0)]
        self.assertEqual(best(*plate_row(parts))[0], "MBX5244")  # not 0, the first class of the list

    def test_a_special_plate_may_have_more_letters(self):
        self.assertEqual(best(*plate_row(self.characters("PERADUA262")))[0], "PERADUA262")

    def test_four_letters_are_kept(self):
        # the first letter must not be lost, and the fourth must not become a digit
        for text, confused in (("JWWT4811", ""), ("BSAA328", "4"), ("JGGS172", "5"), ("VBBX8278", ""), ("HHWE9", "")):
            parts = self.characters(text)
            if confused:
                parts[3][2][confused] = 0.04  # the fourth letter looks a little like this digit
            self.assertEqual(best(*plate_row(parts))[0], text)

    def test_i_and_o_are_read_in_plates_with_four_letters(self):
        for text, shapes in (("UITM1234", "U1TM1234"), ("LIMO55", "L1M055"), ("IIUM2020", "11UM2020"), ("VIPS8888", "V1PS8888")):
            self.assertEqual(best(*plate_row(self.characters(shapes)))[0], text)

    def test_i_and_o_are_never_read_in_normal_plates(self):
        for text in ("WMT1313", "WMT1", "W1", "BQD100", "JQ1010", "QAB4838E"):
            self.assertEqual(best(*plate_row(self.characters(text)))[0], text)

    def test_a_piece_of_the_frame_does_not_become_a_fourth_letter(self):
        parts = [(0, 1, {"1": 0.9}, -1.0)] + [(a + 1, b + 1, share, like) for a, b, share, like in self.characters("WMT313")]
        self.assertEqual(best(*plate_row(parts))[0], "WMT313")

    def test_a_character_lost_beside_the_plate_costs_points(self):
        row, shares, likeness = plate_row(self.characters("KK9830"))
        clean = best(row, shares, likeness)[2]
        row.beside[0] = (0.3, 0.0)
        self.assertLess(best(row, shares, likeness)[2], clean - 3)

    def test_a_frame_at_the_end_is_left_out(self):
        parts = self.characters("WMT313") + [(6, 7, {"1": 0.9}, -3.0)]
        self.assertEqual(best(*plate_row(parts))[0], "WMT313")


class TrainingFileTests(unittest.TestCase):
    def test_grey_pictures_can_be_saved_and_opened(self):
        rng = np.random.default_rng(1)
        pictures = [rng.random((48, 20)), rng.random((50, 31))]
        with tempfile.TemporaryDirectory() as folder:
            training.pack_glyphs(pictures, ["A", "#"], Path(folder) / "a.npz")
            with np.load(Path(folder) / "a.npz") as data:
                again = training.unpack_glyphs(data)
        for old, new in zip(pictures, again):
            self.assertEqual(old.shape, new.shape)
            self.assertLess(np.abs(old - new).max(), 0.05)
            np.testing.assert_array_equal(old > 0.5, new > 0.5)  # the binary picture does not change

    def test_binary_pictures_saved_by_the_earlier_version_still_open(self):
        binary = np.zeros((2, 48, 30), bool)
        binary[0, :, :10] = binary[1, 5:9] = True
        with tempfile.TemporaryDirectory() as folder:
            np.savez_compressed(Path(folder) / "old.npz", bits=np.packbits(binary.reshape(2, -1), axis=1), size=np.array([48, 30]),
                                shapes=np.array([[48, 30], [48, 22]]), labels=np.array(["1", "7"]))
            with np.load(Path(folder) / "old.npz") as data:
                pictures = training.unpack_glyphs(data)
        np.testing.assert_array_equal(pictures[0], binary[0])
        self.assertEqual(pictures[1].shape, (48, 22))

    def test_after_learning_a_plate_only_its_own_characters_are_measured_again(self):
        from unittest import mock
        from gatelog import features, learning, training
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            names = 3 * list(CLASSES + "#~")
            glyphs = [rng.random((48, 24)).astype(np.float32) for _ in names]
            training.pack_glyphs(glyphs, names, folder / "characters.npz")
            first = training.load_recognizer(folder)
            learning.save([learning.Sample(rng.random((48, 24)).astype(np.float32), "7", "a.jpg", "W7")], folder / learning.FILE)
            with mock.patch.object(features, "feature_vector", wraps=features.feature_vector) as measured:
                second = training.load_recognizer(folder)
                self.assertEqual(measured.call_count, 1 + training.COPIES)
                training.load_recognizer(folder)
                self.assertEqual(measured.call_count, 1 + training.COPIES)
            self.assertEqual(second.labels.tolist(), first.labels.tolist() + ["7"] * (1 + training.COPIES))
            np.testing.assert_array_equal(second.raw[:len(first.raw)], first.raw)

    def test_blurred_copies_are_the_same_every_time(self):
        glyph = np.zeros((48, 26))
        glyph[:, 9:17] = 1.0
        a, b = training.blurred_copies(glyph), training.blurred_copies(glyph)
        self.assertEqual(len(a), training.COPIES)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


class PlateLimitTests(unittest.TestCase):
    def test_a_short_plate_needs_fewer_points_than_a_long_one(self):
        from gatelog.pipeline import is_plate
        self.assertTrue(is_plate("CB6", 10.4))
        self.assertFalse(is_plate("MD0", 7.9))           # bars of a grille
        self.assertTrue(is_plate("WMT313", 14.5))
        self.assertFalse(is_plate("HHH1111", 12.2))
        self.assertTrue(is_plate("PERODUA262", 30.0))    # a special plate: a word and digits
        self.assertFalse(is_plate("HYBRD1", 20.0))       # a badge
        self.assertTrue(is_plate("UITM7", 20.0))
        self.assertFalse(is_plate("IIII1111", 12.2))     # bars of a grille


class FourLetterTests(unittest.TestCase):
    """Whole pictures: special series such as UITM and LIMO have four letters."""

    @classmethod
    def setUpClass(cls):
        from gatelog.pipeline import GateReader
        cls.reader = GateReader()

    def picture(self, text, seed=4):
        import make_test_scenes
        with mock.patch.object(make_test_scenes, "random_plate", lambda rng, condition: text):
            return np.asarray(make_test_scenes.make_scene("day", np.random.default_rng(seed))[0])

    def test_four_letters_are_read_and_sure(self):
        from gatelog import checks
        for text in ("JWWT4811", "UTHM3281", "UITM2468", "LIMO5567"):
            result = self.reader.read(self.picture(text))
            self.assertEqual((result.text, result.plate.reading.valid, checks.sure(result)), (text, True, True))
            self.assertEqual("".join(c.text for c in result.plate.reading.characters), text)
            for one in result.plate.reading.characters:
                self.assertIn(one.text, [name for name, _ in checks.shortlist(one)])

    def test_a_w_stays_a_w(self):
        for text in ("PQW165", "WMT313", "BWA77", "WXY1234"):
            self.assertEqual(self.reader.read(self.picture(text)).text, text)

    def test_the_live_camera_confirms_four_letters(self):
        from gatelog import live
        same = live.SameNumber()
        answers = [same.add(self.reader.read(live.shrink(self.picture("UITM2468")), tries=1)) for _ in range(live.SAME_READINGS)]
        self.assertEqual((same.text, answers[-1]), ("UITM2468", True))


class CertaintyTests(unittest.TestCase):
    def test_every_character_has_its_percentages_and_a_clear_plate_is_sure(self):
        from make_test_scenes import make_scene
        from gatelog import checks
        from gatelog.pipeline import GateReader
        picture, text = make_scene("day", np.random.default_rng(4))
        result = GateReader().read(np.asarray(picture))
        self.assertEqual(result.text, text)
        for char, one in zip(text, result.plate.reading.characters):
            self.assertEqual(one.text, char)
            names = [name for name, _ in one.choices]
            values = [value for _, value in one.choices]
            self.assertIn(char, names)
            self.assertEqual(values, sorted(values, reverse=True))
            self.assertLessEqual(sum(values), 1.0001)
        self.assertTrue(checks.sure(result))


class TwoThreadsTest(unittest.TestCase):
    def test_learning_and_reading_at_the_same_time_does_not_freeze(self):
        """The window reads in one thread while another one loads or learns characters. It runs as its own
        program, because NumPy crashes the whole program when this goes wrong."""
        import subprocess
        code = """
import gatelog
from threading import Thread
import numpy as np
rng = np.random.default_rng(1)
table, vectors, weights = np.cov(rng.random((157, 900))), rng.random((500, 157)), rng.random((157, 128))
jobs = [lambda: [np.linalg.eigh(table) for _ in range(40)], lambda: [vectors @ weights for _ in range(1500)]]
threads = [Thread(target=job) for job in jobs]
[t.start() for t in threads], [t.join() for t in threads]
print("finished")
"""
        import os
        clean = {k: v for k, v in os.environ.items() if not k.endswith("NUM_THREADS")}
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=clean, capture_output=True, text=True, timeout=30)
        self.assertEqual(done.stdout.strip(), "finished", done.stderr[-500:])


class QuickReadingTest(unittest.TestCase):
    def test_a_live_picture_is_cut_in_only_one_way(self):
        from unittest import mock
        from make_test_scenes import make_scene
        from gatelog import pipeline
        rgb = np.asarray(make_scene("day", np.random.default_rng(4))[0])
        reader = pipeline.GateReader()
        with mock.patch.object(pipeline, "CLEAR_SCORE", 99):  # as if nothing were clear
            slow, quick = reader.read(rgb), reader.read(rgb, tries=1)
        ways = lambda result: len(result.checked) - len({id(one.source) for one in result.checked})
        self.assertGreater(ways(slow), 0)
        self.assertEqual(ways(quick), 0)


if __name__ == "__main__":
    unittest.main()
