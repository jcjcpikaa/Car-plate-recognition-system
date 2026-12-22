"""Checks for the live camera reading: when a number counts as confirmed, and what the window shows."""
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from gatelog import live  # noqa: E402
from gatelog.pipeline import GateReader  # noqa: E402
from gatelog.recognition import make_reading  # noqa: E402
from test_camera import wait_for  # noqa: E402


class Answer:
    """A reading with a chosen number and certainty."""

    def __init__(self, text, confidence=0.9, valid=True):
        self.text, self.confidence, self.rgb = text, confidence, np.zeros((4, 6, 3), np.uint8)
        self.plate = None
        if text:
            self.plate = type("Plate", (), {})()
            self.plate.reading = make_reading(text, np.zeros((len(text), 34)), np.zeros(len(text)), 9.0)
            self.plate.reading.valid = valid


class OneFrameCamera:
    def __init__(self, frame):
        self.frame = frame


class ConfirmTests(unittest.TestCase):
    def confirmed_after(self, *answers):
        same = live.SameNumber()
        return [same.add(answer) for answer in answers]

    def test_the_same_sure_number_three_times_in_a_row_is_confirmed(self):
        self.assertEqual(self.confirmed_after(Answer("PQW165"), Answer("PQW165"), Answer("PQW165")), [False, False, True])

    def test_another_number_starts_the_count_again(self):
        answers = [Answer(t) for t in ("PQW165", "PQW165", "PQW185", "PQW165", "PQW165", "PQW165")]
        self.assertEqual(self.confirmed_after(*answers), [False] * 5 + [True])

    def test_unsure_empty_and_strange_numbers_are_never_confirmed(self):
        for answer in (Answer("PQW165", 0.3), Answer(""), Answer("ABCDE12", valid=False)):
            self.assertEqual(self.confirmed_after(*[answer] * 5), [False] * 5)


class LiveReaderTests(unittest.TestCase):
    def test_reads_new_frames_only_and_keeps_the_confirmed_one(self):
        class Reader:
            count = 0

            def read(self, rgb, tries):
                self.count += 1
                answer = Answer("PQW165")
                answer.rgb = rgb
                return answer
        reader, camera = Reader(), OneFrameCamera(np.zeros((4, 6, 3), np.uint8))
        reading = live.LiveReader(reader, camera)
        self.addCleanup(reading.close)
        self.assertTrue(wait_for(lambda: reading.result is not None))
        self.assertFalse(wait_for(lambda: reader.count > 1, seconds=0.2))
        for number in (2, 3):
            camera.frame = np.full((4, 6, 3), number, np.uint8)
            self.assertTrue(wait_for(lambda: reader.count == number))
        self.assertTrue(wait_for(lambda: reading.confirmed is not None))
        self.assertIs(reading.confirmed, camera.frame)

    def test_a_small_copy_is_read_first_and_the_full_picture_when_nothing_was_found(self):
        widths, answers = [], ["", "", "PQW165", "PQW165", ""]

        class Reader:
            def read(self, rgb, tries):
                widths.append(rgb.shape[1])
                answer = Answer(answers[len(widths) - 1])
                answer.rgb = rgb
                return answer
        camera = OneFrameCamera(np.zeros((720, 1280, 3), np.uint8))
        reading = live.LiveReader(Reader(), camera)
        self.addCleanup(reading.close)
        for number in range(1, 6):
            self.assertTrue(wait_for(lambda: len(widths) == number and reading.result is not None))
            camera.frame = camera.frame.copy()
        self.assertEqual(widths[:5], [live.SMALL, 1280, live.SMALL, live.SMALL, live.SMALL])

    def test_a_problem_while_reading_is_reported(self):
        class Reader:
            def read(self, rgb, tries):
                raise ValueError("bad picture")
        reading = live.LiveReader(Reader(), OneFrameCamera(np.zeros((4, 6, 3), np.uint8)))
        self.addCleanup(reading.close)
        self.assertTrue(wait_for(lambda: reading.error))
        self.assertIn("bad picture", reading.error)

    def test_a_real_plate_is_confirmed_and_gives_its_border_and_segmentation(self):
        from make_test_scenes import make_scene
        from gatelog import checks
        picture, text = make_scene("day", np.random.default_rng(4))
        camera = OneFrameCamera(np.asarray(picture))
        reading = live.LiveReader(GateReader(), camera)
        self.addCleanup(reading.close)
        for _ in range(3):
            before = reading.result
            camera.frame = camera.frame.copy()
            self.assertTrue(wait_for(lambda: reading.result is not before, seconds=20))
        self.assertTrue(wait_for(lambda: reading.confirmed is not None))
        self.assertEqual(reading.result.text, text)
        picture, boxes = checks.cut_picture(reading.result)
        self.assertEqual(picture.dtype, bool)
        self.assertEqual(len(boxes), len(text))
        self.assertTrue(all(0 <= x0 < x1 <= picture.shape[1] and 0 <= y0 < y1 <= picture.shape[0] for x0, y0, x1, y1 in boxes))


if __name__ == "__main__":
    unittest.main()
