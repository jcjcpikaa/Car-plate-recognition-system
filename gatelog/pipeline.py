"""Runs the five modules in order on one gate photo and keeps every intermediate result.

photo -> a. enhancement -> b. colour -> c. segmentation -> d. features -> e. recognition -> plate number

A row of characters is cut in every sensible way, all pieces are recognized, and the path of cuts that
reads best is kept (see recognition.best_path). The most promising rows are cut again with a slightly
different slant and a stricter threshold, because that can part characters that touch. Only then is it
decided which row is the plate.
"""
from dataclasses import dataclass, field
import time

import numpy as np

from . import colour, enhancement, features, segmentation
from .imaging import load_image, to_gray
from .recognition import Reading, best_path, count_letters, make_reading, read_text
from .training import load_recognizer

MIN_CHARACTERS = 3
PLATE_SCORE = 14.0       # a row with fewer points is a grille, a badge or a shadow, see is_plate
SHORT_SCORE = 3.2        # a plate with 3 or 4 characters cannot earn as many, so it needs this for each one
CLEAR_SCORE = 20.0       # with this many points and
CLEAR_CERTAINTY = 0.60   # this certainty no other cut and no second try is needed
SECOND_WINDOW = 25       # the second try looks at smaller neighbourhoods, which parts characters that touch
SECOND_GAP = 0.20        # and accepts plates with less contrast
VERSIONS = ((-0.12, 0.0), (0.12, 0.0), (0.0, 0.25))  # other ways to cut a promising row: (more slant, stricter T)
PROMISING = 3            # so many rows are cut in these ways too


@dataclass
class Plate:
    rows: list               # segmentation.PlateRow, top row first (two for square plates)
    source: list             # the segmentation.Row each one came from
    vectors: list            # feature vector of every character
    reading: Reading
    score: float             # points of the best path

    @property
    def glyphs(self):
        return [glyph for row in self.rows for glyph in row.glyphs]

    def outline(self):
        """Corners of every row in working-image coordinates, with a small margin."""
        out = []
        for row in self.rows:
            b = np.array(row.boxes)
            pad = 8
            out.append(row.corners((b[:, 0].min() - pad, b[:, 1].min() - pad, b[:, 2].max() + pad, b[:, 3].max() + pad)))
        return out

    def character_outlines(self):
        return [row.corners(box) for row in self.rows for box in row.boxes]


@dataclass
class Result:
    rgb: np.ndarray
    gray: np.ndarray
    enhancement: enhancement.Enhancement
    colour: colour.ColourResult
    candidates: list         # every segmentation.Row that was checked
    plate: Plate | None
    seconds: float
    timings: dict = field(default_factory=dict)
    checked: list = field(default_factory=list)  # CandidateRow: every version of every row

    @property
    def text(self):
        return self.plate.reading.text if self.plate else ""

    @property
    def confidence(self):
        return self.plate.reading.confidence if self.plate else 0.0


@dataclass
class CandidateRow:
    """One version of a candidate row with all its pieces recognized."""
    source: segmentation.Row
    row: segmentation.PlateRow
    vectors: np.ndarray
    shares: np.ndarray = None
    likeness: np.ndarray = None
    paths: dict = field(default_factory=dict)
    points: float = -99.0    # of its best path


@dataclass
class Path:
    """One reading of one plate."""
    score: float
    text: str
    chosen: tuple            # (piece number, class number) of every character
    lines: tuple             # the CandidateRow of the upper line, if there is one, and of the main line


class GateReader:
    """Loads the training characters once, then reads any number of photos."""

    def __init__(self, recognizer=None, threshold_method="Basic global"):
        self.recognizer = recognizer or load_recognizer()
        self.threshold_method = threshold_method
        self.use_enhancement = self.use_colour = True  # switched off only to measure their effect

    def read_file(self, path):
        rgb, _ = load_image(path)
        return self.read(rgb)

    def read(self, rgb, tries=2):
        """tries=1 is faster: every row is cut in one way only and there is no second try. The live camera uses
        it, because the next picture comes at once."""
        start = time.perf_counter()
        gray = to_gray(rgb)
        colours = colour.analyse(rgb) if self.use_colour else colour.unchecked(rgb)
        colour_time = time.perf_counter() - start
        result = self._attempt(rgb, gray, colours, False, tries == 1)
        if self.use_enhancement and tries > 1 and not clear(result.plate):
            second = self._attempt(rgb, gray, colour.unchecked(rgb), True)  # stronger contrast, any colour of light
            if second.plate and (result.plate is None or second.plate.score > result.plate.score):
                result = second
        result.timings["b. Colour"] = colour_time
        result.seconds = time.perf_counter() - start
        return result

    def _attempt(self, rgb, gray, colours, second, quick=False):
        t0 = time.perf_counter()
        enhanced = enhancement.enhance(gray, second) if self.use_enhancement else enhancement.unchanged(gray)
        t1 = time.perf_counter()
        gap = SECOND_GAP if second else segmentation.MIN_GAP if self.use_colour else 0.0
        candidates = segmentation.locate_rows(enhanced.image, colours, gap, SECOND_WINDOW if second else segmentation.LOCAL_WINDOW)
        sources = {id(row): segmentation.find_more(enhanced.image, row)
                   for row in [*candidates, *(c.upper for c in candidates if c.upper)]}
        clock = [time.perf_counter() - t1, 0.0, 0.0]  # seconds spent in modules c, d and e
        versions = self._versions(enhanced.image, sources, [(0.0, 0.0)], clock)
        points = {id(row): max((v.points for v in versions if v.source is sources[id(row)]), default=-99.0) for row in candidates}
        best = sorted(candidates, key=lambda row: points[id(row)], reverse=True)[:PROMISING]
        plate = self._best_plate(self._paths(candidates, sources, versions))
        again = {} if quick or clear(plate) else {
            id(row): sources[id(row)] for one in best for row in (one, one.upper) if row and points[id(one)] > 0}
        t2 = time.perf_counter()
        if again:
            versions += self._versions(enhanced.image, again, VERSIONS, clock)
            t2 = time.perf_counter()
            plate = self._best_plate(self._paths(candidates, sources, versions))
        t3 = time.perf_counter()
        return Result(rgb, gray, enhanced, colours, candidates, plate, t3 - t0,
                      {"a. Enhancement": t1 - t0, "c. Segmentation": clock[0], "d. Features": clock[1],
                       "e. Recognition": clock[2] + t3 - t2}, versions)

    def _versions(self, image, sources, ways, clock):
        """Cut every row in the given ways, then recognize all pieces at once."""
        t0 = time.perf_counter()
        versions = []
        for source in sources.values():
            for more_slant, strict in ways:
                row = segmentation.cut_row(image, source, self.threshold_method, more_slant, strict)
                if row and row.pieces:
                    versions.append(CandidateRow(source, row, None))
        t1 = time.perf_counter()
        for one in versions:
            one.vectors = np.array([features.feature_vector(piece.glyph) for piece in one.row.pieces])
        t2 = time.perf_counter()
        if versions:
            shares, likeness = self.recognizer.judge(np.concatenate([one.vectors for one in versions]))
            ends = np.cumsum([len(one.vectors) for one in versions])[:-1]
            for one, share, like in zip(versions, np.split(shares, ends), np.split(likeness, ends)):
                one.shares, one.likeness = share, like
                one.paths = best_path(one.row, share, like)
                one.points = max((score for state, (score, _) in one.paths.items() if state[1]), default=-99.0)
        for number, seconds in enumerate((t1 - t0, t2 - t1, time.perf_counter() - t2)):
            clock[number] += seconds
        return versions

    def _paths(self, candidates, sources, versions):
        """The best path of every version of every candidate row, for each plate format, the highest score
        first. A row is read alone, and together with the line above it for two-line plates."""
        paths = []
        of = lambda row: [v for v in versions if row and v.source is sources[id(row)]]
        for row in candidates:
            lines = {}  # the best version of the upper line for each number of letters
            for above in of(row.upper):
                for state, (score, chosen) in best_path(above.row, above.shares, above.likeness, upper=True).items():
                    if state not in lines or lines[state][0] < score:
                        lines[state] = (score, chosen, above)
            for main in of(row):
                paths += [Path(score, read_text(chosen), chosen, (main,)) for state, (score, chosen) in main.paths.items() if state[1]]
                for state, (score, chosen, above) in lines.items():
                    both = best_path(main.row, main.shares, main.likeness, {state: (score, chosen)})
                    paths += [Path(total, read_text(c), c, (above, main)) for ends, (total, c) in both.items() if ends[1]]
        return sorted(paths, key=lambda path: path.score, reverse=True)

    def _best_plate(self, paths):
        paths = [path for path in paths if len(path.text) >= MIN_CHARACTERS]
        if not paths or not is_plate(paths[0].text, paths[0].score):
            return None
        best = paths[0]
        lead = best.score - max((path.score for path in paths if path.text != best.text), default=0.0)
        rows, vectors, shares, likeness, characters = [], [], [], [], list(best.chosen)
        for number, line in enumerate(best.lines):
            count = len(characters) if number == len(best.lines) - 1 else count_letters(best.text)
            own, characters = [piece for piece, _ in characters[:count]], characters[count:]
            line.row.boxes = [line.row.pieces[i].box for i in own]
            line.row.glyphs = [line.row.pieces[i].glyph for i in own]
            rows.append(line.row)
            vectors += [line.vectors[i] for i in own]
            shares += [line.shares[i] for i in own]
            likeness += [line.likeness[i] for i in own]
        return Plate(rows, [line.source for line in best.lines], vectors, make_reading(best.text, shares, likeness, lead), best.score)


def clear(plate):
    """So clear that no other way to cut the photo has to be tried."""
    return plate is not None and plate.score >= CLEAR_SCORE and plate.reading.confidence >= CLEAR_CERTAINTY


def is_plate(text, score):
    """Tell a plate from a grille, a badge or a shadow that happens to look like characters.

    Every good character of a plate earns up to 5 points, so a real plate gets many. The limit was checked on
    98 photos that are neither training nor test photos. When the plates in these photos are covered, something
    else passes the limit in 9 of them, but only 1 of those is certain enough to be called sure. A number with four letters
    must end with a digit, and one with more letters with two: a word and a number, not a badge such as HYBR1D."""
    letters = count_letters(text)
    return (letters <= 3 or text[-1 if letters == 4 else -2:].isdigit()) and score >= min(PLATE_SCORE, SHORT_SCORE * len(text))
