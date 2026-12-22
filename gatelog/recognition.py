"""Module e - Pattern recognition.

Input : every possible character of a straightened row, with its feature vector.
Output: the plate number, the percentage of every character, and whether the number is a valid plate.

1. Neural network (Chapter 9). Input layer: the 157 features. Hidden layer: 128 neurons. Output layer: one
   neuron for every class. The outputs are turned into percentages that add up to 100 %, such as
   6: 60 %, 0: 40 %.
   The network learns from the training characters: it compares its output with the right answer and
   changes its weights a little so that the error gets smaller (backpropagation).
   Wrong cuts and pieces of the car (grille, lamps, frame) have classes of their own, so the program
   also knows how likely it is that a picture is not a character at all.
2. The best way to cut. A row can be cut in many ways. Every character earns points for how sure it is;
   cutting through a character, leaving ink out and uneven heights cost points. The way with the most
   points is the reading.
3. Plate format (post-processing, Chapter 9). Only numbers with letters first and digits after them are
   allowed, so a shape between B and 8 is read as B in the letter part and 8 in the digit part. A letter
   after the digits is used only by some series. Normal plates have 1 to 3 letters and never use I and O,
   because they look like 1 and 0. Special series such as UITM, IIUM and LIMO have four letters and do use
   them: there the shape 1 is read as I and the shape 0 as O.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import features
from .segmentation import CHARACTER_HEIGHT

LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # no I and O
DIGITS = "0123456789"
CLASSES = DIGITS + LETTERS
SAME_SHAPE = {"I": "1", "O": "0"}     # the network cannot tell these apart; the plate format decides
ALL_LETTERS = LETTERS + "".join(SAME_SHAPE)
NAMES = CLASSES + "".join(SAME_SHAPE)  # what a character can be called: its class, or I and O
I_AND_O = [(NAMES.index(name), CLASSES.index(shape)) for name, shape in SAME_SHAPE.items()]
WRONG_CUT, SCENE = "#", "~"           # half a character or two joined, and pieces of the car
NOT_A_CHARACTER = (WRONG_CUT, SCENE)

DATA = Path(__file__).resolve().parent.parent / "data"

# ---------- the neural network ----------
HIDDEN = 128          # neurons in the hidden layer
ROUNDS = 15           # how often every training character is shown while learning
GROUP = 128           # training characters shown before the weights are changed
STEP = 0.5            # size of the first change; the changes get smaller until the last round
NOISE = 0.6           # random change of the features while learning, so the network does not learn them by heart
SHRINK = 0.001        # pulls every weight a little towards 0, which keeps the percentages honest

# ---------- points of a path ----------
MOST_POINTS = 5.0     # a character earns at most this
FEWEST_POINTS = -4.0
THIN = 0.50           # a very thin character earns only this share: a frame edge looks like a 1
CUT_COST = 1.0        # cutting through ink
SKIP_COST = 10.0      # ink left out between two characters
END_COST = 2.0        # ink left out before the first and after the last character
BESIDE_COST = 15.0    # and more when it is right beside them: it may be a character that was lost
LINE_COST = 4.0       # characters that are not on one line
GAP_COST = 8.0        # a wide gap where there should be none
SUFFIX_COST = 4.0     # a last letter on a series that does not use one
FOURTH_COST = 2.0     # four letters: only special series such as UITM
SPECIAL_COST = 8.0    # more letters: only words such as PERODUA 262. Also four letters with a W cut into VV:
W_DEPTH = 0.10        # the cut between the two Vs goes through more ink than this share of the height
MOST_LETTERS = 8


class Recognizer:
    """A neural network that learned from feature vectors and their classes.
    weights: how much each training character counts."""

    def __init__(self, vectors, labels, weights=None, groups=features.GROUPS):
        self.raw, self.labels = np.asarray(vectors, np.float32), np.array(labels)
        self.weights = np.ones(len(self.labels)) if weights is None else np.asarray(weights, float)
        self.groups = tuple(groups)
        real = ~np.isin(self.labels, NOT_A_CHARACTER)
        self.mean, self.std = self.raw[real].mean(axis=0), self.raw[real].std(axis=0) + 1e-6
        self.shares = np.zeros(len(self.mean), np.float32)  # each group counts as one, whatever its size
        for group, part in features.group_slices().items():
            if group in self.groups:
                self.shares[part] = features.WEIGHTS[group] / np.sqrt(part.stop - part.start)
        self.shares /= self.standardize(self.raw[real]).std()
        self.names = [*CLASSES, *(c for c in NOT_A_CHARACTER if (self.labels == c).any())]
        self._learn()

    def with_groups(self, groups):
        """A network that learned the same training characters with only some of the feature groups."""
        return Recognizer(self.raw, self.labels, self.weights, groups)

    @property
    def known(self):
        return CLASSES

    def standardize(self, vectors):
        """Every feature with mean 0 and the same spread within its group, so the unit of a feature does not matter."""
        return (np.clip((np.atleast_2d(vectors) - self.mean) / self.std, -4, 4) * self.shares).astype(np.float32)

    def _learn(self):
        """Backpropagation: show the training characters in small groups, compare the output with the right
        answer, and change every weight in the direction that makes the error smaller."""
        rng = np.random.default_rng(0)  # the same start every time, so the network is always the same
        inputs = self.standardize(self.raw)
        answers = np.eye(len(self.names), dtype=np.float32)[[self.names.index(c) for c in self.labels]]
        counts = (self.weights / self.weights.mean()).astype(np.float32)[:, None]
        # small random weights to begin with; the last row belongs to the constant 1
        self.to_hidden = rng.normal(0, np.sqrt(2 / (self.shares > 0).sum()), (inputs.shape[1] + 1, HIDDEN)).astype(np.float32)
        self.to_output = rng.normal(0, np.sqrt(1 / HIDDEN), (HIDDEN + 1, len(self.names))).astype(np.float32)
        self.to_hidden[-1] = self.to_output[-1] = 0
        groups = max(1, len(inputs) // GROUP)
        for number in range(ROUNDS * groups):
            if number % groups == 0:
                order = np.array_split(rng.permutation(len(inputs)), groups)
            chosen = order[number % groups]
            shown = with_one(inputs[chosen] + NOISE * rng.standard_normal((len(chosen), inputs.shape[1]), np.float32))
            hidden = with_one(np.maximum(shown @ self.to_hidden, 0))
            error = (to_shares(hidden @ self.to_output) - answers[chosen]) * counts[chosen] / len(chosen)
            error_hidden = (error @ self.to_output[:-1].T) * (hidden[:, :-1] > 0)  # the error, sent back one layer
            step = STEP * (1 - number / (ROUNDS * groups))
            self.to_output -= step * (hidden.T @ error + SHRINK * self.to_output)
            self.to_hidden -= step * (shown.T @ error_hidden + SHRINK * self.to_hidden)

    def outputs(self, vectors):
        """The value of every output neuron for every picture."""
        hidden = np.maximum(with_one(self.standardize(vectors)) @ self.to_hidden, 0)  # activation: a negative sum becomes 0
        return (with_one(hidden) @ self.to_output).astype(float)

    def judge(self, vectors):
        """Two answers for every picture: the share of each class (they add up to 1), and how much more it
        looks like a character than like anything else (above 0 = a character)."""
        values = self.outputs(vectors)
        characters, others = values[:, :len(CLASSES)], values[:, len(CLASSES):]
        return to_shares(characters), log_sum(characters) - log_sum(others)

    def accuracy(self, vectors, labels):
        """Share of characters read right when it is known whether each is a letter or a digit."""
        values = self.outputs(np.asarray(vectors))[:, :len(CLASSES)]
        digit = np.isin(labels, list(DIGITS))
        values[np.ix_(digit, range(len(DIGITS), len(CLASSES)))] = -np.inf
        values[np.ix_(~digit, range(len(DIGITS)))] = -np.inf
        return float((np.array(list(CLASSES))[values.argmax(axis=1)] == labels).mean())


def with_one(values):
    """A constant 1 beside every row, so that every neuron can also have a fixed part."""
    return np.pad(values, ((0, 0), (0, 1)), constant_values=1)


def to_shares(values):
    """Output values -> shares between 0 and 1 that add up to 1: e^value / sum of e^values."""
    powers = np.exp(values - values.max(axis=1, keepdims=True))
    return powers / powers.sum(axis=1, keepdims=True)


def log_sum(logs):
    """log of the sum of exp(logs) in every row, without overflow."""
    if not logs.shape[1]:
        return np.full(len(logs), -50.0)
    top = logs.max(axis=1)
    return top + np.log(np.exp(logs - top[:, None]).sum(axis=1))


# ---------- the best way to cut ----------

START = {(0, 0, 0): (0.0, ())}


def best_path(row, shares, likeness, begin=None, upper=False):
    """The best path for each plate format. A second search is only for special series with four letters: a
    fourth letter costs less there, and I and O are allowed.
    begin: the paths of the upper line of a two-line plate. upper: this is the upper line, letters only.
    Returns {(letters, digits, last letter): (points, ((piece number, class number), ...))}."""
    paths = search(row, shares, likeness, begin or START, upper)
    if not begin:
        for state, path in search(row, shares, likeness, START, upper, four=True).items():
            paths[state] = max(path, paths.get(state, path), key=lambda one: one[0])
    return paths


def search(row, shares, likeness, begin, upper, four=False):
    """Try every path of cuts through one row and keep the best one for each plate format.

    From left to right, every cut remembers its best path for each number of letters, digits and last
    letters so far. A path grows by one character or skips a strip. This finds the best of all paths without
    listing them one by one."""
    fewest, most = (4, 4) if four else (1, MOST_LETTERS)
    cuts, last_cut = row.cuts, len(row.cuts) - 1
    ink = np.concatenate([[0.0], np.cumsum(row.ink)])
    digits_end = len(DIGITS)
    leaving = [[] for _ in cuts]  # the pieces that begin at each cut
    for number, piece in enumerate(row.pieces):
        x0, _, x1, _ = piece.box
        thin = THIN + (1 - THIN) * min(1.0, (x1 - x0) / (0.6 * CHARACTER_HEIGHT))
        points = min(likeness[number], MOST_POINTS) + np.maximum(np.log(shares[number] + 1e-9), -6)
        points = thin * np.maximum(points, FEWEST_POINTS) - CUT_COST * (row.depth[piece.first] + row.depth[piece.last])
        # by share, because every class of a poor piece has the same, fewest points
        digit, letter = int(shares[number][:digits_end].argmax()), digits_end + int(shares[number][digits_end:].argmax())
        could_be = [(points[letter], shares[number][letter], letter)]
        if four:
            could_be += [(points[shape], shares[number][shape], name) for name, shape in I_AND_O]
        for_letter, _, letter = max(could_be)
        leaving[piece.first].append((number, piece, (digit, points[digit]), (letter, for_letter)))
    # points lost when the reading begins or ends at each cut
    before = [END_COST * min(ink[at], 0.5) + BESIDE_COST * min(row.beside[at][0], 0.4) for at in range(len(cuts))]
    after = [END_COST * min(ink[-1] - ink[at], 0.5) + BESIDE_COST * min(row.beside[at][1], 0.4) for at in range(len(cuts))]
    best = [{} for _ in cuts]     # state -> (points, characters, box of the last character)
    done = {}

    def keep(table, state, points, characters, box):
        if state not in table or table[state][0] < points:
            table[state] = (points, characters, box)

    for at in range(len(cuts)):
        for state, (points, characters) in begin.items():
            keep(best[at], state, points - before[at], characters, None)
        for (letters, digits, last), (points, characters, box) in list(best[at].items()):
            if box is not None:
                if letters >= fewest:
                    keep(done, (letters, digits, last), points - after[at], characters, None)
                if at < last_cut:
                    keep(best[at + 1], (letters, digits, last), points - SKIP_COST * row.ink[at], characters, box)
            if last:
                continue
            for number, piece, (digit, for_digit), (letter, for_letter) in leaving[at]:
                line, gap = (0.0, 0.0) if box is None else neighbour_costs(box, piece.box)
                half_w = four and letters and letter == characters[-1][1] == CLASSES.index("V") and row.depth[piece.first] > W_DEPTH
                if digits == 0 and letters < most and begin is START and not half_w:
                    cost = line + gap + (0 if letters != 3 else FOURTH_COST if four else SPECIAL_COST)
                    keep(best[piece.last], (letters + 1, 0, 0), points + for_letter - cost, characters + ((number, letter),), piece.box)
                if letters >= fewest and digits < 4 and not upper:  # a wide gap between the letters and the digits is normal
                    cost = line + (gap if digits else 0)
                    keep(best[piece.last], (letters, digits + 1, 0), points + for_digit - cost, characters + ((number, digit),), piece.box)
                if digits and letters <= 3 and not upper:
                    cost = line + (0 if ends_with_letter(read_text(characters[:letters])) else SUFFIX_COST)
                    keep(best[piece.last], (letters, digits, 1), points + for_letter - cost, characters + ((number, letter),), piece.box)
    return {state: (points, characters) for state, (points, characters, _) in done.items()}


def neighbour_costs(a, b):
    """Points lost when two neighbours are not on one line, and when the gap between them is wide."""
    line = max(0.0, (abs(b[1] - a[1]) + abs(b[3] - a[3])) / CHARACTER_HEIGHT - 0.07)
    gap = max(0.0, (b[0] - a[2]) / CHARACTER_HEIGHT - 0.35)
    return LINE_COST * line, GAP_COST * gap


def read_text(characters):
    return "".join(NAMES[number] for _, number in characters)


def ends_with_letter(series):
    """Series that carry a letter after the digits: Sabah (S), Sarawak (Q), Langkawi (KV), and Kuala
    Lumpur with one or two letters (W 921 M, WB 4949 B)."""
    return series[0] in "SQ" or series == "KV" or (series[0] == "W" and len(series) < 3)


# ---------- the reading ----------

@dataclass
class Character:
    text: str
    choices: list                # (class, share) of the most likely classes, highest first
    chance: float                # share of this class among its own kind (letters or digits) and "not a character"

    @property
    def share(self):
        return dict(self.choices).get(self.text, 0.0)


@dataclass
class Reading:
    text: str                    # for example "WMT313"
    spaced: str                  # for example "WMT 313"
    valid: bool                  # follows the standard plate format
    confidence: float            # 0 to 1
    characters: list = field(default_factory=list)
    free_text: str = ""          # the most likely class of every character, before the plate format


def make_reading(text, shares, likeness, lead):
    """lead: points between this reading and the next best one."""
    characters = []
    free = ""
    for char, share, like in zip(text, shares, likeness):
        own = CLASSES.index(SAME_SHAPE.get(char, char))
        kind = {own, *(CLASSES.index(c) for c in (DIGITS if char in DIGITS else LETTERS))}
        order = [i for i in np.argsort(-share) if share[i] >= 0.005][:4]
        if own not in order:
            order = order[:3] + [own]
        characters.append(Character(char, [(char if i == own else CLASSES[i], float(share[i])) for i in order],
                                    float(share[own] / (sum(share[i] for i in kind) + np.exp(-min(like, 50))))))
        free += CLASSES[order[0]]
    chances = np.array([c.chance for c in characters])
    # a plate is only as sure as its weakest characters, and not sure when another reading is almost as good
    confidence = (0.5 * chances.min() + 0.5 * chances.mean()) * min(1.0, max(0.0, lead) / 3)
    return Reading(text, space_plate(text), count_letters(text) <= 4, float(confidence), characters, free)


def count_letters(text):
    """Letters before the first digit."""
    return len(text) - len(text.lstrip(ALL_LETTERS))


def space_plate(text):
    """WMT313 -> WMT 313, QAB4838E -> QAB 4838 E."""
    out = ""
    for previous, char in zip(" " + text, text):
        if out and previous.isdigit() != char.isdigit():
            out += " "
        out += char
    return out
