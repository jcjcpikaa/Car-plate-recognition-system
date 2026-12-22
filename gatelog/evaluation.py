"""Measures how well the program reads a labelled folder of gate photos.

A dataset folder holds the photos and labels.csv with these columns:
  file        photo name
  plate       the true plate number, read by a person (leave empty if there is no plate)
  condition   for example day, night, rain, glare, angle
  difficulty  easy or hard
  use         train = may be used to learn characters, test = only used to measure

Without labels.csv the photo names are used: WXY1234_night.jpg is plate WXY 1234 at night, and
WXY1234_night_train.jpg is a training photo. Normal and day count as easy, every other condition as hard.

Photos marked "train" are never counted in the results, so the test stays fair.
"""
from collections import Counter
from dataclasses import dataclass, field
import csv
import json
from pathlib import Path
import re

import numpy as np

from . import features, learning
from .recognition import DATA, SAME_SHAPE, Recognizer, count_letters
from .training import load_recognizer, photo_vectors

PHOTO_TYPES = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp"}


def clean_plate(text):
    """'wmt 313' -> 'WMT313'."""
    return "".join(c for c in text.upper() if c.isalnum())


# ---------- the dataset ----------

@dataclass
class Photo:
    path: Path
    plate: str
    condition: str
    difficulty: str
    use: str


def photo_from_name(path):
    """WXY1234_night_2.jpg -> its Photo, or None when the name does not start with a plate number."""
    first, *rest = path.stem.split("_")
    plate = clean_plate(first)
    if not re.fullmatch(r"[A-Z]+[0-9]{1,4}[A-Z]?", plate) or plate.startswith(("IMG", "DSC")):  # names given by cameras
        return None
    words = [word.lower() for word in rest if word.isalpha()]
    condition = next((word for word in words if word not in ("train", "test")), "normal")
    return Photo(path, plate, condition, "easy" if condition in ("normal", "day") else "hard", "train" if "train" in words else "test")


def dataset_from_names(folder):
    photos, problems = [], []
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_TYPES):
        photo = photo_from_name(path)
        if photo:
            photos.append(photo)
        else:
            problems.append(f"{path.name}: the name does not start with a plate number")
    return photos, problems


def load_dataset(folder):
    """Return (photos, problems). Problems are readable messages about rows that cannot be used."""
    folder = Path(folder)
    labels = folder / "labels.csv"
    photos, problems = [], []
    if not labels.exists():
        photos, problems = dataset_from_names(folder)
        if not photos:
            raise FileNotFoundError(f"{folder.name} has no labels.csv, and no photo is named like WXY1234_night.jpg.")
        return photos, problems
    with open(labels, newline="", encoding="utf-8-sig") as file:
        for number, row in enumerate(csv.DictReader(file), 2):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if isinstance(v, (str, type(None)))}
            name = row.get("file", "")
            if not name:
                continue
            path = folder / name
            if not path.is_file():
                problems.append(f"line {number}: {name} is not in the folder")
                continue
            difficulty, use = row.get("difficulty", "").lower() or "easy", row.get("use", "").lower() or "test"
            if difficulty not in ("easy", "hard") or use not in ("train", "test"):
                problems.append(f"line {number}: difficulty must be easy or hard, use must be train or test")
                continue
            photos.append(Photo(path, clean_plate(row.get("plate", "")), row.get("condition", "") or "not given", difficulty, use))
    if not photos and not problems:  # only the headings are filled in
        return dataset_from_names(folder)
    return photos, problems


# ---------- comparing a reading with the truth ----------

def align(truth, read):
    """Match two strings with the fewest changes (edit distance). Returns pairs (true, read);
    a missed character has None as its reading, an extra one has None as its truth."""
    n, m = len(truth), len(read)
    cost = np.zeros((n + 1, m + 1), int)
    cost[:, 0], cost[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (truth[i - 1] != read[j - 1]), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    pairs, i, j = [], n, m
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (truth[i - 1] != read[j - 1]):
            pairs.append((truth[i - 1], read[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            pairs.append((truth[i - 1], None))
            i -= 1
        else:
            pairs.append((None, read[j - 1]))
            j -= 1
    return pairs[::-1]


@dataclass
class Outcome:
    photo: Photo
    read: str
    confidence: float
    seconds: float
    pairs: list
    glyph_vectors: list = field(default_factory=list)

    @property
    def right(self):
        return self.read == self.photo.plate

    @property
    def matched(self):
        return sum(a == b for a, b in self.pairs)

    @property
    def character_accuracy(self):
        """100 % minus the share of characters that must be changed, added or removed."""
        wrong = sum(a != b for a, b in self.pairs)
        return max(0.0, 100.0 * (1 - wrong / len(self.photo.plate))) if self.photo.plate else None

    @property
    def found(self):
        """The plate was found when at least half of its characters were read."""
        return bool(self.photo.plate) and self.matched >= len(self.photo.plate) / 2


def ratio(part, whole):
    return 100.0 * part / whole if whole else None


def measures(outcomes):
    """All measures in percent, except the times. A measure without data is None."""
    plates = [o for o in outcomes if o.photo.plate]
    found = sum(o.found for o in plates)
    reported = sum(bool(o.read) for o in outcomes)
    matched = sum(o.matched for o in plates)
    read_characters = sum(len(o.read) for o in outcomes)
    true_characters = sum(len(o.photo.plate) for o in plates)
    times = [o.seconds for o in outcomes]
    return {
        "plate accuracy": ratio(sum(o.right for o in plates), len(plates)),
        "plate precision": ratio(found, reported),
        "plate recall": ratio(found, len(plates)),
        "false plates": reported - found,  # something was read that is not the plate
        "character precision": ratio(matched, read_characters),
        "character recall": ratio(matched, true_characters),
        "average time": float(np.mean(times)) if times else None,
        "slowest time": float(np.max(times)) if times else None,
        "photos": len(outcomes),
    }


def barrier(outcomes, registered):
    """Would the right cars be let in as registered cars? Positive = "this car is registered".

    TP registered and recognised, FN registered but not recognised (the guard has to help),
    FP a visitor read as a registered number (the dangerous mistake), TN a visitor treated as one."""
    pairs = [(o.photo.plate in registered, o.read in registered) for o in outcomes if o.photo.plate]
    tp, fp, fn, tn = (pairs.count(pair) for pair in ((True, True), (False, True), (True, False), (False, False)))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "accuracy": ratio(tp + tn, len(pairs)), "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "F1": ratio(2 * tp, 2 * tp + fp + fn)}


@dataclass
class Report:
    outcomes: list
    problems: list
    registered: dict = field(default_factory=dict)  # the registered cars at the time of the test
    features: list = field(default_factory=list)    # filled by Compare features

    @property
    def overall(self):
        return measures(self.outcomes)

    @property
    def barrier(self):
        return barrier(self.outcomes, self.registered)

    def by(self, name):
        """Measures for each condition or difficulty."""
        groups = {}
        for outcome in self.outcomes:
            groups.setdefault(getattr(outcome.photo, name), []).append(outcome)
        return {key: measures(group) for key, group in groups.items()}

    def confusions(self):
        """(true character, what was read) and how often, most frequent first."""
        return Counter((a, b) for o in self.outcomes if o.photo.plate for a, b in o.pairs if a != b).most_common()

    def save(self, path):
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["file", "true plate", "read", "correct", "confidence", "seconds", "condition", "difficulty"])
            for o in self.outcomes:
                writer.writerow([o.photo.path.name, o.photo.plate, o.read, "yes" if o.right else "no", f"{o.confidence:.2f}",
                                 f"{o.seconds:.2f}", o.photo.condition, o.photo.difficulty])
            writer.writerow([])
            number = lambda value: "" if value is None else f"{value:.2f}" if isinstance(value, float) else value
            for name, value in self.overall.items():
                writer.writerow([name, "" if value is None else f"{value:.2f}"])
            for name, value in self.barrier.items():
                writer.writerow([f"barrier {name}", number(value)])
            writer.writerow([])
            writer.writerow(["condition", "photos", "plate accuracy"])
            for name, m in sorted(self.by("condition").items()):
                writer.writerow([name, m["photos"], number(m["plate accuracy"])])
            if self.features:
                writer.writerow([])
                writer.writerow(["feature groups", "character accuracy"])
                writer.writerows([name, number(value)] for name, value in self.features)


def run_test(reader, folder, progress=None, registered=()):
    """Read every test photo in the folder. registered: the registered cars, for the barrier check."""
    photos, problems = load_dataset(folder)
    tests = [p for p in photos if p.use == "test"]
    outcomes = []
    for number, photo in enumerate(tests, 1):
        result = reader.read_file(photo.path)
        vectors = result.plate.vectors if result.plate else []
        outcomes.append(Outcome(photo, result.text, result.confidence, result.seconds, align(photo.plate, result.text), vectors))
        if progress:
            progress(number, len(tests), photo.path.name)
    return Report(outcomes, problems, dict.fromkeys(registered, ""))


# ---------- the client's targets ----------

def load_targets(path=DATA / "targets.json"):
    """The success criteria from the Client Needs Brief: see data/targets.json."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def check_targets(report, targets):
    """Measured against target, one row per criterion: (criterion, measured, target, met)."""
    rows = []
    hard = report.by("difficulty").get("hard", {})
    for item in targets["criteria"]:
        source = hard if item.get("photos") == "hard" else report.overall
        value = source.get(item["measure"])
        met = None if value is None else value >= item["target"] if item["better"] == "higher" else value <= item["target"]
        rows.append((item, value, met))
    return rows


# ---------- effect of each feature group ----------

def compare_features(reader, report):
    """Character accuracy with all features, without each group, and with each group alone.

    Uses the characters cut from the test photos, so segmentation errors do not mix in. Only photos
    where the number of characters is right can be used, because then each one has a known label."""
    vectors, labels = [], []
    for o in report.outcomes:
        if o.glyph_vectors and len(o.glyph_vectors) == len(o.photo.plate):
            vectors += o.glyph_vectors
            labels += list(o.photo.plate)
    if not vectors:
        return [], 0
    vectors, labels = np.array(vectors), np.array(labels)
    tests = [("All features", features.GROUPS)]
    tests += [(f"Without {g}", tuple(x for x in features.GROUPS if x != g)) for g in features.GROUPS]
    tests += [(f"Only {g}", (g,)) for g in features.GROUPS]
    rows = []
    for name, groups in tests:
        rows.append((name, 100 * reader.recognizer.with_groups(groups).accuracy(vectors, labels)))
    return rows, len(labels)


# ---------- learning from the client's photos ----------

def shapes(plate):
    """The classes of the characters of a plate. In plates with four letters, I has the shape of 1 and O the
    shape of 0. In other plates I and O are typing mistakes, so they stay as they are and are refused."""
    return "".join(SAME_SHAPE.get(c, c) for c in plate) if count_letters(plate) == 4 else plate


def replace_learned(reader, samples, data):
    """Save the learned characters and use them at once. Only their features are worked out: the other
    training characters stay as they are, which is much faster than loading everything again."""
    old, before = reader.recognizer, learning.load(data / learning.FILE)
    others = len(old.labels) - len(photo_vectors([s.glyph for s in before], [s.label for s in before])[1])
    learning.save(samples, data / learning.FILE)
    samples = learning.load(data / learning.FILE)  # as they were saved, so a restart gives the same program
    vectors, labels, weights = photo_vectors([s.glyph for s in samples], [s.label for s in samples])
    reader.recognizer = Recognizer(np.concatenate([old.raw[:others], vectors]), [*old.labels[:others], *labels],
                                   [*old.weights[:others], *weights], old.groups)


def learn(reader, folder, progress=None, data=DATA, name=learning.FILE):
    """Add the characters of the photos marked "train" to the training set. They replace the characters
    of the folder learned before; plates learned one by one on the Gate page are kept.

    A photo is used only when the program cuts out exactly as many characters as the label has and
    already reads at least half of them, so the plate of another car in the photo is not learned.
    Returns (characters added, photos used, names of the photos that could not be used)."""
    photos, _ = load_dataset(folder)
    train = [p for p in photos if p.use == "train" and p.plate]
    samples, used, skipped = [], 0, []
    for number, photo in enumerate(train, 1):
        result = reader.read_file(photo.path)
        pictures = result.plate.glyphs if result.plate else []
        same = sum(a == b for a, b in zip(photo.plate, result.text))
        if len(pictures) == len(photo.plate) and same >= len(pictures) / 2 and all(c in reader.recognizer.known for c in shapes(photo.plate)):
            samples += [learning.Sample(g, c, photo.path.name, photo.plate) for g, c in zip(pictures, shapes(photo.plate))]
            used += 1
        else:
            skipped.append(photo.path.name)
        if progress:
            progress(number, len(train), photo.path.name)
    if samples and name == learning.FILE:
        replace_learned(reader, [s for s in learning.load(data / name) if s.one_by_one] + samples, data)
    elif samples:
        learning.save(samples, data / name)
        reader.recognizer = load_recognizer(data)
    return len(samples), used, skipped


def is_test_photo(path):
    """Is this photo used to measure the program? Then learning from it would make the test unfair."""
    path = Path(path)
    try:
        photos, _ = load_dataset(path.parent)
    except OSError:
        return False
    return any(p.path.name == path.name and p.use == "test" for p in photos)


def learn_plate(reader, result, plate, path, data=DATA):
    """Learn the characters of the photo on screen with the number the guard typed. Returns how many.
    Raises ValueError with a message for the user when they cannot be used."""
    plate, pictures = clean_plate(plate), result.plate.glyphs if result.plate else []
    if len(plate) != len(pictures):
        raise ValueError(f"The number has {len(plate)} characters, but {len(pictures)} were cut out of the photo. "
                         "They can be learned only when both are the same.")
    unknown = sorted({c for c in shapes(plate) if c not in reader.recognizer.known})
    if unknown:
        raise ValueError(f"Not used on a standard plate: {', '.join(unknown)}")
    if is_test_photo(path):
        raise ValueError("This is a test photo. Learning from it would make the test unfair. To learn from it, mark it train in "
                         "labels.csv, or add _train to its name.")
    name = Path(path).name
    kept = [s for s in learning.load(data / learning.FILE) if s.photo != name]
    replace_learned(reader, kept + [learning.Sample(g, c, name, plate, True) for g, c in zip(pictures, shapes(plate))], data)
    return len(plate)


def forget_plate(reader, learned, data=DATA):
    """Take the characters of one learned photo out of the training set again."""
    replace_learned(reader, [s for s in learning.load(data / learning.FILE) if s.photo != learned.photo], data)


def learned_characters(folder=DATA):
    """How many characters came from the client's photos."""
    return len(learning.load(folder / learning.FILE))
