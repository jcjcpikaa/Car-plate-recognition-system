"""Learn from the training photos in dataset_public (saved as data/public_characters.npz).

Run: python tools/learn_public.py

Only photos marked "train" are used. The test photos stay unseen, so the results stay fair.

A photo is used when the program cuts out as many characters as the label has and reads at least half of
them right. Three things are kept: its characters, some wrong cuts of the same plate, and some pieces of
the car that are not characters. The work is done twice, because the program reads more of the photos
after the first time.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import shutil
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gatelog.evaluation import load_dataset  # noqa: E402
from gatelog.pipeline import GateReader  # noqa: E402
from gatelog.recognition import DATA, SCENE, WRONG_CUT  # noqa: E402
from gatelog.segmentation import overlap  # noqa: E402
from gatelog.training import load_recognizer, pack_glyphs  # noqa: E402

EACH = 12           # wrong cuts, and pieces of the car, kept from one photo
OTHER_PLATE = 10.0  # a row with this many points may be the plate of another car, so it is not used


def shared_width(a, b):
    return (min(a[2], b[2]) - max(a[0], b[0])) / (max(a[2], b[2]) - min(a[0], b[0]))


def samples(result, plate, seed):
    """(picture, label) of everything that is learned from one photo, or None when it cannot be used."""
    same = sum(a == b for a, b in zip(plate, result.text))
    if len(result.text) != len(plate) or same < len(plate) / 2:
        return None
    rng = np.random.default_rng(seed)
    wrong, scene = [], []
    for one in result.checked:
        if any(one.row is row for row in result.plate.rows):
            wrong += [p.glyph for p in one.row.pieces if max(shared_width(p.box, box) for box in one.row.boxes) < 0.6]
        elif all(overlap(one.source.box, source.box) == 0 for source in result.plate.source) and one.points < OTHER_PLATE:
            scene += [p.glyph for p in one.row.pieces]
    some = lambda pictures: [pictures[i] for i in rng.permutation(len(pictures))[:EACH]]
    return list(zip(result.plate.glyphs, plate)) + [(g, WRONG_CUT) for g in some(wrong)] + [(g, SCENE) for g in some(scene)]


def learn_photo(job):
    path, plate, seed, data = job
    global READER
    if "READER" not in globals():
        READER = GateReader(load_recognizer(data))
    return samples(READER.read_file(path), plate, seed)


def main():
    photos = [p for p in load_dataset(ROOT / "dataset_public")[0] if p.use == "train" and p.plate]
    with tempfile.TemporaryDirectory() as folder:  # a place of its own, without what the client's photos taught
        data = Path(folder)
        shutil.copy(DATA / "characters.npz", data)
        for turn in (1, 2):
            load_recognizer(data)  # writes the cache once, before the other processes need it
            jobs = [(p.path, p.plate, number, data) for number, p in enumerate(photos)]
            with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
                found = list(pool.map(learn_photo, jobs, chunksize=2))
            learned = [pair for one in found if one for pair in one]
            labels = [c for _, c in learned]
            pack_glyphs([g for g, _ in learned], labels, data / "public_characters.npz")
            print(f"turn {turn}: {sum(one is not None for one in found)} of {len(photos)} photos used, "
                  f"{len(labels) - labels.count(WRONG_CUT) - labels.count(SCENE)} characters, {labels.count(WRONG_CUT)} wrong cuts, "
                  f"{labels.count(SCENE)} pieces of cars")
        shutil.copy(data / "public_characters.npz", DATA)
    print("Not used:", ", ".join(p.plate for p, one in zip(photos, found) if one is None) or "none")


if __name__ == "__main__":
    main()
