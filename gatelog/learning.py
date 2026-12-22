"""Keeps the characters learned from the client's photos in data/client_characters.npz.

Next to every character the file remembers the photo it came from, so one wrongly typed plate can be
taken out again."""
from dataclasses import dataclass
import io

import numpy as np

from .recognition import DATA
from .training import pack_glyphs, unpack_glyphs

FILE = "client_characters.npz"


@dataclass
class Sample:
    glyph: np.ndarray
    label: str
    photo: str = ""
    plate: str = ""
    one_by_one: bool = False   # learned on the Gate page, not from a folder of training photos


@dataclass
class LearnedPhoto:
    plate: str
    photo: str
    count: int


def load(path):
    if not path.exists():
        return []
    with np.load(path) as data:
        glyphs, labels = unpack_glyphs(data), [str(c) for c in data["labels"]]
        source = [data[name].tolist() if name in data else [empty] * len(labels)
                  for name, empty in (("photo", ""), ("plate", ""), ("one_by_one", False))]
    return [Sample(*fields) for fields in zip(glyphs, labels, *source)]


def save(samples, path):
    if not samples:
        path.unlink(missing_ok=True)
        return
    packed = io.BytesIO()
    pack_glyphs([s.glyph for s in samples], [s.label for s in samples], packed)
    packed.seek(0)
    with np.load(packed) as data:
        np.savez_compressed(path, **data, photo=np.array([s.photo for s in samples]), plate=np.array([s.plate for s in samples]),
                            one_by_one=np.array([s.one_by_one for s in samples]))


def search(items, text):
    """The learned photos whose plate or photo name contains the text. Spaces and capitals do not matter."""
    plain = lambda s: "".join(s.split()).upper()
    return [item for item in items if plain(text) in plain(item.plate) or plain(text) in plain(item.photo)]


def photos(folder=DATA):
    """The photos the characters came from, in the order they were learned."""
    found = {}
    for sample in load(folder / FILE):
        item = found.setdefault(sample.photo, LearnedPhoto(sample.plate, sample.photo, 0))
        item.count += 1
    return list(found.values())
