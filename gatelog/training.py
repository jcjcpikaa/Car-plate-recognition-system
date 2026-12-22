"""The training characters: how they are stored, and how the neural network is made from them.

characters.npz         letters and digits from Windows fonts      (tools/build_characters.py)
public_characters.npz  characters from the public training photos (tools/learn_public.py)
client_characters.npz  characters learned from the client's photos (learning.py)

A character of a real photo is also used in blurred and smaller copies, so the program can read the same
letter on a car that is further away.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
from zipfile import BadZipFile
import zlib

import numpy as np
from PIL import Image, ImageFilter

from . import features
from .recognition import CLASSES, DATA, Recognizer
from .segmentation import global_threshold, grow_regions

COPIES = 4            # one slightly worse copy and three much worse ones
PHOTO_WEIGHT = 3.0    # a real character and its copies count more than a font character
FILES = ("characters.npz", "public_characters.npz", "client_characters.npz")


# ---------- files ----------

def pack_glyphs(glyphs, labels, path):
    """Grey pictures of different sizes, saved one after the other in 16 grey levels."""
    shapes = np.array([g.shape for g in glyphs])
    pixels = np.concatenate([np.round(np.asarray(g, np.float32) * 15).astype(np.uint8).ravel() for g in glyphs])
    np.savez_compressed(path, pixels=pixels, shapes=shapes, labels=np.array(list(labels)))


def unpack_glyphs(data):
    """Pictures from 0 to 1. Files from the earlier version hold binary pictures and still open."""
    if "bits" in data:
        h, w = data["size"]
        pictures = np.unpackbits(data["bits"], axis=1)[:, :h * w].reshape(-1, h, w).astype(bool)
        return [p[:a, :b] for p, (a, b) in zip(pictures, data["shapes"])]
    sizes = data["shapes"].prod(axis=1)
    pixels = data["pixels"].astype(np.float32) / 15
    return [part.reshape(shape) for part, shape in zip(np.split(pixels, np.cumsum(sizes)[:-1]), data["shapes"])]


# ---------- blurred copies ----------

def blurred_copies(glyph):
    """The character as it would look on a smaller, less sharp and noisier photo, cut out again."""
    glyph = np.asarray(glyph, np.float32)
    rng = np.random.default_rng(zlib.crc32(np.round(glyph * 15).astype(np.uint8).tobytes()))  # the same copies every time
    return [blur(glyph, rng, 0.8 if number == 0 else 1.5) for number in range(COPIES)]


def blur(glyph, rng, strength):
    h, w = glyph.shape
    padded = np.pad(glyph, 8)
    tall = rng.uniform(9, 20) if strength > 1 else rng.uniform(14, 40)  # height of the character on that photo
    picture = Image.fromarray((padded * 255).astype(np.uint8)).rotate(rng.normal(0, 2.5), Image.Resampling.BICUBIC)
    small = picture.resize((max(4, round((w + 16) * tall / h)), max(4, round((h + 16) * tall / h))), Image.Resampling.BOX)
    small = small.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.055 * tall * strength) + 0.01))
    large = np.asarray(small.resize((w + 16, h + 16), Image.Resampling.BICUBIC), np.float32) / 255
    low, high = rng.uniform(15, 80), rng.uniform(140, 245)
    gray = low + (high - low) * large + rng.normal(0, rng.uniform(1, 8) * strength, large.shape)
    found = cut_one(np.clip(gray, 0, 255).astype(np.uint8), rng.normal(0, 6))
    return glyph if found is None else found


def cut_one(gray, shift=0.0):
    """The largest region of a picture with one character, as grey levels from 0 to 1. None if it fell apart."""
    t, _ = global_threshold(gray)
    regions = grow_regions(gray > t + shift)
    if not len(regions.areas):
        return None
    number = int(np.argmax(regions.areas))
    x0, y0, x1, y1 = regions.boxes[number]
    if y1 - y0 < 0.6 * (gray.shape[0] - 16) or x1 - x0 < 3:
        return None
    dark, bright = gray[gray <= t].mean(), gray[gray > t].mean()
    levels = np.clip((gray[y0:y1, x0:x1] - dark) / (bright - dark + 1e-3), 0, 1)
    mask = regions.mask([number])[y0:y1, x0:x1]
    return np.where(mask, np.maximum(levels, 0.501), np.minimum(levels, 0.499)).astype(np.float32)


# ---------- from pictures to the neural network ----------

@lru_cache(maxsize=6000)
def _photo_vectors(pixels, shape, copies):
    glyph = np.frombuffer(pixels, np.float32).reshape(shape)
    return np.array([features.feature_vector(g) for g in [glyph, *(blurred_copies(glyph) if copies else [])]])


def photo_vectors(glyphs, labels):
    """Feature vectors, classes and weights of characters from photos. Every character gives 1 + COPIES of
    them, a piece that is not a character gives one."""
    vectors, names, weights = [], [], []
    for glyph, label in zip(glyphs, labels):
        real = label in CLASSES
        glyph = np.asarray(glyph, np.float32)
        rows = _photo_vectors(glyph.tobytes(), glyph.shape, real)
        vectors.append(rows)
        names += [label] * len(rows)
        weights += [PHOTO_WEIGHT if real else 1.0] * len(rows)
    return np.concatenate(vectors) if vectors else np.zeros((0, sum(map(len, features.feature_names().values()))), np.float32), names, weights


def load_recognizer(folder=DATA, groups=features.GROUPS):
    """Load all training characters. Their feature vectors are kept in a cache file. A file is measured again
    only when it changed, so learning one plate does not measure everything again."""
    files = [folder / name for name in FILES if (folder / name).exists()]
    if not files:
        raise FileNotFoundError(f"No training characters in {folder}. Run tools/build_characters.py first.")
    cache, program = folder / "feature_cache.npz", Path(features.__file__).read_bytes() + Path(__file__).read_bytes()
    try:
        with np.load(cache) as data:
            saved = dict(data)
    except (OSError, ValueError, BadZipFile):
        saved = {}  # no cache yet, or a damaged one
    kept, changed = {}, False
    for path in files:
        name = path.stem
        key = hashlib.sha1(program + path.read_bytes()).hexdigest()
        if str(saved.get(f"{name}_key")) != key:
            changed = True
            vectors, labels, weights = measure(path)
            saved |= {f"{name}_key": np.array(key), f"{name}_vectors": np.asarray(vectors, np.float32),
                      f"{name}_labels": np.array(labels), f"{name}_weights": np.array(weights)}
        kept |= {f"{name}_{part}": saved[f"{name}_{part}"] for part in ("key", "vectors", "labels", "weights")}
    if changed:
        try:
            np.savez_compressed(cache, **kept)
        except OSError:
            pass  # a read-only folder only costs a slower start
    whole = [np.concatenate([kept[f"{path.stem}_{part}"] for path in files]) for part in ("vectors", "labels", "weights")]
    return Recognizer(*whole, groups)


def measure(path):
    """Feature vectors, classes and weights of all pictures in one training file."""
    with np.load(path) as data:
        glyphs, names = unpack_glyphs(data), [str(c) for c in data["labels"]]
    if path.name == FILES[0]:
        return np.array([features.feature_vector(g) for g in glyphs]), names, [1.0] * len(names)
    return photo_vectors(glyphs, names)
