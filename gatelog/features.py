"""Module d - Feature extraction (Chapter 8).

Input : the grey picture of one character from the segmentation module (0 = plate, 1 = character).
Output: a list of numbers (the feature vector) that describes its shape.

Four groups of features are used. Each group can be switched off, so its effect on the recognition
accuracy can be measured (see evaluation.compare_features). Region and moments use the binary picture
(above 0.5), grid and orientation use the grey levels, because the soft edges of a small or blurred
character still show its shape:
  region       simple region descriptors: area, perimeter, compactness P^2/A, elongation,
               width/height and number of holes
  moments      normalized central moments of order 2 and 3: position and size do not matter
  grid         area in each of 4 x 4 subregions: where the ink is
  orientation  histogram of gradient directions in each of 4 x 4 subregions, as in the SIFT
               descriptor: which way the edges run in each part of the character

Hu moments are not used on purpose: they ignore rotation, so a 6 and a 9 would look the same.
"""
import numpy as np
from PIL import Image

from .imaging import convolve, gaussian_kernel, sobel

GROUPS = ("region", "moments", "grid", "orientation")
# How large the values of each group are when they enter the network: the edge directions say most about a
# character. The network then learns by itself how important every single feature is.
WEIGHTS = {"region": 0.2, "moments": 0.2, "grid": 0.6, "orientation": 1.0}

ROWS, COLUMNS = 32, 24  # every character is resized to this before the grid features
DIRECTIONS = 8


# ---------- region descriptors ----------

def perimeter(glyph):
    """Number of character pixels that touch the background (4-connectivity)."""
    p = np.pad(glyph, 1)
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return int((glyph & ~inner).sum())


def count_holes(glyph):
    """Background regions completely surrounded by the character: 0 in T, 1 in A, 2 in 8."""
    from .segmentation import grow_regions  # region growing on the background
    background = ~np.pad(glyph, 1)
    regions = grow_regions(background & ~_diagonal_leaks(background))
    h, w = background.shape
    b = regions.boxes
    inside = (b[:, 0] > 0) & (b[:, 1] > 0) & (b[:, 2] < w) & (b[:, 3] < h)
    return int((inside & (regions.areas >= 0.012 * glyph.size)).sum())


def _diagonal_leaks(background):
    """Background pixels that join two areas only at a corner; removing them keeps holes closed."""
    p = np.pad(background, 1)
    up, down, left, right = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    return background & ~up & ~down & ~left & ~right


def central_moments(glyph):
    """mu_pq = sum of (x - mean x)^p * (y - mean y)^q over the character pixels."""
    y, x = np.nonzero(glyph)
    dx, dy = x - x.mean(), y - y.mean()
    return {(p, q): float((dx ** p * dy ** q).sum()) for p in range(4) for q in range(4) if p + q <= 3}


def region_descriptors(glyph):
    area, edge = int(glyph.sum()), perimeter(glyph)
    h, w = glyph.shape
    mu = central_moments(glyph)
    # lengths of the major and minor axis come from the spread of the pixels
    a, b, c = mu[2, 0] / area, mu[1, 1] / area, mu[0, 2] / area
    root = np.sqrt(4 * b * b + (a - c) ** 2)
    elongation = np.sqrt((a + c + root) / max(a + c - root, 0.05))
    return {"area": area / (h * w), "perimeter": edge / (2 * (h + w)), "compactness": edge ** 2 / area,
            "elongation": float(min(elongation, 12)), "width/height": w / h, "holes": count_holes(glyph)}


def moment_descriptors(glyph):
    """eta_pq = mu_pq / mu_00^(1 + (p + q) / 2)."""
    mu = central_moments(glyph)
    order = [(2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
    return {f"eta{p}{q}": mu[p, q] / mu[0, 0] ** (1 + (p + q) / 2) for p, q in order}


# ---------- 4 x 4 subregions ----------

def resize_character(glyph):
    """The character as a ROWS x COLUMNS picture with values 0 to 1. A narrow character such as 1 is
    first centred on a wider background, otherwise stretching would make it look like another one."""
    h, w = glyph.shape
    missing = int(0.5 * h) - w
    if missing > 0:
        glyph = np.pad(glyph, ((0, 0), (missing // 2, missing - missing // 2)))
    picture = Image.fromarray(np.round(np.asarray(glyph, np.float32) * 255).astype(np.uint8))
    return np.asarray(picture.resize((COLUMNS, ROWS), Image.Resampling.BOX if glyph.shape[0] > ROWS
                                     else Image.Resampling.BILINEAR), np.float32) / 255


def grid_areas(small):
    return small.reshape(4, ROWS // 4, 4, COLUMNS // 4).mean(axis=(1, 3))


def orientation_histograms(small):
    """4 x 4 subregions x 8 directions. Each pixel votes for its gradient direction with a weight
    equal to its gradient magnitude; a direction between two bins is shared between them."""
    padded = np.pad(small, 4)
    magnitude, direction = sobel(convolve(padded, gaussian_kernel(3, 0.85)))
    magnitude, direction = magnitude[4:-4, 4:-4], direction[4:-4, 4:-4]
    position = direction / (360 / DIRECTIONS)
    low = np.floor(position).astype(int) % DIRECTIONS
    share = position - np.floor(position)
    histograms = np.zeros((4, 4, DIRECTIONS))
    r, c = np.mgrid[0:ROWS, 0:COLUMNS]
    r, c = r // (ROWS // 4), c // (COLUMNS // 4)
    np.add.at(histograms, (r, c, low), magnitude * (1 - share))
    np.add.at(histograms, (r, c, (low + 1) % DIRECTIONS), magnitude * share)
    return histograms / (np.linalg.norm(histograms) + 1e-6)


# ---------- the feature vector ----------

def describe(glyph):
    """All features of one character, by group. Used for the vector and for the screen."""
    small, binary = resize_character(glyph), glyph > 0.5
    return {"region": region_descriptors(binary), "moments": moment_descriptors(binary),
            "grid": grid_areas(small), "orientation": orientation_histograms(small), "picture": small}


def feature_names():
    region = ["area", "perimeter", "compactness", "elongation", "width/height", "holes"]
    moments = ["eta20", "eta11", "eta02", "eta30", "eta21", "eta12", "eta03"]
    grid = [f"area r{r + 1}c{c + 1}" for r in range(4) for c in range(4)]
    orientation = [f"r{r + 1}c{c + 1} {d * 45} deg" for r in range(4) for c in range(4) for d in range(DIRECTIONS)]
    return {"region": region, "moments": moments, "grid": grid, "orientation": orientation}


def group_slices():
    """Position of each group inside the feature vector."""
    slices, start = {}, 0
    for group, names in feature_names().items():
        slices[group] = slice(start, start + len(names))
        start += len(names)
    return slices


def feature_vector(glyph):
    d = describe(glyph)
    return np.concatenate([list(d["region"].values()), list(d["moments"].values()),
                           d["grid"].ravel(), d["orientation"].ravel()]).astype(np.float32)
