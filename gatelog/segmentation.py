"""Module c - Image segmentation (Chapter 7).

Input : the enhanced grayscale image and the colour module's masks.
Output: the plate's position and one binary picture per character.

The work is done in two stages, because the two problems need different thresholds:
  1. Find the plate.  The light varies over the whole scene, so a LOCAL threshold T(x, y) is used.
     Region growing turns the object pixels into regions, and a plate is a straight row of regions
     that look like characters.
  2. Separate the characters.  The plate is turned level and its characters upright. Inside the plate
     the light is even and the histogram has two peaks (characters and plate), so one basic GLOBAL
     threshold T is enough. The row is then cut at every column where it gets emptier. That is often
     more cuts than there are characters, so every part between two cuts that has the size of a
     character is handed on. The recognition module keeps the cuts that read best.
"""
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .colour import background_is_plate
from .imaging import histogram, local_mean

CHARACTER_HEIGHT = 48      # characters in the straightened plate picture are this tall
LOCAL_WINDOW = 45          # neighbourhood of the local threshold, in pixels
LOCAL_OFFSET = 10          # a pixel must differ from its neighbourhood mean by at least this much
LOCAL_SPREAD = 1.0         # and by this share of the neighbourhood's standard deviation
MIN_GAP = 0.30             # brightness gap a plate needs, see colour.background_is_plate
SCALES = (1.0, 0.5, 0.25)  # smaller copies of the image find larger characters
MAX_ROWS = 8               # candidate rows handed to the recognition module
SIDE = 3.6                 # extra space kept at both ends of a straightened row, in character heights
ABOVE = 0.45               # and above and below it
DIP = 0.07                 # a column can be a cut when it is this much emptier than the columns beside it
LEAN = 12                  # a leaning character may reach this many pixels over a cut
WIDEST = 1.6               # no character is wider than this, in character heights


# ---------- Thresholding ----------

def global_threshold(gray, start=None, tolerance=0.5):
    """Basic global thresholding. Returns (T, list of every T tried).

    1. Start with T = the mean grey level.
    2. Split the pixels: G1 = pixels > T, G2 = pixels <= T.
    3. New T = (mean of G1 + mean of G2) / 2.
    4. Repeat from step 2 until T changes by less than the tolerance."""
    counts = histogram(gray).astype(np.float64)
    levels = np.arange(256)
    t = float((counts * levels).sum() / counts.sum()) if start is None else float(start)
    tried = [t]
    for _ in range(100):
        high = levels > t
        n1, n2 = counts[high].sum(), counts[~high].sum()
        if n1 == 0 or n2 == 0:
            break
        new = ((counts * levels)[high].sum() / n1 + (counts * levels)[~high].sum() / n2) / 2
        tried.append(float(new))
        if abs(new - t) < tolerance:
            t = float(new)
            break
        t = float(new)
    return t, tried


def otsu_threshold(gray):
    """Otsu's method: the T that gives the largest between-class variance."""
    p = histogram(gray) / gray.size
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return float(np.nanargmax(np.where(np.isfinite(variance), variance, 0)))


def local_threshold(gray, white_on_black, window=LOCAL_WINDOW, offset=LOCAL_OFFSET):
    """Local thresholding: T(x, y) = m(x, y) +/- max(offset, s(x, y)), where m and s are the mean and
    the standard deviation of the neighbourhood. s is large around bright characters on a black plate.
    T then moves away from m, so the blur between two characters does not join them."""
    mean = local_mean(gray, window)
    variance = local_mean(gray.astype(np.float64) ** 2, window) - mean ** 2
    offset = np.maximum(offset, LOCAL_SPREAD * np.sqrt(np.maximum(variance, 0)))
    return gray > mean + offset if white_on_black else gray < mean - offset


# ---------- Region growing ----------

@dataclass
class Regions:
    """Connected regions of a binary image. boxes holds x0, y0, x1, y1 (x1 and y1 exclusive)."""
    boxes: np.ndarray
    areas: np.ndarray
    runs: tuple            # row, start column, end column and region number of every run
    shape: tuple

    def mask(self, numbers):
        """Binary image that contains only the given regions."""
        row, start, end, owner = self.runs
        out = np.zeros(self.shape, bool)
        for i in np.nonzero(np.isin(owner, numbers))[0]:
            out[row[i], start[i]:end[i]] = True
        return out


def grow_regions(binary):
    """Region growing with 8-connectivity.

    A seed grows by adding neighbouring object pixels until no neighbour is left; then the next
    unused pixel becomes a new seed. To be fast, whole horizontal runs of object pixels are added
    at once instead of single pixels: two runs on neighbouring rows touch when they overlap or meet
    at a corner."""
    h, w = binary.shape
    padded = np.zeros((h, w + 2), np.int8)
    padded[:, 1:-1] = binary
    change = np.diff(padded, axis=1)
    row, start = np.nonzero(change == 1)
    _, end = np.nonzero(change == -1)
    n = len(row)
    if n == 0:
        return Regions(np.zeros((0, 4), int), np.zeros(0, int), (row, start, end, row), binary.shape)
    # runs touched on the row above and the row below, as index ranges
    step = w + 3
    start_key, end_key = row * step + start, row * step + end
    below = (np.searchsorted(end_key, (row + 1) * step + start, "left"),
             np.searchsorted(start_key, (row + 1) * step + end, "right"))
    above = (np.searchsorted(end_key, (row - 1) * step + start, "left"),
             np.searchsorted(start_key, (row - 1) * step + end, "right"))
    b0, b1, a0, a1 = (x.tolist() for x in (*below, *above))

    owner = [-1] * n
    region = 0
    for seed in range(n):
        if owner[seed] >= 0:
            continue
        owner[seed] = region
        waiting = [seed]
        while waiting:
            i = waiting.pop()
            for first, last in ((b0[i], b1[i]), (a0[i], a1[i])):
                for j in range(first, last):
                    if owner[j] < 0:
                        owner[j] = region
                        waiting.append(j)
        region += 1

    owner = np.array(owner)
    boxes = np.empty((region, 4), int)
    boxes[:, :2], boxes[:, 2:] = 10 ** 9, 0
    np.minimum.at(boxes[:, 0], owner, start)
    np.minimum.at(boxes[:, 1], owner, row)
    np.maximum.at(boxes[:, 2], owner, end)
    np.maximum.at(boxes[:, 3], owner, row + 1)
    areas = np.bincount(owner, weights=end - start, minlength=region).astype(int)
    return Regions(boxes, areas, (row, start, end, owner), binary.shape)


# ---------- Stage 1: find rows of characters ----------

@dataclass
class Row:
    """A straight row of character-like regions, in working-image coordinates."""
    boxes: np.ndarray
    white_on_black: bool
    score: float
    angle: float           # slope of the row in degrees
    height: float          # typical character height
    gap: float = 0.0       # brightness gap between characters and plate, from the colour module
    upper: "Row | None" = None  # the line above, on a two-line plate

    @property
    def box(self):
        return (self.boxes[:, 0].min(), self.boxes[:, 1].min(), self.boxes[:, 2].max(), self.boxes[:, 3].max())

    @property
    def centres(self):
        return (self.boxes[:, 0] + self.boxes[:, 2]) / 2, (self.boxes[:, 1] + self.boxes[:, 3]) / 2


def character_like(regions):
    """Keep regions with the size and proportions of a plate character."""
    b = regions.boxes
    if len(b) == 0:
        return np.zeros(0, int)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    fill = regions.areas / (w * h)
    ok = (h >= 11) & (h <= 0.75 * regions.shape[0]) & (w >= 2) & (w <= 1.25 * h) & (h <= 9 * w) & (fill >= 0.16)
    return np.nonzero(ok)[0]


def find_rows(regions, keep):
    """Group character-like regions into straight rows.

    Two neighbours of similar height define a line; every region of similar height whose centre is
    on that line joins the row, as long as no gap is wider than about two characters."""
    if len(keep) < 2:
        return []
    b = regions.boxes[keep].astype(np.float64)
    order = np.argsort(b[:, 0])
    keep, b = keep[order], b[order]
    h = b[:, 3] - b[:, 1]
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    rows, seen = [], set()
    for i in range(len(b)):
        gap = b[:, 0] - b[i, 2]
        dx = cx - cx[i]
        near = (dx > 0.15 * h[i]) & (gap < 1.6 * h[i]) & (gap > -0.25 * h[i])
        near &= np.abs(h - h[i]) < 0.28 * np.maximum(h, h[i])
        near &= np.abs(cy - cy[i]) < 0.45 * dx + 0.1 * h[i]
        for j in np.nonzero(near)[0][:6]:
            slope = (cy[j] - cy[i]) / (cx[j] - cx[i])
            if abs(slope) > 0.45:
                continue
            size = (h[i] + h[j]) / 2
            on_line = (np.abs(cy - cy[i] - slope * (cx - cx[i])) < 0.2 * size) & (np.abs(h - size) < 0.28 * size)
            members = [m for m in np.nonzero(on_line)[0]]
            at = members.index(i) if i in members else None
            if at is None:
                continue
            first = last = at
            while first > 0 and b[members[first], 0] - b[members[first - 1], 2] < 1.6 * size:
                first -= 1
            while last < len(members) - 1 and b[members[last + 1], 0] - b[members[last], 2] < 1.6 * size:
                last += 1
            chain = tuple(members[first:last + 1])
            if len(chain) >= 2 and chain not in seen:
                seen.add(chain)
                rows.append(chain)
    return [keep[list(chain)] for chain in rows]


def find_upper_line(regions, keep, chain):
    """On a two-line plate (motorcycles) the letters stand above the digits. Look for one to three
    character-like regions of the same height just above this row."""
    b = regions.boxes[chain]
    size = float(np.median(b[:, 3] - b[:, 1]))
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    slope = np.polyfit(cx, cy, 1)[0]
    k = regions.boxes[keep]
    kx, ky, kh = (k[:, 0] + k[:, 2]) / 2, (k[:, 1] + k[:, 3]) / 2, k[:, 3] - k[:, 1]
    rise = cy.mean() + slope * (kx - cx.mean()) - ky
    ok = (rise > 1.02 * size) & (rise < 1.9 * size) & (np.abs(kh - size) < 0.25 * size)
    ok &= (kx > b[:, 0].min() - 0.4 * size) & (kx < b[:, 2].max() + 0.4 * size)
    found = keep[ok][np.argsort(kx[ok])]
    if not 1 <= len(found) <= 3:
        return None
    f = regions.boxes[found]
    level = np.abs(rise[ok] - np.median(rise[ok])).max() < 0.25 * size
    close = len(found) == 1 or (f[1:, 0] - f[:-1, 2]).max() < 1.2 * size
    return found if level and close else None


def score_row(boxes, gap):
    """Longer, more regular rows with a clear brightness gap to the plate score higher."""
    h = boxes[:, 3] - boxes[:, 1]
    regular = 1 - min(1.0, 4 * h.std() / h.mean())
    return min(len(boxes), 8) + 2 * regular + 4 * gap


def locate_rows(gray, colour, min_gap=MIN_GAP, window=LOCAL_WINDOW):
    """Search both polarities at several scales. Returns candidate rows, best first.
    min_gap = 0 switches the plate colour check off."""
    found = []
    for scale in SCALES:
        if scale == 1.0:
            small, hsv, neutral = gray, colour.hsv, colour.neutral
        else:
            step = int(round(1 / scale))
            size = (gray.shape[1] // step, gray.shape[0] // step)
            if min(size) < 60:
                continue
            small = np.asarray(Image.fromarray(gray).resize(size, Image.Resampling.BOX))
            rows_, cols_ = size[1], size[0]
            hsv = colour.hsv[::step, ::step][:rows_, :cols_]
            neutral = colour.neutral[::step, ::step][:rows_, :cols_]
        for white_on_black in (True, False):
            binary = local_threshold(small, white_on_black, window) & neutral
            regions = grow_regions(binary)
            keep = character_like(regions)
            for chain in find_rows(regions, keep):
                boxes = regions.boxes[chain]
                x0, y0, x1, y1 = boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()
                gap = background_is_plate(hsv, binary, (x0, y0, x1, y1), white_on_black)
                if gap < min_gap:
                    continue
                row = make_row(boxes, scale, white_on_black, gap)
                upper = find_upper_line(regions, keep, chain)
                if upper is not None:
                    row.upper = make_row(regions.boxes[upper], scale, white_on_black, gap, row.angle)
                found.append(row)
    found.sort(key=lambda r: r.score, reverse=True)
    best = []
    for row in found:
        if all(overlap(row.box, other.box) < 0.4 or row.white_on_black != other.white_on_black for other in best):
            best.append(row)
        if len(best) == MAX_ROWS:
            break
    return best


def make_row(boxes, scale, white_on_black, gap, angle=None):
    if angle is None:
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        angle = float(np.degrees(np.arctan(np.polyfit(cx, cy, 1)[0])))
    return Row(np.round(boxes / scale).astype(int), white_on_black, score_row(boxes, gap), angle,
               float(np.median(boxes[:, 3] - boxes[:, 1]) / scale), gap)


def overlap(a, b):
    """Shared area divided by the smaller box's area."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


# ---------- Stage 2: straighten the plate and separate the characters ----------

@dataclass
class Piece:
    """The part of a row between two cuts. It may be a character, half of one, or two joined."""
    first: int                  # number of the cut on its left
    last: int                   # and on its right
    box: tuple                  # x0, y0, x1, y1 in the straightened picture
    glyph: np.ndarray           # its grey levels: 0 = plate, 0.5 = T, 1 = character


@dataclass
class PlateRow:
    """One straightened row and every way to cut it."""
    gray: np.ndarray            # straightened grayscale picture, characters about 48 px tall
    threshold: float            # the T that was used
    tried: list                 # every T the method tried
    binary: np.ndarray          # True = character pixel
    to_image: tuple             # affine map from this picture to the working image
    cuts: list                  # columns where the row can be cut
    depth: list                 # share of character pixels in each of those columns: 0 = a clean gap
    ink: list                   # character pixels between each two cuts, in squares of the character height
    beside: list                # (ink just left, ink just right) of every cut
    pieces: list                # every Piece with the size of a character
    boxes: list = field(default_factory=list)   # the characters that were chosen by the recognition module
    glyphs: list = field(default_factory=list)

    def corners(self, box):
        """Corners of a box of this picture in working-image coordinates."""
        a, b, c, d, e, f = self.to_image
        x0, y0, x1, y1 = box
        return [(a * x + b * y + c, d * x + e * y + f) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def row_around(boxes, to_image, row):
    """Boxes found in a straightened picture as a Row in working-image coordinates."""
    a, b, c, d, e, f = to_image
    boxes = np.array(boxes, np.float64)
    x, y = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    cx, cy = a * x + b * y + c, d * x + e * y + f
    w, h = (boxes[:, 2] - boxes[:, 0]) * a, (boxes[:, 3] - boxes[:, 1]) * np.hypot(a, d)
    found = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return Row(found, row.white_on_black, row.score, float(np.degrees(np.arctan2(d, a))), float(np.median(h)), row.gap)


def straighten(gray, row, angle, side=SIDE, above=ABOVE, slant=0.0):
    """Rotate and scale the row so it is level and its characters are CHARACTER_HEIGHT tall. The slant
    shifts every picture row sideways, which puts leaning characters upright.

    Extra space is kept at both ends, in case the first stage missed a character there."""
    scale = row.height / CHARACTER_HEIGHT
    theta = np.radians(angle)
    cos, sin = np.cos(theta), np.sin(theta)
    cx, cy = row.centres
    mx, my = cx.mean(), cy.mean()
    along = (row.boxes[:, [0, 2]] - mx) / cos
    left, right = along.min() - side * row.height, along.max() + side * row.height
    top = -(0.5 + above) * row.height
    width = int(round((right - left) / scale))
    height = int(round((1 + 2 * above) * CHARACTER_HEIGHT))
    a, d = scale * cos, scale * sin
    b, e = scale * (slant * cos - sin), scale * (slant * sin + cos)
    start = left + slant * top
    c = mx + start * cos - top * sin
    f = my + start * sin + top * cos
    picture = Image.fromarray(gray).transform((width, height), Image.Transform.AFFINE, (a, b, c, d, e, f),
                                              Image.Resampling.BICUBIC)
    core = (int(side * CHARACTER_HEIGHT), int(above * CHARACTER_HEIGHT),
            width - int(side * CHARACTER_HEIGHT), height - int(above * CHARACTER_HEIGHT))
    return np.asarray(picture), core, (a, b, c, d, e, f)


def best_angle(gray, row):
    """Level the row more precisely: the centres of only two or three characters give a rough slope.

    At the right angle the tops and bottoms of the characters line up, so the number of character
    pixels per picture row jumps sharply. Try angles around the first estimate and keep the sharpest."""
    best = (-1.0, row.angle)
    limit = 14 if len(row.boxes) < 4 else 4
    for angle in np.arange(row.angle - limit, row.angle + limit + 0.1, 2 if limit > 4 else 1):
        picture, core, _ = straighten(gray, row, angle, side=0.1)
        t, _ = global_threshold(picture[core[1]:core[3], core[0]:core[2]])
        ink = (picture > t if row.white_on_black else picture <= t)[:, core[0]:core[2]]
        sharpness = float((np.diff(ink.sum(axis=1).astype(float)) ** 2).sum()) / max(1, core[2] - core[0]) ** 2
        sharpness *= 1 - 0.01 * abs(angle - row.angle)  # prefer the first estimate when nearly equal
        best = max(best, (sharpness, float(angle)))
    return best[1]


def best_slant(ink):
    """How far the characters lean, in pixels sideways per pixel down (a plate seen from the side).

    Upright characters leave empty columns between them. When they lean, their corners reach into these
    gaps. So try 13 slants and keep the one with the emptiest gaps: every column that is less than 15 %
    full adds what is missing to 15 %."""
    rows, columns = ink.shape
    y, x = np.nonzero(ink)
    best = (-1.0, 0.0)
    for step in range(-6, 7):
        slant = step / 10
        moved = x - slant * (y - rows / 2) + rows
        left = np.floor(moved).astype(int)
        share = moved - left  # a pixel that lands between two columns counts for both
        size = columns + 2 * rows + 2
        totals = np.bincount(left, 1 - share, size) + np.bincount(left + 1, share, size)
        best = max(best, (float(np.maximum(0, 0.15 * rows - totals).sum()), slant))
    return best[1]


def level_row(gray, row, more_slant=0.0):
    """The row as a level picture with upright characters. more_slant is added to the slant that was found."""
    angle = best_angle(gray, row)
    picture, core, to_image = straighten(gray, row, angle)
    if picture.size == 0 or core[2] <= core[0]:
        return None
    area = picture[core[1]:core[3], core[0]:core[2]]
    t, _ = global_threshold(area)
    slant = best_slant(area > t if row.white_on_black else area <= t) + more_slant
    return straighten(gray, row, angle, slant=slant) if slant else (picture, core, to_image)


def split_wide(binary, box, brave=False):
    """Touching characters form one wide region: cut it at the emptiest column near the middle.
    W and M are wide on their own, so a moderately wide region is cut only where it almost parts.
    A brave cut also separates narrower regions and characters that touch over a longer stretch."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w <= (0.92 if brave else 1.15) * h:
        return [box]
    columns = binary[y0:y1, x0:x1].sum(axis=0)
    middle = slice(int(0.25 * w), int(0.75 * w) + 1)
    cut = middle.start + int(np.argmin(columns[middle]))
    if columns[cut] > (0.6 if brave else 0.45 if w > 1.45 * h else 0.2) * h:
        return [box]
    return split_wide(binary, (x0, y0, x0 + cut, y1), brave) + split_wide(binary, (x0 + cut, y0, x1, y1), brave)


def rough_cut(level, white_on_black):
    """A first cut of the straightened row with a slightly stricter T. It only shows where the characters
    are, because the first stage may have found just a few of them."""
    picture, core, _ = level
    area = picture[core[1]:core[3], core[0]:core[2]]
    t, _ = global_threshold(area)
    characters = area[area > t] if white_on_black else area[area <= t]
    if characters.size:
        t += 0.2 * (float(characters.mean()) - t)
    binary = picture > t if white_on_black else picture <= t
    regions = grow_regions(binary)
    height, width = binary.shape
    boxes = []
    for number, (x0, y0, x1, y1) in enumerate(regions.boxes):
        w, h = x1 - x0, y1 - y0
        if not 0.72 * CHARACTER_HEIGHT <= h <= 1.32 * CHARACTER_HEIGHT or abs((y0 + y1) / 2 - height / 2) > 0.32 * CHARACTER_HEIGHT:
            continue
        if x0 == 0 or x1 == width or not 0.08 * CHARACTER_HEIGHT <= w <= 3.2 * CHARACTER_HEIGHT or regions.areas[number] < 0.14 * w * h:
            continue
        boxes += split_wide(regions.mask([number]), (int(x0), int(y0), int(x1), int(y1)), brave=True)
    return nearest_group(sorted(boxes), (core[0] + core[2]) / 2)


def grey_levels(picture, core, white_on_black, method="Basic global", strict=0.0):
    """The row as numbers from 0 (plate) to 1 (character), with T at 0.5. Returns (levels, T, every T tried)
    or None when the row has almost no contrast. strict moves T towards the characters' own grey level (0 = not
    at all, 1 = all the way), which makes them thinner."""
    area = picture[core[1]:core[3], core[0]:core[2]]
    if method == "Otsu":
        t = otsu_threshold(area)
        tried = [t]
    else:
        t, tried = global_threshold(area)
    dark, bright = area[area <= t], area[area > t]
    if not dark.size or not bright.size or bright.mean() - dark.mean() < 4:
        return None
    if strict:
        t += strict * (float(bright.mean() if white_on_black else dark.mean()) - t)
    levels = 0.5 + (picture.astype(np.float32) - t) / (bright.mean() - dark.mean())
    return np.clip(levels if white_on_black else 1 - levels, 0, 1), t, tried


def keep_text_line(levels, core):
    """Cut the plate's frame off where it touches the characters. The line of characters ends at the emptiest
    picture row near the expected top and bottom. Only regions that go on far above or below that line are
    cut there, so the tail of a Q stays."""
    ink = (levels[:, core[0]:core[2]] > 0.5).mean(axis=1)
    ends = []
    for expected, nearby in ((core[1], range(core[1] - 8, core[1] + 4)), (core[3], range(core[3] - 4, core[3] + 8))):
        nearby = [y for y in nearby if 0 <= y < len(ink)]
        emptiest = min(ink[y] for y in nearby)
        ends.append(min((y for y in nearby if ink[y] <= emptiest + 0.01), key=lambda y: abs(y - expected)))
    numbers, regions = number_regions(levels)
    far = np.append((regions.boxes[:, 1] < core[1] - 13) | (regions.boxes[:, 3] > core[3] + 13), False)  # -1 = plate
    outside = far[numbers]
    outside[ends[0]:ends[1] + 1] = False
    return np.where(outside, 0, levels)


def cut_columns(levels, top, bottom):
    """Columns where the row can be cut: the emptiest part of every dip between two fuller parts. A wide
    empty stretch gives two cuts, one at each end. Returns (columns, share of character in each)."""
    left, right = 12, levels.shape[1] - 12
    fill = levels[top:bottom, left:right].mean(axis=0)
    fill = np.convolve(np.pad(fill, 1, "edge"), [0.25, 0.5, 0.25], "valid")
    cuts, start = [left], 0
    low = high = fill[0]
    falling = True

    def cut_dip(start, end):
        emptiest = start + np.nonzero(fill[start:end] <= fill[start:end].min() + 0.04)[0]
        first, last = int(emptiest[0]), int(emptiest[-1])
        cuts.extend([left + (first + last) // 2] if last - first < 8 else [left + first + 1, left + last - 1])

    for x, value in enumerate(fill):
        if falling:
            low = min(low, value)
            if value > low + DIP:
                cut_dip(start, x)
                falling, high = False, value
        else:
            if value > high:
                high, start = value, x
            if value < high - DIP:
                falling, low = True, value
    if falling:
        cut_dip(start, len(fill))
    cuts = sorted({*cuts, right})[:60]
    return cuts, [0.0 if x in (cuts[0], cuts[-1]) else float(fill[x - left]) for x in cuts]


def number_regions(levels):
    """Region growing on the whole row. Returns the region number of every pixel (-1 = plate) and the regions."""
    regions = grow_regions(levels > 0.5)
    numbers = np.full(levels.shape, -1)
    for y, a, b, region in zip(*(part.tolist() for part in regions.runs)):
        numbers[y, a:b] = region
    return numbers, regions


def region_shares(levels):
    """The region number of every pixel and, for every region, the share of its pixels to the left of each
    column."""
    numbers, regions = number_regions(levels)
    columns = np.zeros((len(regions.areas) + 1, levels.shape[1] + 1))  # the last line belongs to the plate, -1
    y, x = np.nonzero(numbers >= 0)
    np.add.at(columns, (numbers[y, x], x + 1), 1)
    return numbers, np.cumsum(columns, axis=1) / np.maximum(1, np.append(regions.areas, 1))[:, None]


def cut_out(levels, regions, left, right, top, bottom):
    """The character between two columns as (box, grey picture), or None when nothing there has the size of
    a character. regions comes from region_shares.

    A leaning character reaches a little over the cut. So a region that lies almost completely between the two
    columns is taken whole, one that only reaches in is left out, and only a region that joins two characters
    is really cut. Loose dots and pieces of the frame are left out too."""
    y0, y1 = max(0, top - 7), min(levels.shape[0], bottom + 7)
    x0, x1 = max(0, left - LEAN), min(levels.shape[1], right + LEAN)
    numbers, before = regions
    share = (before[:, right] - before[:, left])[numbers[y0:y1, x0:x1]]
    between = (np.arange(x0, x1) >= left) & (np.arange(x0, x1) < right)
    ink = (share > 0.85) | ((share > 0.15) & between)
    left, part = x0, np.where(ink | (numbers[y0:y1, x0:x1] < 0), levels[y0:y1, x0:x1], 0)
    if ink.sum() < 40:
        return None
    regions = grow_regions(ink)
    b, middle = regions.boxes, (top - y0 + 4, bottom - y0 - 4)
    keep = np.nonzero((b[:, 1] < middle[1]) & (b[:, 3] > middle[0]))[0]
    if not len(keep):
        return None
    largest = keep[np.argmax(regions.areas[keep])]
    keep = [i for i in keep if regions.areas[i] > 0.12 * regions.areas[largest] and b[i, 1] < b[largest, 3] and b[i, 3] > b[largest, 1] - 3]
    x0, row0, x1, row1 = b[keep, 0].min(), b[keep, 1].min(), b[keep, 2].max(), b[keep, 3].max()
    w, h = x1 - x0, row1 - row0
    if not 0.72 * CHARACTER_HEIGHT <= h <= 1.32 * CHARACTER_HEIGHT or not 3 <= w <= 1.25 * h:
        return None
    mask = regions.mask(keep)
    around = np.pad(mask, 2)  # the soft edge next to the character belongs to it too
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            around[2:-2, 2:-2] |= np.pad(mask, 2)[2 + dy:mask.shape[0] + 2 + dy, 2 + dx:mask.shape[1] + 2 + dx]
    mask, soft = mask[row0:row1, x0:x1], np.where(around[2:-2, 2:-2], part, 0)[row0:row1, x0:x1]
    glyph = np.where(mask, np.maximum(soft, 0.501), np.minimum(soft, 0.499)).astype(np.float32)
    return (int(left + x0), int(y0 + row0), int(left + x1), int(y0 + row1)), glyph


def possible_characters(levels, cuts, top, bottom):
    """Every part between two cuts that has the size of a character. A character is at most five strips wide."""
    pieces, regions = [], region_shares(levels)
    for first in range(len(cuts)):
        for last in range(first + 1, min(first + 6, len(cuts))):
            width = cuts[last] - cuts[first]
            if width > WIDEST * CHARACTER_HEIGHT:
                break
            found = cut_out(levels, regions, cuts[first], cuts[last], top, bottom) if width >= 4 else None
            if found:
                pieces.append(Piece(first, last, *found))
    return pieces


def find_more(gray, row):
    """The first stage may have found only some of the characters. The straightened row shows more of them,
    and more characters give a better angle."""
    level = level_row(gray, row)
    boxes = rough_cut(level, row.white_on_black) if level else []
    if len(boxes) >= 3 and (len(boxes) != len(row.boxes) or len(row.boxes) < 5):
        return row_around(boxes, level[2], row)
    return row


def cut_row(gray, row, method="Basic global", more_slant=0.0, strict=0.0):
    """Straighten a candidate row and cut it in every sensible way. Returns a PlateRow or None."""
    level = level_row(gray, row, more_slant)
    if level is None:
        return None
    picture, core, to_image = level
    found = grey_levels(picture, core, row.white_on_black, method, strict)
    if found is None:
        return None
    levels, t, tried = found
    levels = keep_text_line(levels, core)
    top, bottom = core[1], core[3]
    cuts, depth = cut_columns(levels, top, bottom)
    ink = [float((levels[top:bottom, a:b] > 0.5).sum()) / CHARACTER_HEIGHT ** 2 for a, b in zip(cuts, cuts[1:])]
    near = CHARACTER_HEIGHT // 2
    beside = [tuple(float((levels[top:bottom, max(0, a):b] > 0.5).sum()) / CHARACTER_HEIGHT ** 2 for a, b in ((x - near, x), (x, x + near)))
              for x in cuts]
    return PlateRow(picture, t, tried, levels > 0.5, to_image, cuts, depth, ink, beside, possible_characters(levels, cuts, top, bottom))


def nearest_group(boxes, centre):
    """Drop stray regions separated from the plate's characters by a wide gap."""
    groups, current = [], []
    for box in boxes:
        if current and box[0] - current[-1][2] > 1.7 * CHARACTER_HEIGHT:
            groups.append(current)
            current = []
        current.append(box)
    if current:
        groups.append(current)
    if not groups:
        return []
    return max(groups, key=lambda g: (len(g), -abs((g[0][0] + g[-1][2]) / 2 - centre)))
