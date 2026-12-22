"""What the Summary view and the Gate page say about one photo. Nothing here changes how a plate is read."""
import numpy as np
from PIL import Image

from .imaging import histogram

CHECK_BELOW = 0.60  # readings less sure than this should be checked by the guard


def sure(result):
    """The number fits the standard plate format and the program is certain enough."""
    return bool(result.plate and result.plate.reading.valid and result.confidence >= CHECK_BELOW)


def decision(result, book):
    """What to do with this car. A registered number that was read with doubt still goes to the guard."""
    if result.plate is None:
        return "No plate read: the guard checks the car"
    if not sure(result):
        return "Not sure: the guard checks the number"
    return "Registered: open the barrier" if book.lookup(result.text)[0] == "Registered" else "Visitor: log the car"


def photo_checks(result, seconds):
    """Measured against target for one photo: rows of (name, measured, target, met)."""
    yes = lambda value: "yes" if value else "no"
    valid = bool(result.plate and result.plate.reading.valid)
    before, after = result.enhancement.before, result.enhancement.after
    rows = [("Plate found", yes(result.plate), "yes", bool(result.plate)),
            ("Standard plate format", yes(valid), "yes", valid),
            ("Certainty", f"{result.confidence:.2f}", f"at least {CHECK_BELOW:.2f}", result.confidence >= CHECK_BELOW),
            ("Reading time", f"{result.seconds:.2f} s", f"at most {seconds:g} s", result.seconds <= seconds),
            ("Contrast", f"{before['contrast']:.1f} to {after['contrast']:.1f}", "higher", after["contrast"] > before["contrast"])]
    if any(name.startswith("Median") for name, _ in result.enhancement.steps):  # a noisy photo is smoothed, not sharpened
        rows.append(("Noise", f"{before['noise']:.1f} to {after['noise']:.1f}", "lower", after["noise"] < before["noise"]))
    else:
        rows.append(("Sharpness", f"{before['sharpness']:.1f} to {after['sharpness']:.1f}", "higher",
                     after["sharpness"] > before["sharpness"]))
    return rows


def module_times(result):
    """(module, seconds) in the order of the brief, then the total. An unsure photo is tried twice; the
    listed modules belong to the try that was kept."""
    parts = sorted(result.timings.items())
    other = result.seconds - sum(seconds for _, seconds in parts)
    return parts + [("The other try and the rest", other), ("Total", result.seconds)]


def entropy(gray):
    """-sum p(r) log2 p(r) over the grey levels: 0 for one flat grey, 8 when all 256 levels are used equally."""
    p = histogram(gray) / gray.size
    p = p[p > 0]
    return float(abs((p * np.log2(p)).sum()))


def threshold_updates(row):
    """Every update of the basic global threshold on this plate row: (T, mean above T, mean at or below T, new T).

    The method only keeps its T values, so the two means are worked out again from the same plate area."""
    from .segmentation import CHARACTER_HEIGHT, straighten
    side, above = straighten.__defaults__[:2]
    left, top = int(side * CHARACTER_HEIGHT), int(above * CHARACTER_HEIGHT)
    height, width = row.gray.shape
    area = row.gray[top:height - top, left:width - left]
    return [(t, float(area[area > t].mean()), float(area[area <= t].mean()), new) for t, new in zip(row.tried, row.tried[1:])]


def percentages(character):
    """What one character could be, the most likely first: [("0", 60), ("6", 39)]. Less than 1 % is left out."""
    rounded = [(name, round(100 * share)) for name, share in character.choices]
    return [(name, percent) for name, percent in rounded if percent >= 1 or name == character.text]


def shortlist(character, count=3):
    """The most likely percentages of one character. The class that was chosen is always one of them."""
    could_be = percentages(character)
    shown = could_be[:count]
    if character.text not in [name for name, _ in shown]:
        shown = shown[:-1] + [choice for choice in could_be if choice[0] == character.text]
    return shown


def cut_picture(result):
    """The black-and-white plate with the box of every character: (picture, boxes). When no plate was found,
    the row that came closest. (None, []) when nothing looked like a row of characters."""
    if result.plate:
        rows = result.plate.rows
    elif result.checked:
        rows = [max(result.checked, key=lambda one: one.points).row]
    else:
        return None, []
    width = max(row.binary.shape[1] for row in rows)
    boxes, top = [], 0
    for row in rows:
        if result.plate:
            boxes += [(x0, y0 + top, x1, y1 + top) for x0, y0, x1, y1 in row.boxes]
        top += len(row.binary)
    return np.vstack([np.pad(row.binary, ((0, 0), (0, width - row.binary.shape[1]))) for row in rows]), boxes


def plate_picture(result):
    """The plate cut out of the colour photo and levelled, one row under the other. None without a plate."""
    if result.plate is None:
        return None
    photo = Image.fromarray(result.rgb)
    rows = [np.asarray(photo.transform(row.gray.shape[::-1], Image.Transform.AFFINE, row.to_image, Image.Resampling.BICUBIC))
            for row in result.plate.rows]
    width = max(r.shape[1] for r in rows)
    return np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows])
