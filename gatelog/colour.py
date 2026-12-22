"""Module b - Colour image processing (Chapter 6).

Input : the RGB image from the gate.
Output: masks that tell the segmentation module which pixels can belong to a plate.

Malaysian private plates are white characters on black; taxi plates are black characters on white.
Both are nearly colourless, so in HSV a plate pixel has low saturation S whatever the lighting,
while tail lights, grass and painted car bodies have high S. In RGB the same test would need three
limits that all move when the light changes.
"""
from dataclasses import dataclass

import numpy as np

SATURATION_LIMIT = 0.45  # above this a pixel is "coloured" and cannot be a character
SMALLEST_GAP = 0.05      # a smaller difference in V is only noise in a dark corner


@dataclass
class ColourResult:
    hsv: np.ndarray       # H in degrees, S and V in 0-1
    neutral: np.ndarray   # True where the pixel is white, grey or black
    overlay: np.ndarray   # the RGB image with coloured pixels dimmed, for the screen


def rgb_to_hsv(rgb):
    """RGB uint8 -> H in degrees [0, 360), S and V in [0, 1]. Grey pixels (C = 0) get H = 0."""
    x = rgb.astype(np.float32) / 255
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = x.max(axis=2)
    c = v - x.min(axis=2)
    safe_v, safe_c = np.where(v > 0, v, 1), np.where(c > 0, c, 1)
    h = np.where(v == r, ((g - b) / safe_c) % 6, np.where(v == g, (b - r) / safe_c + 2, (r - g) / safe_c + 4))
    return np.stack([np.where(c > 0, h * 60, 0), c / safe_v, v], axis=2)


def analyse(rgb):
    """Convert to HSV and mark the neutral pixels. Very dark pixels have an unreliable S
    (a tiny C divided by a tiny V), so they always count as neutral."""
    hsv = rgb_to_hsv(rgb)
    neutral = (hsv[..., 1] <= SATURATION_LIMIT) | (hsv[..., 2] < 0.22)
    overlay = np.where(neutral[..., None], rgb, rgb // 4)
    return ColourResult(hsv, neutral, overlay)


def unchecked(rgb):
    """Every pixel is accepted. Used for the second try on a photo, because orange street light gives even
    a white character a high S, and to test the program without this module."""
    hsv = rgb_to_hsv(rgb)
    return ColourResult(hsv, np.ones(hsv.shape[:2], bool), rgb)


def background_is_plate(hsv, characters, box, white_on_black):
    """Check a candidate row of characters: is the area around them plate-coloured?

    characters: mask of the character pixels, box: (x0, y0, x1, y1) around the row.
    Returns the brightness gap (V of the bright side - V of the dark side) / V of the bright side, or 0
    when the colours do not fit. Both sides are on the same plate, so the gap stays near 1 by day, by
    night and in the shadow of a bright lamp, while a badge painted on the car body gives a small one."""
    x0, y0, x1, y1 = box
    inside = characters[y0:y1, x0:x1]
    area = hsv[y0:y1, x0:x1]
    if inside.sum() < 20 or (~inside).sum() < 20:
        return 0.0
    character_v, plate_v = np.median(area[..., 2][inside]), np.median(area[..., 2][~inside])
    plate_s = np.median(area[..., 1][~inside])
    gap = character_v - plate_v if white_on_black else plate_v - character_v
    if gap < SMALLEST_GAP:
        return 0.0
    if not white_on_black and plate_s > SATURATION_LIMIT:
        return 0.0  # a white plate must really be white
    return float(gap / max(character_v, plate_v))
