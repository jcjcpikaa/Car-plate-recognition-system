"""Make the starting set of training characters (data/characters.npz) from Windows fonts.

Run: python tools/build_characters.py

Words of three characters are drawn in several bold fonts, made small, blurred and noisy like a gate photo,
and cut with the program's own code. The middle character is kept. A few wrong cuts are kept too, so the
program learns what half a character looks like. The fonts themselves are not stored. Characters from the
client's own photos are added later with "Learn from training photos".
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gatelog.recognition import CLASSES, DATA, WRONG_CUT  # noqa: E402
from gatelog.segmentation import CHARACTER_HEIGHT, cut_out, grey_levels, region_shares  # noqa: E402
from gatelog.training import pack_glyphs  # noqa: E402

FONT_FOLDER = Path(r"C:\Windows\Fonts")
FONTS = [("arialbd.ttf", None), ("ARIALNB.TTF", None), ("bahnschrift.ttf", "Bold"),
         ("bahnschrift.ttf", "Bold SemiCondensed"), ("bahnschrift.ttf", "Bold Condensed"),
         ("bahnschrift.ttf", "SemiBold Condensed"), ("framd.ttf", None), ("FRAMDCN.TTF", None), ("FRADM.TTF", None),
         ("FRADMCN.TTF", None), ("tahomabd.ttf", None), ("verdanab.ttf", None), ("segoeuib.ttf", None),
         ("calibrib.ttf", None), ("trebucbd.ttf", None), ("GOTHICB.TTF", None), ("micross.ttf", None),
         ("LSANSD.TTF", None), ("AGENCYB.TTF", None), ("HATTEN.TTF", None), ("TCCB____.TTF", None), ("impact.ttf", None)]
VARIANTS = 5
WRONG_CUTS = 300


def load_font(name, variation, size=110):
    path = FONT_FOLDER / name
    if not path.exists():
        return None
    font = ImageFont.truetype(str(path), size)
    if variation:
        font.set_variation_by_name(variation)
    return font


def photograph(word, font, rng):
    """Draw a word and treat it like a photo. Returns its grey levels, the top and bottom of the characters
    and the left and right side of each one, or None when it cannot be separated from the background."""
    canvas, sides, x = Image.new("L", (420, 170), 0), [], 20
    draw, gap = ImageDraw.Draw(canvas), int(rng.integers(4, 22))
    for char in word:
        left, _, right, _ = font.getbbox(char, anchor="ls")
        draw.text((x - left, 140), char, font=font, fill=255, anchor="ls")
        sides.append((x, x + right - left))
        x += right - left + gap
    ink = np.nonzero(np.asarray(canvas).max(axis=1))[0]
    top, bottom = int(ink[0]), int(ink[-1]) + 1
    shear, strength = rng.normal(0, 0.05), rng.choice([0.6, 1.0, 1.4])
    canvas = canvas.transform(canvas.size, Image.Transform.AFFINE, (1, shear, -shear * 100, 0, 1, 0), Image.Resampling.BICUBIC)
    tall, squeeze = rng.uniform(10, 45), rng.uniform(0.72, 1.12)  # height of the characters on the photo
    scale = tall / (bottom - top)
    small = canvas.resize((max(8, round(420 * scale * squeeze)), max(8, round(170 * scale))), Image.Resampling.BOX)
    small = small.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.055 * tall * strength) + 0.01))
    back = CHARACTER_HEIGHT / tall
    large = np.asarray(small.resize((round(small.width * back), round(small.height * back)), Image.Resampling.BICUBIC), np.float32)
    low, high = rng.uniform(15, 80), rng.uniform(140, 245)
    gray = low + (high - low) * large / 255 + rng.normal(0, rng.uniform(1, 8) * strength, large.shape)
    scale *= back
    top, bottom = int(top * scale), round(bottom * scale)
    sides = [(a * scale * squeeze, b * scale * squeeze) for a, b in sides]
    found = grey_levels(np.clip(gray, 0, 255).astype(np.uint8), (int(sides[0][0]), top, int(sides[-1][1]), bottom), True)
    return found and (found[0], top, bottom, sides)


def wrong_cut(levels, top, bottom, sides, rng):
    """A piece that is half a character, or parts of two, or None."""
    left, right = np.sort(rng.uniform(sides[0][0], sides[-1][1], 2))
    middle = [(sides[0][1] + sides[1][0]) / 2, (sides[1][1] + sides[2][0]) / 2]
    true = [(sides[0][0], middle[0]), (middle[0], middle[1]), (middle[1], sides[2][1])]
    share = lambda a, b: (min(right, b) - max(left, a)) / (max(right, b) - min(left, a))
    if not 5 < right - left < 60 or max(share(a, b) for a, b in true) > 0.62:
        return None
    return cut_out(levels, region_shares(levels), int(left), int(right), top, bottom)


def build(fonts, variants, wrong, seed):
    rng = np.random.default_rng(seed)
    glyphs, labels, bad, used = [], [], [], []
    for name, variation in fonts:
        font = load_font(name, variation)
        if font is None:
            print("skipped, not on this PC:", name)
            continue
        used.append(name)
        for char in CLASSES:
            for _ in range(variants):
                picture = photograph(rng.choice(list(CLASSES)) + char + rng.choice(list(CLASSES)), font, rng)
                if not picture:
                    continue
                levels, top, bottom, sides = picture
                left = (sides[0][1] + sides[1][0]) / 2 + rng.normal(0, 1.2)
                right = (sides[1][1] + sides[2][0]) / 2 + rng.normal(0, 1.2)
                good = cut_out(levels, region_shares(levels), int(left), int(right) + 1, top, bottom)
                if good:
                    glyphs.append(good[1])
                    labels.append(char)
                half = wrong_cut(levels, top, bottom, sides, rng)
                if half:
                    bad.append(half[1])
    bad = [bad[i] for i in rng.permutation(len(bad))[:wrong]]
    return glyphs + bad, labels + [WRONG_CUT] * len(bad), used


def main():
    DATA.mkdir(exist_ok=True)
    glyphs, labels, used = build(FONTS, VARIANTS, WRONG_CUTS, seed=2013)
    pack_glyphs(glyphs, labels, DATA / "characters.npz")
    print(f"{len(glyphs)} pictures, {labels.count(WRONG_CUT)} of them wrong cuts, {len(CLASSES)} classes, {len(used)} font styles")
    print(f"saved {DATA / 'characters.npz'} ({(DATA / 'characters.npz').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
