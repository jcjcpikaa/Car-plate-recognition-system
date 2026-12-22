"""Draw simulated gate scenes with known plate numbers (dataset_simulated/).

Run: python tools/make_test_scenes.py [number of scenes per condition]

These pictures are only for trying the program before the client's photos arrive. They are drawings,
so results on them say nothing about the client's gate: the report needs the client's own photos.
The plate numbers are random.
"""
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see gatelog/__init__.py

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dataset_simulated"
FONT_FOLDER = Path(r"C:\Windows\Fonts")
# not the fonts used by build_characters.py
PLATE_FONTS = ["seguisb.ttf", "ariblk.ttf", "malgunbd.ttf", "msyhbd.ttc", "YuGothB.ttc"]
SIZE = (1280, 860)
CONDITIONS = ["day", "far", "angle", "night", "glare", "blur", "rain", "taxi", "motorcycle", "no plate"]
EASY = ("day", "taxi", "motorcycle", "no plate")


def random_plate(rng, condition):
    letters = "ABCDEFGHJKLMNPQRSTUVWXY"
    pick = lambda n: "".join(rng.choice(list(letters), n))
    digits = str(rng.integers(1, 10 ** int(rng.choice([2, 3, 4, 4, 4]))))
    if condition == "taxi":
        return f"H{pick(1)}{digits}"
    prefix = pick(int(rng.choice([1, 2, 3, 3, 3])))
    return prefix + digits + (pick(1) if rng.random() < 0.12 else "")


def split_plate(text):
    i = next(k for k, c in enumerate(text) if c.isdigit())
    j = next((k for k in range(i, len(text)) if text[k].isalpha()), len(text))
    return [part for part in (text[:i], text[i:j], text[j:]) if part]


def draw_plate(text, rng, condition):
    """A flat plate picture, characters about 120 px tall."""
    size = 170
    font = ImageFont.truetype(str(FONT_FOLDER / str(rng.choice(PLATE_FONTS))), size)
    white_plate = condition == "taxi"
    back, ink = ((232, 230, 222), (22, 22, 26)) if white_plate else ((20, 21, 25), (238, 238, 234))
    parts = split_plate(text)
    lines = [parts[0], "".join(parts[1:])] if condition == "motorcycle" else [" ".join(parts)]
    squeeze = rng.uniform(0.72, 0.95)
    pictures = []
    for line in lines:
        x0, y0, x1, y1 = font.getbbox(line)
        tile = Image.new("RGB", (x1 - x0 + 4 * len(line), y1 - y0), back)
        pen, x = ImageDraw.Draw(tile), 0
        for char in line:
            pen.text((x - x0, -y0), char, font=font, fill=ink)
            x += font.getlength(char) + 4
        pictures.append(tile.resize((max(1, int(tile.width * squeeze)), tile.height), Image.Resampling.LANCZOS))
    gap, margin = 34, 38
    w = max(p.width for p in pictures) + 2 * margin + 20
    h = sum(p.height for p in pictures) + gap * (len(pictures) - 1) + 2 * margin
    plate = Image.new("RGB", (w, h), back)
    pen = ImageDraw.Draw(plate)
    if rng.random() < 0.5:
        pen.rounded_rectangle((5, 5, w - 6, h - 6), 14, outline=(190, 190, 190), width=5)
    y = margin
    for p in pictures:
        plate.paste(p, ((w - p.width) // 2, y))
        y += p.height + gap
    return plate


def car(rng):
    """Background, car body, lights, grille and badge text."""
    w, h = SIZE
    road = int(rng.integers(85, 130))
    scene = Image.new("RGB", SIZE, (road + 60, road + 66, road + 72))
    d = ImageDraw.Draw(scene)
    d.rectangle((0, int(h * 0.5), w, h), fill=(road, road, road + 4))
    for _ in range(7):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h * 0.4))
        d.rectangle((x, y, x + int(rng.integers(40, 200)), y + int(rng.integers(40, 180))),
                    fill=tuple(int(v) for v in rng.integers(60, 220, 3)))
    body = [(196, 198, 202), (30, 32, 38), (160, 26, 30), (30, 60, 130), (235, 235, 235), (110, 112, 116)][int(rng.integers(6))]
    cx, cy, bw, bh = w // 2 + int(rng.integers(-120, 120)), int(h * 0.56), int(rng.integers(760, 980)), int(rng.integers(430, 520))
    d.rounded_rectangle((cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2), 70, fill=body)
    d.polygon([(cx - bw * 0.36, cy - bh * 0.42), (cx + bw * 0.36, cy - bh * 0.42), (cx + bw * 0.42, cy - bh * 0.08),
               (cx - bw * 0.42, cy - bh * 0.08)], fill=(40, 46, 54))
    for side in (-1, 1):
        x = cx + side * bw * 0.4
        d.rounded_rectangle((x - 48, cy + 8, x + 48, cy + 74), 16, fill=(176, 24, 24) if rng.random() < 0.6 else (225, 228, 230))
    shade = tuple(max(0, v - 45) for v in body)
    for k in range(6):
        y = cy + bh * 0.02 + k * 11
        d.line((cx - 170, y, cx + 170, y), fill=shade, width=4)
    d.rounded_rectangle((cx - bw // 2 + 14, cy + bh * 0.27, cx + bw // 2 - 14, cy + bh * 0.48), 30, fill=shade)
    badge = ImageFont.truetype(str(FONT_FOLDER / "arialbd.ttf"), 26)
    d.text((cx + bw * 0.2, cy + bh * 0.02), str(rng.choice(["1.5 G", "TURBO", "VVT-I", "HYBRID"])), font=badge,
           fill=tuple(min(255, v + 50) for v in body))
    return scene, (cx, cy + int(bh * 0.2))


def perspective(source, target):
    """Coefficients that map the target corners back to the source corners."""
    rows, values = [], []
    for (x, y), (u, v) in zip(target, source):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        values += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(values, float))


def paste_plate(scene, plate, centre, width, yaw, roll):
    """Put the plate on the car, seen from the side (yaw) and tilted (roll), angles in degrees."""
    height = width * plate.height / plate.width
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    corners = []
    for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        depth = 1 + 0.28 * s * x
        px, py = x * width / 2 * c / depth, y * height / 2 / depth
        t = np.radians(roll)
        corners.append((centre[0] + px * np.cos(t) - py * np.sin(t), centre[1] + px * np.sin(t) + py * np.cos(t)))
    source = [(0, 0), (plate.width, 0), (plate.width, plate.height), (0, plate.height)]
    coefficients = perspective(source, corners)
    shrink = Image.new("L", plate.size, 255)
    blur = plate.filter(ImageFilter.GaussianBlur(0.4 * plate.width / width))
    warped = blur.transform(scene.size, Image.Transform.PERSPECTIVE, coefficients, Image.Resampling.BICUBIC)
    mask = shrink.transform(scene.size, Image.Transform.PERSPECTIVE, coefficients, Image.Resampling.BICUBIC)
    scene.paste(warped, (0, 0), mask)
    return corners


def weather(scene, condition, centre, rng):
    if condition == "blur":
        scene = scene.filter(ImageFilter.GaussianBlur(rng.uniform(1.6, 2.6)))
    x = np.asarray(scene, np.float64)
    yy, xx = np.mgrid[0:SIZE[1], 0:SIZE[0]]
    x = x * (0.86 + 0.28 * (xx / SIZE[0] if rng.random() < 0.5 else 1 - xx / SIZE[0]))[..., None]
    noise = rng.uniform(2, 4)
    if condition == "night":
        x, noise = x * rng.uniform(0.2, 0.34), rng.uniform(4, 8)
    if condition == "glare":
        gx, gy = centre[0] + rng.uniform(-120, 120), centre[1] - rng.uniform(10, 60)
        light = np.exp(-(((xx - gx) / 170) ** 2 + ((yy - gy) / 70) ** 2))
        x = x + (rng.uniform(110, 165) * light)[..., None]
    if condition == "rain":
        noise = 7
        drops = Image.new("L", SIZE, 0)
        pen = ImageDraw.Draw(drops)
        for _ in range(420):
            a, b, n = rng.integers(0, SIZE[0]), rng.integers(0, SIZE[1]), int(rng.integers(12, 34))
            pen.line((int(a), int(b), int(a) + n // 5, int(b) + n), fill=int(rng.integers(50, 130)), width=1)
        x = x * 0.75 + 30 + np.asarray(drops, np.float64)[..., None] * 0.8
    return Image.fromarray(np.clip(x + rng.normal(0, noise, x.shape), 0, 255).astype(np.uint8))


def make_scene(condition, rng):
    scene, centre = car(rng)
    text = ""
    if condition != "no plate":
        text = random_plate(rng, condition)
        width = rng.uniform(250, 360)
        yaw, roll = rng.uniform(-12, 12), rng.uniform(-3, 3)
        if condition == "far":
            width = rng.uniform(135, 180)
        if condition == "angle":
            yaw, roll = float(rng.choice([-1, 1])) * rng.uniform(28, 42), rng.uniform(-10, 10)
        if condition == "motorcycle":
            width = rng.uniform(130, 200)
        paste_plate(scene, draw_plate(text, rng, condition), centre, width, yaw, roll)
    return weather(scene, condition, centre, rng), text


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "plate", "condition", "difficulty", "use"])
        for condition in CONDITIONS:
            for number in range(1, count + 1):
                scene, text = make_scene(condition, rng)
                name = f"{condition.replace(' ', '_')}_{number:02d}.jpg"
                scene.save(out / name, quality=88)
                writer.writerow([name, text, condition, "easy" if condition in EASY else "hard", "test"])
    (out / "SIMULATED.txt").write_text("Drawn by tools/make_test_scenes.py. These are not photos of a real gate.\n", encoding="utf-8")
    print(f"{count * len(CONDITIONS)} scenes in {out}")


if __name__ == "__main__":
    main()
