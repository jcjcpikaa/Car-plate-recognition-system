"""Files for the report's manual segmentation calculation: the patch and where it is on the plate.

The working itself (histogram, updates of T, binary matrix) has to be done by hand, so it is not written here."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def matrix_text(values, width=5):
    return "\n".join("".join(str(v).rjust(width) for v in row) for row in values)


def patch_text(photo, corner, levels, threshold=None):
    """threshold: the program's T on this patch, given only after the user asked to see it."""
    (x, y), n = corner, len(levels)
    text = [f"Photo: {photo}", f"Patch: {n} x {n} pixels, columns {x} to {x + n - 1}, rows {y} to {y + n - 1} of the enhanced picture",
            "", "Grey levels f(x, y)", matrix_text(levels.tolist()), "",
            "Work out the histogram, the threshold and the binary matrix by hand (no AI, no code)."]
    if threshold is not None:
        text += ["", "For the comparison afterwards: the program's answer on this patch", f"T = {threshold:.2f}",
                 matrix_text((levels > threshold).astype(int).tolist(), 3)]
    return "\n".join(text) + "\n"


def plate_with_patch(image, area, corner, n, margin=8, block=16):
    """The plate with the patch in a red square. Away from the patch the plate is hidden behind large
    squares, because the report must not show anybody's plate number."""
    x0, y0, x1, y1 = area
    plate = Image.fromarray(image[y0:y1, x0:x1])
    small = plate.resize((max(1, plate.width // block), max(1, plate.height // block)), Image.Resampling.BOX)
    hidden = small.resize(plate.size, Image.Resampling.NEAREST)
    x, y = corner[0] - x0, corner[1] - y0
    window = (max(0, x - margin), max(0, y - margin), min(plate.width, x + n + margin), min(plate.height, y + n + margin))
    hidden.paste(plate.crop(window), window[:2])
    zoom = max(1, min(4, 1600 // plate.width))
    picture = hidden.resize((plate.width * zoom, plate.height * zoom), Image.Resampling.NEAREST).convert("RGB")
    ImageDraw.Draw(picture).rectangle((x * zoom - 1, y * zoom - 1, (x + n) * zoom, (y + n) * zoom), outline=(194, 49, 42), width=2)
    return picture


def levels_picture(levels, cell=70):
    """The patch enlarged, with the grey level written in every pixel."""
    n = len(levels)
    picture = Image.fromarray(np.kron(levels, np.ones((cell, cell), np.uint8)))
    pen, font = ImageDraw.Draw(picture), ImageFont.load_default(cell // 3)
    for row in range(n):
        for column in range(n):
            value = int(levels[row, column])
            pen.text(((column + 0.5) * cell, (row + 0.5) * cell), str(value), fill=255 if value < 128 else 0, font=font, anchor="mm")
    return picture
