"""The visitor log that replaces the handwritten book, and the list of registered cars.

Both are CSV files in data/, so the guardhouse can open them in Excel.
"""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .evaluation import clean_plate
from .recognition import DATA, space_plate

LOG_COLUMNS = ["date", "time", "plate", "type", "holder", "confidence", "corrected by guard", "photo"]


class Logbook:
    def __init__(self, folder=DATA):
        self.log_path = Path(folder) / "visitor_log.csv"
        self.registered_path = Path(folder) / "registered.csv"
        self.registered, self.units = self._load_registered()

    def _load_registered(self):
        """({plate: holder}, {plate: unit}). Lists saved before units were added have no unit column."""
        holders, units = {}, {}
        if self.registered_path.exists():
            with open(self.registered_path, newline="", encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    plate, unit = clean_plate(row.get("plate") or ""), (row.get("unit") or "").strip()
                    if plate:
                        holders[plate] = (row.get("holder") or "").strip()
                    if plate and unit:
                        units[plate] = unit
        return holders, units

    def register(self, plate, holder, unit=""):
        plate = clean_plate(plate)
        units = {p: u for p, u in self.units.items() if p != plate}
        self._save_registered({**self.registered, plate: holder.strip()}, {**units, plate: unit.strip()} if unit.strip() else units)

    def unregister(self, plate):
        """The car is a visitor again. Its past visits stay in the log as they were."""
        plate = clean_plate(plate)
        self._save_registered({p: holder for p, holder in self.registered.items() if p != plate},
                              {p: unit for p, unit in self.units.items() if p != plate})

    def _save_registered(self, cars, units):
        with open(self.registered_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["plate", "holder", "unit"])
            writer.writerows([plate, holder, units.get(plate, "")] for plate, holder in sorted(cars.items()))
        self.registered, self.units = cars, units  # only once they are safely in the file

    def holder(self, plate):
        """'Aina, A-3-6': the holder and the unit, or the one that is known."""
        return ", ".join(part for part in (self.registered[plate], self.units.get(plate, "")) if part)

    def lookup(self, plate):
        """('Registered', holder and unit) or ('Visitor', '')."""
        key = clean_plate(plate)
        return ("Registered", self.holder(key)) if key in self.registered else ("Visitor", "")

    def add(self, plate, confidence, corrected, photo, now=None):
        now = now or datetime.now()
        kind, holder = self.lookup(plate)
        entry = [now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), space_plate(clean_plate(plate)), kind, holder,
                 f"{confidence:.2f}", "yes" if corrected else "no", photo]
        new = not self.log_path.exists()
        with open(self.log_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(LOG_COLUMNS)
            writer.writerow(entry)
        return entry

    def entries(self, limit=200):
        """Latest entries first; limit=None gives all of them."""
        if not self.log_path.exists():
            return []
        with open(self.log_path, newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))[1:]
        return rows[::-1][:limit]

    def delete_entry(self, entry):
        """Remove one visit, given as a row from entries()."""
        kept = self.entries(limit=None)
        if entry in kept:
            kept.remove(entry)
            with open(self.log_path, "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(LOG_COLUMNS)
                writer.writerows(kept[::-1])


def mask_plate(result, block=None):
    """A copy of the photo with the plate made unreadable, for the report.

    The plate area is replaced with large squares of its average colour. The whole plate is covered,
    with a margin, because the report must not show anybody's plate number."""
    picture = Image.fromarray(result.rgb)
    if result.plate is None:
        return picture
    area = Image.new("L", picture.size, 0)
    pen = ImageDraw.Draw(area)
    for corners in result.plate.outline():
        points = np.array(corners)
        centre = points.mean(axis=0)
        pen.polygon([tuple(p) for p in centre + (points - centre) * 1.12], fill=255)
    height = max(row.height for row in result.plate.source)
    block = block or max(6, int(height * 0.8))
    small = picture.resize((max(1, picture.width // block), max(1, picture.height // block)), Image.Resampling.BOX)
    picture.paste(small.resize(picture.size, Image.Resampling.NEAREST), (0, 0), area)
    return picture
