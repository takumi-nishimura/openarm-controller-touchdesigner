"""Translate visible colored pixels while keeping the registered background fixed."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "localize"


def read_image(row):
    path = BASE / "images" / (row["id"] + ".png")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha"]
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def build():
    rng = random.Random(8831)
    rows = [
        r for r in json.loads((BASE / "manifest.json").read_text()) if r["rot"] == 0
    ]
    by_group = {(r["group"], r["hue"]): r for r in rows}
    records = []
    (ROOT / "images").mkdir(exist_ok=True)
    for group in range(16):
        orange, blue, absent = [
            by_group[group, hue] for hue in ("orange", "blue", "absent")
        ]
        orange_rgb, blue_rgb, background = map(read_image, (orange, blue, absent))
        h, w, _ = background.shape
        xyxy = np.rint(np.array(orange["box"]) * [w, h, w, h]).astype(int)
        x1, y1, x2, y2 = xyxy
        mask = np.any(orange_rgb[y1:y2, x1:x2] != blue_rgb[y1:y2, x1:x2], axis=2)
        ys, xs = np.nonzero(mask)
        xs, ys = xs + x1, ys + y1
        source_box = [
            int(xs.min()),
            int(ys.min()),
            int(xs.max() + 1),
            int(ys.max() + 1),
        ]
        bound = min(120, source_box[0], w - source_box[2])
        shift = rng.randint(80, bound)
        for hue, image, dx in [
            ("orange", orange_rgb, -shift),
            ("orange", orange_rgb, shift),
            ("blue", blue_rgb, -shift),
            ("blue", blue_rgb, shift),
            ("absent", background, 0),
        ]:
            mixed = background.copy()
            if dx:
                mixed[ys, xs + dx] = image[ys, xs]
            ident = f"g{group:02}-{hue}-{dx:+d}"
            path = ROOT / "images" / (ident + ".png")
            Image.fromarray(mixed).save(path)
            rect = [v + (dx if k % 2 == 0 else 0) for k, v in enumerate(source_box)]
            records.append(
                {
                    "id": ident,
                    "hue": hue,
                    "group": group,
                    "dx": dx,
                    "source_box": source_box if dx else None,
                    "box": rect if dx else None,
                    "changed_pixels_mask_size": len(xs) if dx else 0,
                    "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    (ROOT / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    build()
