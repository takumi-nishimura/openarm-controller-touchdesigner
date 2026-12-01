"""Compare localizer, unchanged source rectangle, and a fixed color detector."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def pixel_box(raw):
    if raw is None:
        return None
    return [
        raw[key] * scale
        for key, scale in zip(
            ("left", "top", "right", "bottom"), (480, 300, 480, 300), strict=True
        )
    ]


def color_box(rgb, hue):
    r, g, b = rgb.astype(int).transpose(2, 0, 1)
    mask = (
        (r > g + 30) & (r > b + 45) if hue == "orange" else (b > g + 30) & (b > r + 45)
    )
    y, x = np.nonzero(mask)
    if len(x) < 30:
        return None
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def center(box):
    return (np.array(box[:2]) + box[2:]) / 2


def iou(a, b):
    a, b = np.array(a), np.array(b)
    common = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(common / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - common))


def main():
    source = json.loads((ROOT / "manifest.json").read_text())
    rows = [json.loads(s) for s in (ROOT / "raw.jsonl").read_text().splitlines()]
    raw = {r["id"]: r["result"]["answers"] for r in rows}
    assert len(source) == len(rows) == len(raw) == 80 and set(raw) == {
        r["id"] for r in source
    }
    summary = {}
    details = []
    for method in ("jev", "static", "color"):
        pairs = defaultdict(list)
        errors = []
        ious = []
        false_alarms = missed = 0
        for item in source:
            with Image.open(ROOT / "images" / (item["id"] + ".png")) as image:
                rgb = np.array(image)
            for hue in ("orange", "blue"):
                truth = hue == item["hue"]
                if method == "jev":
                    box = pixel_box(raw[item["id"]][hue + "_box"]["box"])
                elif method == "static":
                    box = item["source_box"] if truth else None
                else:
                    box = color_box(rgb, hue)
                if not truth:
                    false_alarms += box is not None
                    continue
                missed += box is None
                if box is not None:
                    errors.append(
                        float(np.linalg.norm(center(box) - center(item["box"])))
                    )
                ious.append(iou(box, item["box"]) if box is not None else 0.0)
                pairs[item["group"], hue].append(
                    (item["dx"], None if box is None else center(box)[0])
                )
                details.append(
                    {"id": item["id"], "method": method, "box": box, "iou": ious[-1]}
                )
        gains = []
        for group in pairs.values():
            ((dx0, x0), (dx1, x1)) = sorted(group)
            gains.append(None if x0 is None or x1 is None else (x1 - x0) / (dx1 - dx0))
        summary[method] = {
            "positive_n": len(ious),
            "missed": missed,
            "iou_ge_05": sum(v >= 0.5 for v in ious),
            "median_iou": median(ious),
            "median_center_error_detected_px": median(errors) if errors else None,
            "negative_n": 96,
            "false_alarms": false_alarms,
            "paired_n": len(pairs),
            "paired_success": sum(v is not None and 0.75 <= v <= 1.25 for v in gains),
            "median_gain_detected_pairs": median(v for v in gains if v is not None)
            if any(v is not None for v in gains)
            else None,
        }
    (ROOT / "detail.json").write_text(json.dumps(details) + "\n")
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda value: value.item()) + "\n")


if __name__ == "__main__":
    main()
