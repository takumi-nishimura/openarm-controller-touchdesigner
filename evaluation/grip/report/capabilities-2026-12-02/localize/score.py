"""Score colour-specific localization, absence and orientation equivariance."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    )


def main():
    manifest = {r["id"]: r for r in json.loads((ROOT / "manifest.json").read_bytes())}
    out = defaultdict(Counter)
    overlaps = []
    hits = defaultdict(list)
    for row in map(json.loads, (ROOT / "raw.jsonl").read_text().splitlines()):
        m = manifest[row["id"]]
        for hue in ("blue", "orange"):
            answers = row["result"]["answers"]
            box = answers[hue + "_box"]["box"]
            detect = box is not None
            present = answers[hue + "_present"]["noul"] >= 0.5
            truth = m["hue"] == hue
            relation = (
                "positive"
                if truth
                else "blank"
                if m["hue"] == "absent"
                else "other_color"
            )
            for key in [relation, relation + "_rotation" + str(m["rot"])]:
                out[key]["n"] += 1
                out[key]["reported_box"] += detect
                out[key]["reported_present"] += present
            if truth:
                overlap = (
                    iou([box[k] for k in ("left", "top", "right", "bottom")], m["box"])
                    if box
                    else 0
                )
                overlaps.append(overlap)
                hits[m["group"], hue].append(overlap >= 0.5)
                out[relation]["iou_pass"] += overlap >= 0.5
                out[relation + "_rotation" + str(m["rot"])]["iou_pass"] += (
                    overlap >= 0.5
                )
    assert len(overlaps) == 64 and len(hits) == 32
    summary = {
        "cells": out,
        "median_iou": median(overlaps),
        "correct_both_orientations": sum(all(v) for v in hits.values()),
        "total_pairs": len(hits),
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
