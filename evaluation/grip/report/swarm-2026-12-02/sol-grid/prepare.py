"""Freeze the full crossed control comparisons and verify every source PNG."""

import hashlib
import json
import random
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
grid = HERE.parent / "grid"
oracle = json.loads((grid / "oracle.json").read_text())
images = {
    r["sample"]: r["sha256"] for r in json.loads((grid / "images.json").read_text())
}
prompts = {
    "relative": [
        "These two wrist-camera images show alternative gripper poses for the same object. For each pose, imagine closing the fingers at that pose and then raising the hand. In which image is the object more likely to lift off the support and stay held between the fingers?",
        {
            "first": "The pose in the first image.",
            "second": "The pose in the second image.",
        },
    ],
    "four": [
        "These two wrist-camera images show alternative gripper poses for the same object. For each pose, imagine closing the fingers at that pose and then raising the hand. In which image or images will the object lift off the support and stay held between the fingers?",
        {
            "first": "Only the first grasp succeeds.",
            "second": "Only the second grasp succeeds.",
            "both": "Both grasps succeed.",
            "neither": "Neither grasp succeeds.",
        },
    ],
}
for row in oracle:
    sid = row["sample"]
    assert (
        hashlib.sha256((grid / "original" / f"{sid}.png").read_bytes()).hexdigest()
        == images[sid]
    )
rows = []
for group in range(16):
    for a, b in combinations([r for r in oracle if r["group"] == group], 2):
        if a["z"] != b["z"] and a["x"] != b["x"]:
            continue
        mixed = a["z"] == b["z"]
        for mode in ("relative", "four") if mixed else ("four",):
            for r, s in [(a, b), (b, a)]:
                ids = [r["sample"], s["sample"]]
                rows.append(
                    {
                        "group": group,
                        "mode": mode,
                        "ids": ids,
                        "sha256": [images[i] for i in ids],
                    }
                )
assert len(rows) == 192
random.Random(2026120203).shuffle(rows)
(HERE / "requests.json").write_text(json.dumps(rows, indent=2) + "\n")
(HERE / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")
