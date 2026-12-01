"""Score all assignments and separate visual grounding from remapping."""

import json
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent


def rows(name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


cases = {tuple(r["id"]): r for r in rows("inputs.jsonl")}
pred = {
    tuple(r["id"]): r["raw"]["answers"]["button"]["choice"] for r in rows("raw.jsonl")
}
assert pred.keys() == cases.keys()
total = defaultdict(lambda: [0, 0])


def count(group, value):
    total[group][0] += int(value)
    total[group][1] += 1


for key, case in cases.items():
    arm, *idx = key
    correct = pred[key] == case["gold"]
    count(arm, correct)
    if arm in ("image", "oracle_hue"):
        gi, ci, mapping, order = idx
        if mapping == 0:
            alt = (arm, gi, ci, 1, order)
            count(arm + "_both_maps", correct and pred[alt] == cases[alt]["gold"])
        if ci == 0:
            alt = (arm, gi, 1, mapping, order)
            count(arm + "_both_colors", correct and pred[alt] == cases[alt]["gold"])
        if arm == "image":
            hue = pred["hue", gi, ci]
            button = ("X+2mm", "X-2mm")[int(hue == "blue") ^ mapping]
            count("hue_then_dictionary", button == case["gold"])
    if arm == "four":
        pi, cue, order = idx
        if cue == 0:
            count(
                "four_all_cues",
                all(
                    pred[arm, pi, j, order] == cases[arm, pi, j, order]["gold"]
                    for j in range(4)
                ),
            )
(root / "summary.json").write_text(json.dumps(dict(total), indent=2) + "\n")
