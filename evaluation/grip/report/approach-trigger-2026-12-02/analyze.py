"""Score first-trigger decisions using only observations up to that stop."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).parent
if "--sweep" in sys.argv:
    root = root / "sweep"


def read(split):
    groups = defaultdict(list)
    for row in json.loads((root / f"{split}.json").read_text()):
        groups[row["group"]].append(row)
    return groups


def pixels(path):
    with Image.open(path) as im:
        return (
            np.asarray(
                im.convert("RGB").resize((48, 30), Image.Resampling.BOX), dtype=float
            ).ravel()
            / 255
        )


def pixel_weights():
    data = Path("out/grip-sol-main-wrist-0vuIBt/views")
    parts = json.loads((data / "evaluator/splits.json").read_text())
    rows = [
        r
        for r in map(
            json.loads, (data / "evaluator/labels.jsonl").read_text().splitlines()
        )
        if parts[r["group_id"]] == "dev"
    ]
    x = np.stack(
        [pixels(data / "observation/images" / (r["sample_id"] + ".png")) for r in rows]
    )
    center = x.mean(axis=0)
    x -= center
    k = x @ x.T
    w = np.linalg.solve(
        k + np.eye(len(x)) * k.trace() / len(x) * 0.1,
        [2 * r["label"] - 1 for r in rows],
    )
    return center, x.T @ w


def evaluate(groups, policy):
    result = Counter()
    for path in groups.values():
        first = next((r["step"] for r in path if r["label"] == 1), None)
        for row in path:
            if policy(row, path[0]):
                result[{0: "failed", 1: "held", None: "invalid"}[row["label"]]] += 1
                if row["label"] == 1:
                    result["earliest"] += row["step"] == first
                    result["delay_sum"] += row["step"] - first
                break
        else:
            result["wait"] += 1
    return dict(result)


def score(row):
    return round(row["answer"]["probabilities"]["close"], 6)


def rise(delta):
    return lambda row, initial: score(row) - score(initial) >= delta


def fixed(step):
    return lambda row, _: row["step"] == step


dev = read("dev")


def rank(policy):
    m = evaluate(dev, policy)
    return m.get("held", 0), -m.get("failed", 0) - m.get("invalid", 0)


delta = max([0.01, 0.03, 0.05, 0.08, 0.12], key=lambda d: rank(rise(d)))
step = max(range(7), key=lambda i: rank(fixed(i)))
print("selected", step, delta)
center, coef = pixel_weights()
all_results = {}
for split in ("dev", "test"):
    groups = read(split)
    for group, path in groups.items():
        for row in path:
            row["pixel"] = float(
                (pixels(root / split / group / f"{row['step']}-wrist.png") - center)
                @ coef
            )
    methods = {
        "native": lambda r, _: r["answer"]["choice"] == "close",
        "absolute": lambda r, _: score(r) >= 0.727383,
        "rise": rise(delta),
        "fixed": fixed(step),
        "end": fixed(6),
        "pixel": lambda r, _: r["pixel"] > 0,
        "oracle": lambda r, _: r["label"] == 1,
    }
    results = {k: evaluate(groups, v) for k, v in methods.items()}
    print(split, len(groups), results)
    all_results[split] = results
(root / "summary.json").write_text(
    json.dumps({"fixed_step": step, "rise": delta, "results": all_results}, indent=2)
)

# Reassign observed trigger times to all other layouts to preserve the timing distribution.
for name, policy in methods.items():
    if name == "oracle":
        continue
    chosen = {
        g: next((r["step"] for r in path if policy(r, path[0])), None)
        for g, path in groups.items()
    }
    held = sum(
        step is not None and path[step]["label"] == 1
        for g, path in groups.items()
        for other, step in chosen.items()
        if g != other
    )
    print("other-layout timings", name, round(held / (len(groups) - 1), 2))
