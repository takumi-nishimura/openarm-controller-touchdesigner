"""Fit single-frame and consecutive-frame triggers to development trajectory success."""

import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(__file__).parent
if "--sweep" in sys.argv:
    root = root / "sweep"


def load(split):
    rows = json.loads((root / f"{split}.json").read_text())
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    assert len(groups) == (10 if split == "dev" else 24)
    return groups


def choose(path, t, n):
    scores = [round(r["answer"]["probabilities"]["close"], 6) for r in path]
    return next(
        (i for i in range(n - 1, len(scores)) if min(scores[i + 1 - n : i + 1]) >= t),
        None,
    )


def metrics(groups, t, n):
    picked = {k: choose(v, t, n) for k, v in groups.items()}
    held = sum(
        idx is not None and groups[k][idx]["label"] == 1 for k, idx in picked.items()
    )
    wait = sum(idx is None for idx in picked.values())
    swapped = sum(
        idx is not None and seq[idx]["label"] == 1
        for k, idx in picked.items()
        for other, seq in groups.items()
        if other != k
    ) / (len(groups) - 1)
    return {
        "held": held,
        "wait": wait,
        "other_failure": len(groups) - held - wait,
        "reassigned_held": swapped,
    }


dev = load("dev")
test = load("test")
for n in (1, 2):
    best = None
    for t in [i / 100 for i in range(101)]:
        res = metrics(dev, t, n)
        rank = (res["held"], -res["other_failure"], t)
        if best is None or rank > best:
            best = rank
    assert best
    t = best[-1]
    print(n, t, metrics(dev, t, n), metrics(test, t, n))
