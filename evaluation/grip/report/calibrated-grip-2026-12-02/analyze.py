"""Select thresholds exclusively on development layouts and count paired errors."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

root = Path(__file__).parent


def read(folder):
    rows = [
        json.loads(s) for s in (folder / "predictions.jsonl").read_text().splitlines()
    ]
    assert all(r["status"] == "ok" for r in rows)
    return rows


def counts(rows, t):
    decisions = [
        r["prediction"] == "close"
        if t is None
        else round(r["probabilities"]["close"], 6) >= t
        for r in rows
    ]
    return tuple(
        sum(
            flag and r["label"] == label
            for flag, r in zip(decisions, rows, strict=True)
        )
        for label in (1, 0)
    )


def fit(rows, strict=False):
    options = {round(r["probabilities"]["close"], 6) for r in rows} | {1.0}
    ranks = []
    for t in options:
        tp, fp = counts(rows, t)
        if not strict or not fp:
            ranks.append((tp - fp, -fp, t))
    return max(ranks)[-1]


dev = read(root / "dev")
main, strict = fit(dev), fit(dev, True)
print("thresholds", main, strict)
groups = sorted({r["group_id"] for r in dev})
for n in (1, 3, 5, 10):
    print(
        "dev subset",
        n,
        Counter(
            fit([r for r in dev if r["group_id"] in ids])
            for ids in combinations(groups, n)
        ),
    )
for folder in (
    root / "dev",
    root.parent / "grip-only-views-2026-12-02" / "both",
    root / "fresh",
):
    if folder.exists():
        rows = read(folder)
        print(
            folder.name, len(rows), [(t, counts(rows, t)) for t in (None, main, strict)]
        )
