"""Check one-to-one instance matches within each question and condition."""

import json
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def overlap(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return (
        x * y / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - x * y)
    )


def main():
    cases = {r["id"]: r for r in json.loads((HERE / "manifest.json").read_bytes())}
    totals = defaultdict(Counter)
    by_n = defaultdict(Counter)
    for line in (HERE / "raw.jsonl").read_text().splitlines():
        raw = json.loads(line)
        item = cases[raw["id"]]
        for hue, truth in item["boxes"].items():
            answers = raw["result"]["answers"]
            pred = [
                [r["box"][k] for k in ("left", "top", "right", "bottom")]
                for r in answers[hue]["boxes"]
            ]
            n = len(truth)
            exact = len(pred) == n and any(
                all(overlap(a, b) >= 0.5 for a, b in zip(perm, truth, strict=True))
                for perm in permutations(pred)
            )
            stats = {
                "n": 1,
                "locations": exact,
                "box_count": len(pred) == n,
                "choice": answers[hue + "_count"]["choice"]
                == ("zero", "one", "two", "three")[n],
            }
            for cell in [totals[str(item["clutter"])], by_n[str(n)]]:
                cell.update(stats)
    (HERE / "summary.json").write_text(
        json.dumps({"spheres": totals, "by_true_count": by_n}, indent=2)
    )


if __name__ == "__main__":
    main()
