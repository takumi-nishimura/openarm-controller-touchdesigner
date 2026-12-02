"""Check all matched returns against independent forced-action executions."""

import json
from collections import Counter
from pathlib import Path

root = Path(__file__).parent


def read(name, count):
    rows = json.loads((root / name / "results.json").read_text())
    assert len(rows) == count
    return rows


names = ("stay", "forward", "back", "left", "right")
branches = {n: read(f"sequential-{n}", 12) for n in names}
successes = [
    {n for n in names if branches[n][i]["physical"]["held"]} for i in range(12)
]
print(
    "sequential upper bound",
    sum(map(bool, successes)),
    "uniform successes/60",
    sum(map(len, successes)),
)
for method in (
    "sequential",
    "sequential-jev",
    "sequential-jev-reverse",
    "sequential-jev-rotate",
):
    rows = read(method, 12)
    for i, row in enumerate(rows):
        assert (
            row["case"] == i
            and row["physical"] == branches[row["selected"]][i]["physical"]
        )
    print(
        method,
        sum(row["physical"]["held"] for row in rows),
        Counter(
            row["answer"]["answers"]["match"]["choice"]
            for row in rows
            if row.get("answer")
        ),
    )
rows = read("symmetric", 8)
for row in rows:
    held = [n for n in names if row["physical"][n]["held"]]
    print(
        row["offset_mm"],
        held,
        row["selected"],
        min(row["mae"], key=row["mae"].__getitem__),
    )

grid = read("grid", 35)
assert len({tuple(r["offset_mm"]) for r in grid}) == len(grid)
counts = Counter()
for row in grid:
    held = {n for n in names if row["physical"][n]["held"]}
    counts["oracle"] += bool(held)
    for n in names:
        counts[n] += n in held
    counts["montage"] += row["selected"] in held
    counts["pairs"] += row["pair"][0] in held
    counts["mae"] += min(row["mae"], key=row["mae"].__getitem__) in held
print("grid", counts)

# Weight each informative layout equally, regardless of its number of successful candidates.
rates = {"pairs": [], "mae": []}
for row in grid:
    held = [n for n in names if row["physical"][n]["held"]]
    missed = [n for n in names if n not in held]
    if not held or not missed:
        continue
    scores = {
        n: ans["answers"]["alignment"]["probabilities"]["aligned"]
        for n, ans in row["pair"][1].items()
    }
    for label, values in (
        ("pairs", scores),
        ("mae", {n: -v for n, v in row["mae"].items()}),
    ):
        agreements = [
            float(values[a] > values[b]) + 0.5 * (values[a] == values[b])
            for a in held
            for b in missed
        ]
        rates[label].append(sum(agreements) / len(agreements))
for label, values in rates.items():
    print(
        label,
        "mixed layouts",
        len(values),
        "mean within-layout concordance",
        sum(values) / len(values),
    )
