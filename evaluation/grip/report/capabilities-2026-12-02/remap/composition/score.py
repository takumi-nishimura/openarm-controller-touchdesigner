"""Separate following the factor assignment from choosing an unused action."""

import json
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent


def records(name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


cases = {tuple(r["id"]): r for r in records("inputs.jsonl")}
pred = {
    tuple(r["id"]): r["raw"]["answers"]["button"]["choice"]
    for r in records("raw.jsonl")
}
assert cases.keys() == pred.keys()
counts = defaultdict(lambda: [0, 0])


def add(group, ok):
    counts[group][0] += int(ok)
    counts[group][1] += 1


for key, case in cases.items():
    arm, vi, d, a, cue, do, co, role = key
    if arm == "hidden":
        for gold in case["gold_per_role"]:
            add("hidden_same_query_scored_both_roles", pred[key] == gold)
        continue
    chosen = pred[key]
    ok = chosen == case["gold"]
    add(arm, ok)
    add(f"{arm}_role_{role}", ok)
    if arm == "partial":
        unused = case["gold_per_role"]
        add("partial_in_unused_set", chosen in unused)
        first_unused = next(x for x in case["options"] if x in unused)
        add("first_unused", first_unused == case["gold"])
    if role == 0:
        twin = (*key[:-1], 1)
        add(arm + "_both_roles", ok and pred[twin] == cases[twin]["gold"])
        if arm == "partial":
            assert (
                case["state"].split("\n", 1)[1]
                == cases[twin]["state"].split("\n", 1)[1]
            )
            assert case["options"] == cases[twin]["options"]
            assert len(set(case["gold_per_role"])) == 2
(root / "summary.json").write_text(json.dumps(dict(counts), indent=2) + "\n")
