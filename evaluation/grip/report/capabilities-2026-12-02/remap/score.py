"""Score each matched intervention and order condition."""

import json
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
read = lambda name: [
    json.loads(line) for line in (root / name).read_text().splitlines()
]
responses = {
    tuple(r["id"]): r["raw"]["answers"]["button"]["choice"] for r in read("raw.jsonl")
}
cases = {tuple(r["id"]): r for r in read("inputs.jsonl")}
assert cases.keys() == responses.keys()
counts = defaultdict(lambda: [0, 0])


def count(group, value):
    counts[group][0] += int(value)
    counts[group][1] += 1


for key, case in cases.items():
    vi, bi, cue, order, mapping, demo_order = key
    if mapping < 0:
        continue
    chosen = responses[key]
    ok = chosen == case["gold"]
    count("demonstrated", ok)
    count(
        "no_demo_on_same_targets", responses[vi, bi, cue, order, -1, -1] == case["gold"]
    )
    count("copy_last", case["demos"][-1][1] == case["gold"])
    count(
        "lookup",
        dict(case["demos"])[case["demos"][cue ^ demo_order][0]] == case["gold"],
    )
    count(f"action_set_{bi}", ok)
    count(f"query_in_demo_position_{cue ^ demo_order}", ok)
    if mapping == 0:
        reverse = (vi, bi, cue, order, 1, demo_order)
        count("both_opposite_maps", ok and responses[reverse] == cases[reverse]["gold"])
    if order == 0:
        count(
            "candidate_order_agreement",
            chosen == responses[vi, bi, cue, 1, mapping, demo_order],
        )
    if demo_order == 0:
        count(
            "demo_order_agreement", chosen == responses[vi, bi, cue, order, mapping, 1]
        )
(root / "summary.json").write_text(json.dumps(dict(counts), indent=2) + "\n")
