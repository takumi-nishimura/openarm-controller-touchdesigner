"""Recompute both-order outcomes, preserving all planned denominators."""

import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
truth = {
    r["sample"]: r for r in json.loads((HERE.parent / "grid/oracle.json").read_text())
}
plan = json.loads((HERE / "requests.json").read_text())
results = [json.loads(s) for s in (HERE / "responses.jsonl").read_text().splitlines()]
idx = {r["index"]: r for r in results}
assert len(idx) == len(results) and set(idx) <= set(range(len(plan)))
bypair = defaultdict(dict)
choices = defaultdict(Counter)
counts = defaultdict(Counter)
group_outcomes = defaultdict(Counter)
for i, trial in enumerate(plan):
    ids = trial["ids"]
    a, b = (truth[s] for s in ids)
    y = (a["oracle"]["label"], b["oracle"]["label"])
    gold = {(0, 0): "neither", (1, 1): "both", (1, 0): "first", (0, 1): "second"}[y]
    kind = "mixed" if sum(y) == 1 else gold
    mode = trial["mode"]
    choice = idx.get(i, {}).get("choice")
    choices[mode][choice or "missing"] += 1
    key = (mode, kind, tuple(sorted(ids)))
    bypair[key][tuple(ids)] = choice == gold
    for name in (
        f"{mode}/{kind}",
        f"{mode}/{kind}/z{a['z']}" if kind == "mixed" else f"{mode}/{kind}/x{a['x']}",
    ):
        counts[name]["raw_correct"] += choice == gold
        counts[name]["raw_total"] += 1
for (mode, kind, ids), orders in bypair.items():
    assert set(orders) == {ids, ids[::-1]}
    ok = all(orders.values())
    r = truth[ids[0]]
    group_outcomes[f"{mode}/{kind}"][r["group"]] += ok
    for name in (
        f"{mode}/{kind}",
        f"{mode}/{kind}/z{r['z']}" if kind == "mixed" else f"{mode}/{kind}/x{r['x']}",
    ):
        counts[name]["both_orders_correct"] += ok
        counts[name]["pairs"] += 1
totals = {
    k: sum(r["usage"].get(k, 0) for r in results)
    for k in ("input_tokens", "output_tokens", "total_tokens")
}
print(
    json.dumps(
        {
            "planned": len(plan),
            "sent": len(results),
            "valid": sum(r["choice"] is not None for r in results),
            "http": dict(Counter(r["status"] for r in results)),
            "models": dict(Counter(r["model"] for r in results)),
            "tiers": dict(Counter(r["service_tier"] for r in results)),
            "estimated_usd_known": sum(r["estimated_usd"] or 0 for r in results),
            "n_unknown_cost": sum(r["estimated_usd"] is None for r in results),
            "tokens": totals,
            "choices": choices,
            "counts": counts,
            "n_groups_by_correct_pairs": {
                k: dict(Counter(v.values())) for k, v in group_outcomes.items()
            },
        },
        indent=2,
    )
)
