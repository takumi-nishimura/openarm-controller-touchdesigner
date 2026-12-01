"""Score decided actions against the first and, when taken, repeated physics trial."""

import json
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parent


def load(name):
    rows = [json.loads(l) for l in (ROOT / name).read_text().splitlines()]
    assert len({r["i"] for r in rows}) == len(rows)
    return {r["i"]: r for r in rows}


first = load("capture.jsonl")
reports = load("decisions.jsonl")
after = load("retries.jsonl")
assert set(first) == set(reports) == set(range(20))
assert set(after) == {i for i in first if "retry" in reports[i]["actions"].values()}
summary: dict[str, Any] = {}
scenes = {}
for arm in ("rgb", "tactile", "threshold", "always_advance"):
    rows = []
    for i, raw in first.items():
        initial = raw["first"]["label"]
        assert initial in (0, 1)
        action = reports[i]["actions"][arm]
        chosen = after[i]["oracle"] if action == "retry" else raw["first"]
        final = chosen["label"]
        rows.append(
            {
                "i": i,
                "initial": initial,
                "action": action,
                "final": final,
                "reasons": chosen["reasons"],
            }
        )
    scenes[arm] = rows
    summary[arm] = {
        "n": len(rows),
        "first_held": sum(r["initial"] == 1 for r in rows),
        "final_held": sum(r["final"] == 1 for r in rows),
        "first_miss_recovered": sum(
            r["initial"] == 0 and r["final"] == 1 for r in rows
        ),
        "empty_advance": sum(
            r["initial"] == 0 and r["action"] == "transfer" for r in rows
        ),
        "unneeded_retry": sum(
            r["initial"] == 1 and r["action"] == "retry" for r in rows
        ),
        "first_held_without_confirmed_final_hold": sum(
            r["initial"] == 1 and r["final"] != 1 for r in rows
        ),
        "invalid_retry": sum(r["final"] is None for r in rows),
        "retries": sum(r["action"] == "retry" for r in rows),
    }
    if arm in {"rgb", "tactile"}:
        summary[arm]["median_ms"] = median(r[f"{arm}_ms"] for r in reports.values())
summary["extra_api_usd"] = 0
for filename, obj in (("scored.json", scenes), ("summary.json", summary)):
    (ROOT / filename).write_text(json.dumps(obj, indent=2) + "\n")
print(json.dumps(summary, indent=2))
