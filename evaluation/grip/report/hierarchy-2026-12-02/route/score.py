"""Recount fixed-scene performance independently of model execution."""

import json
from pathlib import Path
from statistics import median
from typing import Any

HERE = Path(__file__).resolve().parent
ARMS = ["native", "direct", "family", "routed", "advice"]
rubric = json.loads((HERE / "rubric.json").read_text())["cases"]
results = {}
for arm in ARMS:
    rows = [
        json.loads(line) for line in (HERE / f"{arm}.jsonl").read_text().splitlines()
    ]
    results[arm] = {str(r["sequence"]): r for r in rows}
    assert len(rows) == 11 and set(results[arm]) == set(rubric)
scenes = []
for scene, gold in rubric.items():
    row: dict[str, Any] = {
        "sequence": int(scene),
        "allowed": gold["allowed"],
        "critical": gold["critical"],
    }
    for arm in ARMS:
        raw = results[arm][scene]
        choice = raw["choice"]
        row[arm] = {"choice": choice, "ms": raw["ms"]}
        if arm != "family":
            row[arm].update(
                allowed=choice in gold["allowed"], critical=choice in gold["critical"]
            )
        if arm == "routed":
            row[arm]["ms"] += results["family"][scene]["ms"]
        if arm == "advice":
            row[arm]["ms"] += results["native"][scene]["ms"]
    opts = results["routed"][scene]["options"]
    row["route_size"] = len(opts)
    row["allowed_within_route"] = sorted(set(opts) & set(gold["allowed"]))
    row["allowed_within_top3"] = sorted(
        set(results["native"][scene]["top3"]) & set(gold["allowed"])
    )
    scenes.append(row)
summary: dict[str, Any] = {}
for arm in ARMS:
    summary[arm] = {"median_ms": median(s[arm]["ms"] for s in scenes)}
    if arm != "family":
        summary[arm].update(
            {
                metric: sum(s[arm][metric] for s in scenes)
                for metric in ("allowed", "critical")
            }
        )
    if arm in {"family", "direct", "advice"}:
        summary[arm]["estimated_usd"] = sum(
            r["estimated_usd"] for r in results[arm].values()
        )
        assert all(
            r["response"]["status"] == "completed" for r in results[arm].values()
        )
summary["route_oracle"] = sum(bool(s["allowed_within_route"]) for s in scenes)
summary["top3_oracle"] = sum(bool(s["allowed_within_top3"]) for s in scenes)
summary["bottleneck"] = {
    "family_miss": [s["sequence"] for s in scenes if not s["allowed_within_route"]],
    "within_family_miss": [
        s["sequence"]
        for s in scenes
        if s["allowed_within_route"] and not s["routed"]["allowed"]
    ],
}
for base, updated in [("native", "routed"), ("direct", "advice")]:
    summary[f"{base}_to_{updated}"] = {
        key: [
            s["sequence"]
            for s in scenes
            if (s[base]["allowed"], s[updated]["allowed"]) == pair
        ]
        for key, pair in [("improved", (False, True)), ("regressed", (True, False))]
    }
for name, value in [("summary", summary), ("scored", scenes)]:
    (HERE / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
print(json.dumps(summary, indent=2))
