"""Audit the native observations and compare two supervisor interfaces on saved states."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
compiled = json.loads((ROOT / "compiled.json").read_text())
summary = json.loads((ROOT / "summary.json").read_text())
assert len(summary["cases"]) == 24 and len(compiled) == 3
counts = Counter()
usd = 0
for case in summary["cases"]:
    base = ROOT / f"{case['i']}-{case['task']}-{case['method']}"
    steps = json.loads((base / "decisions.json").read_text())
    result = json.loads((base / "result.json").read_text())
    identical = True
    for decision, obs in zip(steps, result["observations"], strict=True):
        assert (
            hashlib.sha256((base / obs["image"]).read_bytes()).hexdigest()
            == obs["sha256"]
        )
        state = decision["state"]
        visible = obs["raw"]["answers"]["target"]["box"] is not None
        assert visible == state["visible"]
        if case["method"] == "sol":
            slot = (
                "missing"
                if not visible
                else "outside"
                if state["correction_norm_mm"] > 4
                else "aligned"
            )
            route = compiled[state["instruction"]]["result"][slot]
            counts["compiled_step_match"] += route == decision["action"]
            identical &= route == decision["action"]
            usd += decision["api"]["estimated_usd"]
            counts["calls"] += 1
            counts["rule_step_match"] += decision["rule"] == decision["action"]
    if case["method"] == "sol":
        counts["compiled_trace_match"] += identical
    counts[case["method"] + "_" + case["task"] + "_ok"] += case["ok"]
    if result["status"] == "held":
        assert (
            result["physical"]["held"]
            and result["physical"]["min_hold_clearance_m"] >= 0.015
        )
    else:
        assert "close" not in result["phases"]
assert abs(usd - summary["cost"]) < 1e-9
print(
    json.dumps(
        dict(
            counts=counts,
            step_cost=usd,
            compiled_cost=sum(x["estimated_usd"] for x in compiled.values()),
        ),
        indent=2,
    )
)
