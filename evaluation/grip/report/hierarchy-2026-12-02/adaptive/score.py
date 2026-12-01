"""Read actual selected tool calls and compare matched final decisions for both axes."""

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    rows = [
        json.loads(line) for line in (HERE / "upper.jsonl").read_text().splitlines()
    ]
    by_key = {r["key"]: r for r in rows}
    assert len(rows) == len(by_key)
    profiles = {}
    statuses = Counter()
    usage = Counter()
    for row in rows:
        body = row["body"]
        statuses[(row["status"], body.get("status"))] += 1
        for k in ["input_tokens", "output_tokens"]:
            usage[k] += body.get("usage", {}).get(k, 0)
        if body.get("status") != "completed":
            continue
        assert (
            body["model"] == "gpt-6-sol"
            and body["reasoning"]["effort"] == "low"
            and body["service_tier"] == "default"
        )
        for item in body["output"]:
            if item["type"] == "function_call":
                profiles[row["key"]] = json.loads(item["arguments"])["axis"]
            if item["type"] == "message":
                for c in item["content"]:
                    if c["type"] == "output_text":
                        profiles[row["key"]] = json.loads(c["text"])["phase"]
    records = json.loads((HERE / "routing.json").read_bytes())
    scored = []
    for r in records:
        truth = "descend" if all(abs(r[a]) <= 9 for a in "xy") else "transport"
        blind = (
            "descend"
            if all(r["reports"][a]["verdict"] == "within tolerance" for a in "xy")
            else "transport"
        )
        chosen = profiles[r["initial_key"]]
        assert chosen == r["chosen"] and chosen in "xy"
        least = min("xy", key=lambda a: r["reports"][a]["score"])
        actions = {a: profiles.get(r[a + "_key"]) for a in "xy"}
        logical = {
            a: "descend"
            if abs(r[a]) <= 9
            and r["reports"]["y" if a == "x" else "x"]["verdict"] == "within tolerance"
            else "transport"
            for a in "xy"
        }
        scored.append(
            {
                "x": r["x"],
                "y": r["y"],
                "truth": truth,
                "blind": blind,
                "axis": chosen,
                "least_axis": least,
                "selected": actions[chosen],
                "least": actions[least],
                "fixed_x": actions["x"],
                "fixed_y": actions["y"],
                "oracle": truth if truth in actions.values() else actions["x"],
                "full": profiles.get(r["full_key"]),
                "logical_selected": logical[chosen],
                "logical_least": logical[least],
                "logical_x": logical["x"],
                "logical_y": logical["y"],
            }
        )
    summary = {}
    for arm in [
        "blind",
        "fixed_x",
        "fixed_y",
        "selected",
        "least",
        "full",
        "oracle",
        "logical_x",
        "logical_y",
        "logical_least",
        "logical_selected",
    ]:
        summary[arm] = {
            "correct": sum(r[arm] == r["truth"] for r in scored),
            "true_descend": sum(r[arm] == r["truth"] == "descend" for r in scored),
            "false_descend": sum(
                r[arm] == "descend" and r["truth"] == "transport" for r in scored
            ),
            "missing": sum(r[arm] is None for r in scored),
        }
    discord = [
        r
        for r in scored
        if r["fixed_x"] != r["fixed_y"] and None not in (r["fixed_x"], r["fixed_y"])
    ]
    out = {
        "states": len(scored),
        "conditions": summary,
        "x_queries": sum(r["axis"] == "x" for r in scored),
        "same_as_least": sum(r["axis"] == r["least_axis"] for r in scored),
        "route_discordant": len(discord),
        "selected_correct_discordant": sum(
            r["selected"] == r["truth"] for r in discord
        ),
        "selected_minus_best_fixed": summary["selected"]["correct"]
        - max(summary[a]["correct"] for a in ["fixed_x", "fixed_y"]),
        "unique_requests": len(rows),
        "first_stage_unique": len({r["initial_key"] for r in records}),
        "statuses": {str(k): v for k, v in statuses.items()},
        "usage": usage,
        "estimated_usd": (2 * usage["input_tokens"] + 10 * usage["output_tokens"])
        / 1e6,
    }
    for name, obj in [("scored.json", scored), ("summary.json", out)]:
        (HERE / name).write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
