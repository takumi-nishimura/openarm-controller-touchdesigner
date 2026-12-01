"""Score all measured rows and the preregistered matched boundary pairs."""

import csv
import json
from pathlib import Path

scenes = json.loads(Path("scenes.json").read_bytes())
calls = [json.loads(line) for line in Path("responses.jsonl").read_text().splitlines()]
requests = json.loads(Path("requests.json").read_bytes())
keys = [(r["id"], r["arm"], r["order"]) for r in calls]
assert len(keys) == len(set(keys)) == 80
assert keys == [(r["id"], r["arm"], r["order"]) for r in requests]
answers = {
    key: None if row["error"] else row["result"]["answers"]["button"]["choice"]
    for key, row in zip(keys, calls, strict=True)
}
arms = ["action", "alignment", "composed", "xy", "orientation"]
scored = []
decisions = {}
for s in scenes:
    for order in (0, 1):
        values = {}
        for arm in arms:
            if arm != "composed":
                answer = answers[s["id"], arm, order]
                values[arm] = None if answer is None else answer in (
                    "within tolerance",
                    "lower the block onto the support",
                )
        inputs = [values["xy"], values["orientation"]]
        values["composed"] = None if None in inputs else all(inputs)
        for arm in arms:
            expected = not (s["h"] if arm == "xy" else s["o"] if arm == "orientation" else s["h"] or s["o"])
            correct = values[arm] == expected
            decisions[s["id"], order, arm] = correct
            scored.append(dict(id=s["id"], arm=arm, order=order, positive=values[arm], expected=expected, correct=correct))
with Path("scored.csv").open("w") as out:
    writer = csv.DictWriter(out, fieldnames=list(scored[0]))
    writer.writeheader()
    writer.writerows(scored)
report = {}
for arm in arms:
    rows = [r for r in scored if r["arm"] == arm]
    report[arm] = {
        "correct_20": sum(r["correct"] for r in rows),
        "predicted_positive_20": sum(bool(r["positive"]) for r in rows),
        "correct_at_positive": sum(r["correct"] for r in rows if r["expected"]),
        "n_positive": sum(r["expected"] for r in rows),
        "disagreements_by_order_10": sum(rows[i]["positive"]!=rows[i+1]["positive"] for i in range(0,20,2)),
    }
    if arm in ("action", "alignment", "composed"):
        report[arm]["paired_boundaries"] = {
            f"{block}_{name}": sum(decisions[f"{block}-00",o,arm] and decisions[f"{block}-{end}",o,arm] for o in (0,1))
            for block in ("negative_x","positive_y")
            for name,end in (("horizontal","10"),("orientation","01"))
        }
report["errors"] = sum(r["error"] is not None for r in calls)
Path("summary.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report,indent=2))
