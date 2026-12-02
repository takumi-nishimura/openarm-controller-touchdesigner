"""Summarize paired image-choice and retention outcomes."""

import json
from collections import Counter
from pathlib import Path

rows = json.loads((Path(__file__).parent / "cuda" / "results.json").read_text())
metrics = Counter()
letters = [Counter(), Counter()]
for row in rows:
    held = {k for k, v in row["physical"].items() if v["held"]}
    picks = [p["selected"] for p in row["predictions"]]
    mae = min(row["mae"], key=row["mae"].__getitem__)
    for idx, pred in enumerate(row["predictions"]):
        letters[idx][pred["answer"]["answers"]["match"]["choice"]] += 1
        metrics[f"held_order_{idx}"] += pred["selected"] in held
        metrics[f"rescued_order_{idx}"] += (
            pred["selected"] in held and "stay" not in held
        )
        metrics[f"lost_order_{idx}"] += pred["selected"] not in held and "stay" in held
    metrics["agreement"] += picks[0] == picks[1]
    metrics["has_success"] += bool(held)
    metrics["stay"] += "stay" in held
    metrics["mae"] += mae in held
    metrics["successful_branches"] += len(held)
    print(row["case"], sorted(held), picks, mae)
print(len(rows), dict(metrics), letters)
