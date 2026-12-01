"""Audit upper decisions and compare with reading the canonical layout directly."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
route = ROOT / "gui_route"
rows = (route / "utterances.tsv").read_text().splitlines()
scenes = json.loads((ROOT / "gui/scenes.json").read_bytes())
upper = [json.loads(s) for s in (route / "upper.jsonl").read_text().splitlines()]
lookup = {r["id"]: r for r in upper}
counts = Counter()
for i, row in enumerate(rows):
    _, _, gold, _ = row.split("\t")
    r = lookup[i]
    answer = json.loads(
        next(
            c["text"]
            for o in r["body"]["output"]
            if o["type"] == "message"
            for c in o["content"]
        )
    )
    assert list(answer.values()) == [r["decision"]]
    counts["intent"] += gold == r["decision"]
    for scene in scenes:
        cond = scene["condition"]
        if cond == "blank":
            continue
        matches = [b for b in scene["buttons"] if b["label"] == r["decision"]]
        actual = matches[0]["label"] if matches else "ABSTAIN"
        counts["layout_" + cond] += actual == (gold if cond == "visible" else "ABSTAIN")
for r in json.loads((route / "scored.json").read_bytes()):
    for key, val in r["hits"].items():
        counts[key + "_" + r["scene"].split("-")[1]] += val == r["truth"]
counts["input_tokens"] = sum(r["body"]["usage"]["input_tokens"] for r in upper)
counts["output_tokens"] = sum(r["body"]["usage"]["output_tokens"] for r in upper)
(ROOT / "verification/route.json").write_text(json.dumps(counts, indent=2))
