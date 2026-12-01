"""Verify translations, note extraction, and routed acceptance against saved data."""

import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def main():
    shift = ROOT / "localize_shift"
    manifest = {r["id"]: r for r in json.loads((shift / "manifest.json").read_text())}
    errors, pairs, false = [], defaultdict(list), 0
    for raw in rows(shift / "raw.jsonl"):
        case = manifest[raw["id"]]
        img = (shift / "images" / (raw["id"] + ".png")).read_bytes()
        assert hashlib.sha256(img).hexdigest() == case["sha"]
        for hue in ("blue", "orange"):
            b = raw["result"]["answers"][hue + "_box"]["box"]
            if hue != case["hue"]:
                false += bool(b)
                continue
            x = (b["left"] + b["right"]) * 240
            y = (b["top"] + b["bottom"]) * 150
            l, t, r, bot = case["box"]
            errors.append(math.hypot(x - (l + r) / 2, y - (t + bot) / 2))
            pairs[case["group"], hue].append((case["dx"], x))
    gains = []
    for items in pairs.values():
        (a, x), (b, y) = sorted(items)
        gains.append((y - x) / (b - a))
    shift_stats = {
        "hits": sum(0.75 <= g <= 1.25 for g in gains),
        "median_center_error": statistics.median(errors),
        "false_positive": false,
    }
    assert shift_stats["hits"] == 32 and false == 0
    notes = ROOT / "notes"
    results = {r["id"]: r["raw"]["answers"] for r in rows(notes / "responses.jsonl")}
    table = defaultdict(Counter)
    for r in rows(notes / "inputs.jsonl"):
        all_native, all_parsed = True, True
        for field, typed in (("part", "text"), ("distance", "number"), ("day", "date")):
            a = results[r["id"]][field]
            found = a["found"] >= 0.5
            correct = r["gold"][field]
            span = a["span"]
            if span:
                assert r["note"][slice(*span)] == a["text"]
                table[r["lang"]]["spans"] += 1
            read = a[typed]
            pred_found = correct is not None
            all_native &= read == correct and found == pred_found
            if (
                field == "distance"
                and found
                and (m := re.fullmatch(r"(\d+) mm", a.get("text") or ""))
            ):
                read = int(m[1])
            all_parsed &= read == correct and found == pred_found
        table[r["lang"]].update(native=all_native, parsed=all_parsed)
    hold = ROOT / "notes_holdout"
    gold = {r["id"]: r for r in rows(hold / "inputs.jsonl")}
    for r in rows(hold / "decisions.jsonl"):
        case = gold[r["id"]]
        output = r["outputs"]["clause_guard"]
        if output is not None:
            table[case["lang"]].update(
                accepted_correct=output == case["gold"],
                accepted_ambiguous=case["gold"] is None,
            )
    (HERE / "lead.json").write_text(
        json.dumps({"shift": shift_stats, "notes": table}, indent=2)
    )


if __name__ == "__main__":
    main()
