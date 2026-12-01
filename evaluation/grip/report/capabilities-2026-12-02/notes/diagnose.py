"""Post-hoc localization of the error to span selection or typed conversion."""

import json
import re
from collections import Counter, defaultdict

from score import FIELDS, ROOT, read

results = defaultdict(Counter)
for row, output in zip(read("inputs.jsonl"), read("responses.jsonl"), strict=True):
    assert row["id"] == output["id"]
    raw = output["raw"]["answers"]
    distance = raw["distance"]
    span_mm = re.fullmatch(r"(\d+)\s*mm", distance["text"] or "")
    distance_value = int(span_mm[1]) if span_mm else distance["number"]
    present = row["gold"]["distance"] is not None
    correct = (distance_value == row["gold"]["distance"]) and (
        (distance["found"] >= 0.5) == present
    )
    whole = correct and all(
        raw[k][FIELDS[k]] == row["gold"][k]
        and (raw[k]["found"] >= 0.5) == (row["gold"][k] is not None)
        for k in ("part", "day")
    )
    for key in (row["lang"], row["lang"] + "/" + row["kind"]):
        r = results[key]
        r["records"] += 1
        r["positive_distances"] += present
        r["native_numeric_positive"] += present and distance["number"] is not None
        r["correct_mm_span_on_positive"] += bool(
            present and span_mm and int(span_mm[1]) == row["gold"]["distance"]
        )
        r["span_parsed_distance_exact"] += correct
        r["span_parsed_record_exact"] += whole
(ROOT / "diagnostic.json").write_text(json.dumps(results, indent=2) + "\n")
