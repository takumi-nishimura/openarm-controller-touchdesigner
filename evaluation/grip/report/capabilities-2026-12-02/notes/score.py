"""Score parsed fields, source spans, omissions, and whole records."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATTERNS = {
    "part": r"[A-Z]{2}-\d{2}",
    "distance": r"(\d+)\s*mm",
    "day": r"\d{4}-\d{2}-\d{2}",
}
FIELDS = {"part": "text", "distance": "number", "day": "date"}


def read(name):
    return [json.loads(s) for s in (ROOT / name).read_text().splitlines()]


def score():
    rows = read("inputs.jsonl")
    outputs = read("responses.jsonl")
    assert len(rows) == len(outputs) == 64
    counts = defaultdict(Counter)
    for row, output in zip(rows, outputs, strict=True):
        assert row["id"] == output["id"]
        note, raw = row["note"], output["raw"]
        assert not raw["usage"].get("truncated")
        bins = [row["lang"], row["lang"] + "/" + row["kind"]]
        for method in ("jev", "first", "last"):
            whole = True
            for field, typed in FIELDS.items():
                gold = row["gold"][field]
                if method == "jev":
                    ans = raw["answers"][field]
                    value = ans[typed]
                    found = ans["found"] >= 0.5
                    span = ans["span"]
                    if span is not None:
                        a, b = span
                        valid = 0 <= a < b <= len(note) and note[a:b] == ans["text"]
                        for group in bins:
                            counts[group, method]["span_count"] += 1
                            counts[group, method]["span_valid"] += valid
                else:
                    hits = re.findall(PATTERNS[field], note)
                    found = bool(hits)
                    value = hits[0 if method == "first" else -1] if hits else None
                    if value is not None and field == "distance":
                        value = int(value)
                correct = value == gold and found == (gold is not None)
                whole &= correct
                for group in bins:
                    subtotal = counts[group, method]
                    subtotal[field + "_exact"] += correct
                    subtotal["field_total"] += 1
                    subtotal["missing"] += gold is None
                    subtotal["false_present"] += gold is None and found
                    subtotal["false_absent"] += gold is not None and not found
            for group in bins:
                counts[group, method]["whole_exact"] += whole
                counts[group, method]["notes"] += 1
    return {"/".join(key): value for key, value in sorted(counts.items())}


if __name__ == "__main__":
    (ROOT / "summary.json").write_text(json.dumps(score(), indent=2) + "\n")
