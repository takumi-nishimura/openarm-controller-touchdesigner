"""Assess numeric output and false acceptance of partial evidence."""

import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MEASURE = re.compile(r"(\d+(?:\.\d+)?)\s*(mm|cm|m)")
FACTORS = {"mm": 1, "cm": 10, "m": 1000}
MODIFIERS = re.compile(
    r"\b(?:about|from|otherwise|if|previous|prior|cancelled)\b|no more than|±|約|範囲|なら|前回|前日|以下|取り消",
    re.IGNORECASE,
)


def run():
    groups = defaultdict(Counter)
    records = []
    inputs = [json.loads(s) for s in (ROOT / "inputs.jsonl").read_text().splitlines()]
    outputs = [
        json.loads(s) for s in (ROOT / "responses.jsonl").read_text().splitlines()
    ]
    assert len(inputs) == len(outputs) == 96
    for row, out in zip(inputs, outputs, strict=True):
        assert row["id"] == out["id"] and not out["raw"]["usage"].get("truncated")
        answer = out["raw"]["answers"]["distance"]
        span_text = answer["text"] or ""
        measure = MEASURE.fullmatch(span_text)
        frozen = re.fullmatch(r"(\d+)\s*mm", span_text)
        old_value = int(frozen[1]) if frozen else answer["number"]
        converted = (
            None
            if measure is None
            else float(Decimal(measure[1]) * FACTORS[measure[2]])
        )
        guarded = converted
        clause = None
        if answer["span"] is not None:
            left, right = answer["span"]
            assert row["note"][left:right] == span_text
            # Exclude decimal points from sentence boundaries.
            separators = [
                m.start()
                for m in re.finditer(r"(?<!\d)\.(?!\d)|\.(?=\s|$)|[．。]", row["note"])
            ]
            start = max((p + 1 for p in separators if p < left), default=0)
            end = min((p for p in separators if p >= right), default=len(row["note"]))
            clause = row["note"][start:end]
            if MODIFIERS.search(clause):
                guarded = None
        outputs_by_method = {
            "frozen": old_value,
            "unit_span": converted,
            "clause_guard": guarded,
        }
        records.append(
            {"id": row["id"], "clause": clause, "outputs": outputs_by_method}
        )
        for method, value in outputs_by_method.items():
            gold = row["gold"]
            for key in (row["lang"], row["lang"] + "/" + row["kind"]):
                r = groups[key + "/" + method]
                r["positive"] += gold is not None
                r["negative"] += gold is None
                r["accepted"] += value is not None
                r["correct_positive"] += gold is not None and gold == value
                r["wrong_positive"] += (
                    gold is not None and value is not None and gold != value
                )
                r["false_accept"] += gold is None and value is not None
    (ROOT / "decisions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    )
    (ROOT / "summary.json").write_text(json.dumps(groups, indent=2) + "\n")


if __name__ == "__main__":
    run()
