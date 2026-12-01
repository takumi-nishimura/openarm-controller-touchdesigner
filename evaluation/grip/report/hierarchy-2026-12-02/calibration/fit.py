"""Fit directional thresholds on the existing fixed grid, including constant rules."""

import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "feedback"


def classify(rule, score):
    side = rule["side"]
    if side.startswith("always_"):
        return int(side == "always_held")
    return int(
        score > rule["threshold"] if side == "increasing" else score < rule["threshold"]
    )


def metrics(truth, pred):
    tp = sum(y == p == 1 for y, p in zip(truth, pred, strict=True))
    tn = sum(y == p == 0 for y, p in zip(truth, pred, strict=True))
    pos = sum(truth)
    neg = len(truth) - pos
    return {
        "n": len(truth),
        "pos": pos,
        "neg": neg,
        "correct": tp + tn,
        "tp": tp,
        "tn": tn,
        "false_hold": neg - tn,
        "missed_hold": pos - tp,
        "ba": (tp / pos + tn / neg) / 2 if pos and neg else None,
    }


def fit(rows, free):
    values = sorted({r["score"] for r in rows})
    candidates = [
        {"side": s, "threshold": None} for s in ["always_missed", "always_held"]
    ]
    for a, b in itertools.pairwise(values):
        for side in ["increasing", "decreasing"] if free else ["increasing"]:
            candidates.append({"side": side, "threshold": (a + b) / 2})

    def key(rule):
        m = metrics(
            [r["label"] for r in rows], [classify(rule, r["score"]) for r in rows]
        )
        return (
            m["ba"],
            -m["false_hold"],
            rule["side"].startswith("always"),
            rule["side"] == "increasing",
            -(rule["threshold"] or 0),
        )

    return max(candidates, key=key)


def main():
    labels = {r["sample"]: r for r in json.loads((OLD / "post.json").read_bytes())}
    rows = []
    for line in (OLD / "detections.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["view"] == "post" and row["order"] == 0:
            y = labels[row["sample"]]
            ans = row["result"]["answers"]["result"]
            assert row["sha256"] == [y["sha256"]]
            rows.append(
                {
                    "group": y["group"],
                    "sample": row["sample"],
                    "label": y["label"],
                    "score": round(ans["probabilities"]["held"], 6),
                    "native": int(ans["choice"] == "held"),
                }
            )
    assert len(rows) == len({r["sample"] for r in rows}) == 64
    truth = [r["label"] for r in rows]
    frozen = {"native": metrics(truth, [r["native"] for r in rows])}
    for free, name in ((True, "either"), (False, "increasing_only")):
        rule = fit(rows, free)
        folds = {
            g: fit([r for r in rows if r["group"] != g], free)
            for g in sorted({r["group"] for r in rows})
        }
        frozen[name] = {
            "rule": rule,
            "dev": metrics(truth, [classify(rule, r["score"]) for r in rows]),
            "leave_group_out": metrics(
                truth, [classify(folds[r["group"]], r["score"]) for r in rows]
            ),
            "fold_rules": folds,
        }
    for name, value in (("frozen", frozen), ("dev", rows)):
        (HERE / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    main()
