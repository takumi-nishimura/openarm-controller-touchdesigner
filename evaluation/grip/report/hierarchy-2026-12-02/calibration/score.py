"""Compare frozen score rules with the physically observed outcome."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fit import classify, metrics

HERE = Path(__file__).resolve().parent


def read(name):
    rows = [json.loads(line) for line in (HERE / name).read_text().splitlines()]
    assert len({r["sample"] for r in rows}) == len(rows) == 48
    return {r["sample"]: r for r in rows}


def spread(values):
    if not values:
        return None
    return dict(
        zip(
            ["min", "q25", "median", "q75", "max"],
            np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            strict=True,
        )
    )


phys = read("physical.jsonl")
response = read("responses.jsonl")
assert set(phys) == set(response)
frozen = json.loads((HERE / "frozen.json").read_bytes())
rows = []
for sample, raw in phys.items():
    output = response[sample]
    assert raw["rgb_sha256"] == output["rgb_sha256"]
    ans = output["result"]["answers"]["result"]
    score = round(ans["probabilities"]["held"], 6)
    rows.append(
        {
            "sample": sample,
            "group": raw["group"],
            "family": raw["family"],
            "label": raw["oracle"]["label"],
            "score": score,
            "choices": {
                "native": int(ans["choice"] == "held"),
                "either": classify(frozen["either"]["rule"], score),
                "increasing_only": classify(frozen["increasing_only"]["rule"], score),
                "always_missed": 0,
                "always_held": 1,
                "sensor": int(min(raw["force"]) >= 0.1),
            },
        }
    )
summary = {}
for family in ("all", "forward", "height"):
    assigned = [r for r in rows if family == "all" or r["family"] == family]
    valid = [r for r in assigned if r["label"] is not None]
    truth = [r["label"] for r in valid]
    arms = {
        arm: metrics(truth, [r["choices"][arm] for r in valid])
        for arm in rows[0]["choices"]
    }
    groups = defaultdict(list)
    for r in valid:
        groups[r["group"]].append(r)
    pairs = Counter()
    for pair in groups.values():
        if len(pair) != 2 or pair[0]["label"] == pair[1]["label"]:
            pairs["not_mixed"] += 1
            continue
        miss, held = sorted(pair, key=lambda r: r["label"])
        pairs[
            "lower_on_held"
            if held["score"] < miss["score"]
            else "higher_on_held"
            if held["score"] > miss["score"]
            else "tied"
        ] += 1
    summary[family] = {
        "planned": len(assigned),
        "invalid": len(assigned) - len(valid),
        "arms": arms,
        "pairs": dict(pairs),
        "score_quantiles": {
            name: spread([r["score"] for r in valid if r["label"] == y])
            for y, name in [(0, "missed"), (1, "held")]
        },
    }
for name, result in (("scored", rows), ("summary", summary)):
    (HERE / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
