"""Compare frozen triggers and time-matched controls across physical approaches."""

import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).parent
summary = {}
for folder in (root, root / "sweep", root / "varied"):
    trials = defaultdict(list)
    for row in json.loads((folder / "test.json").read_text()):
        trials[row["group"]].append(row)
    assert len(trials) == 24 and all(len(v) == 7 for v in trials.values())
    ro = json.loads((folder / "readouts.json").read_text())
    thresholds = json.loads(
        (
            (root / "sweep" if folder.name == "varied" else folder) / "summary.json"
        ).read_text()
    )
    for name, observations in ro.items():
        for obs in observations:
            row = trials[obs["group"]][obs["step"]]
            assert row["label"] == obs["label"]
            row[name] = obs["score"]
            row["detected"] = obs["box"] is not None
    methods = {
        "native": lambda seq, i: seq[i]["answer"]["choice"] == "close",
        "absolute": lambda seq, i: (
            round(seq[i]["answer"]["probabilities"]["close"], 6) >= 0.727383
        ),
        "rise": lambda seq, i, thresholds=thresholds: (
            round(seq[i]["answer"]["probabilities"]["close"], 6)
            - round(seq[0]["answer"]["probabilities"]["close"], 6)
            >= thresholds["rise"]
        ),
        "fixed": lambda seq, i, thresholds=thresholds: i == thresholds["fixed_step"],
        "box": lambda seq, i: seq[i]["box"] > 0,
        "box_visible": lambda seq, i: seq[i]["detected"] and seq[i]["box"] > 0,
        "rgb": lambda seq, i: seq[i]["rgb"] > 0,
        "oracle": lambda seq, i: seq[i]["label"] == 1,
    }
    output = {}
    for name, trigger in methods.items():
        picks = {
            g: next((i for i in range(7) if trigger(seq, i)), None)
            for g, seq in trials.items()
        }
        scored = Counter(
            "wait"
            if i is None
            else {1: "held", 0: "failed", None: "invalid"}[trials[g][i]["label"]]
            for g, i in picks.items()
        )
        scored["reassigned_mean"] = (
            sum(
                i is not None and seq[i]["label"] == 1
                for g, i in picks.items()
                for h, seq in trials.items()
                if g != h
            )
            / 23
        )
        output[name] = dict(scored)
    output["all_fixed"] = [
        sum(seq[i]["label"] == 1 for seq in trials.values()) for i in range(7)
    ]
    summary[folder.name] = output
    print(folder.name, output)
(root / "comparison.json").write_text(json.dumps(summary, indent=2))


def zero_shift(folder, file):
    records = json.loads((root / folder / file).read_text())
    if file == "readouts.json":
        records = records["box"]
    return [r for r in records if int(r["group"][-4:]) % 3 == 1]


for file in ("test.json", "readouts.json"):
    common = zero_shift("sweep", file)
    repeat = zero_shift("varied", file)
    assert len(common) == len(repeat) == 56
    for a, b in zip(common, repeat, strict=True):
        for key in (
            "group",
            "step",
            "label",
            "answer" if file == "test.json" else "box",
        ):
            assert a[key] == b[key], (file, key, a["group"], a["step"])
