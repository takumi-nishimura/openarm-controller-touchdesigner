"""Check complete trial alignment and tabulate reversal-consistent decisions."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def rows(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def main():
    responses = rows("responses.jsonl")
    trials = rows("trials.jsonl")
    singles = {}
    pair_rows = defaultdict(list)
    answers = defaultdict(Counter)
    singles_by_label = defaultdict(Counter)
    latency = defaultdict(list)
    for index, (trial, response) in enumerate(zip(trials, responses, strict=True)):
        assert response["index"] == index
        assert all(response[k] == v for k, v in trial.items())
        mode = response["mode"]
        guess = response["answer"]["choice"]
        answers[mode][guess] += 1
        latency[mode].append(response["elapsed_ms"])
        if mode == "single":
            singles[response["ids"][0]] = guess == "success"
            singles_by_label[response["truth"]][guess] += 1
        else:
            pair_rows[mode, tuple(sorted(response["ids"]))].append(response)
    assert len(singles) == 80
    statistics = defaultdict(lambda: defaultdict(Counter))
    for (mode, _), pair in pair_rows.items():
        a, b = pair
        assert a["ids"] == b["ids"][::-1]
        kind = a["truth"] if a["truth"] in ("both", "neither") else "mixed"
        for score in [mode, "composed_single"] if mode == "four" else [mode]:
            correct = []
            for row in pair:
                prediction = row["answer"]["choice"]
                if score == "composed_single":
                    x, y = (singles[k] for k in row["ids"])
                    prediction = {
                        (0, 0): "neither",
                        (1, 0): "first",
                        (0, 1): "second",
                        (1, 1): "both",
                    }[x, y]
                correct.append(prediction == row["truth"])
            for family in ("all", a["family"]):
                result = statistics[score][family][kind]
                statistics[score][family][kind] = result + int(all(correct))
                statistics[score][family][kind + "_total"] += 1
                statistics[score][family][kind + "_individual_correct"] += sum(correct)
    data = {
        "completed": len(responses),
        "choices": answers,
        "single_confusion": singles_by_label,
        "both_orders": statistics,
        "median_ms": {k: median(v) for k, v in latency.items()},
    }
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
