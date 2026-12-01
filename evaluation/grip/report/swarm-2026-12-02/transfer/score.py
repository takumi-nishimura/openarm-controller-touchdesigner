"""Analyze the preregistered paired ranking and fixed threshold tests."""

import json
import sys
from collections import defaultdict
from itertools import pairwise
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def counts(rows, threshold):
    positives = [r for r in rows if r["label"] == 1]
    negatives = [r for r in rows if r["label"] == 0]
    assert len(positives) == len(negatives)
    tp = sum(r["score"] >= threshold for r in positives)
    fp = sum(r["score"] >= threshold for r in negatives)
    return tp, fp


def optimize(rows):
    scores = sorted({r["score"] for r in rows})
    candidates = [0.0, 1.0] + [(a + b) / 2 for a, b in pairwise(scores)]

    def objective(threshold):
        tp, fp = counts(rows, threshold)
        return tp - fp, -fp, threshold

    return max(candidates, key=objective)


def sign_test(wins, losses):
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def summarize(rows, threshold):
    groups = defaultdict(dict)
    for r in rows:
        scores = groups[r["group"]]
        assert r["label"] not in scores
        scores[r["label"]] = r["score"]
    assert all(set(pair) == {0, 1} for pair in groups.values())
    n = len(groups)
    wins = sum(pair[1] > pair[0] for pair in groups.values())
    losses = sum(pair[1] < pair[0] for pair in groups.values())
    result = {
        "groups": n,
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "rank_p": sign_test(wins, losses),
    }
    for name, t in [("calibrated", threshold), ("native", 0.5)]:
        tp, fp = counts(rows, t)
        both = sum(pair[1] >= t > pair[0] for pair in groups.values())
        neither = sum(pair[0] >= t > pair[1] for pair in groups.values())
        result[name] = {
            "tp": tp,
            "fp": fp,
            "both": both,
            "neither": neither,
            "accuracy": (tp + n - fp) / (2 * n),
            "p_vs_wait": sign_test(both, neither),
        }
    return result


def main(directory):
    rows = [
        json.loads(line)
        for line in (directory / "trials.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len({(r["seed"], r["sample_id"]) for r in rows}) == 126
    for r in rows:
        r["score"] = r["probabilities"]["close"]
    dev = [r for r in rows if r["seed"] == 113 and r["split"] == "dev"]
    threshold = optimize(dev)
    result = {"threshold": threshold, "partitions": {}}
    for seed, split in [(113, "dev"), (113, "eval"), (114, "eval")]:
        base = [r for r in rows if r["seed"] == seed and r["split"] == split]
        partitions = {"all": base}
        if seed == 114:
            partitions.update(
                prior=[r for r in base if r["prior114"]],
                fresh=[r for r in base if not r["prior114"]],
            )
        for name, subset in partitions.items():
            key = f"{seed}-{split}-{name}"
            result["partitions"][key] = {"all": summarize(subset, threshold)}
            for axis in sorted({r["family"] for r in subset}):
                result["partitions"][key][axis] = summarize(
                    [r for r in subset if r["family"] == axis], threshold
                )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
