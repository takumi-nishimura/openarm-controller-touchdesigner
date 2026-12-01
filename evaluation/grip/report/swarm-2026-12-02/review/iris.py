"""Independently audit physical labels, image identity and empirical decisions."""

import itertools
import json
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRANSFER = ROOT / "transfer"
APPEARANCE = ROOT / "appearance"
OLD = ROOT.parent / "followup-2026-11-30"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def binomial(w, l):
    n = w + l
    return sum(comb(n, i) for i in range(w, n + 1)) / 2**n


def recount(pairs, t):
    diff = [p > n for n, p in pairs]
    w = sum(diff)
    l = sum(p < n for n, p in pairs)
    tp = sum(p >= t for n, p in pairs)
    fp = sum(n >= t for n, p in pairs)
    both = sum(n < t <= p for n, p in pairs)
    wrong = sum(p < t <= n for n, p in pairs)
    return {
        "groups": len(pairs),
        "wins": w,
        "losses": l,
        "ties": len(pairs) - w - l,
        "rank_p": binomial(w, l),
        "tp": tp,
        "fp": fp,
        "both": both,
        "neither": wrong,
        "p_vs_wait": binomial(both, wrong),
        "accuracy": (tp + len(pairs) - fp) / (2 * len(pairs)),
    }


def check_transfer():
    samples = rows(TRANSFER / "trials.jsonl")
    assert len({(r["seed"], r["sample_id"]) for r in samples}) == len(samples) == 126
    historic = {
        (113, r["sample_id"]): r["probabilities"]
        for r in rows(OLD / "verbal/d1.jsonl")
        if r["condition"] == "rule"
    }
    invited = set()
    for r in rows(OLD / "holdout/d1.jsonl"):
        if len(r["ids"]) == 1:
            historic[114, r["ids"][0]] = r["probabilities"]
            invited.add(r["group"])
    matched = 0
    by_group = defaultdict(dict)
    groups = {}
    for seed, dataset in [
        (113, ROOT.parents[1] / "fixtures/pilot-113"),
        (114, TRANSFER / "seed114"),
    ]:
        splits = read(dataset / "evaluator/splits.json")
        labels = {r["sample_id"]: r for r in rows(dataset / "evaluator/labels.jsonl")}
        for r in samples:
            if r["seed"] != seed:
                continue
            sid = r["sample_id"]
            key = (seed, r["group"])
            truth = labels[sid]
            assert (
                r["status"] == "ok"
                and splits[r["group"]] == r["split"]
                and truth["group_id"] == r["group"]
            )
            assert truth["label"] == r["label"] == truth["oracle"]["label"]
            assert (key[0] == 114 and key[1] in invited) == r["prior114"]
            assert r["sha256"] == digest(
                dataset / "observation/images" / (sid + ".png")
            )
            if (seed, sid) in historic:
                assert historic[seed, sid] == r["probabilities"]
                matched += 1
            by_group[key][r["label"]] = r["probabilities"]["close"]
            if not r["label"]:
                family = (
                    "high" if "high" in truth["proposal"]["proposal_kind"] else "short"
                )
                assert r["family"] == family
                groups[key] = (r["split"], family)
    assert matched == 24 and len(invited) == 4
    dev = [p for k, p in by_group.items() if k[0] == 113 and groups[k][0] == "dev"]
    levels = sorted({v for p in dev for v in p.values()})
    candidates = [0.0, 1.0, *[(a + b) / 2 for a, b in itertools.pairwise(levels)]]

    def objective(t):
        tp = sum(p[1] >= t for p in dev)
        tn = sum(p[0] < t for p in dev)
        return (Fraction(tp + tn, 2 * len(dev)), tn, t)

    threshold = max(candidates, key=objective)
    reported = read(TRANSFER / "summary.json")
    assert threshold == reported["threshold"]
    results = {}
    for partition, by_family in reported["partitions"].items():
        seed_s, split, prior = partition.split("-")
        for family, published in by_family.items():
            pairs = [
                (v[0], v[1])
                for (s, g), v in by_group.items()
                if str(s) == seed_s
                and groups[s, g][0] == split
                and (family == "all" or groups[s, g][1] == family)
                and (prior == "all" or (g in invited) == (prior == "prior"))
            ]
            for level, t in (("native", 0.5), ("calibrated", threshold)):
                stats = recount(pairs, t)
                assert all(stats[k] == v for k, v in published[level].items())
                assert all(
                    stats[k] == published[k]
                    for k in ("groups", "wins", "losses", "ties", "rank_p")
                )
                if level == "calibrated" and family == "all":
                    results[partition] = stats
    return {"matched_prior_scores": matched, "threshold": threshold, "groups": results}


def check_color(threshold):
    labels = {r["sample_id"]: r for r in rows(APPEARANCE / "evaluator/labels.jsonl")}
    responses = rows(APPEARANCE / "responses.jsonl")
    manifest = {(r["sample"], r["color"]): r for r in read(APPEARANCE / "images.json")}
    assert len(responses) == len(manifest) == 2 * len(labels) == 128
    assert read(APPEARANCE / "settings.json") == read(TRANSFER / "runtime.json")
    assert read(APPEARANCE / "evaluator/dataset_meta.json")["seed"] == 1202
    data = defaultdict(dict)
    seen = set()
    families = {}
    for r in responses:
        sid, color = r["sample"], r["color"]
        assert (sid, color) not in seen
        seen.add((sid, color))
        truth = labels[sid]
        assert r["group"] == truth["group_id"] and r["status"] == "ok"
        label = truth["label"]
        assert label == truth["oracle"]["label"]
        key = (r["group"], color)
        assert label not in data[key]
        data[key][label] = r["probabilities"]["close"]
        if label == 0:
            families[key[0]] = (
                "high" if "high" in truth["proposal"]["proposal_kind"] else "short"
            )
        pic = APPEARANCE / color / (sid + ".png")
        assert digest(pic) == r["sha256"] == manifest[sid, color]["sha256"]
        other = "original" if color == "blue" else "blue"
        assert manifest[sid, other]["sha256"] != r["sha256"]
        a, b, c, d = r["rgba"]
        assert [c, b, a, d] == manifest[sid, other]["rgba"]
    results = {}
    transition = Counter()
    for family in ["all", "high", "short"]:
        for color in ["original", "blue"]:
            pairs = [
                (v[0], v[1])
                for (g, c), v in data.items()
                if c == color and family in ("all", families[g])
            ]
            results[family + "-" + color] = {
                "native": recount(pairs, 0.5),
                "transferred": recount(pairs, threshold),
            }
    for g in families:
        signs = []
        for c in ["original", "blue"]:
            v = data[g, c]
            signs.append(str((v[1] > v[0]) - (v[1] < v[0])))
        transition["/".join(signs)] += 1
    return {"partitions": results, "original_to_blue_rank_sign": transition}


if __name__ == "__main__":
    transfer = check_transfer()
    print(
        json.dumps(
            {"transfer": transfer, "appearance": check_color(transfer["threshold"])},
            indent=2,
        )
    )
