"""Independently score the feedback study from fixed labels, image hashes and raw outputs."""

import hashlib
import itertools
import json
import subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEED = HERE.parent / "feedback"
GRID = "evaluation/grip/report/swarm-2026-12-02/grid"
REV = "928dc5bd985cd42c2b7393df2cf99b7a559901b4"


def fixed(name):
    return subprocess.check_output(["git", "show", f"{REV}:{GRID}/{name}"], cwd=HERE)


def lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def main():
    oracle = {
        r["sample"]: r["oracle"]["label"] for r in json.loads(fixed("oracle.json"))
    }
    post = {r["sample"]: r for r in json.loads((FEED / "post.json").read_bytes())}
    assert (
        len(post) == len(oracle) == 64
        and {s: r["label"] for s, r in post.items()} == oracle
    )
    hashes = {}
    for s, r in post.items():
        sha = digest((FEED / "post" / f"{s}.png").read_bytes())
        assert r["sha256"] == sha
        hashes[s] = (digest(fixed(f"original/{s}.png")), sha)
    lower = {}
    for r in lines(FEED / "detections.jsonl"):
        s, v, o = r["sample"], r["view"], r["order"]
        assert r["sha256"] == list(hashes[s] if v == "before_after" else hashes[s][1:])
        k = (s, v, o)
        assert k not in lower
        ans = r["result"]["answers"]["result"]
        assert ans["probabilities"][ans["choice"]] == max(ans["probabilities"].values())
        lower[k] = ans["choice"]
    assert len(lower) == 256
    before = {
        r["sample"]: "held"
        if r["probabilities"]["close"] >= 0.5696430902105154
        else "missed"
        for r in map(json.loads, fixed("responses.jsonl").splitlines())
    }
    upper = {}
    costs = 0
    for r in lines(FEED / "upper.jsonl"):
        b = r["body"]
        assert (
            b["status"] == "completed"
            and b["service_tier"] == "default"
            and b["model"] == "gpt-6-sol"
            and b["reasoning"]["effort"] == "low"
        )
        msgs = [
            json.loads(c["text"])["action"]
            for m in b["output"]
            if m["type"] == "message"
            for c in m["content"]
            if c["type"] == "output_text"
        ]
        assert len(msgs) == 1
        upper[r["report"], r["retries"]] = msgs[0]
        costs += 2 * b["usage"]["input_tokens"] + 10 * b["usage"]["output_tokens"]
    assert len(upper) == 6
    branches = {}
    for v, o in itertools.product(["post", "before_after"], range(2)):
        branches[f"{v}-{o}"] = {s: lower[s, v, o] for s in oracle}
    branches.update(
        pre=before,
        oracle={s: "held" if truth else "missed" for s, truth in oracle.items()},
        unavailable=dict.fromkeys(oracle, "unavailable"),
    )
    expected = json.loads((FEED / "summary.json").read_text())
    totals = {}
    for branch, by_sample in branches.items():
        n = Counter(correct=0, total=0, empty_transfer=0, missed_transfer=0)
        for s, t in oracle.items():
            for retries in [0, 1]:
                action = upper[by_sample[s], retries]
                n["total"] += 1
                n["correct"] += action == (
                    "transfer" if t else ["ask_for_help", "retry"][retries]
                )
                n["empty_transfer"] += action == "transfer" and not t
                n["missed_transfer"] += action != "transfer" and bool(t)
        assert dict(n) == expected["results"][branch]
        totals[branch] = n
    assert abs(expected["estimated_usd"] - costs / 1e6) < 1e-10
    result = {
        "source_revision": REV,
        "distinct_post_hashes": len({h[1] for h in hashes.values()}),
        "checked_detections": len(lower),
        "matched_summary": totals,
        "upper_unique_calls": len(upper),
        "estimated_usd": costs / 1e6,
    }
    (HERE / "verify_feedback.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
