"""Compare single-image scores on the same cross-layout grasp pairs."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT.parents[1] / "fixtures/pilot-113"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    raw = rows(ROOT / "grip/responses.jsonl")
    close = {
        r["sample_id"]: r
        for r in rows(ROOT / "transfer/trials.jsonl")
        if r["seed"] == 113 and r["split"] == "eval"
    }
    single = {r["ids"][0]: r for r in raw if r["mode"] == "single"}
    pairs = defaultdict(list)
    for r in raw:
        if r["mode"] == "relative":
            pairs[tuple(sorted(r["ids"]))].append(r)
    assert len(close) == len(single) == 80 and len(pairs) == 40
    by_axis = defaultdict(lambda: defaultdict(Counter))
    details = []
    for _, entries in sorted(pairs.items()):
        a, b = entries
        assert a["ids"] == b["ids"][::-1]
        p, n = a["ids"] if a["truth"] == "first" else b["ids"]
        assert (
            close[p]["label"] == 1
            and close[n]["label"] == 0
            and close[p]["group"] != close[n]["group"]
        )
        for id_ in [p, n]:
            checksum = sha256(
                (FIX / "observation/images" / (id_ + ".png")).read_bytes()
            ).hexdigest()
            assert close[id_]["sha256"] == single[id_]["sha256"][0] == checksum
            assert all(r["sha256"][r["ids"].index(id_)] == checksum for r in entries)
        success_score = [
            single[k]["answer"]["probabilities"]["success"] for k in [p, n]
        ]
        close_score = [close[k]["probabilities"]["close"] for k in [p, n]]
        performance = {}
        for mode, (positive, negative) in [
            ("single_success", success_score),
            ("single_close", close_score),
        ]:
            performance[mode] = (
                "win"
                if positive > negative
                else "loss"
                if negative > positive
                else "tie"
            )
        successes = sum(r["truth"] == r["answer"]["choice"] for r in entries)
        performance["forced"] = ["loss", "inconsistent", "win"][successes]
        for category in [a["family"], "all"]:
            for mode, outcome in performance.items():
                by_axis[category][mode][outcome] += 1
        details.append(
            {
                "block": a["block"],
                "family": a["family"],
                "positive": p,
                "negative": n,
                "success_scores": success_score,
                "close_scores": close_score,
                "outcomes": performance,
            }
        )
    print(json.dumps({"counts": by_axis, "pairs": details}, indent=2))


if __name__ == "__main__":
    main()
