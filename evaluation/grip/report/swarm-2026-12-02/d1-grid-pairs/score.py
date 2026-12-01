"""Count strict order-consistent decisions against the physical oracle."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def main():
    requests = json.loads((HERE.parent / "sol-grid/requests.json").read_text())
    raw = [
        json.loads(line) for line in (HERE / "responses.jsonl").read_text().splitlines()
    ]
    physics = {
        r["sample"]: r
        for r in json.loads((HERE.parent / "grid/oracle.json").read_text())
    }
    pairs = defaultdict(list)
    choices = defaultdict(Counter)
    order_scores = defaultdict(Counter)
    latency = []
    for index, (req, obs) in enumerate(zip(requests, raw, strict=True)):
        assert obs["index"] == index and all(obs[k] == v for k, v in req.items())
        p, q = [physics[s] for s in req["ids"]]
        assert obs["group"] == p["group"] == q["group"]
        y = p["oracle"]["label"], q["oracle"]["label"]
        truth = {(0, 0): "neither", (1, 1): "both", (1, 0): "first", (0, 1): "second"}[
            y
        ]
        mix = truth in ("first", "second")
        kind = "mixed" if mix else truth
        mode = obs["mode"]
        assert mode == "four" or mix
        key = mode + "/" + kind
        a = obs["result"]["answers"]["grasp"]
        assert max(a["probabilities"], key=a["probabilities"].get) == a["choice"]
        choices[key][a["choice"]] += 1
        order_scores[key]["questions"] += 1
        order_scores[key]["correct"] += truth == a["choice"]
        latency.append(obs["elapsed_ms"])
        pairs[key, tuple(sorted(req["ids"]))].append((req["ids"], truth == a["choice"]))
    results = defaultdict(Counter)
    for (key, _), pair in pairs.items():
        (ids1, correct1), (ids2, correct2) = pair
        assert ids1 == ids2[::-1]
        score = ["neither_order", "one_order", "both_orders"][correct1 + correct2]
        results[key][score] += 1
        results[key]["pairs"] += 1
    print(
        json.dumps(
            {
                "counts": results,
                "choices": choices,
                "individual": order_scores,
                "median_ms": median(latency),
                "valid": len(raw),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
