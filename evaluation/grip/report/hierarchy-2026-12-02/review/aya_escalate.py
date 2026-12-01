"""Verify lower-confidence routing, native choices and upper request latency medians."""

import hashlib
import json
import random
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "escalate"
FB = HERE.parent / "feedback"


def lines(p):
    return list(map(json.loads, p.read_text().splitlines()))


def main():
    labels = {
        r["sample"]: bool(r["label"])
        for r in json.loads((FB / "post.json").read_text())
    }
    lower = {
        r["sample"]: r["result"]["answers"]["result"]
        for r in lines(FB / "detections.jsonl")
        if (r["view"], r["order"]) == ("post", 0)
    }
    scores = {s: row["probabilities"]["held"] for s, row in lower.items()}
    d1 = {s: row["choice"] == "held" for s, row in lower.items()}
    assert all(d1[s] == (p >= 0.5) for s, p in scores.items())
    idx = sorted(
        scores,
        key=lambda s: (abs(scores[s] - 0.5), hashlib.sha256(s.encode()).hexdigest()),
    )
    image, advice = {}, {}
    latency = {"image": [], "advice": []}
    requests = {
        (r["sample"], r["arm"]): r
        for r in json.loads((DIR / "requests.json").read_text())
    }
    cost = 0
    for r in lines(DIR / "responses.jsonl"):
        b = r["body"]
        assert b["status"] == "completed" and b["service_tier"] == "default"
        s, a = r["sample"], r["arm"]
        req = requests[s, a]
        assert (
            hashlib.sha256((FB / "post" / (s + ".png")).read_bytes()).hexdigest()
            == req["sha256"]
        )
        pred = json.loads(
            next(
                c["text"]
                for m in b["output"]
                for c in m.get("content", [])
                if c["type"] == "output_text"
            )
        )["outcome"]
        (image if a == "image" else advice)[s] = pred == "held"
        latency[a].append(r["duration_s"])
        cost += 2 * b["usage"]["input_tokens"] + 10 * b["usage"]["output_tokens"]
    rng_set = set(random.Random(1207).sample(sorted(scores), 32))
    assert set(image) == set(advice) == set(scores) == set(labels)

    def routed(ids):
        return {s: image[s] if s in ids else d1[s] for s in labels}

    stats = {}
    for k, v in {
        "d1": d1,
        "image": image,
        "advice": advice,
        "uncertainty": routed(idx[:32]),
        "random": routed(rng_set),
    }.items():
        stats[k] = {
            "correct": sum(pred == labels[s] for s, pred in v.items()),
            "tp": sum(pred and labels[s] for s, pred in v.items()),
            "fp": sum(pred and not labels[s] for s, pred in v.items()),
        }
    ref = json.loads((DIR / "summary.json").read_text())
    assert stats == ref["results"] and cost / 1e6 == round(ref["estimated_usd"], 8)
    med = {a: median(v) for a, v in latency.items()}
    assert med == ref["median_s"]
    parts = {}
    for name, ss in [
        ("escalated_low_confidence", idx[:32]),
        ("retained_high_confidence", idx[32:]),
    ]:
        parts[name] = {
            "held": sum(labels[s] for s in ss),
            "lower_errors": sum(d1[s] != labels[s] for s in ss),
            "upper_errors": sum(image[s] != labels[s] for s in ss),
            "n": len(ss),
            "min_selected_choice_score": min(lower[s]["confidence"] for s in ss),
            "max_selected_choice_score": max(lower[s]["confidence"] for s in ss),
        }
    (HERE / "aya_escalate.json").write_text(
        json.dumps(
            {
                "counts": stats,
                "confidence_halves": parts,
                "fallback_cost_usd_128": cost / 1e6,
                "median_seconds_per_upper_request_in_four_concurrent_calls": med,
                "random_32_expected_correct": (
                    stats["d1"]["correct"] + stats["image"]["correct"]
                )
                / 2,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
