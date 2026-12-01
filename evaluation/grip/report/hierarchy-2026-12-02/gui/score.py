"""Count phase decisions, matched changes, and shifts following corrupted advice."""

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def phase(advice):
    return (
        "descend"
        if all(v == "within tolerance" for v in advice.values())
        else "transport"
    )


def answer(body):
    if body.get("status") != "completed":
        return None
    texts = [
        v["text"]
        for item in body["output"]
        if item["type"] == "message"
        for v in item["content"]
        if v["type"] == "output_text"
    ]
    if len(texts) == 1:
        a = json.loads(texts[0]).get("phase")
        if a in ("transport", "descend"):
            return a
    return None


def main():
    trials = json.loads((HERE / "trials.json").read_text())
    requests = json.loads((HERE / "requests.json").read_text())
    rows = [
        json.loads(line) for line in (HERE / "responses.jsonl").read_text().splitlines()
    ]
    outputs = {r["key"]: answer(r["body"]) for r in rows}
    assert len(outputs) == len(rows) and set(outputs) <= requests.keys()
    usage, models, status = Counter(), Counter(), Counter()
    for r in rows:
        body = r["body"]
        status[str(r["status"]), str(body.get("status"))] += 1
        models[str(body.get("model"))] += 1
        for k in ("input_tokens", "output_tokens"):
            usage[k] += (body.get("usage") or {}).get(k, 0)
    scored = []
    for t in trials:
        prediction = {arm: outputs.get(key) for arm, key in t["requests"].items()}
        truth = "descend" if max(abs(t["x"]), abs(t["y"])) <= 9 else "transport"
        scored.append(
            dict(
                index=t["index"],
                x=t["x"],
                y=t["y"],
                truth=truth,
                jev_and=phase(t["actual"]),
                permuted_and=phase(t["permuted"]),
                **prediction,
            )
        )
    conditions = {}
    for arm in ("jev_and", "raw", "jev", "raw_jev", "raw_permuted"):
        advice_arm = "permuted_and" if arm == "raw_permuted" else "jev_and"
        conditions[arm] = {
            "correct": sum(r[arm] == r["truth"] for r in scored),
            "correct_descend_of_4": sum(
                r[arm] == r["truth"] == "descend" for r in scored
            ),
            "correct_transport_of_12": sum(
                r[arm] == r["truth"] == "transport" for r in scored
            ),
            "missing": sum(r[arm] is None for r in scored),
            "advice_wrong": sum(r[advice_arm] != r["truth"] for r in scored),
            "advice_errors_corrected": sum(
                r[arm] == r["truth"] != r[advice_arm] for r in scored
            ),
            "correct_advice_overridden_to_wrong": sum(
                r[arm] is not None and r[arm] != r["truth"] == r[advice_arm]
                for r in scored
            ),
        }
    pairs = {}
    for base, compare in (
        ("raw", "raw_jev"),
        ("raw_permuted", "raw_jev"),
        ("jev_and", "jev"),
    ):
        pairs[base + "_to_" + compare] = {
            "gains": [
                r["index"]
                for r in scored
                if r[base] is not None and r[base] != r["truth"] == r[compare]
            ],
            "losses": [
                r["index"]
                for r in scored
                if r[compare] is not None and r[compare] != r["truth"] == r[base]
            ],
        }
    summary = dict(
        unique_requests=len(requests),
        returned=len(rows),
        models=models,
        usage=usage,
        http_and_response_status={f"{k[0]}_{k[1]}": v for k, v in status.items()},
        usd_upper_estimate=(2 * usage["input_tokens"] + 10 * usage["output_tokens"])
        / 1e6,
        conditions=conditions,
        paired=pairs,
        moved_judgment_changed=sum(t["actual"] != t["permuted"] for t in trials),
    )
    for name, obj in (("summary.json", summary), ("scored.json", scored)):
        (HERE / name).write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
