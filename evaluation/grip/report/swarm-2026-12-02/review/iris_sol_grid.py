"""Audit two-image API outputs and their local comparator from raw records."""

import json
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

P = Path(__file__).resolve().parent.parent
SOL = P / "sol-grid"


def data(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def audit():
    for path in [SOL, P / "d1-grid-pairs"]:
        for line in (path / "prereg.sha256").read_text().splitlines():
            expected, file = line.split(maxsplit=1)
            assert expected == sha256((path / file).read_bytes()).hexdigest()
    plan = data(SOL / "requests.json")
    source = {r["sample"]: r for r in data(P / "grid/oracle.json")}
    api = lines(SOL / "responses.jsonl")
    local = lines(P / "d1-grid-pairs/responses.jsonl")
    assert len(plan) == len(api) == len(local) == 192
    assert len({r["id"] for r in api}) == len(api)
    q = {r["index"]: r for r in api}
    natives = {r["index"]: r for r in local}
    cost = 0
    tokens = Counter()
    by_pair = defaultdict(dict)
    for i, req in enumerate(plan):
        first, second = req["ids"]
        sid, sjd = source[first], source[second]
        assert sid["group"] == sjd["group"] == req["group"]
        for name, expected in zip(req["ids"], req["sha256"], strict=True):
            assert (
                sha256((P / "grid/original" / (name + ".png")).read_bytes()).hexdigest()
                == expected
            )
        labels = sid["oracle"]["label"], sjd["oracle"]["label"]
        if sum(labels) == 1:
            assert sid["z"] == sjd["z"] and sid["x"] != sjd["x"]
            gold = "first" if labels[0] else "second"
            kind = "mixed"
        else:
            assert (
                sid["x"] == sjd["x"] and sid["z"] != sjd["z"] and req["mode"] == "four"
            )
            gold = kind = "both" if labels[0] else "neither"
        row = q[i]
        assert (
            row["status"] == 200
            and row["response_status"] == "completed"
            and row["model"] == "gpt-6-sol"
            and row["service_tier"] == "default"
        )
        extracted = [
            json.loads(c["text"])
            for o in row["output"]
            if o["type"] == "message"
            for c in o["content"]
            if c["type"] == "output_text"
        ]
        assert extracted == [{"choice": row["choice"]}]
        u = row["usage"]
        assert u["input_tokens"] + u["output_tokens"] == u["total_tokens"]
        for token_key in ("input_tokens", "output_tokens", "total_tokens"):
            tokens[token_key] += u[token_key]
        micro = 2 * u["input_tokens"] + 10 * u["output_tokens"]
        assert Decimal(str(row["estimated_usd"])) * 1_000_000 == micro
        cost += micro
        native = natives[i]
        assert all(native[k] == v for k, v in req.items())
        native_choice = native["result"]["answers"]["grasp"]["choice"]
        key = (req["mode"] + "/" + kind, tuple(sorted(req["ids"])))
        ordered = tuple(req["ids"])
        assert ordered not in by_pair[key]
        by_pair[key][ordered] = (row["choice"] == gold, native_choice == gold)
    results = defaultdict(Counter)
    for (condition, ids), answers in by_pair.items():
        assert set(answers) == {ids, ids[::-1]}
        s, d = zip(*answers.values(), strict=True)
        cell = results[condition]
        cell["pairs"] += 1
        cell["sol_individual"] += sum(s)
        cell["d1_individual"] += sum(d)
        cell["sol_both_orders"] += all(s)
        cell["d1_both_orders"] += all(d)
        cell["both_models_both_orders"] += all(s) and all(d)
    print(
        json.dumps(
            {"counts": results, "tokens": tokens, "estimated_usd": cost / 1_000_000},
            indent=2,
        )
    )


if __name__ == "__main__":
    audit()
