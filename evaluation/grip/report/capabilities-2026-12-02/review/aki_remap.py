"""Reconstruct two-button demonstration targets from actual query text."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "remap"


def load(name):
    rows = [json.loads(line) for line in (ROOT / name).read_text().splitlines()]
    by_id = {tuple(row["id"]): row for row in rows}
    assert len(rows) == len(by_id)
    return by_id


def run():
    inputs, raw = load("inputs.jsonl"), load("raw.jsonl")
    assert inputs.keys() == raw.keys() and len(inputs) == 160
    controls = {}
    pairs = defaultdict(list)
    stats = Counter()
    for key, req in inputs.items():
        response = raw[key]["raw"]
        assert not response["usage"].get("truncated")
        ans = response["answers"]["button"]
        assert ans["choice"] == max(ans["probabilities"], key=ans["probabilities"].get)
        assert list(ans["probabilities"]) == req["options"]
        match = re.search(r"Operator now says (\w+)\.$", req["state"])
        assert match is not None
        query = match[1]
        demonstrations = re.findall(
            r"Operator said (\w+)\. Button pressed: ([^\.]+)\.", req["state"]
        )
        signature = (query, tuple(req["options"]))
        if not demonstrations:
            assert signature not in controls
            controls[signature] = ans["choice"]
            continue
        assert len(dict(demonstrations)) == 2
        gold = dict(demonstrations)[query]
        assert gold == req["gold"]
        order = tuple(word for word, _ in demonstrations)
        pair_key = (*signature, order)
        pairs[pair_key].append((ans["choice"], gold))
        stats["lookup_correct"] += gold == ans["choice"]
        stats["copy_last_correct"] += gold == demonstrations[-1][1]
        stats["query_first_correct" if order[0] == query else "query_last_correct"] += (
            gold == ans["choice"]
        )
    for (query, options, _), observed in pairs.items():
        assert len(observed) == 2 and {v for _, v in observed} == set(options)
        stats["pairs_reversed_correct"] += all(a == g for a, g in observed)
        stats["no_demo_correct_same_targets"] += sum(
            g == controls[query, options] for _, g in observed
        )
    return {"distinct_controls": len(controls), "mapping_pairs": len(pairs), **stats}


if __name__ == "__main__":
    (HERE / "aki_remap.json").write_text(json.dumps(run(), indent=2) + "\n")
