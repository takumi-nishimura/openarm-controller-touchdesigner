"""Decode compositional requests without relying on evaluator-provided gold."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "remap/composition"
DEMO = re.compile(r"Operator said (\w+) (\w+)\. Button pressed: X([+-])(\d+)mm\.")


def read(name):
    rows = [json.loads(line) for line in (BASE / name).read_text().splitlines()]
    table = {tuple(r["id"]): r for r in rows}
    assert len(table) == len(rows) == 640
    return table


def run():
    cases, raw = read("inputs.jsonl"), read("raw.jsonl")
    assert cases.keys() == raw.keys()
    stats = Counter()
    pairs = defaultdict(list)
    for key, row in cases.items():
        model = raw[key]["raw"]
        ans = model["answers"]["button"]
        choice = ans["choice"]
        assert choice == max(ans["probabilities"], key=ans["probabilities"].get)
        assert list(ans["probabilities"]) == row["options"] and not model["usage"].get(
            "truncated"
        )
        clause, body = row["state"].split("\n", 1)
        demos = DEMO.findall(body)
        match = re.search(r"Operator now says (\w+) (\w+)\.$", body)
        assert match is not None
        words = match.groups()
        arm = key[0]
        stats[arm + "_inferences"] += 1
        prev = [f"X{sign}{n}mm" for _, _, sign, n in demos]
        if arm == "full":
            # The direct lookup provides the same answer as composing consistent factors.
            lookup = [
                v for d, v in zip(demos, prev, strict=True) if tuple(d[:2]) == words
            ]
            assert len(lookup) == 1 and lookup[0] == row["gold"]
            stats["full_correct"] += choice == lookup[0]
        else:
            assert len(prev) == 2 and words not in [tuple(d[:2]) for d in demos]
            for factor in (0, 1):
                if arm == "partial" and (
                    clause.startswith("The first word selects the direction")
                    != (factor == 0)
                ):
                    continue
                direction = [d[2] for d in demos if d[factor] == words[factor]]
                dist = [d[3] for d in demos if d[1 - factor] == words[1 - factor]]
                assert len(direction) == len(dist) == 1
                gold = f"X{direction[0]}{dist[0]}mm"
                assert gold == row["gold_per_role"][factor] and gold not in prev
                stats[arm + "_scored"] += 1
                stats[arm + "_correct"] += choice == gold
                if arm == "partial":
                    assert gold == row["gold"]
                    pairs[body, tuple(row["options"])].append((choice, gold))
                    stats["partial_selected_shown"] += choice in prev
                    stats["partial_selected_last"] += choice == prev[-1]
                    stats["partial_selected_first"] += choice == prev[0]
                    stats[f"role_{factor}_correct"] += choice == gold
    for vals in pairs.values():
        assert len(vals) == len({g for _, g in vals}) == 2
        stats["partial_pairs"] += 1
        stats["partial_both_correct"] += all(c == g for c, g in vals)
        stats["partial_same_prediction"] += vals[0][0] == vals[1][0]
    return stats


if __name__ == "__main__":
    (HERE / "aki_composition.json").write_text(json.dumps(run(), indent=2) + "\n")
