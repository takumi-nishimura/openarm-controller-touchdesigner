"""Verify frozen image pairs against physical labels and reconstruct both-order accuracy."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

here = Path(__file__).resolve().parent.parent
dataset = here.parents[1] / "fixtures/pilot-113"
exp = here / "grip"


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


prereg = json.loads((exp / "preregistration.json").read_text())
for name, value in prereg["sha256"].items():
    assert digest(here.parents[3] / name) == value
splits = json.loads((dataset / "evaluator/splits.json").read_text())
labels = {
    r["sample_id"]: r
    for r in lines(dataset / "evaluator/labels.jsonl")
    if splits[r["group_id"]] == "eval"
}
assert len(labels) == 80
images = {sid: digest(dataset / "observation/images" / f"{sid}.png") for sid in labels}
trials = lines(exp / "trials.jsonl")
responses = lines(exp / "responses.jsonl")
assert len(trials) == len(responses) == 320
assert len({(r["mode"], tuple(r["ids"])) for r in trials}) == 320
counts = defaultdict(Counter)
pairs = defaultdict(dict)
marginal = defaultdict(Counter)
for i, (t, r) in enumerate(zip(trials, responses, strict=True)):
    assert {k: r[k] for k in t} == t and i == r["index"]
    mode, ids = t["mode"], t["ids"]
    assert [images[s] for s in ids] == t["sha256"]
    y = tuple(labels[s]["label"] for s in ids)
    observed = r["answer"]["choice"]
    assert observed == max(
        r["answer"]["probabilities"], key=r["answer"]["probabilities"].get
    )
    correct = {
        (0,): "failure",
        (1,): "success",
        (0, 0): "neither",
        (1, 1): "both",
        (0, 1): "second",
        (1, 0): "first",
    }[y]
    assert correct == r["truth"]
    counts[mode][observed] += 1
    marginal[mode].update(ids)
    if len(ids) == 2:
        a, b = [labels[s] for s in ids]
        assert a["group_id"] != b["group_id"]
        family = {v["proposal"]["proposal_kind"].split("_")[1] for v in (a, b)}
        assert len(family) == 1
        key = (
            mode,
            family.pop(),
            "mixed" if sum(y) == 1 else correct,
            tuple(sorted(ids)),
        )
        pairs[key][tuple(ids)] = observed == correct
assert all(len(c) == 80 and len(set(c.values())) == 1 for c in marginal.values())
tallies = defaultdict(lambda: [0, 0])
for (mode, axis, kind, ids), orders in pairs.items():
    assert set(orders) == {ids, ids[::-1]}
    out = tallies[f"{mode}/{axis}/{kind}"]
    out[0] += all(orders.values())
    out[1] += 1
print(
    json.dumps(
        {
            "responses": counts,
            "both_orders_correct_total": tallies,
            "distinct_images": len(images),
        },
        indent=2,
    )
)
