"""Score held numeric boundaries simultaneously for both answer orders."""

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
req = json.loads((HERE / "requests.json").read_text())
res = [json.loads(s) for s in (HERE / "responses.jsonl").read_text().splitlines()]
assert len(req) == len(res) == 32
cells = defaultdict(dict)
order_correct = defaultdict(int)
for i, (r, a) in enumerate(zip(req, res, strict=True)):
    assert a["index"] == i
    ans = a["result"]["answers"]["button"]
    assert not a["result"]["usage"].get("truncated")
    opts = r["questions"]["button"]["criteria"]
    assert set(opts) == set(ans["probabilities"]) and ans["choice"] == max(
        opts, key=ans["probabilities"].__getitem__
    )
    expect = "within tolerance" if r["mm"] == 8.5 else "outside tolerance"
    k = (r["view"], r["axis"], r["sign"])
    slot = (r["order"], r["mm"])
    assert slot not in cells[k]
    cells[k][slot] = ans["choice"] == expect
    order_correct[f"{r['view']}/order{r['order']}"] += ans["choice"] == expect
result = {}
for (view, axis, sign), answers in sorted(cells.items()):
    assert len(answers) == 4
    result[f"{view}/{axis}/{sign}"] = {
        "correct_of_four": sum(answers.values()),
        "both_endpoints_by_order": [
            all(answers[o, mm] for mm in (8.5, 9.5)) for o in range(2)
        ],
    }
print(
    json.dumps({"cells": result, "correct_of_eight_by_order": order_correct}, indent=2)
)
