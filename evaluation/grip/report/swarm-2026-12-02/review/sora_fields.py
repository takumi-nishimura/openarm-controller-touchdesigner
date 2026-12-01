"""Verify scalar and joint numeric judgments using their serialized inputs."""

import json
import subprocess
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "gui-fields"
subprocess.run(
    ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=root, check=True
)
plan = json.loads((root / "requests.json").read_text())
res = [json.loads(s) for s in (root / "responses.jsonl").read_text().splitlines()]
assert len(plan) == len(res) == 80
answers = {}
for r, a in zip(plan, res, strict=True):
    arm, order = r["arm"], r["order"]
    assert (arm, order, r["id"]) == (a["arm"], a["order"], a["id"]) and a[
        "error"
    ] is None
    q = r["request"]["questions"]["button"]
    assert list(q["criteria"]) == (
        ["within tolerance", "outside tolerance"]
        if order == 0
        else ["outside tolerance", "within tolerance"]
    )
    state = json.loads(r["request"]["state"])
    axes = [k.removeprefix("goal_minus_block_").removesuffix("_mm") for k in state]
    assert all(
        k == f"goal_minus_block_{axis}_mm" for k, axis in zip(state, axes, strict=True)
    )
    if arm == "scalar":
        assert (
            len(axes) == 1
            and "Its absolute value must be within 9 mm" in q["instructions"]
        )
        key = (axes[0], order, *state.values())
    else:
        assert (
            "".join(axes) == arm
            and "Both absolute horizontal offsets must be within 9 mm"
            in q["instructions"]
        )
        key = (
            arm,
            order,
            state["goal_minus_block_x_mm"],
            state["goal_minus_block_y_mm"],
        )
    assert key not in answers
    ans = a["result"]["answers"]["button"]
    assert ans["choice"] == max(
        ans["probabilities"], key=ans["probabilities"].__getitem__
    )
    answers[key] = ans["choice"] == "within tolerance"
n = defaultdict(Counter)
strict = Counter()
order_effect = 0
values = (-9.4, -8.6, 8.6, 9.4)
for x, y in product(values, repeat=2):
    truth = abs(x) <= 9 and abs(y) <= 9
    kind = ("X" if abs(x) > 9 else "I") + ("X" if abs(y) > 9 else "I")
    for arm in ("xy", "yx", "composed"):
        outcomes = []
        for o in range(2):
            if arm == "composed":
                decision = answers["x", o, x] and answers["y", o, y]
            else:
                decision = answers[arm, o, x, y]
            outcomes.append(decision == truth)
            n[arm][kind] += decision == truth
        strict[arm] += all(outcomes)
    order_effect += sum(
        answers["xy", o, x, y] != answers["yx", o, x, y] for o in range(2)
    )
print(
    json.dumps(
        {
            "correct_per_category_of_8": n,
            "states_correct_both_orders_of_16": strict,
            "source_field_order_disagreements_of_32": order_effect,
        },
        indent=2,
    )
)
