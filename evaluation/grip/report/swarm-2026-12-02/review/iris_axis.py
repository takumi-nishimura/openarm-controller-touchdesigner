"""Validate axis conditions and derive expected answers from the actual state arrays."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "gui-axis"


def run():
    for line in (WORK / "prereg.sha256").read_text().splitlines():
        value, path = line.split(maxsplit=1)
        assert sha256((WORK / path).read_bytes()).hexdigest() == value
    req = json.loads((WORK / "requests.json").read_text())
    raw = [
        json.loads(line) for line in (WORK / "responses.jsonl").read_text().splitlines()
    ]
    index = {r["index"]: r for r in raw}
    assert len(req) == len(raw) == len(index) == 32
    original = next(
        r["state"]
        for r in json.loads((ROOT / "gui/scenes.json").read_text())
        if r["id"] == "negative_x-00"
    )
    old_questions = {
        r["order"]: r["request"]["questions"]
        for r in json.loads((ROOT / "gui/requests.json").read_text())
        if r["arm"] == "xy" and r["id"] == "negative_x-00"
    }
    seen = set()
    table = defaultdict(list)
    for i, r in enumerate(req):
        s = json.loads(r["state"])
        assert r["questions"] == old_questions[r["order"]]
        keys = list(r["questions"]["button"]["criteria"])
        assert (
            keys
            == list(old_questions[0]["button"]["criteria"])[
                :: 1 if not r["order"] else -1
            ]
        )
        xy = s["goal_minus_block_xy_mm"]
        axis = ["x", "y"][abs(xy[1]) > abs(xy[0])]
        idx = ["x", "y"].index(axis)
        signed = xy[idx]
        assert xy[1 - idx] == -0.5 and abs(signed) == r["mm"] and axis == r["axis"]
        assert (1 if signed > 0 else -1) == r["sign"] and s["tolerance_mm_rad"] == [
            9.0,
            0.08,
        ]
        if r["view"] == "full":
            assert s == {**original, "goal_minus_block_xy_mm": xy}
        else:
            assert set(s) == {"goal_minus_block_xy_mm", "tolerance_mm_rad"}
        ident = (r["view"], axis, signed, r["order"])
        assert ident not in seen
        seen.add(ident)
        truth = max(map(abs, xy)) <= s["tolerance_mm_rad"][0]
        result = index[i]["result"]
        answer = result["answers"]["button"]
        assert not result["usage"].get("truncated")
        assert answer["choice"] == max(keys, key=answer["probabilities"].get)
        key = f"{r['view']}/{axis}/{r['sign']}"
        table[key].append(
            {
                "mm": abs(signed),
                "order": r["order"],
                "correct": truth == (answer["choice"] == "within tolerance"),
            }
        )
    expected = json.loads((WORK / "summary.json").read_text())
    for k, entries in table.items():
        assert (
            sum(r["correct"] for r in entries)
            == expected["cells"][k]["correct_of_four"]
        )
        assert [
            all(r["correct"] for r in entries if r["order"] == o) for o in (0, 1)
        ] == expected["cells"][k]["both_endpoints_by_order"]
    for v in ("full", "minimal"):
        for o in (0, 1):
            assert (
                sum(
                    r["correct"]
                    for k, t in table.items()
                    if k.startswith(v + "/")
                    for r in t
                    if r["order"] == o
                )
                == expected["correct_of_eight_by_order"][f"{v}/order{o}"]
            )
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    run()
