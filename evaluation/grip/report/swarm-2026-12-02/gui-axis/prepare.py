"""Construct the factorial fixed input conditions."""

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
GUI = HERE.parent / "gui"
source = next(
    s["state"]
    for s in json.loads((GUI / "scenes.json").read_text())
    if s["id"] == "negative_x-00"
)
questions = {
    r["order"]: r["request"]["questions"]
    for r in json.loads((GUI / "requests.json").read_text())
    if r["id"] == "negative_x-00" and r["arm"] == "xy"
}
rows = []
for axis in ("x", "y"):
    for sign in (-1, 1):
        for mm in (8.5, 9.5):
            state = source.copy()
            offsets = [-0.5, -0.5]
            offsets[axis == "y"] = sign * mm
            state["goal_minus_block_xy_mm"] = offsets
            for view in ("full", "minimal"):
                obs = (
                    state
                    if view == "full"
                    else {
                        k: state[k]
                        for k in ("goal_minus_block_xy_mm", "tolerance_mm_rad")
                    }
                )
                for order in (0, 1):
                    rows.append(
                        {
                            "axis": axis,
                            "sign": sign,
                            "mm": mm,
                            "view": view,
                            "order": order,
                            "state": json.dumps(obs, separators=(",", ":")),
                            "questions": questions[order],
                        }
                    )
random.Random(120202).shuffle(rows)
(HERE / "requests.json").write_text(json.dumps(rows, indent=2) + "\n")
