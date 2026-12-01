"""Check the fixed trial roster, paired states, physical outcomes and image hashes."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def score(root):
    summary: dict[str, Any] = {
        "pairs": [],
        "d1_plus_static_minus": 0,
        "static_plus_d1_minus": 0,
    }
    for i in range(12):
        pair: dict[str, Any] = {"index": i}
        initial = None
        for arm in ("static", "servo"):
            base = root / f"{i:02}-{arm}"
            r = json.loads((base / "episode.json").read_bytes())
            with np.load(base / "trajectory.npz") as tr:
                first = tr["state"][0]
                assert (
                    hashlib.sha256(first.tobytes()).hexdigest()
                    == r["initial_state_sha256"]
                )
                if initial is None:
                    initial = first
                else:
                    np.testing.assert_array_equal(first, initial)
                assert list(dict.fromkeys(tr["phase"])) == [
                    "initial",
                    *[f"align-{j}" for j in range(5)],
                    "descend",
                    "close",
                    "lift",
                    "hold",
                ]
            assert len(r["observations"]) == 5
            for obs in r["observations"]:
                assert (
                    hashlib.sha256((base / obs["image"]).read_bytes()).hexdigest()
                    == obs["sha256"]
                )
                delta = np.array(obs["applied_delta_xy_m"])
                assert np.linalg.norm(delta) <= 0.01200001
                if arm == "static":
                    np.testing.assert_array_equal(delta, np.zeros(2))
            p = r["physical"]
            hold = p["hold_samples"]
            assert len(hold) == 40
            end = hold[-1]
            held = bool(
                p["object_rise_m"] >= 0.025
                and min(h["clearance_m"] for h in hold) >= 0.015
                and not end["support"]
                and min(end["forces_n"]) >= 0.10
                and sum(h["bilateral"] for h in hold) >= 32
                and p["relative_drift_m"] <= 0.025
            )
            assert held == p["held"]
            pair[arm] = {
                "held": held,
                "rise_mm": p["object_rise_m"] * 1000,
                "bilateral_fraction": p["bilateral_fraction"],
            }
        summary["pairs"].append(pair)
        summary["d1_plus_static_minus"] += (
            pair["servo"]["held"] and not pair["static"]["held"]
        )
        summary["static_plus_d1_minus"] += (
            pair["static"]["held"] and not pair["servo"]["held"]
        )
    summary["holds"] = {
        arm: sum(p[arm]["held"] for p in summary["pairs"])
        for arm in ("servo", "static")
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(score(args.trials), indent=2) + "\n")
