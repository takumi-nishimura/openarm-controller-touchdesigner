"""Replay physical trajectories and verify selected actions from raw monitor evidence."""

import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "recovery"
spec = importlib.util.spec_from_file_location("replay", DIR / "simulate.py")
assert spec is not None and spec.loader is not None
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)


def records(name):
    return {r["i"]: r for r in map(json.loads, (DIR / name).read_text().splitlines())}


def main():
    initial, retry, choices = [
        records(n) for n in ["capture.jsonl", "retries.jsonl", "decisions.jsonl"]
    ]
    upper = {}
    for r in map(
        json.loads, (DIR.parent / "feedback/upper.jsonl").read_text().splitlines()
    ):
        if r["retries"] == 1:
            value = next(
                c["text"]
                for m in r["body"]["output"]
                for c in m.get("content", [])
                if c["type"] == "output_text"
            )
            upper[r["report"]] = json.loads(value)["action"]
    model, c = sim.build_eval_scene(sim.CFG)
    ctl = sim.RightArmController(model, c, open_finger_rad=sim.CFG.open_finger_rad)
    flags = {}
    for i in range(20):
        row = initial[i]
        png = DIR / f"post/{i:02}.png"
        assert hashlib.sha256(png.read_bytes()).hexdigest() == row["rgb_sha256"]
        before = sim.load_state_snapshot(DIR / f"states/{i:02}-initial.npz")
        data = sim.restore_integration_state(model, before)
        predicted = sim.attempt(model, c, ctl, data, np.array(row["target"]))
        assert predicted == row["first"]
        stop = sim.capture_integration_state(model, data, sim.CFG)
        saved = sim.load_state_snapshot(DIR / f"states/{i:02}-post.npz")
        assert (
            np.array_equal(stop.state, saved.state)
            and hashlib.sha256(stop.state.tobytes()).hexdigest()
            == retry[i]["verified_post_sha"]
        )
        forces = sim.oracle.inspect_contacts(model, data, c)
        assert {k: forces[k] for k in row["sensors"]} == row["sensors"]
        assert data.time == retry[i]["start_time"]
        rerun = sim.retry(model, c, ctl, data, np.array(row["target"]))
        assert rerun == {k: retry[i][k] for k in rerun}
        recorded = sim.load_state_snapshot(DIR / f"states/{i:02}-retry-end.npz")
        assert np.array_equal(
            recorded.state, sim.capture_integration_state(model, data, sim.CFG).state
        )
        ref = choices[i]
        flags[i] = {
            name: upper[ref[name]["answers"]["result"]["choice"]]
            for name in ("rgb", "tactile")
        }
        flags[i]["threshold"] = upper[
            "held" if min(row["sensors"].values()) >= 0.1 else "missed"
        ]
        flags[i]["always_advance"] = "transfer"
        assert flags[i] == ref["actions"]
    metrics = {}
    for name in flags[0]:
        obs = [
            (initial[i]["first"]["label"], retry[i]["oracle"]["label"], flags[i][name])
            for i in flags
        ]
        final = [b if act == "retry" else a for a, b, act in obs]
        metrics[name] = {
            "n": 20,
            "first_held": sum(a == 1 for a, _, _ in obs),
            "final_held": sum(s == 1 for s in final),
            "first_miss_recovered": sum(
                a == 0 and f == 1 for (a, _, _), f in zip(obs, final, strict=True)
            ),
            "empty_advance": sum(a == 0 and act == "transfer" for a, _, act in obs),
            "unneeded_retry": sum(a == 1 and act == "retry" for a, _, act in obs),
            "first_held_without_confirmed_final_hold": sum(
                a == 1 and f != 1 for (a, _, _), f in zip(obs, final, strict=True)
            ),
            "invalid_retry": sum(f is None for f in final),
            "retries": sum(act == "retry" for _, _, act in obs),
        }
        if name in ("rgb", "tactile"):
            metrics[name]["median_ms"] = median(
                r[name + "_ms"] for r in choices.values()
            )
    summary = json.loads((DIR / "summary.json").read_text())
    assert all(summary[n] == m for n, m in metrics.items())
    (HERE / "aya_recovery.json").write_text(
        json.dumps(
            {
                "independently_replayed_endpoint_and_retry": 20,
                "metrics": metrics,
                "upper": upper,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
