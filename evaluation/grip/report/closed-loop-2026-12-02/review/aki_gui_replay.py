"""Replay recorded native GUI commands in a fresh physical environment."""

import argparse
import json
from pathlib import Path

import numpy as np
from gui_manipulation.execution import ExecutionMachine
from gui_manipulation.models import Limits, MotionCommand, Stamp, Vec3
from gui_manipulation.rig import load_rig
from gui_manipulation.verification.task_run import MujocoTaskEnvironment

from aki_gui import events, forces


def replay(checkout, trial):
    folder = checkout / "validation/jev-gui-hand-2026-12-02" / trial
    summary = json.loads((folder / "summary.json").read_text())
    schedule = {
        r["action"]["stamp"]["seq"]: MotionCommand.model_validate(
            r["admission"]["command"]
        )
        for r in events(folder, "clicks.jsonl")
        if "action" in r
    }
    samples = {r["tick"]: r for r in events(folder, "physical.jsonl")}
    env = MujocoTaskEnvironment(
        seed=summary["seed"],
        rig_spec=load_rig(
            checkout / "configs/rigs/xarm7-sim-tabletop-placement-candidate.yml"
        ),
    )
    run_id = next(iter(schedule.values())).issued.run_id
    machine = ExecutionMachine(
        env.env,
        Limits(
            minimum_m=Vec3(x=0.15, y=-0.4, z=0.005),
            maximum_m=Vec3(x=0.8, y=0.45, z=0.5),
            timeout_s=14,
        ),
        run_id,
        "sim",
        mode="simulation_functional",
        require_source_observation=True,
    )
    worst_pos = worst_force = 0.0
    try:
        for tick in range(max(samples) + 1):
            env.advance(0.04)
            stamp = Stamp(
                run_id=run_id, clock_id="sim", seq=tick, time_ns=tick * 40_000_000
            )
            finished = machine.poll(stamp)
            if finished is not None:
                assert finished.status == "completed"
            if tick in samples:
                previous = samples[tick]
                worst_pos = max(
                    worst_pos,
                    float(
                        np.linalg.norm(
                            np.array(previous["block"])
                            - env.env.data.body("block").xpos
                        )
                    ),
                )
                actual = forces({"contacts": env.contact_snapshot("block")})
                worst_force = max(
                    worst_force, float(abs(actual - forces(previous)).max())
                )
            if tick in schedule:
                receipt = machine.submit(schedule[tick], stamp)
                assert receipt.status in {"executing", "accepted"}
        assert worst_pos < 1e-6 and worst_force < 1e-4
        return {
            "trial": trial,
            "seed": summary["seed"],
            "num_commands": len(schedule),
            "samples": len(samples),
            "max_position_delta_m": worst_pos,
            "max_summed_contact_error_n": worst_force,
        }
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkout", type=Path)
    parser.add_argument("trial")
    args = parser.parse_args()
    result = replay(args.checkout, args.trial)
    out = Path(__file__).resolve().parent / f"aki_gui_replay_{args.trial}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
