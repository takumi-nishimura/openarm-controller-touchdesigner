"""Pick and hold an orange box in MuJoCo using the wrist camera."""

import argparse
import hashlib
import json
import os
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import mujoco
import numpy as np

from evaluation.grip.cuda_decisions import load_cuda_model
from evaluation.grip.scene import (
    RightArmController,
    build_eval_scene,
    prepare_settled_state,
)
from evaluation.grip.snapshot import INTEGRATION_STATE_SPEC
from evaluation.grip.visual_alignment import align_before_descent
from evaluation.grip.visual_servo import PlanarVisualServo

trial = import_module("evaluation.grip.report.closed-loop-2026-12-02.openarm.run")
CALIBRATION = trial.HERE / "trials/calibration.json"


def run_one(scene, contract, ctrl, data, model, renderer, out):
    calibration = json.loads(CALIBRATION.read_bytes())
    servo = PlanarVisualServo(
        np.array(calibration["reference"]), np.array(calibration["jacobian"])
    )
    ep = trial.Episode(scene, contract, ctrl, data)
    measurement = trial.GraspMeasurement(ep)
    target = trial.starting_pose(ctrl)
    observations = []

    def observe():
        obs = trial.capture_box(
            renderer,
            model,
            data,
            contract.camera_name,
            out / f"wrist-{len(observations)}.png",
        )
        obs["applied_delta_xy_m"] = [0.0, 0.0]
        observations.append(obs)
        return trial.target_box(obs)

    def move(delta):
        target[:2] = ctrl.read_right_ee_pose_world(data)[:2] + delta
        observations[-1]["applied_delta_xy_m"] = delta.tolist()
        ep.move(target, 30, 18, trial.CFG.open_finger_rad, f"align-{len(observations)}")

    decision = align_before_descent(servo, observe, move)
    if decision == "aligned":
        target[2] -= 0.035
        ep.move(target, 60, 40, trial.CFG.open_finger_rad, "descend")
        start_finger = float(data.qpos[contract.right_finger_qpos_indices[0]])
        ep.q = ctrl.read_right_arm_qpos(data)
        ep.hold(50, lambda i: start_finger * (1 - min(1.0, (i + 1) / 35)), "close")
        measurement.after_close()
        target = ctrl.read_right_ee_pose_world(data)
        target[2] += trial.PROFILE.lift_height_m
        ep.move(target, 40, 40, 0.0, "lift")
        ep.hold(40, lambda _: 0.0, "hold", measurement.observe_hold)
        physical = measurement.result()
        status = "held" if physical["held"] else "grasp_failed"
    else:
        ep.hold(10, lambda _: trial.CFG.open_finger_rad, "stop_open")
        physical = None
        status = "abstained"
    np.savez_compressed(
        out / "trajectory.npz",
        state=np.stack(ep.states),
        phase=np.array(ep.phases),
        state_spec=INTEGRATION_STATE_SPEC,
    )
    return {
        "status": status,
        "decision": decision,
        "phases": list(dict.fromkeys(ep.phases)),
        "observations": observations,
        "physical": physical,
        "final_time_s": data.time,
        "final_finger_command_rad": float(
            data.ctrl[contract.right_gripper_actuator_id]
        ),
        "final_finger_qpos_rad": float(
            data.qpos[contract.right_finger_qpos_indices[0]]
        ),
        "ik_failures": ep.ik_failures,
        "calibration_sha256": hashlib.sha256(CALIBRATION.read_bytes()).hexdigest(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offset-mm",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=[18, -11],
        help="Box placement relative to the teaching fixture, in millimeters.",
    )
    parser.add_argument(
        "--hide-target",
        action="store_true",
        help="Simulate an invisible box to demonstrate open-gripper abstention.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for the recorded run."
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.offset_mm).all():
        parser.error("The two offsets must be finite.")
    if args.output.exists():
        parser.error("The output directory already exists. Choose a new path.")
    config = (
        replace(trial.CFG, box_rgba=(*trial.CFG.box_rgba[:3], 0.0))
        if args.hide_target
        else trial.CFG
    )
    scene, contract = build_eval_scene(config)
    ctrl = RightArmController(scene, contract)
    position = np.array(trial.FIXTURE) + np.array([*args.offset_mm, 0.0]) / 1000
    data = prepare_settled_state(
        scene,
        contract,
        ctrl,
        box_pos=position,
        box_yaw_rad=0.1,
        target_hand_pose=trial.starting_pose(ctrl),
    )
    model = load_cuda_model("d1-2b")
    with mujoco.Renderer(scene, height=300, width=480) as renderer:
        args.output.mkdir(parents=True, exist_ok=False)
        result = run_one(scene, contract, ctrl, data, model, renderer, args.output)
    trial.write(
        args.output / "result.json",
        {
            **result,
            "environment": {
                "box_offset_mm": args.offset_mm,
                "box_hidden": args.hide_target,
                "scene_config": config.to_dict(),
                "mujoco_gl": os.environ.get("MUJOCO_GL"),
            },
            "model": model.settings,
        },
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "decision": result["decision"],
                "result": str(args.output / "result.json"),
            }
        )
    )
    return 0
