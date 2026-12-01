"""Capture post-observations and execute selected retries from the actual endpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from evaluation.grip import oracle
from evaluation.grip.camera import CameraConfig, WristCameraCapture, write_png_rgb
from evaluation.grip.scene import (
    RightArmController,
    SceneConfig,
    build_eval_scene,
    prepare_settled_state,
)
from evaluation.grip.snapshot import (
    capture_integration_state,
    restore_integration_state,
    save_state_snapshot,
    load_state_snapshot,
)

ROOT = Path(__file__).resolve().parent
CFG = SceneConfig()


def readlog(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def attempt(model, contract, ctrl, data, target):
    state = capture_integration_state(model, data, CFG)
    with patch.object(
        oracle, "restore_integration_state", return_value=data
    ) as current:
        result = oracle.evaluate_snapshot(
            model, contract, ctrl, state, expected_hand_pose=target
        )
    current.assert_called_once_with(model, state)
    return result.to_dict()


def retry(model, contract, ctrl, data, target):
    start_time = data.time
    q = ctrl.read_right_arm_qpos(data)
    left = ctrl.read_left_arm_qpos(data)
    f0 = data.qpos[contract.right_finger_qpos_indices[0]]
    dt = model.opt.timestep

    def step(finger):
        ctrl.apply_position_controls(
            data, q_right_target=q, right_finger_target=finger, q_left_target=left
        )
        mujoco.mj_step(model, data)

    for i in range(round(0.60 / dt)):
        fraction = min(1, (i + 1) / round(0.35 / dt))
        step(f0 + fraction * (CFG.open_finger_rad - f0))
    mujoco.mj_forward(model, data)
    initial = ctrl.read_right_ee_pose_world(data)
    ctrl.sync_ik_from_data(data)
    end = target.copy()
    end[0] += 0.012
    trajectory = []
    ik_failures = 0
    for i in range(90):
        alpha = min(1.0, (i + 1) / 60)
        goal = end.copy()
        goal[:3] = initial[:3] + alpha * (end[:3] - initial[:3])
        sol = ctrl.step_right_ik(goal)
        if sol is not None:
            q = sol
        else:
            ik_failures += 1
        for _ in range(round(0.01 / dt)):
            step(CFG.open_finger_rad)
        if (i + 1) % 10 == 0:
            trajectory.append(
                [
                    float(data.time),
                    *ctrl.read_right_ee_pose_world(data)[:3].tolist(),
                    *data.qpos[
                        contract.box_qpos_adr : contract.box_qpos_adr + 3
                    ].tolist(),
                ]
            )
    mujoco.mj_forward(model, data)
    reached = data.time
    result = attempt(model, contract, ctrl, data, end)
    return {
        "start_time": float(start_time),
        "approach_end_time": float(reached),
        "end_time": float(data.time),
        "target": end.tolist(),
        "trajectory": trajectory,
        "approach_ik_failures": ik_failures,
        "oracle": result,
    }


def main(mode):
    model, contract = build_eval_scene(CFG)
    ctrl = RightArmController(model, contract, open_finger_rad=CFG.open_finger_rad)
    if mode == "capture":
        rng = np.random.default_rng(12173)
        with (
            WristCameraCapture(model, contract, CameraConfig()) as camera,
            (ROOT / "capture.jsonl").open("x", buffering=1) as out,
        ):
            for i in range(20):
                pos = np.array(
                    [
                        rng.uniform(0.400, 0.422),
                        rng.uniform(-0.168, -0.132),
                        CFG.table_top_z + CFG.box_half_extents[2],
                    ]
                )
                yaw = float(rng.uniform(-0.14, 0.14))
                jitter = rng.uniform(-0.002, 0.002, 3)
                x = [-22, -34][i % 2]
                z = [5, -6][i // 2 % 2]
                target = ctrl.nominal_pregrasp_pose(
                    pos,
                    hand_offset_xyz=jitter + np.array([x, 0, z]) / 1000,
                    pinch_z_above_box_center_m=CFG.pinch_z_offset_above_box_center_m,
                )
                data = prepare_settled_state(
                    model,
                    contract,
                    ctrl,
                    box_pos=pos,
                    box_yaw_rad=yaw,
                    target_hand_pose=target,
                    open_finger_rad=CFG.open_finger_rad,
                    settle_duration_s=CFG.settle_duration_s,
                )
                snap = capture_integration_state(model, data, CFG)
                save_state_snapshot(ROOT / f"states/{i:02}-initial.npz", snap)
                data = restore_integration_state(model, snap)
                result = attempt(model, contract, ctrl, data, target)
                post = capture_integration_state(model, data, CFG)
                save_state_snapshot(ROOT / f"states/{i:02}-post.npz", post)
                rgb, _ = camera.capture(data)
                png = write_png_rgb(ROOT / f"post/{i:02}.png", rgb)
                contacts = oracle.inspect_contacts(model, data, contract)
                sensors = {
                    k: contacts[k]
                    for k in (
                        "left_finger_max_normal_force_n",
                        "right_finger_max_normal_force_n",
                    )
                }
                print(
                    json.dumps(
                        {
                            "i": i,
                            "x_mm": x,
                            "z_mm": z,
                            "target": target.tolist(),
                            "first": result,
                            "sensors": sensors,
                            "rgb_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
                        }
                    ),
                    file=out,
                )
    else:
        decisions = {r["i"]: r["actions"] for r in readlog(ROOT / "decisions.jsonl")}
        with (ROOT / "retries.jsonl").open("x", buffering=1) as out:
            for row in readlog(ROOT / "capture.jsonl"):
                i = row["i"]
                if "retry" not in decisions[i].values():
                    continue
                data = restore_integration_state(
                    model, load_state_snapshot(ROOT / f"states/{i:02}-initial.npz")
                )
                target = np.array(row["target"])
                first = attempt(model, contract, ctrl, data, target)
                actual = capture_integration_state(model, data, CFG).state
                retained = load_state_snapshot(ROOT / f"states/{i:02}-post.npz")
                assert first == row["first"] and np.array_equal(actual, retained.state)
                result = retry(model, contract, ctrl, data, target)
                save_state_snapshot(
                    ROOT / f"states/{i:02}-retry-end.npz",
                    capture_integration_state(model, data, CFG),
                )
                print(
                    json.dumps(
                        {
                            "i": i,
                            "verified_post_sha": hashlib.sha256(
                                actual.tobytes()
                            ).hexdigest(),
                            **result,
                        }
                    ),
                    file=out,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["capture", "continue"])
    main(parser.parse_args().mode)
