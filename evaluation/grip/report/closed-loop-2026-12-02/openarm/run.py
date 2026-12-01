"""Run the preregistered RGB-to-physics OpenArm closed loop and matched ablation."""

import argparse
import hashlib
import json
import socket
import subprocess
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from evaluation.grip.camera import write_png_rgb
from evaluation.grip.cuda_decisions import load_cuda_model
from evaluation.grip.input_images import ImageInput
from evaluation.grip.oracle import (
    OracleProfile,
    _box_clearance,
    _box_in_hand_frame,
    inspect_contacts,
)
from evaluation.grip.scene import (
    RightArmController,
    SceneConfig,
    build_eval_scene,
    prepare_settled_state,
)
from evaluation.grip.snapshot import (
    capture_integration_state,
    restore_integration_state,
)
from evaluation.grip.visual_servo import PlanarVisualServo

HERE = Path(__file__).resolve().parent
CFG = SceneConfig()
PROFILE = OracleProfile()
# These are common demonstration coordinates for a fixed-height workstation.
TEACH_XYZ = [0.237, -0.150, 0.507]
FIXTURE = [0.411, -0.150, 0.452]
OFFSETS_MM = [
    (-13, -19),
    (-13, 0),
    (-13, 19),
    (0, -19),
    (0, 0),
    (0, 19),
    (14, -19),
    (14, 0),
    (14, 19),
    (27, -19),
    (27, 0),
    (27, 19),
]
QUESTIONS = {
    "target": {
        "type": "box",
        "instructions": "The visible orange target box on the worktable or in the gripper. Locate only a box of that color.",
    }
}


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def starting_pose(ctrl):
    target = ctrl.home_pose_right.copy()
    target[:3] = TEACH_XYZ
    return target


def capture_box(renderer, model, data, camera_name, path):
    renderer.update_scene(data, camera=camera_name)
    png = write_png_rgb(path, renderer.render())
    b = png.read_bytes()
    start = perf_counter()
    raw = model.predict(QUESTIONS, [ImageInput(b)])
    return {
        "image": path.name,
        "sha256": hashlib.sha256(b).hexdigest(),
        "raw": raw,
        "latency_ms": (perf_counter() - start) * 1000,
    }


def target_box(observation):
    return observation["raw"]["answers"]["target"]["box"]


def calibrate(scene, contract, ctrl, renderer, predictor, out):
    poses = []
    boxes = []
    records = []
    for i, (dx, dy) in enumerate([(0, 0), (-8, 0), (8, 0), (0, -8), (0, 8)]):
        pose = starting_pose(ctrl)
        pose[:2] += np.array([dx, dy]) / 1000
        data = prepare_settled_state(
            scene,
            contract,
            ctrl,
            box_pos=np.array(FIXTURE),
            box_yaw_rad=0.0,
            target_hand_pose=pose,
        )
        obs = capture_box(
            renderer,
            predictor,
            data,
            contract.camera_name,
            out / f"calibration-{i}.png",
        )
        measured = ctrl.read_right_ee_pose_world(data)[:2]
        boxes.append(target_box(obs))
        poses.append(measured)
        records.append({"tcp_xy": measured.tolist(), "observation": obs})
    if any(b is None for b in boxes):
        raise RuntimeError("Missing box at a calibration pose.")
    servo = PlanarVisualServo.from_probes(boxes, np.array(poses))
    write(
        out / "calibration.json",
        {
            "observations": records,
            "reference": servo.reference.tolist(),
            "jacobian": servo.jacobian.tolist(),
        },
    )
    return servo


class Episode:
    """Advance the arm and record a synchronized, replayable physical trajectory."""

    def __init__(self, scene, contract, ctrl, data):
        self.scene, self.contract, self.ctrl, self.data = scene, contract, ctrl, data
        self.q = ctrl.read_right_arm_qpos(data)
        self.left = ctrl.read_left_arm_qpos(data)
        self.substeps = round(0.01 / scene.opt.timestep)
        self.states = []
        self.phases = []
        self.ik_failures = 0
        self.save("initial")

    def save(self, phase):
        snap = capture_integration_state(self.scene, self.data, CFG)
        self.states.append(snap.state)
        self.phases.append(phase)

    def tick(self, finger):
        for _ in range(self.substeps):
            self.ctrl.apply_position_controls(self.data, self.q, finger, self.left)
            mujoco.mj_step(self.scene, self.data)
        mujoco.mj_forward(self.scene, self.data)

    def move(self, target, ticks, ramp, finger, phase):
        initial = self.ctrl.read_right_ee_pose_world(self.data)
        self.ctrl.sync_ik_from_data(self.data)
        for i in range(ticks):
            waypoint = target.copy()
            waypoint[:3] = initial[:3] + min(1.0, (i + 1) / ramp) * (
                target[:3] - initial[:3]
            )
            solution = self.ctrl.step_right_ik(waypoint)
            if solution is not None:
                self.q = solution
            else:
                self.ik_failures += 1
            self.tick(finger)
            if (i + 1) % 5 == 0 or i + 1 == ticks:
                self.save(phase)

    def hold(self, ticks, finger, phase, observer=None):
        for i in range(ticks):
            self.tick(finger(i))
            if observer is not None:
                observer()
            if (i + 1) % 5 == 0 or i + 1 == ticks:
                self.save(phase)


class GraspMeasurement:
    """Observe physical retention without returning information to the policy."""

    def __init__(self, episode):
        self.e = episode
        self.start = self.object_position()
        self.hold = []

    def object_position(self):
        c = self.e.contract
        return self.e.data.qpos[c.box_qpos_adr : c.box_qpos_adr + 3].copy()

    def after_close(self):
        self.closed_relative = _box_in_hand_frame(self.e.data, self.e.contract)

    def observe_hold(self):
        e = self.e
        c = inspect_contacts(e.scene, e.data, e.contract)
        self.hold.append(
            {
                "time": e.data.time,
                "bilateral": c["bilateral_contact"],
                "clearance_m": _box_clearance(e.scene, e.data, e.contract),
                "support": c["support_contact"],
                "forces_n": [
                    c["left_finger_max_normal_force_n"],
                    c["right_finger_max_normal_force_n"],
                ],
                "object_xyz": self.object_position().tolist(),
            }
        )

    def result(self):
        end = self.hold[-1]
        rise = self.object_position()[2] - self.start[2]
        drift = np.linalg.norm(
            _box_in_hand_frame(self.e.data, self.e.contract) - self.closed_relative
        )
        bilateral = np.mean([r["bilateral"] for r in self.hold])
        low = min(r["clearance_m"] for r in self.hold)
        held = (
            rise >= PROFILE.min_object_rise_m
            and low >= PROFILE.min_support_clearance_m
            and not end["support"]
            and end["bilateral"]
            and bilateral >= PROFILE.min_hold_bilateral_fraction
            and drift <= PROFILE.max_object_drift_rel_hand_m
        )
        return {
            "held": bool(held),
            "object_rise_m": float(rise),
            "min_hold_clearance_m": float(low),
            "relative_drift_m": float(drift),
            "bilateral_fraction": float(bilateral),
            "hold_samples": self.hold,
        }


def attempt(scene, contract, ctrl, snapshot, renderer, predictor, servo, arm, out):
    data = restore_integration_state(scene, snapshot)
    ep = Episode(scene, contract, ctrl, data)
    measurement = GraspMeasurement(ep)
    target = starting_pose(ctrl)
    observations = []
    for i in range(5):
        observation = capture_box(
            renderer, predictor, data, contract.camera_name, out / f"observe-{i}.png"
        )
        proposed = servo.correction(target_box(observation))
        delta = proposed if arm == "servo" else np.zeros(2)
        previous = ctrl.read_right_ee_pose_world(data)
        target[:2] = previous[:2] + delta
        ep.move(target, 30, 18, CFG.open_finger_rad, f"align-{i}")
        observations.append(
            {
                **observation,
                "proposed_delta_xy_m": proposed.tolist(),
                "applied_delta_xy_m": delta.tolist(),
                "tcp_before": previous.tolist(),
                "tcp_after": ctrl.read_right_ee_pose_world(data).tolist(),
            }
        )
    target[2] -= 0.035
    ep.move(target, 60, 40, CFG.open_finger_rad, "descend")
    initial_finger = float(data.qpos[contract.right_finger_qpos_indices[0]])
    ep.q = ctrl.read_right_arm_qpos(data)
    ep.hold(50, lambda i: initial_finger * (1 - min(1.0, (i + 1) / 35)), "close")
    measurement.after_close()
    target = ctrl.read_right_ee_pose_world(data)
    target[2] += PROFILE.lift_height_m
    ep.move(target, 40, 40, 0.0, "lift")
    ep.hold(40, lambda _: 0.0, "hold", measurement.observe_hold)
    np.savez_compressed(
        out / "trajectory.npz",
        state=np.stack(ep.states),
        phase=np.array(ep.phases),
        state_spec=snapshot.state_spec,
    )
    write(
        out / "episode.json",
        {
            "arm": arm,
            "initial_state_sha256": hashlib.sha256(
                snapshot.state.tobytes()
            ).hexdigest(),
            "observations": observations,
            "ik_failures": ep.ik_failures,
            "initial_time_s": snapshot.sim_time_s,
            "final_time_s": data.time,
            "physical": measurement.result(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    subprocess.run(
        ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=HERE, check=True
    )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene, c = build_eval_scene(CFG)
    ctrl = RightArmController(scene, c)
    predictor = load_cuda_model("d1-2b")
    write(
        out / "runtime.json",
        {
            **predictor.settings,
            "host": socket.gethostname(),
            "mujoco": mujoco.__version__,
            "scene_sha256": c.pedestal_xml_sha256,
            "questions": QUESTIONS,
        },
    )
    with mujoco.Renderer(scene, height=300, width=480) as renderer:
        servo = calibrate(scene, c, ctrl, renderer, predictor, out)
        for i, (dx, dy) in enumerate(OFFSETS_MM):
            pos = np.array(FIXTURE) + np.array([dx, dy, 0]) / 1000
            yaw = (-1) ** i * 0.07
            data = prepare_settled_state(
                scene,
                c,
                ctrl,
                box_pos=pos,
                box_yaw_rad=yaw,
                target_hand_pose=starting_pose(ctrl),
            )
            snap = capture_integration_state(scene, data, CFG)
            for arm in ("static", "servo"):
                case = out / f"{i:02}-{arm}"
                case.mkdir()
                attempt(scene, c, ctrl, snap, renderer, predictor, servo, arm, case)
                print(case.name, flush=True)


if __name__ == "__main__":
    main()
