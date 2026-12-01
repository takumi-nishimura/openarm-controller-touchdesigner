"""Audit RGB action inputs and reproduce terminal grasp criteria from dynamics."""

import hashlib
import json
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.grip.oracle import OracleProfile, check_initial_validity
from evaluation.grip.scene import RightArmController, SceneConfig, build_eval_scene

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "openarm/trials"
mujoco: Any = import_module("mujoco")


def features(observation):
    box = observation["raw"]["answers"]["target"]["box"]
    return (
        None
        if box is None
        else np.array([box[k] for k in ("left", "right", "top", "bottom")])
    )


def load_state(model, data, vector, spec):
    mujoco.mj_setState(model, data, vector, spec)
    mujoco.mj_forward(model, data)


def sample(model, data, c):
    target = c.box_geom_id
    support = c.support_geom_id
    object_center = data.geom_xpos[target]
    base_top = data.geom_xpos[support, 2] + model.geom_size[support, 2]
    half_z = np.abs(data.geom_xmat[target].reshape(3, 3)[2]) @ model.geom_size[target]
    rel = data.site_xmat[c.right_ee_site_id].reshape(3, 3).T @ (
        object_center - data.site_xpos[c.right_ee_site_id]
    )
    forces = [0.0, 0.0, 0.0]
    buckets = [c.left_finger_geom_ids, c.right_finger_geom_ids, (support,)]
    for i, contact in enumerate(data.contact[: data.ncon]):
        ids = {contact.geom1, contact.geom2}
        if target in ids:
            for j, geoms in enumerate(buckets):
                if ids.intersection(geoms):
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(model, data, i, wrench)
                    forces[j] = max(forces[j], float(wrench[0]))
    return (
        float(object_center[2]),
        float(object_center[2] - base_top - half_z),
        rel,
        forces,
    )


def run(root):
    cal = json.loads((root / "calibration.json").read_text())
    calibration = cal["observations"]
    x = np.stack([o["tcp_xy"] for o in calibration])
    y = np.stack([features(o["observation"]) for o in calibration])
    jac = np.linalg.pinv(x[1:] - x[0]) @ (y[1:] - y[0])
    np.testing.assert_allclose(jac.T, cal["jacobian"], atol=1e-10)
    for o in calibration:
        img = o["observation"]
        assert (
            hashlib.sha256((root / img["image"]).read_bytes()).hexdigest()
            == img["sha256"]
        )
    m, c = build_eval_scene(SceneConfig())
    ctrl = RightArmController(m, c)
    data = mujoco.MjData(m)
    results = []
    paired = {}
    expected = [
        root / f"{i:02}-{arm}" for i in range(12) for arm in ("servo", "static")
    ]
    for path in expected:
        epi = json.loads((path / "episode.json").read_text())
        for o in epi["observations"]:
            assert (
                hashlib.sha256((path / o["image"]).read_bytes()).hexdigest()
                == o["sha256"]
            )
            a = features(o)
            d = np.zeros(2) if a is None else (y[0] - a) @ np.linalg.pinv(jac)
            norm = np.linalg.norm(d)
            d = np.zeros(2) if norm < 0.0015 else d * min(0.8, 0.012 / norm)
            np.testing.assert_allclose(d, o["proposed_delta_xy_m"], atol=1e-10)
            np.testing.assert_allclose(
                d if epi["arm"] == "servo" else np.zeros(2),
                o["applied_delta_xy_m"],
                atol=1e-10,
            )
        trajectory = np.load(path / "trajectory.npz")
        seq, phase, spec = (
            trajectory["state"],
            trajectory["phase"],
            int(trajectory["state_spec"]),
        )
        assert (
            hashlib.sha256(seq[0].tobytes()).hexdigest() == epi["initial_state_sha256"]
        )
        pair = path.name[:2]
        if pair in paired:
            np.testing.assert_array_equal(paired[pair], seq[0])
        else:
            paired[pair] = seq[0].copy()
        load_state(m, data, seq[0], spec)
        initial, *_ = sample(m, data, c)
        left = ctrl.read_left_arm_qpos(data)
        hand = ctrl.home_pose_right.copy()
        hand[:3] = [0.237, -0.150, 0.507]
        _, invalid = check_initial_validity(m, data, c, ctrl, OracleProfile(), hand)
        load_state(m, data, seq[np.where(phase == "close")[0][-1]], spec)
        closed = sample(m, data, c)[2]
        # Reconstruct the terminal arm joint target from the declared lift motion.
        origin = ctrl.read_right_ee_pose_world(data)
        ctrl.sync_ik_from_data(data)
        q = ctrl.read_right_arm_qpos(data)
        for tick in range(1, 41):
            waypoint = origin.copy()
            waypoint[2] += 0.04 * tick / 40
            trial_q = ctrl.step_right_ik(waypoint)
            if trial_q is not None:
                q = trial_q
            for _ in range(round(0.01 / m.opt.timestep)):
                ctrl.apply_position_controls(data, q, 0.0, left)
                mujoco.mj_step(m, data)
            mujoco.mj_forward(m, data)
        observed = []
        for i in range(40):
            for _ in range(round(0.01 / m.opt.timestep)):
                ctrl.apply_position_controls(data, q, 0.0, left)
                mujoco.mj_step(m, data)
            mujoco.mj_forward(m, data)
            z, clearance, rel, forces = sample(m, data, c)
            observed.append((min(forces[:2]) >= 0.1, clearance))
            reference = epi["physical"]["hold_samples"][i]
            assert reference["bilateral"] == observed[-1][0]
            np.testing.assert_allclose(forces[:2], reference["forces_n"], atol=0.000051)
            np.testing.assert_allclose(clearance, reference["clearance_m"], atol=1e-7)
        rise, drift = z - initial, float(np.linalg.norm(rel - closed))
        minimum = min(v for _, v in observed)
        rate = sum(b for b, _ in observed) / len(observed)
        held = bool(
            rise >= 0.025
            and minimum >= 0.015
            and forces[2] < 0.05
            and observed[-1][0]
            and rate >= 0.8
            and drift <= 0.025
        )
        assert held == epi["physical"]["held"]
        results.append(
            {
                "trial": path.name,
                "held": held,
                "initial_invalid_reasons": invalid,
                "rise_m": rise,
                "drift_m": drift,
                "bilateral_fraction": rate,
                "min_clearance": minimum,
                "final_support_force": forces[2],
            }
        )
    return {
        "trials": results,
        "held_by_arm": dict(
            Counter(str(r["trial"]).split("-")[1] for r in results if r["held"])
        ),
        "rgb_policy_steps": sum(
            len(json.loads((p / "episode.json").read_text())["observations"])
            for p in expected
        ),
        "hold_ticks_replayed": len(expected) * 40,
        "invalid_initial_trials": sum(
            bool(r["initial_invalid_reasons"]) for r in results
        ),
    }


if __name__ == "__main__":
    (HERE / "aki_openarm.json").write_text(json.dumps(run(DEFAULT), indent=2) + "\n")
