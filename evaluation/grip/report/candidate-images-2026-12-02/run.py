"""Compare image choices on independently restored MuJoCo branches."""

import argparse
import json
import random
from pathlib import Path

import mujoco
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from evaluation.grip import demo
from evaluation.grip.cuda_decisions import (
    CHECKPOINT_FILES,
    CUDA_CHECKPOINTS,
    _load_liquid,
)
from evaluation.grip.input_images import ImageInput

T = demo.trial
ROOT = Path(__file__).resolve().parent
SRC = T.HERE / "trials"
OFFSETS = {
    "stay": (0, 0),
    "forward": (0.016, 0),
    "back": (-0.016, 0),
    "left": (0, 0.016),
    "right": (0, -0.016),
}
LETTERS = "ABCDE"


def restore(scene, state):
    # MuJoCo exports these functions from compiled extension modules.
    data = mujoco.MjData(scene)  # ty: ignore[missing-attribute]
    mujoco.mj_setState(scene, data, state["state"][0], int(state["state_spec"]))  # ty: ignore[missing-attribute]
    mujoco.mj_forward(scene, data)  # ty: ignore[missing-attribute]
    return data


def simulate(scene, c, renderer, state, name, path):
    data = restore(scene, state)
    ctrl = demo.RightArmController(scene, c)
    ep = T.Episode(scene, c, ctrl, data)
    measurement = T.GraspMeasurement(ep)
    target = T.starting_pose(ctrl)
    if name != "stay":
        target[:2] = ctrl.read_right_ee_pose_world(data)[:2] + OFFSETS[name]
        ep.move(target, 30, 18, T.CFG.open_finger_rad, "shift")
    renderer.update_scene(data, camera=c.camera_name)
    T.write_png_rgb(path, renderer.render())
    return close_and_lift(ep, target, measurement)


def close_and_lift(ep, target, measurement):
    data, c, ctrl = ep.data, ep.contract, ep.ctrl
    target[2] -= 0.035
    ep.move(target, 60, 40, T.CFG.open_finger_rad, "descend")
    f0 = float(data.qpos[c.right_finger_qpos_indices[0]])
    ep.q = ctrl.read_right_arm_qpos(data)
    ep.hold(50, lambda i: f0 * (1 - min(1.0, (i + 1) / 35)), "close")
    measurement.after_close()
    target = ctrl.read_right_ee_pose_world(data)
    target[2] += T.PROFILE.lift_height_m
    ep.move(target, 40, 40, 0.0, "lift")
    ep.hold(40, lambda _: 0.0, "hold", measurement.observe_hold)
    return measurement.result()


def pixels(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def cpu_predictor():
    model_id, revision = CUDA_CHECKPOINTS["d1-2b"]
    checkpoint = Path(
        snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=CHECKPOINT_FILES,
            local_files_only=True,
        )
    )
    torch.set_num_threads(8)
    return _load_liquid(checkpoint, "cpu")


def main():
    scene, c = demo.build_eval_scene(T.CFG)
    ref = SRC / "calibration-0.png"
    rng = random.Random(20261202)
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    device = parser.parse_args().device
    output = ROOT / device
    output.mkdir(exist_ok=True)
    predict = (
        demo.load_cuda_model("d1-2b").predict if device == "cuda" else cpu_predictor()
    )
    rows = []
    with mujoco.Renderer(scene, height=300, width=480) as renderer:
        for case in range(12):
            folder = output / f"{case:02}"
            folder.mkdir(exist_ok=True)
            paths = {name: folder / f"{name}.png" for name in OFFSETS}
            with np.load(SRC / f"{case:02}-servo/trajectory.npz") as state:
                outcomes = {
                    n: simulate(scene, c, renderer, state, n, p)
                    for n, p in paths.items()
                }
            errors = {
                n: float(np.abs(pixels(p) - pixels(ref)).mean())
                for n, p in paths.items()
            }
            order = list(paths)
            rng.shuffle(order)
            predictions = []
            for seq in (order, order[::-1]):
                ans = predict(
                    {
                        "match": {
                            "type": "choice",
                            "instructions": "Image 1 is the reference wrist-camera photograph for a successful grasp. Which of the next five images most closely matches the position of the orange box relative to the gripper in image 1? Select A through E in order.",
                            "criteria": {
                                k: f"Candidate {k}, image {i + 2}"
                                for i, k in enumerate(LETTERS)
                            },
                        }
                    },
                    [
                        ImageInput(p.read_bytes())
                        for p in [ref, *(paths[n] for n in seq)]
                    ],
                )
                pick = ans["answers"]["match"]["choice"]
                predictions.append(
                    {"order": seq, "answer": ans, "selected": seq[LETTERS.index(pick)]}
                )
            rows.append(
                {
                    "case": case,
                    "physical": outcomes,
                    "mae": errors,
                    "predictions": predictions,
                }
            )
            (output / "results.json").write_text(json.dumps(rows, indent=2))
            print(case, [p["selected"] for p in predictions], flush=True)


if __name__ == "__main__":
    main()
