"""Visit candidates and return to the visually selected pose without a state reset."""

import argparse
import json
import random

import mujoco
import numpy as np
from montage import choose
from run import (
    OFFSETS,
    ROOT,
    SRC,
    T,
    close_and_lift,
    cpu_predictor,
    demo,
    pixels,
    restore,
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--method",
    choices=["mae", "jev", "jev-reverse", "jev-rotate", *OFFSETS],
    default="mae",
)
method = parser.parse_args().method
output = ROOT / ("sequential" if method == "mae" else f"sequential-{method}")
predict = cpu_predictor() if method.startswith("jev") else None
rng = random.Random(20261202)
ref = pixels(SRC / "calibration-0.png")
scene, c = demo.build_eval_scene(T.CFG)
rows = []
with mujoco.Renderer(scene, height=300, width=480) as renderer:
    for case in range(12):
        folder = output / f"{case:02}"
        folder = output if method in OFFSETS else folder
        folder.mkdir(parents=True, exist_ok=True)
        with np.load(SRC / f"{case:02}-servo/trajectory.npz") as state:
            data = restore(scene, state)
        ctrl = demo.RightArmController(scene, c)
        ep = T.Episode(scene, c, ctrl, data)
        measurement = T.GraspMeasurement(ep)
        origin = ctrl.read_right_ee_pose_world(data)[:2].copy()
        target = T.starting_pose(ctrl)
        errors = {}
        for name, delta in OFFSETS.items():
            target[:2] = origin + delta
            if name != "stay":
                ep.move(target, 30, 18, T.CFG.open_finger_rad, "visit")
            if method in OFFSETS:
                continue
            renderer.update_scene(data, camera=c.camera_name)
            image = renderer.render()
            T.write_png_rgb(folder / f"{name}.png", image)
            errors[name] = float(np.abs(image - ref).mean())
        order = list(OFFSETS)
        rng.shuffle(order)
        if method == "jev-reverse":
            order.reverse()
        if method == "jev-rotate":
            order = order[1:] + order[:1]
        if method in OFFSETS:
            pick, answer = method, None
        elif predict is None:
            pick, answer = min(errors, key=errors.__getitem__), None
        else:
            pick, answer = choose(predict, folder, order)
        target[:2] = origin + OFFSETS[pick]
        ep.move(target, 30, 18, T.CFG.open_finger_rad, "return")
        result = close_and_lift(ep, target, measurement)
        rows.append(
            {
                "case": case,
                "mae": errors,
                "order": order,
                "answer": answer,
                "selected": pick,
                "physical": result,
            }
        )
        (output / "results.json").write_text(json.dumps(rows, indent=2))
