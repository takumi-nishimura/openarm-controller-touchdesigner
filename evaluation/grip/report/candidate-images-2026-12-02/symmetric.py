"""Evaluate every axis and sign at two preselected symmetric displacement magnitudes."""

import argparse
import json
import random
from itertools import product

import mujoco
import numpy as np
from montage import choose
from run import OFFSETS, ROOT, SRC, T, cpu_predictor, demo, pixels, simulate
from score import select_pair

scene, c = demo.build_eval_scene(T.CFG)
ctrl = demo.RightArmController(scene, c)
ref = pixels(SRC / "calibration-0.png")
rng = random.Random(20261202)
parser = argparse.ArgumentParser()
parser.add_argument("--grid", action="store_true")
grid = parser.parse_args().grid
output = ROOT / ("grid" if grid else "symmetric")
predict = demo.load_cuda_model("d1-2b").predict if grid else cpu_predictor()
positions = (
    list(product((-64, -48, -32, -16, 0, 16, 32), (-28, -14, 0, 14, 28)))
    if grid
    else [(dx, dy) for r in (24, 32) for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r))]
)
rows = []
with mujoco.Renderer(scene, height=300, width=480) as renderer:
    for dx, dy in positions:
        folder = output / f"{dx}_{dy}"
        folder.mkdir(parents=True, exist_ok=True)
        data = T.prepare_settled_state(
            scene,
            c,
            ctrl,
            box_pos=np.array(T.FIXTURE) + np.array([dx, dy, 0]) / 1000,
            box_yaw_rad=0.0,
            target_hand_pose=T.starting_pose(ctrl),
        )
        snap = T.capture_integration_state(scene, data, T.CFG)
        state = {"state": [snap.state], "state_spec": snap.state_spec}
        outcomes = {
            n: simulate(scene, c, renderer, state, n, folder / f"{n}.png")
            for n in OFFSETS
        }
        mae = {
            n: float(np.abs(pixels(folder / f"{n}.png") - ref).mean()) for n in OFFSETS
        }
        order = list(OFFSETS)
        rng.shuffle(order)
        pick, ans = choose(predict, folder, order)
        pair = select_pair(predict, folder) if grid else None
        rows.append(
            {
                "offset_mm": [dx, dy],
                "physical": outcomes,
                "mae": mae,
                "order": order,
                "selected": pick,
                "answer": ans,
                "pair": pair,
            }
        )
        (output / "results.json").write_text(json.dumps(rows, indent=2))
