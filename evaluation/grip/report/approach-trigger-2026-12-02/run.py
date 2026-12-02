"""Record causal observations and counterfactual grasps on continuous taught approaches."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

from evaluation.grip import benchmark as b
from evaluation.grip import demo
from evaluation.grip.input_images import ImageInput
from evaluation.grip.oracle import evaluate_snapshot
from evaluation.grip.snapshot import (
    capture_integration_state,
    load_state_snapshot,
    restore_integration_state,
)
from evaluation.grip.views import CAMERA_HEAD_RIGHT, SceneConfig, build_eval_scene

root = Path(__file__).parent
varied = "--varied" in sys.argv
sweep = "--sweep" in sys.argv or varied
if sweep:
    root = root / ("varied" if varied else "sweep")
from runtime import load_predict

predict = load_predict("--offload" in sys.argv)
for split, dataset in [
    ("dev", "out/grip-sol-main-wrist-0vuIBt/views"),
    ("test", "out/grip-calibration-115"),
]:
    if varied and split == "dev":
        continue
    base = Path(dataset) / "evaluator"
    groups = defaultdict(dict)
    partitions = json.loads((base / "splits.json").read_text())
    for r in map(json.loads, (base / "labels.jsonl").read_text().splitlines()):
        if split == "test" or partitions[r["group_id"]] == "dev":
            groups[r["group_id"]][r["label"]] = r
    rows = []
    for group, pair in sorted(groups.items()):
        snap = load_state_snapshot(base / pair[0]["snapshot_path"])
        cfg = SceneConfig(**snap.scene_config)
        scene, c = build_eval_scene(cfg, include_head_camera=True)
        scene.vis.global_.offwidth = 1280
        scene.vis.global_.offheight = 720
        data = restore_integration_state(scene, snap)
        ctrl = demo.RightArmController(scene, c)
        a, z = [np.array(pair[k]["proposal"]["target_hand_pose_world"]) for k in (0, 1)]
        if sweep:
            origin = np.array([0.411, -0.150, 0.452])
            a = ctrl.nominal_pregrasp_pose(
                origin,
                hand_offset_xyz=(
                    -0.048
                    + ((-0.032, 0.0, 0.032)[int(group[-4:]) % 3] if varied else 0.0),
                    0,
                    0.005,
                ),
                pinch_z_above_box_center_m=cfg.pinch_z_offset_above_box_center_m,
            )
            z = a.copy()
            z[0] += 0.064
            placement = pair[0]["proposal"]
            data = demo.trial.prepare_settled_state(
                scene,
                c,
                ctrl,
                box_pos=np.array(placement["box_pos_m"]),
                box_yaw_rad=placement["box_yaw_rad"],
                target_hand_pose=a,
                open_finger_rad=cfg.open_finger_rad,
            )
        ep = demo.trial.Episode(scene, c, ctrl, data)
        out = root / split / group
        out.mkdir(parents=True, exist_ok=True)
        with (
            mujoco.Renderer(scene, height=720, width=1280) as head,
            mujoco.Renderer(scene, height=300, width=480) as wrist,
        ):
            for step in range(7):
                if step:
                    pose = a.copy()
                    pose[:3] += step / 4 * (z[:3] - a[:3])
                    ep.move(pose, 35, 15, cfg.open_finger_rad, "approach")
                images = []
                for tag, renderer, camera in [
                    ("head", head, CAMERA_HEAD_RIGHT),
                    ("wrist", wrist, c.camera_name),
                ]:
                    renderer.update_scene(data, camera=camera)
                    path = demo.trial.write_png_rgb(
                        out / f"{step}-{tag}.png", renderer.render()
                    )
                    images.append(ImageInput(path.read_bytes()))
                answer = predict(
                    {
                        "grip": {
                            "type": "choice",
                            "instructions": b.GRASP_QUESTION,
                            "criteria": b.CHOICE_DESCRIPTIONS,
                        }
                    },
                    images,
                )["answers"]["grip"]
                result = evaluate_snapshot(
                    scene,
                    c,
                    demo.RightArmController(scene, c),
                    capture_integration_state(scene, data, cfg),
                )
                rows.append(
                    {
                        "group": group,
                        "step": step,
                        "answer": answer,
                        "label": result.label,
                        "outcome": result.outcome,
                        "reasons": result.reasons,
                        "tcp": ctrl.read_right_ee_pose_world(data).tolist(),
                    }
                )
        (root / f"{split}.json").write_text(json.dumps(rows, indent=2))
        print(split, group, flush=True)
