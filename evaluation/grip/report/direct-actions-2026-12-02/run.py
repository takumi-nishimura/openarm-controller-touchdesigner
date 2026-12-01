"""Direct image-conditioned discrete actions on matched OpenArm initial states."""

import json
from dataclasses import replace
from pathlib import Path
import mujoco
import numpy as np
from evaluation.grip import demo
from evaluation.grip.input_images import ImageInput

T = demo.trial
ROOT = Path(__file__).resolve().parent
SRC = T.HERE / "trials"
moves = {
    "forward": (0.01, 0),
    "back": (-0.01, 0),
    "left": (0, 0.01),
    "right": (0, -0.01),
}
labels = {
    "forward": "Advance the hand along +X",
    "back": "Retract the hand along -X",
    "left": "Shift the hand along +Y",
    "right": "Shift the hand along -Y",
    "grip": "Aligned: descend, close, lift and hold",
    "stop": "Target absent: stop open",
}
model = demo.load_cuda_model("d1-2b")
res = []
for hidden in (False, True):
    cfg = replace(T.CFG, box_rgba=(*T.CFG.box_rgba[:3], 0.0)) if hidden else T.CFG
    scene, c = demo.build_eval_scene(cfg)
    with mujoco.Renderer(scene, height=300, width=480) as renderer:
        for case in range(1 if hidden else 12):
            states = np.load(SRC / f"{case:02}-servo/trajectory.npz")
            for method in ("reference", "examples"):
                out = ROOT / f"{'hidden' if hidden else case}-{method}"
                out.mkdir()
                data = mujoco.MjData(scene)
                mujoco.mj_setState(
                    scene, data, states["state"][0], int(states["state_spec"])
                )
                mujoco.mj_forward(scene, data)
                ctrl = demo.RightArmController(scene, c)
                ep = T.Episode(scene, c, ctrl, data)
                measurement = T.GraspMeasurement(ep)
                target = T.starting_pose(ctrl)
                guidance = (
                    "Image 1 is a correctly aligned reference."
                    if method == "reference"
                    else "The first five images are demonstrations. Correct next actions respectively: grip, forward, back, left, right."
                )
                prompt = (
                    guidance
                    + " The LAST image is the current wrist camera. Pick one next action to grasp the orange box. Moving forward shifts its top lower in the image. Moving left shifts its image right. Match the reference pose; if aligned choose grip. If the current image has no orange box choose stop."
                )
                refs = [
                    ImageInput((SRC / f"calibration-{j}.png").read_bytes())
                    for j in range(1 if method == "reference" else 5)
                ]
                actions = []
                physical = None
                for step in range(6):
                    renderer.update_scene(data, camera=c.camera_name)
                    p = T.write_png_rgb(out / f"{step}.png", renderer.render())
                    answer = model.predict(
                        {
                            "next": {
                                "type": "choice",
                                "instructions": prompt,
                                "criteria": labels,
                            }
                        },
                        [*refs, ImageInput(p.read_bytes())],
                    )
                    action = answer["answers"]["next"]["choice"]
                    actions.append(action)
                    (out / f"{step}.json").write_text(json.dumps(answer))
                    if action == "grip":
                        target[2] -= 0.035
                        ep.move(target, 60, 40, cfg.open_finger_rad, "descend")
                        f0 = float(data.qpos[c.right_finger_qpos_indices[0]])
                        ep.q = ctrl.read_right_arm_qpos(data)
                        ep.hold(
                            50, lambda i: f0 * (1 - min(1.0, (i + 1) / 35)), "close"
                        )
                        measurement.after_close()
                        target = ctrl.read_right_ee_pose_world(data)
                        target[2] += T.PROFILE.lift_height_m
                        ep.move(target, 40, 40, 0.0, "lift")
                        ep.hold(40, lambda _: 0.0, "hold", measurement.observe_hold)
                        physical = measurement.result()
                        break
                    if action == "stop" or step == 5:
                        break
                    target[:2] = ctrl.read_right_ee_pose_world(data)[:2] + moves[action]
                    ep.move(target, 30, 18, cfg.open_finger_rad, "shift")
                res.append(
                    dict(
                        case=case,
                        hidden=hidden,
                        method=method,
                        actions=actions,
                        held=bool(physical and physical["held"]),
                        physical=physical,
                    )
                )
                (ROOT / "results.json").write_text(json.dumps(res, indent=2))
                print(case, hidden, method, actions, res[-1]["held"], flush=True)
