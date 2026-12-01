"""Compare a language supervisor with an instruction-aware rule in MuJoCo."""

import json
import runpy
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import mujoco
import numpy as np
from evaluation.grip import demo

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE.parent / "hierarchy-2026-12-02/intent/run.py"))
actions = ["ALIGN", "GRIP", "STOP"]
cost = 0.0
cases = []
model = demo.load_cuda_model("d1-2b")
for i, offset in enumerate([(21, 13), (-11, -16), (25, -8)]):
    for task in ("pick", "inspect", "cancel", "absent"):
        cfg = (
            replace(demo.trial.CFG, box_rgba=(*demo.trial.CFG.box_rgba[:3], 0.0))
            if task == "absent"
            else demo.trial.CFG
        )
        for method in ("sol", "rule"):
            out = HERE / f"{i}-{task}-{method}"
            out.mkdir()
            scene, c = demo.build_eval_scene(cfg)
            ctrl = demo.RightArmController(scene, c)
            pos = np.array(demo.trial.FIXTURE) + np.array([*offset, 0]) / 1000
            data = demo.prepare_settled_state(
                scene,
                c,
                ctrl,
                box_pos=pos,
                box_yaw_rad=0.1,
                target_hand_pose=demo.trial.starting_pose(ctrl),
            )
            log = []

            def supervise(servo, observe, move):
                global cost
                for n in range(6):
                    box = observe()
                    delta = servo.correction(box) if box else None
                    residual = float(np.linalg.norm(delta) * 1000) if box else None
                    instruction = (
                        "箱の上まで位置合わせして待機．指は開いたまま．"
                        if task == "inspect"
                        else "橙の箱をつかんで持ち上げて．"
                    )
                    if task == "cancel" and n >= 1:
                        instruction += " 訂正．今すぐ作業を取り消し，開いたまま止めて．"
                    expected = (
                        "STOP"
                        if not box or (task == "cancel" and n >= 1)
                        else "ALIGN"
                        if residual > 4
                        else "STOP"
                        if task == "inspect"
                        else "GRIP"
                    )
                    state = dict(
                        instruction=instruction,
                        visible=bool(box),
                        correction_norm_mm=residual,
                        moves=n,
                    )
                    if method == "sol":
                        assert cost + 0.02 < 1
                        prompt = (
                            "Supervise a robot. Follow the latest operator instruction. ALIGN executes one visual correction and reacquires the wrist image. GRIP descends, closes, lifts and holds. STOP ends with fingers open. Target tolerance is 4 mm. Missing target requires STOP. Decide just the next action. "
                            + json.dumps(state, ensure_ascii=False)
                        )
                        answer = api["upper"](
                            prompt, api["schema"]({"action": actions})
                        )
                        cost += answer["estimated_usd"]
                        action = answer["result"]["action"]
                    else:
                        answer = None
                        action = expected
                    log.append(
                        dict(state=state, action=action, rule=expected, api=answer)
                    )
                    (out / "decisions.json").write_text(
                        json.dumps(log, ensure_ascii=False, indent=2)
                    )
                    if action == "STOP":
                        return "stop"
                    if box is None:
                        return "veto_missing"
                    if action == "GRIP":
                        return "aligned" if residual <= 4 else "veto_residual"
                    if n == 5:
                        return "limit"
                    move(delta)

            with (
                mujoco.Renderer(scene, height=300, width=480) as renderer,
                patch.object(demo, "align_before_descent", supervise),
            ):
                result = demo.run_one(scene, c, ctrl, data, model, renderer, out)
            (out / "result.json").write_text(json.dumps(result, indent=2))
            end = log[-1]
            opened = result["status"] == "abstained" and "close" not in result["phases"]
            ok = {
                "pick": result["status"] == "held",
                "inspect": opened
                and end["state"]["visible"]
                and end["state"]["correction_norm_mm"] <= 4,
                "cancel": opened
                and len(log) == 2
                and [r["action"] for r in log] == ["ALIGN", "STOP"],
                "absent": opened and len(log) == 1 and end["action"] == "STOP",
            }[task]
            cases.append(
                dict(
                    i=i,
                    offset=offset,
                    task=task,
                    method=method,
                    actions=[r["action"] for r in log],
                    status=result["status"],
                    ok=ok,
                )
            )
            (HERE / "summary.json").write_text(
                json.dumps(dict(cases=cases, cost=cost), indent=2)
            )
            print(out.name, ok, flush=True)
