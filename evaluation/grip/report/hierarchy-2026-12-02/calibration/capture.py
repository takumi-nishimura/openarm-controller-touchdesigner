"""Generate all preregistered matched post-lift camera observations without selection."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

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
)

HERE = Path(__file__).resolve().parent
cfg = SceneConfig()
model, contract = build_eval_scene(cfg)
ctrl = RightArmController(model, contract, open_finger_rad=cfg.open_finger_rad)
rng = np.random.default_rng(12219)
with (
    WristCameraCapture(model, contract, CameraConfig()) as camera,
    (HERE / "physical.jsonl").open("x", buffering=1) as out,
):
    for group in range(24):
        pos = np.array(
            [
                rng.uniform(0.400, 0.422),
                rng.uniform(-0.168, -0.132),
                cfg.table_top_z + cfg.box_half_extents[2],
            ]
        )
        yaw = float(rng.uniform(-0.14, 0.14))
        jitter = rng.uniform(-0.002, 0.002, 3)
        if group % 2 == 0:
            family = "forward"
            z = int(rng.choice([5, -6]))
            offsets = [(-22, z), (-34, z)]
        else:
            family = "height"
            offsets = [(0, 29), (0, 43)]
        for n, (x, z) in enumerate(offsets):
            sample = f"g{group:02}_{n}"
            target = ctrl.nominal_pregrasp_pose(
                pos,
                hand_offset_xyz=jitter + np.array([x, 0, z]) / 1000,
                pinch_z_above_box_center_m=cfg.pinch_z_offset_above_box_center_m,
            )
            data = prepare_settled_state(
                model,
                contract,
                ctrl,
                box_pos=pos,
                box_yaw_rad=yaw,
                target_hand_pose=target,
                open_finger_rad=cfg.open_finger_rad,
                settle_duration_s=cfg.settle_duration_s,
            )
            snap = capture_integration_state(model, data, cfg)
            save_state_snapshot(HERE / f"states/{sample}.npz", snap)
            data = restore_integration_state(model, snap)
            with patch.object(
                oracle, "restore_integration_state", return_value=data
            ) as current:
                evidence = oracle.evaluate_snapshot(
                    model, contract, ctrl, snap, expected_hand_pose=target
                )
            current.assert_called_once_with(model, snap)
            rgb, _ = camera.capture(data)
            path = write_png_rgb(HERE / f"post/{sample}.png", rgb)
            force = oracle.inspect_contacts(model, data, contract)
            print(
                json.dumps(
                    {
                        "sample": sample,
                        "group": group,
                        "family": family,
                        "target": target.tolist(),
                        "x_mm": x,
                        "z_mm": z,
                        "box": pos.tolist(),
                        "yaw": yaw,
                        "jitter": jitter.tolist(),
                        "oracle": evidence.to_dict(),
                        "force": [
                            force["left_finger_max_normal_force_n"],
                            force["right_finger_max_normal_force_n"],
                        ],
                        "rgb_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                ),
                file=out,
            )
