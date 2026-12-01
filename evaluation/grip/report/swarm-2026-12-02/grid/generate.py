"""Capture the four crossed poses without selecting on oracle outcomes."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from evaluation.grip.camera import CameraConfig, WristCameraCapture, write_png_rgb
from evaluation.grip.dataset import opaque_sample_id
from evaluation.grip.oracle import OracleProfile, evaluate_snapshot
from evaluation.grip.scene import RightArmController, SceneConfig, build_eval_scene, prepare_settled_state
from evaluation.grip.snapshot import capture_integration_state, save_state_snapshot


def main() -> None:
    root = Path(__file__).resolve().parent
    rng = np.random.default_rng(1203)
    cfg = SceneConfig()
    model, contract = build_eval_scene(cfg)
    controller = RightArmController(model, contract, open_finger_rad=cfg.open_finger_rad)
    rows = []
    images = []
    with WristCameraCapture(model, contract, CameraConfig()) as camera:
        for g in range(16):
            pos = np.array([rng.uniform(.400,.422), rng.uniform(-.168,-.132), cfg.table_top_z + cfg.box_half_extents[2]])
            yaw = float(rng.uniform(-.14,.14))
            jitter = rng.uniform(-.002,.002,3)
            for slot, (x,z) in enumerate(itertools.product([-22,-34], [5,-6])):
                sid = opaque_sample_id(1203,g,slot)
                delta = jitter + np.array([x,0,z])/1000
                pose = controller.nominal_pregrasp_pose(pos,hand_offset_xyz=delta,pinch_z_above_box_center_m=cfg.pinch_z_offset_above_box_center_m)
                data = prepare_settled_state(model,contract,controller,box_pos=pos,box_yaw_rad=yaw,target_hand_pose=pose,open_finger_rad=cfg.open_finger_rad,settle_duration_s=cfg.settle_duration_s)
                state = capture_integration_state(model,data,cfg)
                rgb, visibility = camera.capture(data)
                image = write_png_rgb(root/'original'/(sid+'.png'),rgb)
                save_state_snapshot(root/'states'/(sid+'.npz'),state)
                oracle = evaluate_snapshot(model, contract, controller,state,OracleProfile(),expected_hand_pose=pose)
                images.append(dict(sample=sid,group=g,color='original',sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
                rows.append(dict(sample=sid,group=g,x=x,z=z,offset=delta.tolist(),box=pos.tolist(),yaw=yaw,target=pose.tolist(),visibility=visibility.to_dict(),oracle=oracle.to_dict()))
    (root/'oracle.json').write_text(json.dumps(rows,indent=2))
    (root/'images.json').write_text(json.dumps(images,indent=2))


if __name__ == '__main__':
    main()
