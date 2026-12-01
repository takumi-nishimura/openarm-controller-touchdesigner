"""Compare inference PNGs to fresh settled renders and post-restore renders."""
import json
from pathlib import Path
import numpy as np
import cv2
from evaluation.grip.camera import CameraConfig, WristCameraCapture
from evaluation.grip.scene import SceneConfig, RightArmController, build_eval_scene, prepare_settled_state
from evaluation.grip.snapshot import capture_integration_state, load_state_snapshot, restore_integration_state

here = Path(__file__).resolve().parent
grid = here.parent / "grid"
cfg = SceneConfig()
model, contract = build_eval_scene(cfg)
ctrl = RightArmController(model, contract, open_finger_rad=cfg.open_finger_rad)
rows = json.loads((grid / "oracle.json").read_bytes())
out = []
with WristCameraCapture(model,contract,CameraConfig()) as cam:
    for r in rows:
        saved = load_state_snapshot(grid/"states"/(r["sample"]+".npz"))
        orig = cv2.cvtColor(cv2.imread(str(grid/"original"/(r["sample"]+".png"))),cv2.COLOR_BGR2RGB).astype(int)
        states = prepare_settled_state(model,contract,ctrl,box_pos=np.array(r["box"]),box_yaw_rad=r["yaw"],target_hand_pose=np.array(r["target"]),open_finger_rad=cfg.open_finger_rad,settle_duration_s=cfg.settle_duration_s)
        state_maxdiff=float(np.max(abs(capture_integration_state(model,states,cfg).state-saved.state)))
        fresh,_=cam.capture(states)
        restored,_=cam.capture(restore_integration_state(model,saved))
        delta = np.abs(restored.astype(int)-orig)
        out.append(dict(sample=r["sample"],fresh_equal=np.array_equal(fresh,orig),state_maxdiff=state_maxdiff,restored_changed_pixels=int((delta.max(axis=2)>0).sum()),restored_max_delta=int(delta.max()),restored_mean_abs=float(delta.mean())))
(here/"kei_grid_render.json").write_text(json.dumps(out,indent=2)+"\n")
print(sum(r["fresh_equal"] for r in out), max(r["restored_changed_pixels"] for r in out),max(r["restored_mean_abs"] for r in out))
