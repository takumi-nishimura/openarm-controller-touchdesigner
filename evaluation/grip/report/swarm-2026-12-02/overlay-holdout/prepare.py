"""Build matched images at true and displaced mask locations, checking pixel identity."""
import hashlib
import json
import random
from pathlib import Path

import cv2
import mujoco
import numpy as np
from evaluation.grip.camera import write_png_rgb
from evaluation.grip.scene import SceneConfig, build_eval_scene
from evaluation.grip.snapshot import load_state_snapshot, restore_integration_state
from evaluation.grip.views import OVERLAY_OPACITY, OVERLAY_RGB, _empty_close_mask, _finger_visuals

root=Path(__file__).resolve().parent
settings=json.loads((root.parent/"grid"/"settings.json").read_bytes())
settings["threshold"]=0.5696430902105154
(root/"settings.json").write_text(json.dumps(settings,indent=2)+"\n")
model,contract=build_eval_scene(SceneConfig())
fingers=_finger_visuals(model,contract)
schedule=[]
with mujoco.Renderer(model,height=300,width=480) as renderer:
    for r in json.loads((root/"images.json").read_bytes()):
        sid=r["sample"]
        data=restore_integration_state(model,load_state_snapshot(root/"states"/(sid+".npz")))
        png=root/"original"/(sid+".png")
        raw=cv2.cvtColor(cv2.imread(str(png)),cv2.COLOR_BGR2RGB)
        assert hashlib.sha256(png.read_bytes()).hexdigest()==r["sha256"]
        renderer.update_scene(data,camera=contract.camera_name)
        assert np.array_equal(renderer.render(),raw)
        mask=_empty_close_mask(model,contract,renderer,data,fingers)
        displaced=np.roll(mask,mask.shape[1]//2,axis=1)
        assert displaced.sum()==mask.sum()
        common=dict(sample=sid,mask_pixels=int(mask.sum()),mask_intersection=int((mask&displaced).sum()))
        schedule.append(dict(**common,image="original",sha256=r["sha256"]))
        for image,m in [("projected",mask),("shifted",displaced)]:
            edited=raw.copy()
            edited[m]=np.rint((1-OVERLAY_OPACITY)*raw[m]+OVERLAY_OPACITY*np.array(OVERLAY_RGB)).astype(np.uint8)
            assert np.all(edited[~m]==raw[~m]) and np.any(edited[m]!=raw[m])
            p=write_png_rgb(root/image/(sid+".png"),edited)
            schedule.append(dict(**common,image=image,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
assert len(schedule)==288
random.Random(120505).shuffle(schedule)
(root/"trials.json").write_text(json.dumps(schedule,indent=2)+"\n")
