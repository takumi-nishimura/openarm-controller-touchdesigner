"""Project the unloaded closed fingers, preserving the grid camera and RGB."""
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

root = Path(__file__).resolve().parent
grid = root.parent / "grid"
settings = json.loads((grid/"settings.json").read_bytes())
question = settings["question"]
settings["questions"] = {"rule":question,"explained":question+" If a translucent cyan overlay is present, it shows where the fingers would appear fully closed at this arm pose with no object."}
settings["threshold"] = 0.5696430902105154
(root/"settings.json").write_text(json.dumps(settings,indent=2)+"\n")
(root/"images").mkdir()
model,contract = build_eval_scene(SceneConfig())
fingers = _finger_visuals(model,contract)
trials = []
for_renderer = json.loads((grid/"images.json").read_bytes())
with mujoco.Renderer(model,height=300,width=480) as renderer:
    for r in for_renderer:
        sample = r["sample"]
        data = restore_integration_state(model,load_state_snapshot(grid/"states"/(sample+".npz")))
        orig_path = grid/"original"/(sample+".png")
        assert hashlib.sha256(orig_path.read_bytes()).hexdigest()==r["sha256"]
        original = cv2.cvtColor(cv2.imread(str(orig_path)),cv2.COLOR_BGR2RGB)
        renderer.update_scene(data,camera=contract.camera_name)
        assert np.array_equal(renderer.render(),original)
        mask = _empty_close_mask(model,contract,renderer,data,fingers)
        overlay = original.copy()
        overlay[mask] = np.rint((1-OVERLAY_OPACITY)*original[mask]+OVERLAY_OPACITY*np.asarray(OVERLAY_RGB)).astype(np.uint8)
        assert np.array_equal(overlay[~mask],original[~mask]) and np.any(overlay[mask]!=original[mask])
        color_path=write_png_rgb(root/"images"/(sample+".png"),overlay)
        for image,path in [("original",orig_path),("overlay",color_path)]:
            for prompt in settings["questions"]:
                trials.append(dict(sample=sample,image=image,prompt=prompt,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mask_pixels=int(mask.sum())))
random.Random(120204).shuffle(trials)
(root/"trials.json").write_text(json.dumps(trials,indent=2)+"\n")
