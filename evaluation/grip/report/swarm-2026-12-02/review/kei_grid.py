"""Recompute complete physics traces, raster matches, matched pairs, and top choice."""
from collections import Counter, defaultdict
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import cv2
from evaluation.grip.camera import CameraConfig, WristCameraCapture
from evaluation.grip.scene import SceneConfig, RightArmController, build_eval_scene
from evaluation.grip.oracle import evaluate_snapshot, OracleProfile
from evaluation.grip.snapshot import load_state_snapshot, restore_integration_state

here = Path(__file__).resolve().parent
grid = here.parent / "grid"
rows = json.loads((grid / "oracle.json").read_bytes())
images = {r["sample"]: r for r in json.loads((grid / "images.json").read_bytes())}
calls = [json.loads(line) for line in (grid / "responses.jsonl").read_text().splitlines()]
scores = {r["sample"]: r for r in calls}
assert len(rows) == len(images) == len(calls) == len(scores) == len({r["sample"] for r in rows}) == 64
groups = defaultdict(list)
cfg = SceneConfig()
model, contract = build_eval_scene(cfg)
ctrl = RightArmController(model, contract, open_finger_rad=cfg.open_finger_rad)
trace_match = raster_match = 0
with WristCameraCapture(model, contract, CameraConfig()) as cam:
    for row in rows:
        sid = row["sample"]
        groups[row["group"]].append(row)
        raw = scores[sid]
        path = grid / "original" / (sid + ".png")
        assert raw["status"] == "ok" and raw["error"] is None
        assert images[sid]["group"] == row["group"] == raw["group"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == images[sid]["sha256"] == raw["sha256"]
        state = load_state_snapshot(grid / "states" / (sid + ".npz"))
        gold = evaluate_snapshot(model, contract, ctrl, state, OracleProfile(), expected_hand_pose=np.array(row["target"])).to_dict()
        assert gold["outcome"] == row["oracle"]["outcome"] and gold["label"] == row["oracle"]["label"] and gold["label"] in [0, 1]
        trace_match += (gold == row["oracle"])
        rgb, _ = cam.capture(restore_integration_state(model, state))
        raster_match += np.array_equal(rgb, cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB))
        row["label"] = gold["label"]
        row["p"] = raw["probabilities"]["close"]
results = defaultdict(Counter)
top = 0.0
baseline = 0.0
assert set(groups) == set(range(16))
for group in groups.values():
    assert {(r["x"], r["z"]) for r in group} == {(-22,5),(-34,5),(-22,-6),(-34,-6)}
    first = group[0]
    for row in group:
        assert row["box"] == first["box"] and row["yaw"] == first["yaw"]
        expected = np.array([row["x"]-first["x"],0,row["z"]-first["z"]])/1000
        np.testing.assert_allclose(np.array(row["target"])-np.array(first["target"]),np.r_[expected,0,0,0,0],atol=1e-12)
        np.testing.assert_allclose(np.array(row["offset"])-np.array(first["offset"]),expected,atol=1e-12)
    for a,b in combinations(group,2):
        if a["x"] == b["x"]:
            typ = "z_only"
        elif a["z"] == b["z"]:
            typ = "x_only"
        elif (a["x"]-b["x"])*(a["z"]-b["z"])>0:
            typ = "x_z_same_sign"
        else:
            typ = "x_z_opposite_sign"
        if a["label"] == b["label"]:
            results[typ]["same_label"] += 1
        else:
            diff = (a["label"]-b["label"])*(a["p"]-b["p"])
            results[typ]["win" if diff>0 else "loss" if diff<0 else "tie"] += 1
    at_top = [r for r in group if r["p"] == max(q["p"] for q in group)]
    top += np.mean([r["label"] for r in at_top])
    baseline += np.mean([r["label"] for r in group])
obs = Counter((r["x"],r["z"],r["label"]) for r in rows)
out = dict(oracle_replayed=64, exact_oracle_traces=trace_match, exact_restored_rasters=raster_match, groups=16, paired=results, best=top, uniform=baseline, labels_by_cell={str(k):v for k,v in obs.items()})
(here / "kei_grid.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
