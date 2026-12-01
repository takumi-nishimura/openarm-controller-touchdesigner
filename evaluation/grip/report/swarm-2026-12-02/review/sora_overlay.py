"""Audit overlay pixels, physical traces, and single-image ranking without inference."""

import json
import subprocess
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1]
test = ROOT / name
hold = name == "overlay-holdout"
base = test if hold else ROOT / "grid"
plan = json.loads((test / "trials.json").read_text())
records = [json.loads(s) for s in (test / "responses.jsonl").read_text().splitlines()]
assert len(records) == len(plan) == (288 if hold else 256)
image_index = {
    r["sample"]: r["sha256"] for r in json.loads((base / "images.json").read_text())
}
oracle = {r["sample"]: r for r in json.loads((base / "oracle.json").read_text())}
if hold:
    old = {r["sha256"] for r in json.loads((ROOT / "grid/images.json").read_text())}
    assert old.isdisjoint(image_index.values())
    assert not {tuple(r["box"]) + (r["yaw"],) for r in oracle.values()} & {
        tuple(r["box"]) + (r["yaw"],)
        for r in json.loads((ROOT / "grid/oracle.json").read_text())
    }
else:
    subprocess.run(
        ["sha256sum", "-c", "--status", "prereg.sha256"], cwd=test, check=True
    )
for r in oracle.values():
    o = r["oracle"]
    assert o["initial_validity"]["valid"] and o["hand_tracking"]["tracking_valid"]
    p = o["profile"]
    m = o["object_motion"]
    c = o["contacts"]
    y = (
        m["object_rise_m"] >= p["min_object_rise_m"]
        and m["object_min_support_clearance_during_hold_m"]
        >= p["min_support_clearance_m"]
        and m["object_drift_rel_hand_m"] <= p["max_object_drift_rel_hand_m"]
        and c["after_hold"]["bilateral_contact"]
        and not c["after_hold"]["support_contact"]
        and c["hold_bilateral_fraction"] >= p["min_hold_bilateral_fraction"]
    )
    assert y == bool(o["label"])
rows = {}
hashes = {}
nc = Counter()
rank = defaultdict(Counter)
masks = []
for sid in oracle:
    path = base / "original" / (sid + ".png")
    raw = np.asarray(Image.open(path).convert("RGB"))
    hashes[sid, "original"] = sha256(path.read_bytes()).hexdigest()
    assert hashes[sid, "original"] == image_index[sid]
    bounds = []
    for image in ("projected", "shifted") if hold else ("overlay",):
        path = test / (image if hold else "images") / (sid + ".png")
        pic = np.asarray(Image.open(path).convert("RGB"))
        hashes[sid, image] = sha256(path.read_bytes()).hexdigest()
        diff = (pic != raw).any(axis=2)
        bounds.append(diff)
        expected = np.rint(0.6 * raw[diff] + 0.4 * np.array([38, 223, 255])).astype(
            np.uint8
        )
        assert np.array_equal(pic[diff], expected)
    masks.append(bounds[0])
    if hold:
        assert np.array_equal(bounds[1], np.roll(bounds[0], 240, axis=1))
    nc[sid] = int(bounds[0].sum())
for t, r in zip(plan, records, strict=True):
    assert all(t[k] == r[k] for k in t) and r["status"] == "ok"
    sid = r["sample"]
    assert hashes[sid, r["image"]] == r["sha256"] and r["mask_pixels"] == nc[sid]
    condition = r["image"] + "/" + r.get("prompt", "rule")
    k = (condition, sid)
    assert k not in rows
    rows[k] = r["probabilities"]["close"]
    assert r["prediction"] == max(
        r["probabilities"], key=r["probabilities"].__getitem__
    )
samples = {(r["group"], r["z"], r["oracle"]["label"]): s for s, r in oracle.items()}
assert len(samples) == len(oracle)
for (condition, sid), score in rows.items():
    label = oracle[sid]["oracle"]["label"]
    if score >= 0.5696430902105154:
        rank[condition]["accepted_success" if label else "accepted_failure"] += 1
    if label:
        r = oracle[sid]
        other = samples[r["group"], r["z"], 0]
        delta = score - rows[condition, other]
        rank[condition]["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
        if 0 < abs(delta) < 1e-8:
            rank[condition]["tiny_win" if delta > 0 else "tiny_loss"] += 1
print(
    json.dumps(
        {
            "n_records": len(records),
            "n_states": len(oracle),
            "mask_intersection": int(np.asarray(masks).all(axis=0).sum()),
            "mask_union": int(np.asarray(masks).any(axis=0).sum()),
            "n_masks": len({m.tobytes() for m in masks}),
            "rank_and_threshold": rank,
        },
        indent=2,
    )
)
