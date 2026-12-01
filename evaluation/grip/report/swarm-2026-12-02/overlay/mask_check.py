"""Measure mask variation using registered, pixel-aligned original and overlay PNGs."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from evaluation.grip.views import OVERLAY_OPACITY, OVERLAY_RGB

root=Path(__file__).resolve().parent
rows=json.loads((root/"trials.json").read_bytes())
masked={r["sample"]:r["mask_pixels"] for r in rows}
masks=[]
for sample,num in masked.items():
    rgb=cv2.cvtColor(cv2.imread(str(root.parent/"grid"/"original"/(sample+".png"))),cv2.COLOR_BGR2RGB)
    overlay=cv2.cvtColor(cv2.imread(str(root/"images"/(sample+".png"))),cv2.COLOR_BGR2RGB)
    diff=(rgb!=overlay).any(axis=2)
    assert int(diff.sum())==num
    assert np.array_equal(overlay[diff],np.rint((1-OVERLAY_OPACITY)*rgb[diff]+OVERLAY_OPACITY*np.array(OVERLAY_RGB)).astype("uint8"))
    masks.append(diff)
out=dict(total_pixels=int(masks[0].size),common=int(np.logical_and.reduce(masks).sum()),union=int(np.logical_or.reduce(masks).sum()),unique_masks=len({hashlib.sha256(m.tobytes()).hexdigest() for m in masks}))
(root/"mask_check.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
