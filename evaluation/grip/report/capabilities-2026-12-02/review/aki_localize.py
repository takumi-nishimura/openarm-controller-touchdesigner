"""Rebuild wrist-view ground truth separately and audit every saved answer."""

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation.grip.camera import WristCameraCapture, write_png_rgb
from evaluation.grip.scene import SceneConfig, build_eval_scene
from evaluation.grip.snapshot import load_state_snapshot, restore_integration_state

ROOT = Path(__file__).resolve().parents[1]
BRANCH = ROOT / "localize"
GRID = ROOT.parent / "swarm-2026-12-02/grid"


def overlap(a, b):
    a, b = np.array(a), np.array(b)
    intersection = np.maximum(
        0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    ).prod()
    return intersection / (
        (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
    )


def audit():
    cases = json.loads((BRANCH / "manifest.json").read_text())
    oracle = json.loads((GRID / "oracle.json").read_text())
    eligible = {}
    for row in oracle:
        eligible.setdefault(row["group"], []).append(row["sample"])
    raw = [json.loads(x) for x in (BRANCH / "raw.jsonl").read_text().splitlines()]
    answers = {r["id"]: r["result"]["answers"] for r in raw}
    assert len(cases) == len(raw) == len(answers) == 96 and set(answers) == {
        r["id"] for r in cases
    }
    stats = Counter()
    ious = []
    model, contract = build_eval_scene(SceneConfig())
    gid = contract.box_geom_id
    rgba = model.geom_rgba[gid].copy()
    group = int(model.geom_group[gid])
    with (
        tempfile.TemporaryDirectory() as tmp,
        WristCameraCapture(model, contract) as cam,
    ):
        for row in cases:
            sid, hue, rot = row["id"].split("-")
            assert (
                sid == min(eligible[row["group"]])
                and hue == row["hue"]
                and int(rot) == row["rot"]
            )
            sim = restore_integration_state(
                model, load_state_snapshot(GRID / "states" / (sid + ".npz"))
            )
            model.geom_group[gid] = 5 if hue == "absent" else group
            model.geom_rgba[gid] = rgba[[2, 1, 0, 3]] if hue == "blue" else rgba
            rgb, segmentation = cam.capture(sim)
            image = rgb if rot == "0" else rgb[::-1, ::-1, :]
            path = write_png_rgb(Path(tmp) / "regen.png", image)
            saved = (BRANCH / "images" / (row["id"] + ".png")).read_bytes()
            assert (
                path.read_bytes() == saved
                and hashlib.sha256(saved).hexdigest() == row["sha"]
            )
            truth_box = None
            if segmentation.box_bbox_px:
                x1, y1, x2, y2 = segmentation.box_bbox_px
                truth_box = np.array([x1, y1, x2 + 1, y2 + 1]) / [480, 300, 480, 300]
                if rot != "0":
                    truth_box = 1 - truth_box[[2, 3, 0, 1]]
                np.testing.assert_allclose(truth_box, row["box"], atol=1e-12)
            else:
                assert hue == "absent" and row["box"] is None
            for query in ["orange", "blue"]:
                output = answers[row["id"]]
                box = output[query + "_box"]["box"]
                present = output[query + "_present"]["noul"] >= 0.5
                if query != hue:
                    stats["negative"] += 1
                    stats["negative_box"] += box is not None
                    stats["negative_presence"] += present
                    continue
                assert truth_box is not None and box is not None
                pred = [box[key] for key in ("left", "top", "right", "bottom")]
                ious.append(overlap(truth_box, pred))
                stats["positive"] += 1
                stats["positive_hit"] += int(ious[-1] >= 0.5)
                stats["positive_presence"] += present
    positive = [c for c in cases if c["box"]]
    baselines = {}
    for condition in ["all", "rotation"]:
        baseline = []
        for c in positive:
            train = [
                d["box"]
                for d in positive
                if d["group"] != c["group"]
                and (condition == "all" or c["rot"] == d["rot"])
            ]
            baseline.append(overlap(c["box"], np.median(train, axis=0)))
        baselines[condition + "_median_box_hits"] = int(
            np.count_nonzero(np.array(baseline) >= 0.5)
        )
        baselines[condition + "_median_box_median_iou"] = float(np.median(baseline))
    reported = json.loads((BRANCH / "summary.json").read_text())
    assert abs(np.median(ious) - reported["median_iou"]) < 1e-12
    assert reported["cells"]["positive"]["iou_pass"] == stats["positive_hit"]
    return {
        "regenerated_rgb_and_bounds": len(cases),
        "min_iou": min(ious),
        "median_iou": float(np.median(ious)),
        **stats,
        **baselines,
    }


if __name__ == "__main__":
    (ROOT / "review/aki_localize.json").write_text(json.dumps(audit(), indent=2) + "\n")
