"""Capture the terminal wrist view after replaying each unchanged physics trial."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluation.grip import oracle
from evaluation.grip.camera import CameraConfig, WristCameraCapture, write_png_rgb
from evaluation.grip.scene import RightArmController, SceneConfig, build_eval_scene
from evaluation.grip.snapshot import load_state_snapshot, restore_integration_state

ROOT = Path(__file__).resolve().parent
GRID = ROOT.parents[1] / "swarm-2026-12-02/grid"


def main() -> None:
    cfg = SceneConfig()
    model, contract = build_eval_scene(cfg)
    ctrl = RightArmController(model, contract, open_finger_rad=cfg.open_finger_rad)
    records = []
    with WristCameraCapture(model, contract, CameraConfig()) as camera:
        for row in json.loads((GRID / "oracle.json").read_bytes()):
            sid = row["sample"]
            snap = load_state_snapshot(GRID / "states" / f"{sid}.npz")
            data = restore_integration_state(model, snap)
            with patch.object(oracle, "restore_integration_state", return_value=data) as restore:
                result = oracle.evaluate_snapshot(model, contract, ctrl, snap, expected_hand_pose=np.array(row["target"]))
            restore.assert_called_once_with(model, snap)
            assert result.to_dict() == row["oracle"]
            rgb, _ = camera.capture(data)
            path = write_png_rgb(ROOT / "post" / f"{sid}.png", rgb)
            records.append(dict(sample=sid, group=row["group"], label=result.label,
                                end_simulation_s=data.time, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (ROOT / "post.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
