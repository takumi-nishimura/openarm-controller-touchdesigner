"""Create registered colour, object-absence and image-orientation interventions."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from evaluation.grip.camera import write_png_rgb
from evaluation.grip.scene import SceneConfig, build_eval_scene
from evaluation.grip.snapshot import load_state_snapshot, restore_integration_state

HERE = Path(__file__).resolve().parent
GRID = HERE.parents[1] / "swarm-2026-12-02/grid"


def main():
    rows = json.loads((GRID / "oracle.json").read_bytes())
    model, contract = build_eval_scene(SceneConfig())
    geom = contract.box_geom_id
    original = model.geom_rgba[geom].copy()
    group = model.geom_group[geom].item()
    output = []
    with mujoco.Renderer(model, height=300, width=480) as renderer:
        for g in sorted({r["group"] for r in rows}):
            sid = min(r["sample"] for r in rows if r["group"] == g)
            state = restore_integration_state(
                model, load_state_snapshot(GRID / "states" / f"{sid}.npz")
            )
            for hue in ["orange", "blue", "absent"]:
                model.geom_group[geom] = 5 if hue == "absent" else group
                model.geom_rgba[geom] = (
                    original[[2, 1, 0, 3]] if hue == "blue" else original
                )
                renderer.update_scene(state, camera=contract.camera_name)
                rgb = renderer.render().copy()
                renderer.enable_segmentation_rendering()
                renderer.update_scene(state, camera=contract.camera_name)
                seg = renderer.render()
                mask = (seg[:, :, 0] == geom) & (
                    seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                )
                renderer.disable_segmentation_rendering()
                assert mask.any() == (hue != "absent")
                for rot in (0, 2):
                    img = np.rot90(rgb, rot)
                    sid2 = f"{sid}-{hue}-{rot}"
                    path = write_png_rgb(HERE / "images" / f"{sid2}.png", img)
                    if hue == "orange" and rot == 0:
                        assert (
                            path.read_bytes()
                            == (GRID / "original" / f"{sid}.png").read_bytes()
                        )
                    ys, xs = np.where(np.rot90(mask, rot))
                    box = (
                        [
                            xs.min() / 480,
                            ys.min() / 300,
                            (xs.max() + 1) / 480,
                            (ys.max() + 1) / 300,
                        ]
                        if len(xs)
                        else None
                    )
                    output.append(
                        {
                            "id": sid2,
                            "group": g,
                            "hue": hue,
                            "rot": rot,
                            "box": box,
                            "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                    )
    (HERE / "manifest.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
