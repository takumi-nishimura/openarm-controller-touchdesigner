"""Render paired scenes with optional same-colour sphere distractors."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from evaluation.grip.camera import write_png_rgb

ROOT = Path(__file__).resolve().parent
COLORS = {"orange": ".95 .32 .02 1", "blue": ".04 .33 .94 1"}


def main():
    rows = []
    for seed in range(8):
        rng = np.random.default_rng(seed + 1202)
        cells = [
            (x + rng.uniform(-0.012, 0.012), y + rng.uniform(-0.012, 0.012))
            for x in [-0.22, 0, 0.22]
            for y in [-0.14, 0.13]
        ]
        rng.shuffle(cells)
        for n in range(4):
            for clutter in [False, True]:
                objects = []
                for i, (x, y) in enumerate(cells[: 5 if clutter else 3]):
                    hue = (
                        ("orange" if i < n else "blue")
                        if i < 3
                        else ["orange", "blue"][i - 3]
                    )
                    typ = "box" if i < 3 else "sphere"
                    size = ".046 .038 .04" if i < 3 else ".047"
                    objects.append(
                        f'<geom name="g{i}" type="{typ}" size="{size}" pos="{x} {y} .043" euler="0 0 {17 * (i + seed)}" rgba="{COLORS[hue]}"/>'
                    )
                xml = (
                    '<mujoco><visual><global offwidth="480" offheight="320"/></visual><worldbody><camera name="cam" pos="0 -.52 .85" xyaxes="1 0 0 0 .85 .52" fovy="49"/><light pos="-.3 -.2 1.4"/><geom type="plane" size="2 2 .05" rgba=".48 .47 .44 1"/>'
                    + "".join(objects)
                    + "</worldbody></mujoco>"
                )
                model = mujoco.MjModel.from_xml_string(xml)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                with mujoco.Renderer(model, height=320, width=480) as render:
                    render.update_scene(data, camera="cam")
                    key = f"{seed}-{n}-{int(clutter)}"
                    path = write_png_rgb(
                        ROOT / "images" / f"{key}.png", render.render().copy()
                    )
                    render.enable_segmentation_rendering()
                    render.update_scene(data, camera="cam")
                    seg = render.render()
                    boxes = {"orange": [], "blue": []}
                    for i in range(3):
                        ys, xs = np.where(
                            (seg[:, :, 0] == model.geom(f"g{i}").id)
                            & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                        )
                        boxes["orange" if i < n else "blue"].append(
                            [
                                xs.min() / 480,
                                ys.min() / 320,
                                (xs.max() + 1) / 480,
                                (ys.max() + 1) / 320,
                            ]
                        )
                rows.append(
                    {
                        "id": key,
                        "clutter": clutter,
                        "boxes": boxes,
                        "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
    (ROOT / "manifest.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
