"""Show one paired distractor intervention using raw instance boxes."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent


def main():
    cases = {r["id"]: r for r in json.loads((HERE / "manifest.json").read_bytes())}
    outputs = {
        r["id"]: r["result"]["answers"]
        for r in map(json.loads, (HERE / "raw.jsonl").read_text().splitlines())
    }
    # Select the first three-cube condition whose returned count changes with the spheres.
    key = next(
        k
        for k in sorted(cases)
        if k.endswith("-3-1") and outputs[k]["orange"]["count"] != 3
    )
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.05), layout="constrained")
    for ax, cond, title in zip(
        axes, ("0", "1"), ("Cubes only", "Same-colour spheres added"), strict=True
    ):
        k = key[:-1] + cond
        ax.imshow(
            Image.open(HERE / "images" / (k + ".png")),
            extent=(0, 1, 1, 0),
            aspect="auto",
        )
        for box in cases[k]["boxes"]["orange"]:
            l, t, r, b = box
            ax.add_patch(
                Rectangle(
                    (l, t), r - l, b - t, fill=False, color="white", linewidth=2.2
                )
            )
        for d in outputs[k]["orange"]["boxes"]:
            box = d["box"]
            l, t, r, b = [box[x] for x in ("left", "top", "right", "bottom")]
            ax.add_patch(
                Rectangle(
                    (l, t),
                    r - l,
                    b - t,
                    fill=False,
                    color="#25242d",
                    linestyle="--",
                    linewidth=1.8,
                )
            )
        ax.set_title(
            title
            + "\nCount choice = "
            + outputs[k]["orange_count"]["choice"]
            + "; boxes returned = "
            + str(outputs[k]["orange"]["count"]),
            fontsize=10,
        )
        ax.axis("off")
    fig.text(
        0.5,
        0.015,
        "Solid white: simulator target     Dashed black: Jev prediction",
        ha="center",
        fontsize=9,
    )
    fig.savefig(HERE / "distractors.png", dpi=160, bbox_inches="tight", pad_inches=0.12)


if __name__ == "__main__":
    main()
