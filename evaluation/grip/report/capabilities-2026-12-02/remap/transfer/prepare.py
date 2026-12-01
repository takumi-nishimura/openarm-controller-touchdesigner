"""Construct four-action and visual remapping tests."""

import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path("../../../swarm-2026-12-02/appearance")
rows = []
words = ("fep", "nup", "zib", "lom")
buttons = ("X+2mm", "X-2mm", "open75mm", "close0mm")


def add(arm, key, state, opts, gold, **kwargs):
    rows.append(dict(id=[arm, *key], state=state, options=opts, gold=gold, **kwargs))


for pi, perm in enumerate(itertools.permutations(buttons)):
    for cue, order in itertools.product(range(4), range(2)):
        demos = list(zip(words, perm, strict=True))
        if order:
            demos.reverse()
        options = list(buttons[pi % 4 :] + buttons[: pi % 4])
        if (cue + order) % 2:
            options.reverse()
        state = (
            "Session training log:\n"
            + "".join(f"Operator said {w}. Button pressed: {b}.\n" for w, b in demos)
            + f"Operator now says {words[cue]}."
        )
        add("four", [pi, cue, order], state, options, perm[cue], mapping=perm)
images = json.loads((ROOT / SOURCE / "images.json").read_text())
groups = sorted({r["group"] for r in images})[::4]
assert len(groups) == 8
for gi, g in enumerate(groups):
    sample = sorted({r["sample"] for r in images if r["group"] == g})[0]
    for ci, color in enumerate(("orange", "blue")):
        variant = "original" if ci == 0 else "blue"
        img = SOURCE / variant / (sample + ".png")
        expected = next(
            r["sha256"]
            for r in images
            if r["sample"] == sample and r["color"] == variant
        )
        assert hashlib.sha256((ROOT / img).read_bytes()).hexdigest() == expected
        media = dict(image=str(img), sha256=expected)
        add(
            "hue",
            [gi, ci],
            "Wrist-camera image.",
            ["orange", "blue"],
            color,
            instruction="What color is the target box near the gripper fingers?",
            **media,
        )
        for mapping, order in itertools.product(range(2), repeat=2):
            demos = [
                (h, buttons[j ^ mapping]) for j, h in enumerate(("orange", "blue"))
            ]
            if (gi + order) % 2:
                demos.reverse()
            options = list(buttons[:2])[:: 1 if order == 0 else -1]
            state = "Session training log:\n" + "".join(
                f"Target box was {h}. Button pressed: {b}.\n" for h, b in demos
            )
            add(
                "image",
                [gi, ci, mapping, order],
                state + "The current target box is shown in the wrist-camera image.",
                options,
                buttons[ci ^ mapping],
                **media,
            )
            add(
                "oracle_hue",
                [gi, ci, mapping, order],
                state + f"The current target box is {color}.",
                options,
                buttons[ci ^ mapping],
            )
(ROOT / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
