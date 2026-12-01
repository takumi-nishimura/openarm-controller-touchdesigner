"""Test target-conditioned changes between two RGB frames."""

import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from evaluation.grip.cuda_decisions import load_cuda_model
from evaluation.grip.input_images import ImageInput

ROOT = Path(__file__).resolve().parent
COLORS = {"red": (229, 50, 44), "blue": (28, 102, 233)}
DIRECTIONS = {
    "left": "Moved left.",
    "right": "Moved right.",
    "up": "Moved up.",
    "down": "Moved down.",
    "still": "Stayed in the same position.",
}


def write_json(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2) + "\n")


def frame(bg, centers):
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    for color, (x, y) in centers.items():
        draw.rectangle((x - 14, y - 14, x + 14, y + 14), fill=COLORS[color])
    data = io.BytesIO()
    img.save(data, format="PNG")
    raw = data.getvalue()
    key = hashlib.sha256(raw).hexdigest()
    path = ROOT / "frames" / (key + ".png")
    if not path.exists():
        path.write_bytes(raw)
    return key


def direction(dx, dy):
    if dx:
        return "right" if dx > 0 else "left"
    if dy:
        return "down" if dy > 0 else "up"
    return "still"


def centroid(key, color):
    with Image.open(ROOT / "frames" / (key + ".png")) as img:
        pixels = np.asarray(img)
    y, x = np.where((pixels == COLORS[color]).all(axis=-1))
    return np.array([x.mean(), y.mean()])


def dataset():
    (ROOT / "frames").mkdir(exist_ok=True)
    with Image.open(ROOT.parents[1] / "wrist.png") as img:
        wrist = ImageOps.grayscale(ImageOps.fit(img, (224, 224))).convert("RGB")
    rows = []
    for stage, bg in [
        ("flat", Image.new("RGB", (224, 224), (172, 172, 172))),
        ("wrist_composite", wrist),
    ]:
        for axis in range(2):
            for layout, (cx, cy, low, high) in enumerate(
                [(88, 125, 65, 151), (133, 91, 146, 68), (110, 110, 86, 160)]
            ):
                group = f"{axis}-{layout}"
                coords = {"red": (cx, low), "blue": (cy, high)}
                if axis:
                    coords = {c: (y, x) for c, (x, y) in coords.items()}
                a = frame(bg, coords)

                def case(edge, order, color, frames, truth, stage=stage, group=group):
                    rows.append(
                        {
                            "stage": stage,
                            "group": group,
                            "edge": edge,
                            "order": order,
                            "target": color,
                            "frames": frames,
                            "truth": truth,
                        }
                    )

                for sign in [-1, 1]:
                    delta = 41 * sign
                    moved = {c: list(xy) for c, xy in coords.items()}
                    for c, factor in [("red", 1), ("blue", -1)]:
                        moved[c][axis] += delta * factor
                    b = frame(bg, moved)
                    for order, fs in [(0, [a, b]), (1, [b, a])]:
                        for c, factor in [("red", 1), ("blue", -1)]:
                            step = delta * factor * (-1 if order else 1)
                            truth = direction(
                                step if not axis else 0, step if axis else 0
                            )
                            case(str(sign), order, c, fs, truth)
                for target, other in [("red", "blue"), ("blue", "red")]:
                    moved = {c: list(xy) for c, xy in coords.items()}
                    moved[other][axis] += 41 if (layout + axis) % 2 else -41
                    pair = [a, frame(bg, moved)]
                    case(
                        "one_still",
                        0,
                        target,
                        pair[:: 1 if layout % 2 == 0 else -1],
                        "still",
                    )
                    case("null", 0, target, [a, a], "still")
    for row in rows:
        f, s = row["frames"]
        row["centroid"] = direction(
            *(centroid(s, row["target"]) - centroid(f, row["target"]))
        )
        assert row["centroid"] == row["truth"]
    write_json("cases.json", rows)
    return rows


def question(color):
    return {
        "motion": {
            "type": "choice",
            "instructions": f"These are two successive frames from a fixed camera. From the first image to the second image, in which direction on the screen did the {color} square move? Track only the {color} square.",
            "criteria": DIRECTIONS,
        }
    }


def main():
    import socket

    assert socket.gethostname() == "mercury"
    rows = dataset()
    keys = set()
    for row in rows:
        a, b = row["frames"]
        keys.update(
            [(a, b, row["target"]), (a, a, row["target"]), (b, b, row["target"])]
        )
    ordered = sorted(keys)
    random.Random(2181).shuffle(ordered)
    model = load_cuda_model("d1-2b")
    write_json(
        "runtime.json",
        {"settings": model.settings, "questions": {c: question(c) for c in COLORS}},
    )
    lookup = {}
    with (ROOT / "responses.jsonl").open("x", buffering=1) as out:
        for a, b, c in ordered:
            media = [
                ImageInput((ROOT / "frames" / (f + ".png")).read_bytes())
                for f in [a, b]
            ]
            raw = model.predict(question(c), media)
            print(
                json.dumps({"first": a, "last": b, "target": c, "raw": raw}), file=out
            )
            lookup[a, b, c] = raw["answers"]["motion"]["choice"]
    for row in rows:
        a, b = row["frames"]
        c = row["target"]
        row.update(actual=lookup[a, b, c], first=lookup[a, a, c], last=lookup[b, b, c])
    write_json("scored.json", rows)
    summary = {}
    for stage in sorted({r["stage"] for r in rows}):
        all_stage = [r for r in rows if r["stage"] == stage]
        primary = [r for r in all_stage if r["edge"] != "null"]
        moving = [r for r in primary if r["edge"] != "one_still"]
        out = {}
        for k in ["actual", "first", "last", "centroid"]:
            out[k] = sum(r[k] == r["truth"] for r in primary)
        out["null"] = sum(
            r["actual"] == "still" for r in all_stage if r["edge"] == "null"
        )
        for name, fields in [
            ("cue", ["group", "edge", "order"]),
            ("time", ["group", "edge", "target"]),
        ]:
            pairs = defaultdict(list)
            for row in moving:
                pairs[tuple(row[k] for k in fields)].append(
                    row["actual"] == row["truth"]
                )
            assert len(pairs) == 24 and all(len(v) == 2 for v in pairs.values())
            out[name] = sum(all(v) for v in pairs.values())
        out["correct_by_direction"] = {
            d: sum(r["actual"] == d for r in primary if r["truth"] == d)
            for d in DIRECTIONS
        }
        out["confusion"] = {
            d: dict(Counter(r["actual"] for r in primary if r["truth"] == d))
            for d in DIRECTIONS
        }
        summary[stage] = out
    write_json("summary.json", summary)


if __name__ == "__main__":
    main()
