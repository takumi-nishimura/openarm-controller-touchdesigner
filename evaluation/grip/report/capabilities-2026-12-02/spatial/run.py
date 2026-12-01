"""Ground ordinal spatial references and compare with sorting detected instances."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.grip.benchmark import ImageInput
from evaluation.grip.cuda_decisions import load_cuda_model

HERE = Path(__file__).resolve().parent
COUNT = HERE.parent / "count"
NAMES = ("leftmost", "middle", "rightmost")


def array(d):
    return [d[k] for k in ("left", "top", "right", "bottom")] if d else None


def cx(b):
    return (b[0] + b[2]) / 2


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return (
        w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
    )


def main():
    orig = {
        r["id"]: r["result"]["answers"]
        for r in map(json.loads, (COUNT / "raw.jsonl").read_text().splitlines())
    }
    model = load_cuda_model("d1-2b")
    totals = defaultdict(Counter)
    with (HERE / "raw.jsonl").open("x", buffering=1) as out:
        for r in json.loads((COUNT / "manifest.json").read_bytes()):
            for hue, boxes in r["boxes"].items():
                if len(boxes) != 3:
                    continue
                gold = sorted(boxes, key=cx)
                qs = {
                    n: {
                        "type": "box",
                        "instructions": f"Locate the {n} of the three {hue} cubes when their centers are ordered from left to right on the screen. Ignore all spheres.",
                    }
                    for n in NAMES
                }
                ans = model.predict(
                    qs,
                    [ImageInput((COUNT / "images" / (r["id"] + ".png")).read_bytes())],
                )["answers"]
                preds = sorted(
                    [array(d["box"]) for d in orig[r["id"]][hue]["boxes"]], key=cx
                )
                out.write(
                    json.dumps({"id": r["id"], "hue": hue, "answers": ans}) + "\n"
                )
                for method, results in [
                    ("direct", [array(ans[n]["box"]) for n in NAMES]),
                    ("sorted", preds if len(preds) == 3 else [None] * 3),
                ]:
                    cell = totals[f"{method}_spheres_{r['clutter']}"]
                    ok = []
                    for i, b in enumerate(results):
                        overlaps = [iou(b, g) if b else 0 for g in gold]
                        hit = overlaps[i] >= 0.5 and overlaps[i] == max(overlaps)
                        ok.append(hit)
                        cell[NAMES[i]] += hit
                        near = (
                            min(
                                abs(cx(gold[i]) - cx(other))
                                for j, other in enumerate(gold)
                                if j != i
                            )
                            < 0.05
                        )
                        cell[f"near_{near}_n"] += 1
                        cell[f"near_{near}_hit"] += hit
                    cell["three_correct"] += all(ok)
                    cell["images"] += 1
    (HERE / "summary.json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
