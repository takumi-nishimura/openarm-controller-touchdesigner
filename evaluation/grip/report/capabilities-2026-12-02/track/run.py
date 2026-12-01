"""Compose native per-frame grounding with a fixed displacement decision."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.grip.benchmark import ImageInput
from evaluation.grip.cuda_decisions import load_cuda_model

HERE = Path(__file__).resolve().parent
MOTION = HERE.parent / "motion"


def main():
    model = load_cuda_model("d1-2b")
    questions = {
        c: {
            "type": "box",
            "instructions": f"The {c} square. Locate its bounding rectangle.",
        }
        for c in ("red", "blue")
    }
    lookup = {}
    with (HERE / "raw.jsonl").open("x", buffering=1) as out:
        for p in sorted((MOTION / "frames").glob("*.png")):
            answers = model.predict(questions, [ImageInput(p.read_bytes())])["answers"]
            out.write(json.dumps({"id": p.stem, "answers": answers}) + "\n")
            for c, answer in answers.items():
                box = answer["box"]
                lookup[p.stem, c] = (
                    ((box["left"] + box["right"]) / 2, (box["top"] + box["bottom"]) / 2)
                    if box
                    else None
                )
    score(lookup)


def score(lookup):
    stats = defaultdict(Counter)
    for r in json.loads((MOTION / "cases.json").read_bytes()):
        p, q = [lookup[f, r["target"]] for f in r["frames"]]
        pred = "missing"
        if p and q:
            x, y = q[0] - p[0], q[1] - p[1]
            if max(abs(x), abs(y)) <= 0.03:
                pred = "still"
            elif abs(x) >= abs(y):
                pred = "right" if x > 0 else "left"
            else:
                pred = "down" if y > 0 else "up"
        cell = stats[r["stage"] + ("_null" if r["edge"] == "null" else "")]
        cell["n"] += 1
        cell["correct"] += pred == r["truth"]
        cell["missing"] += pred == "missing"
    (HERE / "summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
