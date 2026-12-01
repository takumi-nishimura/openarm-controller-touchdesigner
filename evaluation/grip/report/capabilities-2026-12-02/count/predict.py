"""Predict sets of boxes and an independent count choice."""

import json
import random
from pathlib import Path

from evaluation.grip.benchmark import ImageInput
from evaluation.grip.cuda_decisions import load_cuda_model

HERE = Path(__file__).resolve().parent


def main():
    rows = json.loads((HERE / "manifest.json").read_bytes())
    random.Random(1202).shuffle(rows)
    model = load_cuda_model("d1-2b")
    questions = {}
    for hue in ("blue", "orange"):
        questions[hue] = {
            "type": "boxes",
            "instructions": f"Every {hue} cube on the table. Exclude spheres. Return separate boxes.",
            "max": 4,
        }
        questions[hue + "_count"] = {
            "type": "choice",
            "instructions": f"How many {hue} cubes are on the table? Exclude spheres.",
            "criteria": {
                w: f"{i} cubes" for i, w in enumerate(("zero", "one", "two", "three"))
            },
        }
    (HERE / "questions.json").write_text(json.dumps(questions, indent=2))
    with (HERE / "raw.jsonl").open("x", buffering=1) as out:
        for row in rows:
            result = model.predict(
                questions,
                [ImageInput((HERE / "images" / (row["id"] + ".png")).read_bytes())],
            )
            out.write(json.dumps({"id": row["id"], "result": result}) + "\n")


if __name__ == "__main__":
    main()
