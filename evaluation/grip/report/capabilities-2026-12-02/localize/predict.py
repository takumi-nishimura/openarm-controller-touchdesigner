"""Ask independent native bounding-box and scalar presence questions."""

import json
import random
from pathlib import Path

from evaluation.grip.benchmark import ImageInput
from evaluation.grip.cuda_decisions import load_cuda_model

HERE = Path(__file__).resolve().parent


def main():
    rows = json.loads((HERE / "manifest.json").read_bytes())
    random.Random(12021).shuffle(rows)
    model = load_cuda_model("d1-2b")
    (HERE / "runtime.json").write_text(json.dumps(model.settings, indent=2))
    questions = {}
    for hue in ["orange", "blue"]:
        questions[hue + "_box"] = {
            "type": "box",
            "instructions": f"The visible {hue} target box on the worktable or in the gripper. Locate only a box of that color.",
        }
        questions[hue + "_present"] = {
            "type": "noul",
            "instructions": f"Is there a visible {hue} target box in this wrist-camera image?",
        }
    (HERE / "questions.json").write_text(json.dumps(questions, indent=2))
    with (HERE / "raw.jsonl").open("x", buffering=1) as out:
        for row in rows:
            img = ImageInput((HERE / "images" / (row["id"] + ".png")).read_bytes())
            answer = model.predict(questions, [img])
            out.write(json.dumps({"id": row["id"], "result": answer}) + "\n")


if __name__ == "__main__":
    main()
