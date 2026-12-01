"""Judge hold status from rendered frames without access to the evaluator."""

import hashlib
import itertools
import json
import random
from pathlib import Path

from evaluation.grip.benchmark import ImageInput
from evaluation.grip.cuda_decisions import load_cuda_model

ROOT = Path(__file__).resolve().parent
GRID = ROOT.parents[1] / "swarm-2026-12-02/grid"
OPTIONS = {"held": "The box is held between the gripper fingers above the support.",
           "missed": "The box is on the support, outside the gripper's hold."}
QUESTION = "After closing its gripper, the robot raised its hand. Is the box currently held, or has the robot missed it?"


def main() -> None:
    cases = list(itertools.product(sorted((ROOT / "post").glob("*.png")), ("post", "before_after"), (0, 1)))
    random.Random(1206).shuffle(cases)
    runtime = load_cuda_model("d1-2b")
    (ROOT / "settings.json").write_text(json.dumps(runtime.settings, indent=2))
    with (ROOT / "detections.jsonl").open("x", buffering=1) as out:
        for path, view, order in cases:
            paths = [path] if view == "post" else [GRID / "original" / path.name, path]
            intro = "The image is the wrist view after lifting. " if view == "post" else "The first image is before closing and the second is after lifting, from the wrist camera. "
            criteria = dict(list(OPTIONS.items())[::(-1 if order else 1)])
            question = {"result": {"type": "choice", "instructions": intro + QUESTION, "criteria": criteria}}
            media = [ImageInput(p.read_bytes()) for p in paths]
            result = runtime.predict(question, media)
            out.write(json.dumps(dict(sample=path.stem, view=view, order=order,
                                      sha256=[hashlib.sha256(m.rgb_bytes).hexdigest() for m in media],result=result))+"\n")


if __name__ == "__main__":
    main()
