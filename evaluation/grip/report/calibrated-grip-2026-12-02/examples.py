"""Compare two demonstration orders without modifying the calibrated threshold."""

import json
from pathlib import Path

from evaluation.grip import benchmark as b
from evaluation.grip.cuda_decisions import load_cuda_model
from evaluation.grip.input_images import ImageInput

root = Path(__file__).parent


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def cameras(folder):
    return {
        r["sample_id"]: [
            ImageInput((folder / "observation" / r[k]).read_bytes())
            for k in ("main_rgb_path", "rgb_path")
        ]
        for r in rows(folder / "observation/manifest.jsonl")
    }


dev = rows(root / "dev/predictions.jsonl")
first = min(r["group_id"] for r in dev)
refs = sorted(
    (r for r in dev if r["group_id"] == first), key=lambda r: r["label"], reverse=True
)
source = cameras(Path("out/grip-sol-main-wrist-0vuIBt/views"))
unseen = cameras(Path("out/grip-calibration-115-views"))
model = load_cuda_model("d1-2b")
records = []
for order in (refs, refs[::-1]):
    tags = ["successful" if r["label"] else "failed" for r in order]
    prompt = (
        f"Each consecutive pair of images shows the fixed main camera followed by the wrist camera. The grasp in the first pair was {tags[0]}. The grasp in the second pair was {tags[1]}. The last pair is the current scene. "
        + b.GRASP_QUESTION
    )
    demos = [im for r in order for im in source[r["sample_id"]]]
    for sample, images in unseen.items():
        ans = model.predict(
            {
                "grip": {
                    "type": "choice",
                    "instructions": prompt,
                    "criteria": b.CHOICE_DESCRIPTIONS,
                }
            },
            [*demos, *images],
        )
        records.append(
            {
                "sample": sample,
                "demo_ids": [r["sample_id"] for r in order],
                "answer": ans,
            }
        )
    (root / "examples.json").write_text(json.dumps(records, indent=2))
