"""Run the same native post-only imaging prompt as the calibration source."""

import hashlib
import json
import runpy
from pathlib import Path

from evaluation.grip.cuda_decisions import load_cuda_model
from evaluation.grip.input_images import ImageInput

HERE = Path(__file__).resolve().parent
old = runpy.run_path(str(HERE.parent / "feedback/detect.py"))
q = {
    "result": {
        "type": "choice",
        "instructions": "The image is the wrist view after lifting. " + old["QUESTION"],
        "criteria": old["OPTIONS"],
    }
}
runtime = load_cuda_model("d1-2b")
(HERE / "runtime.json").write_text(
    json.dumps({"settings": runtime.settings, "questions": q}, indent=2) + "\n"
)
images = sorted((HERE / "post").glob("*.png"))
assert len(images) == 48
with (HERE / "responses.jsonl").open("x", buffering=1) as out:
    for p in images:
        rgb = p.read_bytes()
        raw = runtime.predict(q, [ImageInput(rgb)])
        assert not raw["usage"].get("truncated")
        print(
            json.dumps(
                {
                    "sample": p.stem,
                    "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
                    "result": raw,
                }
            ),
            file=out,
        )
