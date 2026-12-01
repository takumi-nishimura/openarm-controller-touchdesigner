"""Route native RGB and force judgements through the recorded upper policy."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from PIL import Image

ROOT = Path(__file__).resolve().parent
FEEDBACK = ROOT.parent / "feedback"
upper_hash = hashlib.sha256((FEEDBACK / "upper.jsonl").read_bytes()).hexdigest()
upper = {}
for line in (FEEDBACK / "upper.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row["retries"] == 1 and row["report"] in {"held", "missed"}:
        answer = next(
            c["text"]
            for m in row["body"]["output"]
            for c in m.get("content", [])
            if c["type"] == "output_text"
        )
        upper[row["report"]] = json.loads(answer)["action"]
assert upper == {"held": "transfer", "missed": "retry"}
revision = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
ckpt = (
    Path.home() / ".cache/huggingface/hub/models--LiquidAI--d1-2B/snapshots" / revision
)
model = (
    transformers.AutoModel.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16
    )
    .to("cuda:0")
    .eval()
)
opts = {
    "held": "The box is held between the gripper fingers above the support.",
    "missed": "The box is on the support, outside the gripper's hold.",
}
image_q = "The image is the wrist view after lifting. After closing its gripper, the robot raised its hand. Is the box currently held, or has the robot missed it?"
tactile_q = "After lifting, a normal contact force of at least 0.10 N on each of the two fingers is evidence of holding the box. Do both fingers show this evidence? Report held if both do, otherwise missed."


def question(instruction):
    return {"result": {"type": "choice", "instructions": instruction, "criteria": opts}}


with torch.inference_mode(), (ROOT / "decisions.jsonl").open("x", buffering=1) as out:
    for line in (ROOT / "capture.jsonl").read_text().splitlines():
        case = json.loads(line)
        i = case["i"]
        path = ROOT / f"post/{i:02}.png"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case["rgb_sha256"]
        with Image.open(path) as im:
            start = perf_counter()
            rgb = model.system_one(None, question(image_q), media=[im.convert("RGB")])
            torch.cuda.synchronize()
            rgb_ms = 1000 * (perf_counter() - start)
        sensor = case["sensors"]
        start = perf_counter()
        touch = model.system_one(json.dumps(sensor), question(tactile_q))
        torch.cuda.synchronize()
        touch_ms = 1000 * (perf_counter() - start)
        assert all(not r["usage"].get("truncated") for r in (rgb, touch))
        exact = "held" if min(sensor.values()) >= 0.10 else "missed"
        reports = {
            "rgb": rgb["answers"]["result"]["choice"],
            "tactile": touch["answers"]["result"]["choice"],
            "threshold": exact,
        }
        actions = {k: upper[v] for k, v in reports.items()}
        actions["always_advance"] = "transfer"
        print(
            json.dumps(
                {
                    "i": i,
                    "reports": reports,
                    "actions": actions,
                    "rgb": rgb,
                    "tactile": touch,
                    "rgb_ms": rgb_ms,
                    "tactile_ms": touch_ms,
                }
            ),
            file=out,
        )

(ROOT / "runtime.json").write_text(
    json.dumps(
        {
            "upper_sha256": upper_hash,
            "upper": upper,
            "checkpoint": revision,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "image_question": question(image_q),
            "tactile_question": question(tactile_q),
        },
        indent=2,
    )
    + "\n"
)
