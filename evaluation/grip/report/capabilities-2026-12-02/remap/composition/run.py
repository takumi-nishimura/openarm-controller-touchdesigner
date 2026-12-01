"""Run one frozen request list against native d1 on Mercury."""

import argparse
import json
import socket
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch
import transformers
from PIL import Image

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("stage", nargs="?", default=".")
root = HERE / parser.parse_args().stage
subprocess.run(
    ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=root, check=True
)
revision = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
snapshot = (
    Path.home() / ".cache/huggingface/hub/models--LiquidAI--d1-2B/snapshots" / revision
)
model = (
    transformers.AutoModel.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16
    )
    .to("cuda:0")
    .eval()
)
(root / "runtime.json").write_text(
    json.dumps(
        dict(
            revision=revision,
            host=socket.gethostname(),
            gpu=torch.cuda.get_device_name(),
            python=sys.executable,
            torch=torch.__version__,
            transformers=transformers.__version__,
        ),
        indent=2,
    )
    + "\n"
)
with torch.inference_mode(), (root / "raw.jsonl").open("x", buffering=1) as f:
    for line in (root / "inputs.jsonl").read_text().splitlines():
        case = json.loads(line)
        question = {
            "button": {
                "type": "choice",
                "instructions": case.get(
                    "instruction",
                    "Which button corresponds to the current cue according to this session's demonstrations?",
                ),
                "criteria": dict.fromkeys(case["options"], ""),
            }
        }
        state = case["state"]
        if "image" in case:
            media = [Image.open(root / case["image"]).convert("RGB")]
        else:
            media = None
        start = perf_counter()
        raw = model.system_one(state, question, media=media)
        torch.cuda.synchronize()
        print(
            json.dumps(
                dict(id=case["id"], raw=raw, elapsed_ms=(perf_counter() - start) * 1000)
            ),
            file=f,
        )
