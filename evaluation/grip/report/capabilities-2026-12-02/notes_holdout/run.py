"""Run fixed source-reading requests against the local CUDA checkpoint."""

import hashlib
import json
import socket
import sys
from pathlib import Path
from time import perf_counter

import torch
import transformers

from cases import ROOT

QUESTIONS = json.loads((ROOT.parent / "notes" / "runtime.json").read_text())[
    "questions"
]

REV = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
for line in (ROOT / "prereg.sha256").read_text().splitlines():
    digest, path = line.split()
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest

ckpt = Path.home() / ".cache/huggingface/hub/models--LiquidAI--d1-2B/snapshots" / REV
model = (
    transformers.AutoModel.from_pretrained(
        ckpt, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16
    )
    .to("cuda:0")
    .eval()
)
meta = {
    "checkpoint": REV,
    "gpu": torch.cuda.get_device_name(),
    "host": socket.gethostname(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "python": sys.executable,
    "questions": QUESTIONS,
}
(ROOT / "runtime.json").write_text(json.dumps(meta, indent=2) + "\n")
with torch.inference_mode(), (ROOT / "responses.jsonl").open("x", buffering=1) as out:
    for line in (ROOT / "inputs.jsonl").read_text().splitlines():
        case = json.loads(line)
        start = perf_counter()
        raw = model.system_one(case["note"], QUESTIONS)
        torch.cuda.synchronize()
        print(
            json.dumps(
                {"id": case["id"], "raw": raw, "seconds": perf_counter() - start},
                ensure_ascii=False,
            ),
            file=out,
        )
