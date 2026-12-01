"""Run the locked offline numeric requests once on a local checkpoint."""

import hashlib
import json
import socket
import subprocess
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModel

HERE = Path(__file__).resolve().parent
GUI = HERE.parent / "gui"
subprocess.run(
    ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=HERE, check=True
)
spec = json.loads((GUI / "upstream-weights.json").read_text())
ckpt = HERE / "d1checkpoint"
for entry in spec["files"]:
    with (ckpt / entry["name"]).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"]
model = (
    AutoModel.from_pretrained(
        str(ckpt.resolve()),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
    )
    .to("cuda:0")
    .eval()
)
runtime = {
    "host": socket.gethostname(),
    "device": torch.cuda.get_device_name(0),
    "torch": str(torch.__version__),
    "dtype": str(next(model.parameters()).dtype),
    "revision": spec["revision"],
}
(HERE / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
with torch.inference_mode(), (HERE / "responses.jsonl").open("x", buffering=1) as f:
    for index, r in enumerate(json.loads((HERE / "requests.json").read_text())):
        t = perf_counter()
        ans = model.system_one(r["state"], r["questions"])
        torch.cuda.synchronize()
        print(
            json.dumps(
                {
                    "index": index,
                    "result": ans,
                    "elapsed_ms": (perf_counter() - t) * 1000,
                }
            ),
            file=f,
        )
