"""Run all frozen requests once, retaining both probabilities and usage."""
import hashlib
import json
import math
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModel

subprocess.run(["sha256sum", "-c", "prereg.sha256"], check=True)
checkpoint = Path("d1checkpoint").resolve()
weights = json.loads(Path("upstream-weights.json").read_bytes())
for spec in weights["files"]:
    with (checkpoint / spec["name"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]
start = time.time()
model = AutoModel.from_pretrained(str(checkpoint), trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16).to("cuda:0").eval()
runtime = dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), platform=platform.platform(), python=sys.version, executable=sys.executable, torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda, revision=weights["revision"], verified_files=len(weights["files"]), dtype=str(next(model.parameters()).dtype), started_unix=start)
with torch.inference_mode(), Path("responses.jsonl").open("x") as output:
    for row in json.loads(Path("requests.json").read_bytes()):
        state = row["request"]["state"]
        questions = row["request"]["questions"]
        t0 = time.perf_counter()
        error = None
        result = None
        try:
            result = model.system_one(state, questions)
            torch.cuda.synchronize()
            answer = result["answers"]["button"]
            probs = answer["probabilities"]
            assert set(probs) == set(questions["button"]["criteria"])
            assert all(math.isfinite(p) and 0 <= p <= 1 for p in probs.values())
            assert math.isclose(sum(probs.values()),1,abs_tol=1e-5)
            assert answer["choice"] in probs and not result["usage"].get("truncated")
            assert result["usage"]["output_tokens"] == 0
        except Exception as exc:
            error = repr(exc)
        output.write(json.dumps(dict(id=row["id"],arm=row["arm"],order=row["order"],result=result,error=error,elapsed_s=time.perf_counter()-t0),allow_nan=False)+"\n")
        output.flush()
runtime["ended_unix"] = time.time()
Path("runtime.json").write_text(json.dumps(runtime, indent=2)+"\n")
