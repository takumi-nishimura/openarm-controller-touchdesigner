"""Run identical four native visual queries per verified RGB image."""

import hashlib
import json
import random
from pathlib import Path

from evaluation.grip.cuda_decisions import load_cuda_model
from evaluation.grip.input_images import ImageInput

ROOT = Path(__file__).resolve().parent
for line in (ROOT / "prereg.sha256").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
questions = json.loads((ROOT.parent / "localize/questions.json").read_text())
rows = json.loads((ROOT / "manifest.json").read_text())
random.Random(2209).shuffle(rows)
model = load_cuda_model("d1-2b")
(ROOT / "runtime.json").write_text(json.dumps(model.settings, indent=2) + "\n")
with (ROOT / "raw.jsonl").open("x", buffering=1) as out:
    for row in rows:
        data = (ROOT / "images" / (row["id"] + ".png")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha"]
        raw = model.predict(questions, [ImageInput(data)])
        print(json.dumps({"id": row["id"], "result": raw}), file=out)
