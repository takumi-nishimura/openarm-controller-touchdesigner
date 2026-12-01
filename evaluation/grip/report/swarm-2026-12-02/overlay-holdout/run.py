"""Evaluate three possible images separately under the same frozen rule."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from evaluation.grip import benchmark as b

root=Path(__file__).resolve().parent
settings=json.loads((root/"settings.json").read_bytes())
backend=b.create_backend("d1-2b")
assert backend.settings==settings["runtime"] and b.CHOICE_DESCRIPTIONS==settings["choices"]
with (root/"responses.jsonl").open("x",buffering=1) as out:
    for row in json.loads((root/"trials.json").read_bytes()):
        payload=(root/row["image"]/(row["sample"]+".png")).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==row["sha256"]
        result=backend.predict_images([b.ImageInput(payload,"image/png")],question=settings["question"])
        out.write(json.dumps(dict(**row,**asdict(result)))+"\n")
        assert result.status=="ok"
