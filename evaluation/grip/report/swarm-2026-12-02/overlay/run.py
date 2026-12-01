"""Run the four randomized image-by-wording cells, each with independent calls."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from evaluation.grip import benchmark as b

root = Path(__file__).resolve().parent
settings=json.loads((root/"settings.json").read_bytes())
schedule=json.loads((root/"trials.json").read_bytes())
backend=b.create_backend("d1-2b")
assert backend.settings == settings["runtime"] and b.CHOICE_DESCRIPTIONS == settings["choices"]
with (root/"responses.jsonl").open("x",buffering=1) as out:
    for r in schedule:
        folder=root/"images" if r["image"]=="overlay" else root.parent/"grid"/"original"
        payload=(folder/(r["sample"]+".png")).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==r["sha256"]
        result=backend.predict_images([b.ImageInput(payload,"image/png")],question=settings["questions"][r["prompt"]])
        out.write(json.dumps(dict(**r,**asdict(result)))+"\n")
        assert result.status=="ok"
