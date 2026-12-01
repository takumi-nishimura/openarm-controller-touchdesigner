import hashlib
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
H = D.parent.parent / "swarm-2026-12-02/overlay-holdout"
rng = random.Random(81044)
groups = defaultdict(list)
for image in json.loads((H / "images.json").read_text()):
    groups[image["group"]].append(image)
scores = {
    r["sample"]: r
    for r in map(json.loads, (H / "responses.jsonl").read_text().splitlines())
    if r["image"] == "original"
}
assert len(groups) == 24 and len(scores) == 96
orders = list(itertools.permutations(range(4)))
derangements = [p for p in orders if all(i != j for i, j in enumerate(p))]
rng.shuffle(orders)
requests = []
for g, order in enumerate(orders):
    ids = [groups[g][i]["sample"] for i in order]
    digests = [groups[g][i]["sha256"] for i in order]
    for sid, digest in zip(ids, digests, strict=True):
        assert scores[sid]["status"] == "ok"
        assert (
            scores[sid]["sha256"]
            == digest
            == hashlib.sha256(
                (H / "original" / (sid + ".png")).read_bytes()
            ).hexdigest()
        )
    true = [format(scores[i]["probabilities"]["close"], ".6f") for i in ids]
    sham = [true[i] for i in rng.choice(derangements)]
    for arm in ["raw", "true", "sham", "scores", "raw_rot", "true_rot"]:
        k = 2 if arm.endswith("_rot") else 0
        values = sham if arm == "sham" else true
        requests.append(
            dict(
                group=g,
                arm=arm,
                ids=ids[k:] + ids[:k],
                digests=digests[k:] + digests[:k],
                scores=None if arm.startswith("raw") else values[k:] + values[:k],
            )
        )
rng.shuffle(requests)
(D / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")
