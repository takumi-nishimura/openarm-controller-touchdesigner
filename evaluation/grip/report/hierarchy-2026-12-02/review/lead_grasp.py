"""Recompute grasp selection from image digests, physical records, and API bodies."""

import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "grasp"
SOURCE = HERE.parents[1] / "swarm-2026-12-02/overlay-holdout"


def main() -> None:
    labels = {r["sample"]: r["oracle"]["label"] for r in json.loads((SOURCE/"oracle.json").read_bytes())}
    requests = json.loads((RUN/"requests.json").read_bytes())
    result = Counter()
    selected = {}
    for row in map(json.loads,(RUN/"responses.jsonl").read_text().splitlines()):
        query = requests[row["index"]]
        for sample, digest in zip(query["ids"],query["digests"],strict=True):
            assert hashlib.sha256((SOURCE/"original"/f"{sample}.png").read_bytes()).hexdigest()==digest
        message = next(m for m in row["body"]["output"] if m["type"]=="message")
        answer = json.loads(message["content"][0]["text"])["choice"]
        sid = query["ids"]["ABCD".index(answer)]
        assert (query["arm"],query["group"]) not in selected
        selected[query["arm"],query["group"]]=sid
        result[query["arm"]]+=labels[sid]
        if query["arm"]=="scores":
            assert query["ids"][max(range(4),key=lambda i:float(query["scores"][i]))]==sid
    assert len(selected)==144
    gains = sum(labels[selected["true",g]] > labels[selected["raw",g]] for g in range(24))
    losses = sum(labels[selected["true",g]] < labels[selected["raw",g]] for g in range(24))
    (HERE/"lead_grasp.json").write_text(json.dumps(dict(counts=result, paired_gains=gains,paired_losses=losses), indent=2))


if __name__=="__main__":
    main()
