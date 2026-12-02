"""Join first online choices to the physical branch labels for the history ablation."""

import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).parent
for split in ("dev", "test"):
    labels = {
        (r["group"], r["step"]): r["label"]
        for r in json.loads((root / f"{split}.json").read_text())
    }
    groups = defaultdict(list)
    for r in json.loads((root / f"history-{split}.json").read_text()):
        groups[r["group"]].append(r)
    for method in ("history", "duplicate"):
        result = Counter()
        for g, rows in groups.items():
            pick = next(
                (r["step"] for r in rows if r[method]["choice"] == "close"), None
            )
            result[
                "wait" if pick is None else "held" if labels[g, pick] == 1 else "failed"
            ] += 1
        print(split, method, result)
