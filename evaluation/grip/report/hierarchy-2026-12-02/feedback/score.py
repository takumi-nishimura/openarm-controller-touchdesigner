"""Join independent lower detections to physical labels and upper responses."""

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main() -> None:
    labels = {r["sample"]: r["label"] for r in json.loads((ROOT / "post.json").read_bytes())}
    prior = read(ROOT.parents[1] / "swarm-2026-12-02/grid/responses.jsonl")
    lower = {"pre": {r["sample"]: int(r["probabilities"]["close"] >= 0.5696430902105154) for r in prior}}
    for r in read(ROOT / "detections.jsonl"):
        lower.setdefault(f"{r['view']}-{r['order']}", {})[r["sample"]] = int(r["result"]["answers"]["result"]["choice"] == "held")
    lower.update(oracle=labels, unavailable={s:None for s in labels})
    upper_rows = read(ROOT / "upper.jsonl")
    upper = {(r["report"],r["retries"]):json.loads(next(c["text"] for m in r["body"]["output"] if m["type"]=="message" for c in m["content"] if c["type"]=="output_text"))["action"] for r in upper_rows}
    summary = defaultdict(Counter)
    for name,reports in lower.items():
        assert set(reports)==set(labels) and len(labels)==64
        for sid, report in reports.items():
            for retries in (0,1):
                label = labels[sid]
                expected = "transfer" if label else ("retry" if retries else "ask_for_help")
                action = upper[{0:"missed",1:"held",None:"unavailable"}[report],retries]
                summary[name]["correct"] += expected==action
                summary[name]["total"] += 1
                summary[name]["empty_transfer"] += not label and action=="transfer"
                summary[name]["missed_transfer"] += label and action!="transfer"
    (ROOT/"summary.json").write_text(json.dumps(dict(results=summary,estimated_usd=sum(r["estimated_usd"] for r in upper_rows)),indent=2))


if __name__ == "__main__":
    main()
