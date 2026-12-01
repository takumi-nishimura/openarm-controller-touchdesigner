"""Apply the frozen score interpretation to independently saved recovery branches."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECOVERY = ROOT.parent / "recovery"


def read(path):
    return list(map(json.loads,path.read_text().splitlines()))


def main():
    rule=json.loads((ROOT/"frozen.json").read_bytes())["either"]["rule"]
    assert rule["side"]=="decreasing"
    upper={}
    for row in read(ROOT.parent/"feedback/upper.jsonl"):
        if row["retries"]!=1:
            continue
        msg=next(m for m in row["body"]["output"] if m["type"]=="message")
        upper[row["report"]]=json.loads(msg["content"][0]["text"])["action"]
    branches=json.loads((RECOVERY/"scored.json").read_bytes())["rgb"]
    counts=Counter()
    for row,branch in zip(read(RECOVERY/"decisions.jsonl"),branches,strict=True):
        assert row["i"]==branch["i"] and branch["action"]=="retry"
        held=round(row["rgb"]["answers"]["result"]["probabilities"]["held"],6)<rule["threshold"]
        action=upper["held" if held else "missed"]
        retry=action=="retry"
        counts["retries"]+=retry
        counts["unnecessary_retries"]+=retry and branch["initial"]==1
        counts["empty_advance"]+=not retry and branch["initial"]==0
        counts["final_held"]+=branch["final"] if retry else branch["initial"]
    (ROOT/"replay_policy.json").write_text(json.dumps(counts,indent=2))


if __name__=="__main__":
    main()
