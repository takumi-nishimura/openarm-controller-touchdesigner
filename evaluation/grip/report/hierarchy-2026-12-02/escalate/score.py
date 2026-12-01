"""Compute the cost-constrained cascade and matched controls on frozen cases."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
FB = ROOT.parent/"feedback"


def read(path):
    return list(map(json.loads,path.read_text().splitlines()))


def main():
    labels={r["sample"]:r["label"] for r in json.loads((FB/"post.json").read_bytes())}
    probs={r["sample"]:r["result"]["answers"]["result"]["probabilities"]["held"] for r in read(FB/"detections.jsonl") if r["view"]=="post" and r["order"]==0}
    opts={"d1":{s:p>=.5 for s,p in probs.items()},"image":{},"advice":{}}
    calls=read(ROOT/"responses.jsonl")
    for r in calls:
        body=r["body"]
        content=next(c["text"] for m in body["output"] if m["type"]=="message" for c in m["content"] if c["type"]=="output_text")
        opts[r["arm"]][r["sample"]]=json.loads(content)["outcome"]=="held"
    assert all(len(v)==64 for v in opts.values())
    fixed=random.Random(1207).sample(sorted(labels),32)
    nearest=sorted(probs,key=lambda s:(abs(probs[s]-.5),hashlib.sha256(s.encode()).digest()))[:32]
    for name,selected in [("uncertainty",nearest),("random",fixed)]:
        opts[name]={s:(opts["image"] if s in selected else opts["d1"])[s] for s in labels}
    stats={}
    for name,pred in opts.items():
        stats[name]=dict(correct=sum(v==labels[s] for s,v in pred.items()),tp=sum(v and labels[s] for s,v in pred.items()),fp=sum(v and not labels[s] for s,v in pred.items()))
    (ROOT/"summary.json").write_text(json.dumps(dict(results=stats,random_expected=(stats["image"]["correct"]+stats["d1"]["correct"])/2,
        median_s={arm:median(r["duration_s"] for r in calls if r["arm"]==arm) for arm in ["image","advice"]},estimated_usd=sum(r["estimated_usd"] for r in calls)),indent=2))


if __name__=="__main__":
    main()
