"""Score all frozen cells, including pairwise transitions, threshold outcomes, and ties."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parent
arms=["original","projected","shifted"]
data=json.loads((root/"oracle.json").read_bytes())
labels={r["sample"]:r for r in data}
assert len(data)==len(labels)==96
prior=json.loads((root.parent/"grid"/"oracle.json").read_bytes())
assert not {tuple(r["box"]) for r in data}&{tuple(r["box"]) for r in prior}
trials=json.loads((root/"trials.json").read_bytes())
threshold=json.loads((root/"settings.json").read_bytes())["threshold"]
raw=[json.loads(s) for s in (root/"responses.jsonl").read_text().splitlines()]
assert len(raw)==len({(r["sample"],r["image"]) for r in raw})==288
cells=defaultdict(dict)
counts={arm:Counter() for arm in arms}
per_height={arm:defaultdict(Counter) for arm in arms}
for response,scheduled in zip(raw,trials,strict=True):
    assert all(response[k]==v for k,v in scheduled.items())
    scene=labels[response["sample"]]
    arm=response["image"]
    label=scene["oracle"]["label"]
    assert label in (0,1) and response["status"]=="ok"
    p=response["probabilities"]["close"]
    accept=p>=threshold
    counts[arm][("TP" if accept else "FN") if label else ("FP" if accept else "TN")]+=1
    cells[scene["group"],scene["z"],arm][scene["x"]]=(label,p)
pairs=[]
transitions=defaultdict(Counter)
for g in range(24):
    for z in (5,-6):
        row={"group":g,"z":z}
        for arm in arms:
            pair=cells[g,z,arm]
            assert set(pair)=={-22,-34}
            a,b=pair.values()
            diff=(a[0]-b[0])*(a[1]-b[1])
            state="unscorable" if a[0]==b[0] else "win" if diff>0 else "loss" if diff<0 else "tie"
            counts[arm][state]+=1
            per_height[arm][z][state]+=1
            row[arm]=state
            row[f"{arm}_margin"]=diff
        for ref in ["original","shifted"]:
            transitions[ref][f"{row[ref]}_to_{row['projected']}"]+=1
        pairs.append(row)
wins={k:v["win"] for k,v in counts.items()}
met=wins["projected"]>=36 and wins["projected"]>max(wins["original"],wins["shifted"])
out=dict(groups=24,states=96,calls=288,counts=counts,by_height=per_height,transitions_to_projected=transitions,acceptance_criterion_met=met,label_distribution=dict(Counter(r["oracle"]["outcome"] for r in data)),mask_pixels_range=[min(r["mask_pixels"] for r in trials),max(r["mask_pixels"] for r in trials)],mask_intersection_range=[min(r["mask_intersection"] for r in trials),max(r["mask_intersection"] for r in trials)])
(root/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
with (root/"pairs.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(pairs[0]))
    w.writeheader()
    w.writerows(pairs)
print(json.dumps(out,indent=2))
