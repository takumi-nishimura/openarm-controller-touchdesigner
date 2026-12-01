"""Count strict wins and matched changes by reading probabilities and physics outcomes."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path

root=Path(__file__).resolve().parent
grid=root.parent/"grid"
labels={r["sample"]:r for r in json.loads((grid/"oracle.json").read_bytes())}
threshold=json.loads((root/"settings.json").read_bytes())["threshold"]
rows=[json.loads(l) for l in (root/"responses.jsonl").read_text().splitlines()]
assert len(rows)==len({(r["sample"],r["image"],r["prompt"]) for r in rows})==256
prior={r["sample"]:r for r in map(json.loads,(grid/"responses.jsonl").read_text().splitlines())}
groups=defaultdict(dict)
counts=defaultdict(Counter)
orig_exact=0
for row in rows:
    scene=labels[row["sample"]]
    arm=(row["image"],row["prompt"])
    p=row["probabilities"]["close"]
    label=scene["oracle"]["label"]
    assert row["status"]=="ok" and label in (0,1)
    groups[scene["group"],scene["z"],arm][label]=p
    if arm==("original","rule"):
        orig_exact += p == prior[row["sample"]]["probabilities"]["close"]
    if p>=threshold:
        counts[arm]["accept_success" if label else "accept_failure"]+=1
out={}
per_pair=[]
for prompt in ("rule","explained"):
    transitions=Counter()
    for z in (5,-6):
        for group in range(16):
            margin={}
            direction={}
            for image in ("original","overlay"):
                arm=(image,prompt)
                belief=groups[group,z,arm]
                assert set(belief)=={0,1}
                margin[image]=belief[1]-belief[0]
                direction[image]="win" if margin[image]>0 else "loss" if margin[image]<0 else "tie"
                counts[arm][direction[image]]+=1
            transitions[f"{direction['original']}_to_{direction['overlay']}"]+=1
            per_pair.append(dict(group=group,z=z,prompt=prompt,plain_margin=margin["original"],overlay_margin=margin["overlay"],plain_outcome=direction["original"],overlay_outcome=direction["overlay"]))
    out[prompt]={"by_image":{i:counts[i,prompt] for i in ("original","overlay")},"transitions":transitions}
out["original_rule_exact_probability_replication_of_64"]=orig_exact
out["mask_pixels_range"]=[min(r["mask_pixels"] for r in rows),max(r["mask_pixels"] for r in rows)]
(root/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
with (root/"paired.csv").open("w") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(per_pair[0]))
    writer.writeheader()
    writer.writerows(per_pair)
print(json.dumps(out,indent=2))
