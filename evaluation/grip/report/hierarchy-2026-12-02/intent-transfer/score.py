"""Score instruction compliance and simulator grasp success from frozen menus."""

from collections import defaultdict, Counter
import json
from pathlib import Path

D = Path(__file__).resolve().parent
H = D.parent.parent / "swarm-2026-12-02/overlay-holdout"


def read(p):
    return json.loads(p.read_bytes())


labels = {s["sample"]: s["oracle"]["label"] for s in read(H / "oracle.json")}
plans = read(D.parent / "intent/plans.json")
responses = {
    s["sample"]: s
    for s in map(json.loads, (D / "responses.jsonl").read_text().splitlines())
}
assert len(responses) == 96
stats = defaultdict(Counter)
rows = []
for m in read(D / "menus.json"):
    cs = m["candidates"]
    h = []
    p = []
    y = []
    colors = []
    for c in cs:
        s = responses[c["sample"]]
        colors.append(c["color"])
        h.append(s["hue"]["answers"]["hue"]["choice"])
        ans = next(iter(s["hold"]["answers"].values()))
        p.append(round(ans["probabilities"]["close"], 8))
        y.append(labels[c["sample"]])
        stats["images"]["correct_hue"] += h[-1] == colors[-1]
    success = defaultdict(list)
    for task, target in [("warm", "orange"), ("cool", "blue")]:

        def choose(t, swap=False):
            plan = plans[t]["result"]
            opt = [i for i in range(4) if h[i] == plan["hue"] or plan["hue"] == "any"]
            if not opt:
                return None
            seq = (
                p
                if not swap
                else [
                    p[next(j for j in range(4) if j != i and colors[i] == colors[j])]
                    for i in range(4)
                ]
            )
            return (
                max(opt, key=seq.__getitem__)
                if plan["rank"] == "highest_hold_score"
                else opt[0]
            )

        opt = [i for i in range(4) if h[i] == plans[task]["result"]["hue"]]
        entry = {"pair": m["pair"], "height": m["height"], "task": task, "methods": {}}
        for nm, inds in {
            "compiled": [choose(task)],
            "reversed": [choose(task, True)],
            "ignore": [max(range(4), key=p.__getitem__)],
            "color_only": opt,
            "opposite": [choose("cool" if task == "warm" else "warm")],
            "oracle": [
                next((i for i in range(4) if colors[i] == target and y[i]), None)
            ],
        }.items():

            def avg(pred):
                return sum(pred(i) for i in inds if i is not None) / max(1, len(inds))

            both = avg(lambda i: colors[i] == target and y[i])
            for k, val in {
                "both": both,
                "color": avg(lambda i: colors[i] == target),
                "physical": avg(lambda i: y[i]),
                str(m["height"]): both,
                task: both,
            }.items():
                stats[nm][k] += val
            success[nm].append(both)
            entry["methods"][nm] = {"positions": inds, "both": both}
        sub = [i for i in range(4) if colors[i] == target]
        assert sum(y[i] for i in sub) == 1
        good, bad = sorted(sub, key=y.__getitem__, reverse=True)
        stats["ranking"][
            "win" if p[good] > p[bad] else "loss" if p[good] < p[bad] else "tie"
        ] += 1
        rows.append(entry)
    for nm, values in success.items():
        stats[nm]["both_orders"] += values[0] * values[1]
out = {
    "counts": stats,
    "passes": stats["compiled"]["both"] >= 36
    and stats["compiled"]["both"]
    > max(stats["ignore"]["both"], stats["color_only"]["both"]),
    "api_requests": 0,
}
for name, data in [("scored", rows), ("summary", out)]:
    (D / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
