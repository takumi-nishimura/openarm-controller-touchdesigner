"""Score task compliance and physical success separately."""

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / "swarm-2026-12-02/appearance"


def read(path):
    return list(map(json.loads,path.read_text().splitlines()))


def main():
    menus=json.loads((ROOT/"menus.json").read_bytes())
    plans=json.loads((ROOT/"plans.json").read_bytes())
    hues={r["sha256"]:r["result"]["answers"]["hue"]["choice"] for r in read(ROOT/"hues.jsonl")}
    scores={r["sha256"]:round(r["probabilities"]["close"],8) for r in read(SOURCE/"responses.jsonl")}
    labels={r["sample_id"]:r["label"] for r in read(SOURCE/"evaluator/labels.jsonl")}
    outputs=read(ROOT/"choices.jsonl")
    choices={(r["task"],r["menu"]):"ABCD".index(r["result"]["choice"]) for r in outputs}
    stats=defaultdict(Counter)
    correct_color=0
    by_menu=defaultdict(list)
    for i,menu in enumerate(menus):
        truth=["orange" if r["color"]=="original" else "blue" for r in menu]
        observed=[hues[r["sha256"]] for r in menu]
        physical=[labels[r["sample"]] for r in menu]
        prob=[scores[r["sha256"]] for r in menu]
        swap=[prob[next(k for k in range(4) if k!=j and truth[j]==truth[k])] for j in range(4)]
        correct_color+=sum(a==b for a,b in zip(truth,observed,strict=True))
        for task,target in [("warm","orange"),("cool","blue")]:
            def compiled(plan,visual,ranking):
                candidates=[j for j in range(4) if plan["hue"]=="any" or visual[j]==plan["hue"]]
                if not candidates:
                    return None
                return max(candidates,key=ranking.__getitem__) if plan["rank"]=="highest_hold_score" else candidates[0]
            plan=plans[task]["result"]
            options=dict(compiled=compiled(plan,observed,prob),llm=choices[task,i],
                         wrong_goal=compiled(plans["warm" if task=="cool" else "cool"]["result"],observed,prob),
                         wrong_scores=compiled(plan,observed,swap),oracle_color=compiled(plan,truth,prob),
                         ignore_goal=max(range(4),key=prob.__getitem__))
            valid=[j for j in range(4) if observed[j]==plan["hue"]]
            stats["color_only"]["both"]+=sum(truth[j]==target and physical[j] for j in valid)/len(valid) if valid else 0
            stats["oracle"]["both"]+=any(t==target and h for t,h in zip(truth,physical,strict=True))
            for name,j in options.items():
                hit=j is not None and truth[j]==target and physical[j]
                stats[name]["both"]+=hit
                stats[name]["color"]+=j is not None and truth[j]==target
                stats[name]["physical"]+=j is not None and physical[j]
                by_menu[name,i].append(hit)
    for (name,_),hits in by_menu.items():
        stats[name]["both_goals_per_menu"]+=all(hits)
    cost=sum(r["estimated_usd"] for r in outputs)+sum(r["estimated_usd"] for r in plans.values())
    (ROOT/"summary.json").write_text(json.dumps(dict(hue_correct=correct_color,total_images=64,results=stats,estimated_usd=cost),indent=2))


if __name__=="__main__":
    main()
