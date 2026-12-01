import json
import math
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
H = D.parent.parent / "swarm-2026-12-02/overlay-holdout"
truth = {
    r["sample"]: r["oracle"]["label"]
    for r in json.loads((H / "oracle.json").read_text())
}
reqs = json.loads((D / "requests.json").read_text())
raw = list(map(json.loads, (D / "responses.jsonl").read_text().splitlines()))
assert len(raw) == len(set(r["index"] for r in raw))
responses = {r["index"]: r for r in raw}
cells = defaultdict(dict)
positions = defaultdict(Counter)
for i, req in enumerate(reqs):
    g, arm = req["group"], req["arm"]
    answer = responses.get(i, {}).get("choice")
    pos = "ABCD".index(answer) if answer else None
    if pos is None:
        cells[arm][g] = (None, 0)
    else:
        sid = req["ids"][pos]
        cells[arm][g] = (sid, truth[sid])
    positions[arm][answer or "invalid"] += 1
    if arm == "true":
        pos = req["scores"].index(max(req["scores"]))
        sid = req["ids"][pos]
        cells["argmax"][g] = (sid, truth[sid])
        positions["argmax"]["ABCD"[pos]] += 1


def compare(a, b):
    pairs = [(cells[a][g], cells[b][g]) for g in range(24)]
    wins = sum(x[1] > y[1] for x, y in pairs)
    losses = sum(x[1] < y[1] for x, y in pairs)
    n = wins + losses
    return dict(
        gains=wins,
        losses=losses,
        p_one_sided=sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n,
        same_valid_candidate=sum(x[0] is not None and x[0] == y[0] for x, y in pairs),
    )


def follows(arm):
    rows = [r for r in reqs if r["arm"] == arm]
    return sum(
        cells[arm][r["group"]][0]
        in {
            s
            for s, v in zip(r["ids"], r["scores"], strict=True)
            if v == max(r["scores"])
        }
        for r in rows
    )


summary = dict(
    groups=24,
    calls=len(raw),
    valid=sum(r["choice"] is not None for r in raw),
    cost_usd=sum(r["estimated_usd"] or 0 for r in raw),
    model=dict(Counter(r["body"].get("model") for r in raw)),
    tier=dict(Counter(r["body"].get("service_tier") for r in raw)),
    successes={a: sum(x[1] for x in gs.values()) for a, gs in cells.items()},
    positions=positions,
    follows_displayed_max={
        a: follows(a) for a in ["true", "sham", "scores", "true_rot"]
    },
    pairs={
        f"{a}_vs_{b}": compare(a, b)
        for a, b in [
            ("true", "raw"),
            ("true", "sham"),
            ("true", "argmax"),
            ("scores", "argmax"),
            ("true", "scores"),
            ("true_rot", "true"),
            ("raw_rot", "raw"),
        ]
    },
)
(D / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
