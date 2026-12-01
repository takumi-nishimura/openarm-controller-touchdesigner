"""Reconstruct numeric reference decisions, crossed comparisons and source anchors."""

import io
import json
import subprocess
import tarfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

gui = Path(__file__).resolve().parent.parent / "gui"
source = "18d7083478086aab24a9bd07f54b527c1cbac2eb"
repo = Path("/home/hapticslab/workspaces/nishi/src/expt-gui-manipulation")
for line in (gui / "prereg.sha256").read_text().splitlines():
    digest, path = line.split()
    assert sha256((gui / path).read_bytes()).hexdigest() == digest


def upstream(name):
    path = f"validation/d1-{name}-2026-11-30/raw-evidence.tar.gz"
    blob = subprocess.check_output(["git", "-C", str(repo), "show", f"{source}:{path}"])
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        f = t.extractfile("experiment/frozen.json")
        assert f is not None
        return {r["sequence"]: r for r in json.load(f)["requests"]}


orig = upstream("pose-component")
prompts = upstream("linguistic-pose")[1410]
scenes = {s["id"]: s for s in json.loads((gui / "scenes.json").read_bytes())}
req = json.loads((gui / "requests.json").read_bytes())
res = [json.loads(s) for s in (gui / "responses.jsonl").read_text().splitlines()]
assert len(req) == len(res) == 80
answers = {}
truth = {}
option_orders = {}
for r, a in zip(req, res, strict=True):
    key = tuple(r[k] for k in ("id", "arm", "order"))
    sid, arm, order = key
    assert key == tuple(a[k] for k in ("id", "arm", "order")) and key not in answers
    assert a["error"] is None and not a["result"]["usage"].get("truncated")
    q = r["request"]["questions"]["button"]
    raw_state = r["request"]["state"]
    state = json.loads(raw_state)
    scene = scenes[sid]
    assert state == scene["state"]
    if scene["original"]:
        assert raw_state == orig[scene["original"]]["axis-0"]["state"]
    if scene["block"] != "anchor":
        original = json.loads(orig[90006 if scene["o"] else 90005]["axis-0"]["state"])
        assert all(
            state[k] == original[k] for k in state if k != "goal_minus_block_xy_mm"
        )
        axis = 0 if scene["block"] == "negative_x" else 1
        assert state["goal_minus_block_xy_mm"][axis] == (9.5 if scene["h"] else 8.5) * (
            -1 if axis == 0 else 1
        )
        nonvar = json.loads(orig[1410]["axis-0"]["state"])["goal_minus_block_xy_mm"][
            1 - axis
        ]
        assert state["goal_minus_block_xy_mm"][1 - axis] == nonvar
    if arm in ("action", "alignment"):
        assert (
            q["instructions"]
            == prompts[f"numeric-{arm}-0"]["questions"]["button"]["instructions"]
        )
    opt = list(q["criteria"])
    option_orders[key] = opt
    model = a["result"]["answers"]["button"]
    assert set(opt) == set(model["probabilities"]) and model["choice"] == max(
        opt, key=model["probabilities"].__getitem__
    )
    answers[key] = model["choice"] in (
        "within tolerance",
        "lower the block onto the support",
    )
    xy_lim, ang_lim = state["tolerance_mm_rad"]
    xy = max(map(abs, state["goal_minus_block_xy_mm"])) <= xy_lim
    orient = abs(state["goal_orientation_error_rad"]) <= ang_lim
    truth[sid] = {
        "action": xy and orient,
        "alignment": xy and orient,
        "xy": xy,
        "orientation": orient,
        "and": xy and orient,
    }
for (sid, arm, order), options in option_orders.items():
    assert options[::-1] == option_orders[(sid, arm, 1 - order)]
for sid in scenes:
    for o in range(2):
        answers[sid, "and", o] = (
            answers[sid, "xy", o] and answers[sid, "orientation", o]
        )
scores = Counter()
edges = Counter()
for sid in scenes:
    for arm in truth[sid]:
        for o in range(2):
            scores[arm] += answers[sid, arm, o] == truth[sid][arm]
for axis in ("negative_x", "positive_y"):
    for arm in ("action", "alignment", "and"):
        for o in range(2):
            for end in ("01", "10"):
                endpoints = [axis + "-00", axis + "-" + end]
                assert [truth[s][arm] for s in endpoints] == [True, False]
                edges[arm] += all(
                    answers[s, arm, o] == truth[s][arm] for s in endpoints
                )
print(
    json.dumps(
        {
            "unique_requests": len(req),
            "order_pairs": len(req) // 2,
            "correct_of_20": scores,
            "both_edge_endpoints_correct_of_8": edges,
        },
        indent=2,
    )
)
