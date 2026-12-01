"""Freeze a crossed tolerance experiment from two committed Jev archives."""

import io
import json
import random
import subprocess
import tarfile
from pathlib import Path

SOURCE = "/home/hapticslab/workspaces/nishi/src/expt-gui-manipulation"
COMMIT = "18d7083478086aab24a9bd07f54b527c1cbac2eb"


def previous(name):
    path = f"validation/d1-{name}-2026-11-30/raw-evidence.tar.gz"
    archive = subprocess.check_output(["git", "-C", SOURCE, "show", f"{COMMIT}:{path}"])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        rows = json.load(tar.extractfile("experiment/frozen.json"))["requests"]
    return {row["sequence"]: row for row in rows}


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


poses = previous("pose-component")
prior = previous("linguistic-pose")
states = {i: json.loads(row["axis-0"]["state"]) for i, row in poses.items()}
questions = {}
for name in ("action", "alignment"):
    questions[name] = prior[1410][f"numeric-{name}-0"]["questions"]["button"]
for name, prompt in {
    "xy": "Is the horizontal position acceptable at the goal? Both absolute horizontal offsets must be within 9 mm.",
    "orientation": "Is the orientation acceptable at the goal? The absolute orientation error must be within 0.08 rad.",
}.items():
    questions[name] = dict(questions["alignment"], instructions=prompt)

scenes = []
for block, offset_axis, sign in [("negative_x", 0, -1), ("positive_y", 1, 1)]:
    for h in (0, 1):
        for o in (0, 1):
            seq = 90006 if o else 90005
            state = dict(states[seq])
            xy = list(states[1410]["goal_minus_block_xy_mm"])
            xy[offset_axis] = sign * (9.5 if h else 8.5)
            state["goal_minus_block_xy_mm"] = xy
            identical = next((s for s, data in states.items() if data == state), None)
            scenes.append(dict(id=f"{block}-{h}{o}", block=block, h=h, o=o, synthetic=True, original=identical, state=state))
for seq in (1410, 90015):
    scenes.append(dict(id=str(seq), block="anchor", h=int(seq==90015), o=int(seq==90015), synthetic=seq!=1410, original=seq, state=states[seq]))
trials = []
for scene in scenes:
    state = json.dumps(scene["state"], separators=(",", ":"))
    if scene["original"]:
        assert state == poses[scene["original"]]["axis-0"]["state"]
    for name, q in questions.items():
        for order in (0, 1):
            opts = list(q["criteria"])[::(-1 if order else 1)]
            request = {"state":state,"questions":{"button":dict(q,criteria=dict.fromkeys(opts,""))}}
            trials.append(dict(id=scene["id"], arm=name, order=order, request=request))
random.Random(20261202).shuffle(trials)
save("scenes.json", scenes)
save("requests.json", trials)
