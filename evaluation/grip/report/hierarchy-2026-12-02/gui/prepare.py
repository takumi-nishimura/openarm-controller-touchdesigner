"""Freeze matched observation and adviser interventions from tracked inputs."""

import hashlib
import itertools
import json
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = "evaluation/grip/report/swarm-2026-12-02/gui-fields/responses.jsonl"
REVISION = "928dc5bd985cd42c2b7393df2cf99b7a559901b4"
PROMPT = (
    "A simulated robot is carrying a held block to the drop goal. Select the next phase. "
    "The block's orientation is already within tolerance. When the absolute horizontal error "
    "on each of x and y is at most 9 mm, start descending toward the support (descend). "
    "Otherwise continue horizontal transport (transport). The observation may contain measured "
    "errors, a lower-level model's axis tolerance judgments, or both. Return the appropriate phase."
)


def write(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2) + "\n")


def main():
    fixed = subprocess.check_output(["git", "show", f"{REVISION}:{SOURCE}"], cwd=HERE)
    source = [json.loads(line) for line in fixed.splitlines()]
    choices = {
        r["id"]: r["result"]["answers"]["button"]["choice"]
        for r in source
        if r["arm"] == "scalar" and r["order"] == 0
    }
    assert len(choices) == 8
    positions = list(itertools.product([-9.4, -8.6, 8.6, 9.4], repeat=2))
    donor = list(range(16))
    rng = random.Random(120203)
    while any(i == j for i, j in enumerate(donor)):
        rng.shuffle(donor)
    requests, trials = {}, []
    for i, (x, y) in enumerate(positions):
        raw = {"goal_minus_block_x_mm": x, "goal_minus_block_y_mm": y}

        def advice(point):
            return {
                axis + "_judgment": choices[f"{axis}/{value}"]
                for axis, value in zip(("x", "y"), point, strict=True)
            }

        actual, permuted = advice((x, y)), advice(positions[donor[i]])
        links = {}
        for arm, observation in [
            ("raw", raw),
            ("jev", actual),
            ("raw_jev", raw | actual),
            ("raw_permuted", raw | permuted),
        ]:
            prompt = PROMPT + "\nObservation: " + json.dumps(observation)
            key = hashlib.sha256(prompt.encode()).hexdigest()
            requests[key] = prompt
            links[arm] = key
        trials.append(
            dict(
                index=i,
                x=x,
                y=y,
                donor=donor[i],
                actual=actual,
                permuted=permuted,
                requests=links,
            )
        )
    entries = list(requests.items())
    rng.shuffle(entries)
    write("requests.json", dict(entries))
    write("trials.json", trials)


if __name__ == "__main__":
    main()
