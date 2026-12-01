"""Prepare and run offline fixed-image grasp decision comparisons."""

import argparse
import json
import random
import socket
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
DATA = REPO / "evaluation/grip/fixtures/pilot-113"
CONTEXT = (
    "For each wrist-camera image, suppose the robot closes its gripper at the "
    "pictured pose and then raises its hand. A grasp succeeds if the object "
    "lifts off the support and stays held between both fingers. "
)
QUESTIONS = {
    "single": (
        "Predict the outcome of this grasp.",
        {"success": "The grasp succeeds.", "failure": "The grasp fails."},
    ),
    "four": (
        "Predict which of the two pictured grasps succeed.",
        {
            "first": "Only the first grasp succeeds.",
            "second": "Only the second grasp succeeds.",
            "both": "Both grasps succeed.",
            "neither": "Neither grasp succeeds.",
        },
    ),
    "relative": (
        "Which of the two pictured grasps is more likely to succeed?",
        {"first": "The first grasp.", "second": "The second grasp."},
    ),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare():
    splits = json.loads((DATA / "evaluator/splits.json").read_text())
    families = defaultdict(dict)
    members = defaultdict(dict)
    for row in load_rows(DATA / "evaluator/labels.jsonl"):
        group = row["group_id"]
        if splits[group] == "eval":
            label = row["label"]
            members[group][label] = row["sample_id"]
            if label == 0:
                families[row["proposal"]["proposal_kind"]][group] = True
    trials = []

    def add(mode, ids, truth):
        paths = [DATA / "observation/images" / f"{key}.png" for key in ids]
        trials.append(
            {
                "mode": mode,
                "block": block,
                "family": family,
                "ids": ids,
                "sha256": [digest(p) for p in paths],
                "truth": truth,
            }
        )

    for family, entries in sorted(families.items()):
        groups = sorted(entries)
        for a, b in zip(groups[::2], groups[1::2], strict=True):
            block = f"{a}+{b}"
            for group in (a, b):
                for label, key in sorted(members[group].items()):
                    add("single", [key], "success" if label else "failure")
            for p, q in product((0, 1), repeat=2):
                ids = [members[a][p], members[b][q]]
                for ordered, x, y in ((ids, p, q), (ids[::-1], q, p)):
                    truth = {
                        (0, 0): "neither",
                        (1, 1): "both",
                        (1, 0): "first",
                        (0, 1): "second",
                    }[x, y]
                    add("four", ordered, truth)
                    if x != y:
                        add("relative", ordered, truth)
    random.Random(1202).shuffle(trials)
    assert len(trials) == 320
    with (HERE / "trials.jsonl").open("x") as out:
        for item in trials:
            print(json.dumps(item), file=out)
    paths = [HERE / n for n in ("design.md", "run.py", "trials.jsonl")]
    paths += [
        DATA / name
        for name in ("SHA256SUMS", "evaluator/labels.jsonl", "evaluator/splits.json")
    ]
    meta = {
        "time_utc": datetime.now(UTC).isoformat(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "sha256": {str(p.relative_to(REPO)): digest(p) for p in paths},
    }
    (HERE / "preregistration.json").write_text(json.dumps(meta, indent=2) + "\n")


def run():
    from evaluation.grip.cuda_decisions import load_cuda_model
    from evaluation.grip.input_images import ImageInput

    for path, expected in json.loads((HERE / "preregistration.json").read_text())[
        "sha256"
    ].items():
        assert digest(REPO / path) == expected, path
    runtime = load_cuda_model("d1-2b")
    (HERE / "runtime.json").write_text(
        json.dumps(
            {
                **runtime.settings,
                "host": socket.gethostname(),
                "model": runtime.model,
                "time_utc": datetime.now(UTC).isoformat(),
                "command": "HF_HUB_OFFLINE=1 PYTHONPATH=. <existing-grip-cuda-python> evaluation/grip/report/swarm-2026-12-02/grip/run.py run",
            },
            indent=2,
        )
        + "\n"
    )
    with (HERE / "responses.jsonl").open("x") as out:
        for index, row in enumerate(load_rows(HERE / "trials.jsonl")):
            images = []
            for key, expected in zip(row["ids"], row["sha256"], strict=True):
                path = DATA / "observation/images" / f"{key}.png"
                assert digest(path) == expected
                images.append(ImageInput(path.read_bytes()))
            prompt, criteria = QUESTIONS[row["mode"]]
            start = perf_counter()
            result = runtime.predict(
                {
                    "grasp": {
                        "type": "choice",
                        "instructions": CONTEXT + prompt,
                        "criteria": criteria,
                    }
                },
                images,
            )
            answer = result["answers"]["grasp"]
            assert answer["choice"] in criteria
            print(
                json.dumps(
                    dict(
                        index=index,
                        **row,
                        answer=answer,
                        elapsed_ms=1000 * (perf_counter() - start),
                    )
                ),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "run"])
    if parser.parse_args().mode == "prepare":
        prepare()
    else:
        run()
