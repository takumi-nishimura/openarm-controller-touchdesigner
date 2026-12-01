"""Construct matched two-example factorial remapping problems."""

import itertools
import json
from pathlib import Path

root = Path(__file__).resolve().parent
vocabularies = [
    (("kiv", "nob"), ("zep", "fom")),
    (("bex", "yot"), ("pav", "lug")),
    (("vek", "zun"), ("sef", "gop")),
    (("mip", "tan"), ("rov", "pek")),
]
roles = [
    "The first word selects the direction (positive or negative X). The second word selects the movement distance (2 or 50 mm).",
    "The first word selects the movement distance (2 or 50 mm). The second word selects the direction (positive or negative X).",
]


def button(d, a):
    return f"X{['+', '-'][d]}{[2, 50][a]}mm"


rows = []
for vi, (first, second) in enumerate(vocabularies):
    for direction, distance, cue, demo_order, candidate_order in itertools.product(
        range(2), repeat=5
    ):
        options = [button(d, a) for d, a in itertools.product(range(2), repeat=2)]
        # Balance the location of options across vocabularies and reverse it independently.
        options = options[vi:] + options[:vi]
        if candidate_order:
            options.reverse()
        for condition, role in [
            ("hidden", 0),
            ("partial", 0),
            ("partial", 1),
            ("full", 0),
            ("full", 1),
        ]:
            examples = [(0, 0), (1, 1)]
            if condition == "full":
                examples += [(0, 1), (1, 0)]
            if demo_order:
                examples.reverse()
            prompt = (
                roles[role]
                if condition != "hidden"
                else "One word selects direction and the other movement distance."
            ) + "\nSession training log:\n"
            for i, j in examples:
                d, a = (i, j) if role == 0 else (j, i)
                prompt += f"Operator said {first[i]} {second[j]}. Button pressed: {button(direction ^ d, distance ^ a)}.\n"
            q1, q2 = cue, 1 - cue
            prompt += f"Operator now says {first[q1]} {second[q2]}."
            gold = [
                button(direction ^ q1, distance ^ q2),
                button(direction ^ q2, distance ^ q1),
            ]
            key = [
                condition,
                vi,
                direction,
                distance,
                cue,
                demo_order,
                candidate_order,
                role,
            ]
            rows.append(
                {
                    "id": key,
                    "state": prompt,
                    "options": options,
                    "gold": gold[role] if condition != "hidden" else None,
                    "gold_per_role": gold,
                }
            )
(root / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
