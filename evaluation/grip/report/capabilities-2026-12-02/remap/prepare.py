"""Freeze demonstration and no-demonstration requests."""

import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOCABS = [("dax", "wug"), ("nep", "zov"), ("kef", "vop"), ("bim", "tul")]
BUTTONS = [("X+2mm", "X-2mm"), ("open75mm", "close0mm")]


def main():
    rows = []
    for vi, vocab in enumerate(VOCABS):
        for bi, buttons in enumerate(BUTTONS):
            for cue, candidate_order in itertools.product(range(2), repeat=2):
                for mapping, demo_order in [
                    (-1, -1),
                    *itertools.product(range(2), repeat=2),
                ]:
                    options = (
                        list(reversed(buttons)) if candidate_order else list(buttons)
                    )
                    key = [vi, bi, cue, candidate_order, mapping, demo_order]
                    demos = []
                    if mapping >= 0:
                        for j in (0, 1) if demo_order == 0 else (1, 0):
                            demos.append([vocab[j], buttons[j ^ mapping]])
                    state = (
                        "Session training log:\n"
                        + "".join(
                            f"Operator said {word}. Button pressed: {button}.\n"
                            for word, button in demos
                        )
                        + f"Operator now says {vocab[cue]}."
                    )
                    rows.append(
                        dict(
                            id=key,
                            demos=demos,
                            state=state,
                            options=options,
                            gold=buttons[cue ^ mapping] if mapping >= 0 else None,
                        )
                    )
    (HERE / "inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
