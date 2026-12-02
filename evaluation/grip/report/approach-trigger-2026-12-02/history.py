"""Test whether a true prior observation changes a causal close decision."""

import json
import sys
from pathlib import Path

from evaluation.grip import benchmark as b
from evaluation.grip import demo
from evaluation.grip.input_images import ImageInput

root = Path(__file__).parent
if "--sweep" in sys.argv:
    root = root / "sweep"
model = demo.load_cuda_model("d1-2b")
question = {
    "grip": {
        "type": "choice",
        "instructions": "Images 1 and 2 are the main and wrist views at the start of approach. Images 3 and 4 are the main and wrist views now. Decide for the NOW views: if the fingers close here and lift, will both jaws hold the object? Close only when they can hold it.",
        "criteria": b.CHOICE_DESCRIPTIONS,
    }
}
out = []
for split in [sys.argv[1]]:
    rows = json.loads((root / f"{split}.json").read_text())
    assert len(rows) == (70 if split == "dev" else 168)
    for row in rows:
        folder = root / split / row["group"]

        def frames(i, folder=folder):
            return [
                ImageInput((folder / f"{i}-{tag}.png").read_bytes())
                for tag in ("head", "wrist")
            ]

        current = frames(row["step"])
        answers = {}
        for name, reference in [("history", frames(0)), ("duplicate", current)]:
            answers[name] = model.predict(question, [*reference, *current])["answers"][
                "grip"
            ]
        out.append(
            {"split": split, "group": row["group"], "step": row["step"], **answers}
        )
    (root / f"history-{split}.json").write_text(json.dumps(out, indent=2))
