"""Train close-only readouts on matched development frames, without position control."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.grip.input_images import ImageInput

base = Path(__file__).parent
from runtime import load_predict

predict = load_predict("--offload" in sys.argv)
question = {
    "target": {
        "type": "box",
        "instructions": "Locate the orange target box on the worktable.",
    }
}
for root in (base / "varied",) if "--varied" in sys.argv else (base, base / "sweep"):
    data = {}
    for split in ("dev", "test"):
        source = base / "sweep" if root.name == "varied" and split == "dev" else root
        rows = json.loads((source / f"{split}.json").read_text())
        assert len(rows) == (70 if split == "dev" else 168)
        for r in rows:
            file = source / split / r["group"] / f"{r['step']}-wrist.png"
            ans = predict(question, [ImageInput(file.read_bytes())])["answers"][
                "target"
            ]
            r["box"] = ans.get("box")
            with Image.open(file) as im:
                r["rgb"] = (
                    np.asarray(
                        im.convert("RGB").resize((48, 30), Image.Resampling.BOX),
                        dtype=float,
                    ).ravel()
                    / 255
                )
        data[split] = rows
    train = [r for r in data["dev"] if r["label"] is not None]
    labels = np.array([2 * r["label"] - 1 for r in train])
    result = {}
    for method in ("box", "rgb"):

        def feature(row, method=method):
            if method == "rgb":
                return row["rgb"]
            return np.array(
                [
                    (row["box"] or {}).get(k, -1)
                    for k in ("left", "right", "top", "bottom")
                ]
            )

        x = np.stack([feature(r) for r in train])
        center = x.mean(axis=0)
        x = x - center
        k = x @ x.T
        weights = np.linalg.solve(
            k + np.eye(len(x)) * k.trace() / len(x) * 0.1, labels - labels.mean()
        )
        coef = x.T @ weights
        out = []
        for r in data["test"]:
            score = float((feature(r) - center) @ coef + labels.mean())
            out.append(
                {
                    "group": r["group"],
                    "step": r["step"],
                    "score": score,
                    "label": r["label"],
                    "box": r["box"],
                }
            )
        result[method] = out
        picks = [
            next((r for r in out if r["group"] == g and r["score"] > 0), None)
            for g in sorted({r["group"] for r in out})
        ]
        print(
            root.name,
            method,
            "held",
            sum(r is not None and r["label"] == 1 for r in picks),
            "wait",
            picks.count(None),
            flush=True,
        )
    (root / "readouts.json").write_text(json.dumps(result, indent=2))
