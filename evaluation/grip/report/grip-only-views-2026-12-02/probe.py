"""Fit a pixel ridge probe on development groups and score untouched evaluation groups."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

root = Path("out/grip-sol-main-wrist-0vuIBt/views")
obs = root / "observation"
rows = [json.loads(x) for x in (obs / "manifest.jsonl").read_text().splitlines()]
labels = {
    r["sample_id"]: r["label"]
    for r in map(json.loads, (root / "evaluator/labels.jsonl").read_text().splitlines())
}
split = json.loads((root / "evaluator/splits.json").read_text())
dev = np.array([split[r["group_id"]] == "dev" for r in rows])
y = np.array([labels[r["sample_id"]] for r in rows])
features = []
out = {}
for name, field in [("wrist", "rgb_path"), ("head", "main_rgb_path"), ("both", None)]:
    if field:
        x = np.stack(
            [
                np.asarray(
                    Image.open(obs / r[field])
                    .convert("RGB")
                    .resize((48, 30), Image.Resampling.BOX),
                    dtype=float,
                ).ravel()
                / 255
                for r in rows
            ]
        )
        features.append(x)
    else:
        x = np.concatenate(features, axis=1)
    center = x[dev].mean(axis=0)
    x = x - center
    kernel = x @ x[dev].T
    weights = np.linalg.solve(
        kernel[dev] + np.eye(dev.sum()) * np.trace(kernel[dev]) / dev.sum() * 0.1,
        2 * y[dev] - 1,
    )
    if name == "wrist":
        other = Path("out/grip-holdout-114/dataset-16")
        outcomes = {
            r["sample_id"]: r["label"]
            for r in map(
                json.loads, (other / "evaluator/labels.jsonl").read_text().splitlines()
            )
        }
        transfer = {}
        for r in map(
            json.loads, (other / "observation/manifest.jsonl").read_text().splitlines()
        ):
            image = (
                Image.open(other / "observation" / r["rgb_path"])
                .convert("RGB")
                .resize((48, 30), Image.Resampling.BOX)
            )
            raw = np.asarray(image, dtype=float).ravel() / 255
            transfer[r["sample_id"]] = float((raw - center) @ x[dev].T @ weights)
        print(
            "transfer",
            len(transfer),
            sum((v > 0) == outcomes[k] for k, v in transfer.items()),
        )
        out["transfer"] = transfer
    scores = kernel @ weights
    out[name] = {
        r["sample_id"]: float(score)
        for r, score, isdev in zip(rows, scores, dev, strict=True)
        if not isdev
    }
    print(
        name,
        dev.sum(),
        sum((scores[~dev] > 0) == y[~dev]),
        sum((scores[~dev] > 0) & (y[~dev] == 1)),
        sum((scores[~dev] > 0) & (y[~dev] == 0)),
    )
Path(__file__).with_name("probe.json").write_text(json.dumps(out, indent=2))
