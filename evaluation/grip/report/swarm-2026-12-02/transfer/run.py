"""Run the pinned single-image transfer experiment from the repository root."""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from evaluation.grip import benchmark as b

ROOT = Path(__file__).resolve().parent
GRIP = ROOT.parents[2]
PREVIOUS = GRIP / "report/followup-2026-11-30"


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main(output):
    settings = json.loads((PREVIOUS / "verbal/d1-settings.json").read_text())
    assert settings["choices"] == b.CHOICE_DESCRIPTIONS
    prior = {
        r["ids"][0]: r["sha256"][0]
        for r in read_rows(PREVIOUS / "holdout/d1.jsonl")
        if len(r["ids"]) == 1
    }
    inputs = []
    hashes = {}
    for seed, dataset, manifest in [
        (113, GRIP / "fixtures/pilot-113", GRIP / "fixtures/pilot-113/SHA256SUMS"),
        (114, ROOT / "seed114", ROOT / "seed114.sha256"),
    ]:
        subprocess.run(
            ["sha256sum", "--check", "--status", manifest], cwd=dataset, check=True
        )
        labels = b.load_labels(dataset)
        splits = b.load_splits(dataset)
        assert splits is not None
        hashes[seed] = set()
        for r in sorted(b.load_manifest(dataset), key=lambda r: r["sample_id"]):
            sid, group = r["sample_id"], r["group_id"]
            truth = labels[sid]
            assert group == truth["group_id"]
            png = b.resolve_rgb_path(dataset, r["rgb_path"]).read_bytes()
            digest = hashlib.sha256(png).hexdigest()
            assert digest not in hashes[seed]
            hashes[seed].add(digest)
            if seed == 114 and splits[group] == "dev":
                continue
            prior114 = seed == 114 and sid in prior
            if prior114:
                assert digest == prior[sid]
            inputs.append(
                (
                    {
                        "seed": seed,
                        "split": splits[group],
                        "group": group,
                        "sample_id": sid,
                        "sha256": digest,
                        "label": truth["label"],
                        "family": truth["proposal"]["proposal_kind"].split("_")[1],
                        "prior114": prior114,
                    },
                    png,
                )
            )
    assert hashes[113].isdisjoint(hashes[114]) and len(inputs) == 126
    assert sum(1 for r, _ in inputs if r["prior114"]) == len(prior) == 8
    backend = b.create_backend("d1-2b")
    assert isinstance(backend, b.CudaDecisionBackend)
    assert backend.settings["revision"] == settings["runtime"]["revision"]
    output.mkdir(exist_ok=True, parents=True)
    (output / "runtime.json").write_text(
        json.dumps(
            {
                "runtime": backend.settings,
                "question": settings["questions"]["rule"],
                "choices": settings["choices"],
            },
            indent=2,
        )
        + "\n"
    )
    with (output / "trials.jsonl").open("x", buffering=1) as f:
        for r, png in inputs:
            inference = backend.predict_images(
                [b.ImageInput(png)], question=settings["questions"]["rule"]
            )
            assert inference.status == "ok", inference
            print(json.dumps({**r, **asdict(inference)}), file=f)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
