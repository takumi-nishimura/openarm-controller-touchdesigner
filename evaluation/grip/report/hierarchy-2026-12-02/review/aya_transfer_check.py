"""Verify appearance-transfer menus, holdings, images and order-sensitive tie handling."""

import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIR = ROOT / "intent-transfer"
REV = "928dc5bd985cd42c2b7393df2cf99b7a559901b4"


def fixed(path):
    return subprocess.check_output(
        [
            "git",
            "show",
            f"{REV}:evaluation/grip/report/swarm-2026-12-02/overlay-holdout/{path}",
        ],
        cwd=HERE,
    )


def main():
    subprocess.run(
        ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=DIR, check=True
    )
    phys = {r["sample"]: r for r in json.loads(fixed("oracle.json"))}
    menus = json.loads((DIR / "menus.json").read_text())
    index = {
        r["sample"]: r
        for r in map(json.loads, (DIR / "responses.jsonl").read_text().splitlines())
    }
    hashes = json.loads((DIR / "image-hashes.json").read_text())
    assert len(phys) == len(index) == len(hashes) == 96
    plans = json.loads((ROOT / "intent/plans.json").read_text())
    rng = random.Random(120901)
    metrics = defaultdict(Counter)
    tie = Counter()
    hue_hits = 0
    for j, m in enumerate(menus):
        n, z = divmod(j, 2)
        z = [5, -6][z]
        assert (m["pair"], m["height"]) == (n, z)
        generated = []
        for offset in range(2):
            g = n * 2 + offset
            for sid in sorted(
                s for s, r in phys.items() if (r["group"], r["z"]) == (g, z)
            ):
                generated.append(
                    {
                        "sample": sid,
                        "color": ["orange", "blue"][(n + offset) % 2],
                        "group": g,
                    }
                )
        rng.shuffle(generated)
        assert generated == m["candidates"] and len(generated) == 4
        colors = []
        scores = []
        holds = []
        guessed = []
        for c in generated:
            s = c["sample"]
            assert isinstance(s, str)
            raw = (DIR / "images" / (s + ".png")).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == hashes[s] == index[s]["sha256"]
            assert (raw == fixed("original/" + s + ".png")) == (c["color"] == "orange")
            colors.append(c["color"])
            scores.append(
                round(index[s]["hold"]["answers"]["grip"]["probabilities"]["close"], 8)
            )
            holds.append(phys[s]["oracle"]["label"])
            guessed.append(index[s]["hue"]["answers"]["hue"]["choice"])
        hue_hits += sum(x == y for x, y in zip(colors, guessed, strict=True))
        both = defaultdict(list)
        for task, color in [("warm", "orange"), ("cool", "blue")]:
            plan = plans[task]["result"]
            assert plan == {"hue": color, "rank": "highest_hold_score"}
            matching = [i for i, x in enumerate(guessed) if x == color]
            opposite = [i for i, x in enumerate(guessed) if x != color]
            assert len(matching) == 2 and sum(holds[i] for i in matching) == 1
            hi = max(matching, key=scores.__getitem__)
            low = min(matching, key=scores.__getitem__)
            good = next(i for i in matching if holds[i])
            bad = next(i for i in matching if not holds[i])
            outcome = (
                "win"
                if scores[good] > scores[bad]
                else "loss"
                if scores[good] < scores[bad]
                else "tie"
            )
            tie[outcome] += 1
            if outcome == "tie":
                tie["ties_won_by_order"] += hi == good
            for arm, selected in {
                "compiled": [hi],
                "reversed": [low],
                "ignore": [max(range(4), key=scores.__getitem__)],
                "opposite": [max(opposite, key=scores.__getitem__)],
                "color_only": matching,
                "oracle": [good],
            }.items():
                joint = sum(holds[i] and colors[i] == color for i in selected) / len(
                    selected
                )
                for k, v in {
                    "both": joint,
                    task: joint,
                    str(z): joint,
                    "color": sum(colors[i] == color for i in selected) / len(selected),
                    "physical": sum(holds[i] for i in selected) / len(selected),
                }.items():
                    metrics[arm][k] += v
                both[arm].append(joint)
        for arm, (w, cool) in both.items():
            metrics[arm]["both_orders"] += w * cool
    ref = json.loads((DIR / "summary.json").read_text())
    assert hue_hits == ref["counts"]["images"]["correct_hue"] == 96
    assert all(ref["counts"][arm] == m for arm, m in metrics.items()) and all(
        ref["counts"]["ranking"][k] == tie[k] for k in ["win", "loss", "tie"]
    )
    (HERE / "lead_transfer.json").write_text(
        json.dumps(
            {
                "verifier": "Aya (OpenAI Codex)",
                "fixed_commit": REV,
                "images": len(phys),
                "paired_groups": len(menus) // 2,
                "menus": len(menus),
                "hue_correct": hue_hits,
                "counts": metrics,
                "rank_and_ties": tie,
                "random_tie_expectation": tie["win"] + 0.5 * tie["tie"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
