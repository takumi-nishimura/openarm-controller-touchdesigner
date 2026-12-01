"""Audit text demonstrations and visual queries via raw choices and RGB pairs."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "remap/transfer"


def load(name):
    rows = [json.loads(line) for line in (ROOT / name).read_text().splitlines()]
    indexed = {tuple(row["id"]): row for row in rows}
    assert len(rows) == len(indexed) == 336
    return indexed


def run():
    inputs, raw = load("inputs.jsonl"), load("raw.jsonl")
    assert inputs.keys() == raw.keys()
    answers = {k: out["raw"]["answers"]["button"]["choice"] for k, out in raw.items()}
    hues = {}
    for g in range(8):
        paths = [ROOT / inputs["hue", g, c]["image"] for c in (0, 1)]
        assert paths[0].name == paths[1].name
        frames = []
        for p, c in zip(paths, (0, 1), strict=True):
            assert (
                hashlib.sha256(p.read_bytes()).hexdigest()
                == inputs["hue", g, c]["sha256"]
            )
            with Image.open(p) as im:
                frames.append(np.array(im.convert("RGB"), dtype=int))
        target = np.any(frames[0] != frames[1], axis=-1)
        assert target.sum() > 100
        for c, frame in enumerate(frames):
            quant = np.mean(frame[target], axis=0)
            hues[g, c] = "orange" if quant[0] > quant[2] else "blue"
        assert {hues[g, 0], hues[g, 1]} == {"orange", "blue"}
    stats = Counter()
    fours = defaultdict(list)
    pair_c = defaultdict(list)
    pair_m = defaultdict(list)
    for key, row in inputs.items():
        assert not raw[key]["raw"]["usage"].get("truncated")
        ans = raw[key]["raw"]["answers"]["button"]
        assert list(ans["probabilities"]) == row["options"]
        assert ans["choice"] == max(ans["probabilities"], key=ans["probabilities"].get)
        mode, *idx = key
        if mode == "four":
            words = re.findall(
                r"Operator said (\w+)\. Button pressed: ([^\.]+)\.", row["state"]
            )
            match = re.search(r"Operator now says (\w+)\.$", row["state"])
            assert match is not None and len(dict(words)) == 4
            q = match[1]
            gold = dict(words)[q]
            fours[tuple(words)].append((q, ans["choice"] == gold))
            stats["copy_last_four"] += words[-1][1] == gold
        elif mode == "hue":
            gold = hues[tuple(idx)]
        else:
            g, c, mapping, order = idx
            demos = dict(
                re.findall(
                    r"Target box was (\w+)\. Button pressed: ([^\.]+)\.", row["state"]
                )
            )
            if mode == "image":
                assert row["sha256"] == inputs["hue", g, c]["sha256"]
                assert row["image"] == inputs["hue", g, c]["image"]
                stats["color_dictionary"] += (
                    demos[answers["hue", g, c]] == demos[hues[g, c]]
                )
            else:
                assert row["state"].endswith(
                    "The current target box is " + hues[g, c] + "."
                )
            gold = demos[hues[g, c]]
            pair_m[mode, g, c, order].append((gold, ans["choice"]))
            pair_c[mode, g, mapping, order].append((gold, ans["choice"]))
        assert gold == row["gold"]
        stats[mode + "_n"] += 1
        stats[mode + "_correct"] += gold == ans["choice"]
    assert len(fours) == 48 and all(
        len(obs) == len({q for q, _ in obs}) == 4 for obs in fours.values()
    )
    stats["four_all_four"] = sum(all(ok for _, ok in vals) for vals in fours.values())
    for kind, pairs in (("maps", pair_m), ("colors", pair_c)):
        for key, vals in pairs.items():
            assert len(vals) == len({g for g, _ in vals}) == 2
            stats[key[0] + "_both_" + kind] += all(g == p for g, p in vals)
    return stats


if __name__ == "__main__":
    (HERE / "aki_remap_transfer.json").write_text(json.dumps(run(), indent=2) + "\n")
