"""Refit using only old labels, then independently verify fresh physical evidence and rules."""

import hashlib
import itertools
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from evaluation.grip import oracle
from evaluation.grip.scene import RightArmController, SceneConfig, build_eval_scene
from evaluation.grip.snapshot import load_state_snapshot

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "calibration"
OLD = HERE.parent / "feedback"


def lines(p):
    return list(map(json.loads, p.read_text().splitlines()))


def metrics(rows):
    m = Counter((truth, int(pred)) for truth, pred in rows)
    tp, tn, fp, fn = [m[k] for k in [(1, 1), (0, 0), (0, 1), (1, 0)]]
    pos, neg = tp + fn, tn + fp
    return {
        "n": len(rows),
        "pos": pos,
        "neg": neg,
        "correct": tp + tn,
        "tp": tp,
        "tn": tn,
        "false_hold": fp,
        "missed_hold": fn,
        "ba": (tp / pos + tn / neg) / 2 if pos and neg else None,
    }


def predict(rule, p):
    side, t = rule
    if side.startswith("always"):
        return side == "always_held"
    return (p < t) if side == "decreasing" else (p > t)


def train(rows, sides):
    vals = sorted({r["score"] for r in rows})
    rules = [("always_missed", None), ("always_held", None)]
    rules.extend((s, (x + y) / 2) for x, y in itertools.pairwise(vals) for s in sides)

    def sort_key(rule):
        m = metrics([(r["label"], predict(rule, r["score"])) for r in rows])
        side, t = rule
        return (
            -m["ba"],
            m["false_hold"],
            not side.startswith("always"),
            side != "increasing",
            t or 0,
        )

    return min(rules, key=sort_key)


def main():
    for check in ["prereg.sha256", "inference.sha256"]:
        subprocess.run(["sha256sum", "--check", "--status", check], cwd=DIR, check=True)
    src = {r["sample"]: r for r in json.loads((OLD / "post.json").read_text())}
    dev = []
    for r in lines(OLD / "detections.jsonl"):
        if (r["view"], r["order"]) != ("post", 0):
            continue
        s = r["sample"]
        o = src[s]
        a = r["result"]["answers"]["result"]
        assert r["sha256"] == [o["sha256"]]
        dev.append(
            {
                "group": o["group"],
                "sample": s,
                "label": o["label"],
                "score": round(a["probabilities"]["held"], 6),
                "native": int(a["choice"] == "held"),
            }
        )
    assert dev == json.loads((DIR / "dev.json").read_text())
    frozen = json.loads((DIR / "frozen.json").read_text())
    rules = {}
    for arm, sides in [
        ("either", ["increasing", "decreasing"]),
        ("increasing_only", ["increasing"]),
    ]:
        rule = train(dev, sides)
        frozen_rule = frozen[arm]["rule"]
        assert rule == (frozen_rule["side"], frozen_rule["threshold"])
        rules[arm] = rule
        groups = {r["group"] for r in dev}
        assert len(groups) == 16
        folds = {g: train([r for r in dev if r["group"] != g], sides) for g in groups}
        assert {
            str(g): {"side": s, "threshold": t} for g, (s, t) in folds.items()
        } == frozen[arm]["fold_rules"]
        assert (
            metrics([(r["label"], predict(folds[r["group"]], r["score"])) for r in dev])
            == frozen[arm]["leave_group_out"]
        )
    truth = {r["sample"]: r for r in lines(DIR / "physical.jsonl")}
    held = {r["sample"]: r for r in lines(DIR / "responses.jsonl")}
    assert set(truth) == set(held) and len(truth) == 48
    cfg = SceneConfig()
    model, c = build_eval_scene(cfg)
    ctrl = RightArmController(model, c, open_finger_rad=cfg.open_finger_rad)
    cases = []
    for s, r in truth.items():
        g, n = map(int, (s[1:3], s[-1]))
        assert r["group"] == g and n in (0, 1)
        assert r["family"] == ("height" if g % 2 else "forward")
        assert r["x_mm"] == (0 if g % 2 else [-22, -34][n]) and (
            r["z_mm"] == [29, 43][n] if g % 2 else r["z_mm"] in (-6, 5)
        )
        twin = truth[f"g{g:02}_{1 - n}"]
        assert all(r[k] == twin[k] for k in ["jitter", "yaw", "box"])
        if g % 2 == 0:
            assert r["z_mm"] == twin["z_mm"]
        snap = load_state_snapshot(DIR / "states" / f"{s}.npz")
        replay = oracle.evaluate_snapshot(
            model, c, ctrl, snap, expected_hand_pose=np.array(r["target"])
        ).to_dict()
        assert replay == r["oracle"]
        img = (DIR / "post" / f"{s}.png").read_bytes()
        assert (
            hashlib.sha256(img).hexdigest() == r["rgb_sha256"] == held[s]["rgb_sha256"]
        )
        assert replay["label"] in (0, 1)
        a = held[s]["result"]["answers"]["result"]
        p = round(a["probabilities"]["held"], 6)
        decision = {k: predict(rule, p) for k, rule in rules.items()}
        decision.update(
            native=a["choice"] == "held",
            always_held=True,
            always_missed=False,
            sensor=min(r["force"]) >= 0.1,
        )
        cases.append((g, r["family"], replay["label"], p, decision))
    summary = json.loads((DIR / "summary.json").read_text())
    result = {}
    for fam in ("all", "forward", "height"):
        subset = [r for r in cases if fam == "all" or r[1] == fam]
        arms = {
            arm: metrics([(y, v[arm]) for _, _, y, _, v in subset])
            for arm in subset[0][4]
        }
        assert arms == summary[fam]["arms"]
        pairs = defaultdict(dict)
        for g, _, y, p, _ in subset:
            pairs[g][y] = p
        outcomes = Counter(
            "lower_on_held"
            if z[1] < z[0]
            else "higher_on_held"
            if z[1] > z[0]
            else "tied"
            for z in pairs.values()
        )
        assert outcomes == summary[fam]["pairs"]
        result[fam] = {"conditions": arms, "mixed_pair_ranks": outcomes}
    (HERE / "lead_calibration.json").write_text(
        json.dumps(
            {
                "verifier": "Aya (OpenAI Codex)",
                "old_development_rows": len(dev),
                "old_group_folds": 16,
                "rules_from_development_only": rules,
                "physics_oracle_replays_and_image_hashes": 48,
                "fresh": result,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
