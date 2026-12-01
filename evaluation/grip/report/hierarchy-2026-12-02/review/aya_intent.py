"""Rebuild all color-command scores using fixed physics labels and archived API messages."""

import hashlib
import json
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "intent"
REV = "928dc5bd985cd42c2b7393df2cf99b7a559901b4"


def original(path):
    return subprocess.check_output(
        [
            "git",
            "show",
            f"{REV}:evaluation/grip/report/swarm-2026-12-02/appearance/{path}",
        ],
        cwd=HERE,
    )


def raw(row):
    body = row["body"]
    assert (
        body["status"] == "completed"
        and body["service_tier"] == "default"
        and body["reasoning"]["effort"] == "low"
    )
    parsed = json.loads(
        next(
            c["text"]
            for m in body["output"]
            for c in m.get("content", [])
            if c["type"] == "output_text"
        )
    )
    assert parsed == row["result"]
    return parsed


def main():
    menus = json.loads((DIR / "menus.json").read_text())
    src = json.loads(original("images.json"))
    groups = sorted({r["group"] for r in src})
    rng = random.Random(1208)
    for j, (g1, g2) in enumerate(zip(groups[::2], groups[1::2], strict=True)):
        palette = ["original", "blue"]
        rng.shuffle(palette)
        m = [
            r
            for r in src
            if (r["group"], r["color"]) in {(g1, palette[0]), (g2, palette[1])}
        ]
        rng.shuffle(m)
        assert m == menus[j]
    labels = {
        r["sample_id"]: r["label"]
        for r in map(json.loads, original("evaluator/labels.jsonl").splitlines())
    }
    p = {
        r["sha256"]: r["probabilities"]["close"]
        for r in map(json.loads, original("responses.jsonl").splitlines())
    }
    hue = {
        r["sha256"]: r["result"]["answers"]["hue"]["choice"]
        for r in map(json.loads, (DIR / "hues.jsonl").read_text().splitlines())
    }
    plans = json.loads((DIR / "plans.json").read_text())
    chosen = {
        (r["task"], r["menu"]): r
        for r in map(json.loads, (DIR / "choices.jsonl").read_text().splitlines())
    }
    assert len(chosen) == 32 and len(menus) == 16 and len(hue) == 64
    cost = (
        sum(
            2 * r["body"]["usage"]["input_tokens"]
            + 10 * r["body"]["usage"]["output_tokens"]
            for r in [*plans.values(), *chosen.values()]
        )
        / 1e6
    )
    main_results = {}
    commands = {"warm": "orange", "cool": "blue"}
    plans = {k: raw(r) for k, r in plans.items()}
    assert plans == {
        k: {"hue": v, "rank": "highest_hold_score"} for k, v in commands.items()
    }
    hue_hits = 0
    same_choices = 0
    for k, col in commands.items():
        main_results[k] = {}
        for j, m in enumerate(menus):
            colors = [{"blue": "blue", "original": "orange"}[r["color"]] for r in m]
            advisory = [hue[r["sha256"]] for r in m]
            full_scores = [p[r["sha256"]] for r in m]
            scores = [round(v, 8) for v in full_scores]
            hold = [labels[r["sample"]] for r in m]
            if k == "warm":
                for r in m:
                    assert (
                        hashlib.sha256(
                            original(r["color"] + "/" + r["sample"] + ".png")
                        ).hexdigest()
                        == r["sha256"]
                    )
                hue_hits += sum(a == b for a, b in zip(colors, advisory, strict=True))
            received = json.loads(chosen[k, j]["prompt"].split("\n", 1)[1])
            assert received == {
                l: {"hue": a, "hold_score": s}
                for l, a, s in zip("ABCD", advisory, scores, strict=True)
            }
            candidates = [i for i, v in enumerate(advisory) if v == col]
            actual = [i for i, v in enumerate(colors) if v == col]
            comp = max(candidates, key=full_scores.__getitem__) if candidates else None
            same_choices += comp == "ABCD".index(raw(chosen[k, j])["choice"])
            opposite = [i for i, v in enumerate(advisory) if v != col]
            reversed_scores = [
                scores[next(t for t in range(4) if t != i and colors[t] == colors[i])]
                for i in range(4)
            ]
            choices = {
                "compiled": comp,
                "llm": "ABCD".index(raw(chosen[k, j])["choice"]),
                "wrong_goal": max(opposite, key=scores.__getitem__)
                if opposite
                else None,
                "wrong_scores": max(candidates, key=reversed_scores.__getitem__)
                if candidates
                else None,
                "oracle_color": max(actual, key=scores.__getitem__),
                "ignore_goal": max(range(4), key=scores.__getitem__),
            }
            for name, i in choices.items():
                main_results[k].setdefault(name, []).append(
                    int(i is not None and colors[i] == col and hold[i])
                )
            main_results[k].setdefault("color_only", []).append(
                sum(colors[i] == col and hold[i] for i in candidates) / len(candidates)
                if candidates
                else 0
            )
            main_results[k].setdefault("oracle", []).append(
                any(hold[i] for i in actual)
            )
    expected = json.loads((DIR / "summary.json").read_text())
    out = {}
    for arm in main_results["warm"]:
        a, b = [main_results[k][arm] for k in ["warm", "cool"]]
        out[arm] = {"warm": sum(a), "cool": sum(b), "both": sum(a) + sum(b)}
        assert expected["results"][arm]["both"] == sum(a) + sum(b)
        if "both_goals_per_menu" in expected["results"][arm]:
            out[arm]["both_goals_per_menu"] = sum(
                i and j for i, j in zip(a, b, strict=True)
            )
            assert (
                out[arm]["both_goals_per_menu"]
                == expected["results"][arm]["both_goals_per_menu"]
            )
    assert (
        hue_hits == expected["hue_correct"]
        and abs(expected["estimated_usd"] - cost) < 1e-10
    )
    (HERE / "aya_intent.json").write_text(
        json.dumps(
            {
                "matched_fixed_menus": 16,
                "hue_correct": hue_hits,
                "llm_same_as_compiled": same_choices,
                "plans": plans,
                "goal_specific_counts": out,
                "verified_usd": cost,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
