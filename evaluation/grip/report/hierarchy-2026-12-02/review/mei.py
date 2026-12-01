"""Independent reconstruction from model messages, stimulus manifests and pinned Git objects."""

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
review = {}


def read(p):
    return json.loads((root / p).read_bytes())


def rows(p):
    return list(map(json.loads, (root / p).read_bytes().splitlines()))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def body(r):
    b = r.get("body") or r["response"]
    assert (
        b["status"] == "completed"
        and b["model"] == "gpt-6-sol"
        and b["reasoning"]["effort"] == "low"
        and b["service_tier"] == "default"
    )
    return b


def answer(r):
    return json.loads(
        next(
            c["text"]
            for m in body(r)["output"]
            for c in m.get("content", [])
            if c["type"] == "output_text"
        )
    )


def cost(rs):
    return (
        sum(
            2 * body(r)["usage"]["input_tokens"]
            + 10 * body(r)["usage"]["output_tokens"]
            for r in rs
        )
        / 1e6
    )


def phase(desc):
    return "descend" if desc else "transport"


def pinned(repo, rev, path):
    return subprocess.check_output(["git", "-C", repo, "show", rev + ":" + path])


for directory in ["gui", "route", "adaptive"]:
    for fname in ["prereg.sha256", "results.sha256"]:
        if (root / directory / fname).exists():
            subprocess.run(
                ["sha256sum", "--check", "--status", fname],
                cwd=root / directory,
                check=True,
            )

t = read("gui/trials.json")
src = pinned(
    root,
    "928dc5b",
    "evaluation/grip/report/swarm-2026-12-02/gui-fields/responses.jsonl",
)
orig = {
    r["id"]: r["result"]["answers"]["button"]["choice"]
    for r in map(json.loads, src.splitlines())
    if r["arm"] == "scalar" and r["order"] == 0
}
q = read("gui/requests.json")
r = rows("gui/responses.jsonl")
outputs = {v["key"]: answer(v)["phase"] for v in r}
assert set(q) == set(outputs) and all(digest(v.encode()) == k for k, v in q.items())
cnt = Counter()
for s in t:
    assert all(s["actual"][a + "_judgment"] == orig[f"{a}/{s[a]}"] for a in "xy")
    assert s["permuted"] == t[s["donor"]]["actual"] and s["donor"] != s["index"]
    truth = phase(all(abs(s[a]) <= 9 for a in "xy"))
    for arm, k in s["requests"].items():
        obs = json.loads(q[k].split("Observation: ")[1])
        expect = {}
        if arm.startswith("raw"):
            expect = {f"goal_minus_block_{a}_mm": s[a] for a in "xy"}
        if arm in {"jev", "raw_jev"}:
            expect.update(s["actual"])
        if arm == "raw_permuted":
            expect.update(s["permuted"])
        assert obs == expect
        cnt[arm] += outputs[k] == truth
    for arm in ["actual", "permuted"]:
        cnt[arm + "_advice_correct"] += (
            phase(all(v == "within tolerance" for v in s[arm].values())) == truth
        )
    cnt["advice_changed"] += s["actual"] != s["permuted"]
review["gui"] = {
    "scores": cnt,
    "unique_by_arm": {a: len({s["requests"][a] for s in t}) for a in t[0]["requests"]},
    "paid_calls": len(r),
    "est_usd": cost(r),
    "client_latency": None,
}

gui = root.parents[4] / "expt-gui-manipulation"
rev = "18d7083478086aab24a9bd07f54b527c1cbac2eb"
for name, path in [
    ("rubric", "configs/decision-evaluation/xr0125-rubric-v2.json"),
    (
        "requests",
        "validation/jev-fixed-scenes-followup-2026-11-26/v2-compact-requests.json",
    ),
]:
    assert pinned(gui, rev, path) == (root / "route" / (name + ".json")).read_bytes()
rub = read("route/rubric.json")["cases"]
cases = {s["sequence"]: s["request"] for s in read("route/requests.json")["cases"]}
rr = {
    a: {r["sequence"]: r for r in rows("route/" + a + ".jsonl")}
    for a in ["direct", "family", "native", "routed", "advice"]
}
scores = {}
matches = Counter()
for a, records in rr.items():
    ok = crit = 0
    ms = []
    for idx, r in records.items():
        opts = list(cases[idx]["questions"]["button"]["criteria"])
        gold = rub[str(idx)]
        if a in {"native", "routed"}:
            ans = r["raw"]["answers"]["button"]
            choice = ans["choice"]
            assert (
                r["top3"]
                == sorted(r["options"], key=ans["probabilities"].get, reverse=True)[:3]
            )
        else:
            choice = answer(r)["choice"]
            assert r["payload"]["input"].startswith(cases[idx]["state"] + "\n")
        assert choice == r["choice"]
        if a == "advice":
            assert (
                json.loads(
                    r["payload"]["input"]
                    .split("first, second and third choices: ")[1]
                    .split(". You")[0]
                )
                == rr["native"][idx]["top3"]
            )
            assert (
                r["payload"]["text"]["format"]["schema"]["properties"]["choice"]["enum"]
                == opts
            )
            matches["advice_same_as_direct"] += choice == rr["direct"][idx]["choice"]
        if a == "routed":
            mapping = json.loads(rr["family"][idx]["payload"]["input"].splitlines()[-1])
            assert r["options"] == mapping[rr["family"][idx]["choice"]]
            matches["within_family_possible"] += bool(
                set(r["options"]) & set(gold["allowed"])
            )
        if a == "native":
            matches["top3_possible"] += bool(set(r["top3"]) & set(gold["allowed"]))
        ok += choice in gold["allowed"]
        crit += choice in gold["critical"]
        ms.append(
            r["ms"]
            + (
                rr["family"][idx]["ms"]
                if a == "routed"
                else rr["native"][idx]["ms"]
                if a == "advice"
                else 0
            )
        )
    scores[a] = {
        "allowed": None if a == "family" else ok,
        "critical": None if a == "family" else crit,
        "median_ms": median(ms),
        "est_usd": cost(records.values()) if a in {"direct", "family", "advice"} else 0,
    }
scores["routed"]["est_usd"] = scores["family"]["est_usd"]
review["route"] = {
    "scores": scores,
    "matches": matches,
    "rubric_sha256": digest((root / "route/rubric.json").read_bytes()),
    "distinct_observations": len({s["state"] for s in cases.values()}),
    "calls": 33,
}
lower = {
    r["id"]: r["result"]["answers"]["button"] for r in rows("adaptive/responses.jsonl")
}
ur = rows("adaptive/upper.jsonl")
by_key = {r["key"]: r for r in ur}
assert len(by_key) == len(ur) == 256
assert all(
    r["key"] == digest(json.dumps(r["payload"], sort_keys=True).encode()) for r in ur
)
ar = read("adaptive/routing.json")
assert len(ar) == 64 and [[s["x"], s["y"]] for s in ar] == read("adaptive/states.json")
cnt = Counter()
false_desc = Counter()
routes = Counter()
diag = Counter()
correction = Counter()
for s in ar:
    truth = phase(max(abs(s[a]) for a in "xy") <= 9)
    b = by_key[s["initial_key"]]
    reports = json.loads(b["payload"]["input"][0]["content"].split(" Reports: ")[1])
    assert reports == {
        a: {
            "verdict": lower[f"{a}/{s[a]}"]["choice"],
            "score": lower[f"{a}/{s[a]}"]["confidence"],
        }
        for a in "xy"
    }
    axis = json.loads(
        next(
            m["arguments"]
            for m in body(b)["output"]
            if m["type"] == "function_call" and m["name"] == "measure_axis"
        )
    )["axis"]
    assert axis == s["chosen"]
    routes[axis] += 1
    low = min("xy", key=lambda a: reports[a]["score"])
    outputs = {
        "lower": phase(
            all(v["verdict"] == "within tolerance" for v in reports.values())
        )
    }
    for a in "xy":
        r = by_key[s[a + "_key"]]
        x = r["payload"]["input"]
        assert (
            x[0] == b["payload"]["input"][0]
            and json.loads(x[1]["arguments"]) == {"axis": a}
            and json.loads(x[2]["output"]) == {"axis": a, "offset_mm": s[a]}
        )
        outputs[a] = answer(r)["phase"]
        other = "x" if a == "y" else "y"
        exact = phase(
            abs(s[a]) <= 9 and reports[other]["verdict"] == "within tolerance"
        )
        diag["llm_logical_route_differences"] += outputs[a] != exact
        correction[a] += exact == truth
        if axis == a:
            correction["chosen"] += exact == truth
        if low == a:
            correction["low"] += exact == truth
    outputs.update(
        chosen=outputs[axis],
        low=outputs[low],
        full=answer(by_key[s["full_key"]])["phase"],
    )
    assert json.loads(
        by_key[s["full_key"]]["payload"]["input"].split("offsets (mm): ")[1]
    ) == {a: s[a] for a in "xy"}
    diag["chosen_same_as_low"] += axis == low
    diag["oracle"] += truth in [outputs["x"], outputs["y"]]
    if outputs["x"] != outputs["y"]:
        diag["discordant"] += 1
        diag["chosen_correct"] += outputs["chosen"] == truth
    for arm, out in outputs.items():
        cnt[arm] += out == truth
        false_desc[arm] += out == "descend" and truth == "transport"
review["adaptive"] = {
    "correct": cnt,
    "false_desc": false_desc,
    "chosen_axes": routes,
    "diagnostic": diag,
    "exact_measured_AND_lower": correction,
    "unique_calls_by_stage": {
        a: len({s[a + "_key"] for s in ar}) for a in ["initial", "x", "y", "full"]
    },
    "responses": len(ur),
    "est_usd": cost(ur),
    "client_latency": None,
}
(root / "review/mei.json").write_text(json.dumps(review, indent=2) + "\n")
