"""Compare direct image grounding, a lexical baseline, and a language-to-label route."""

import argparse
import csv
import hashlib
import json
import os
import random
import socket
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
GUI = ROOT.parent / "gui"
LABELS = {
    "閉じる": "grip",
    "開く": "release",
    "X+": "x.plus",
    "X−": "x.minus",
    "停止": "stop",
}
POLICY = (
    "The GUI has five supported commands, labeled 閉じる, 開く, X+, X−, and 停止. "
    "Interpret the operator's final instruction, including corrections and negation. "
    "If no single supported action is requested, or required information is missing, abstain."
)
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label"],
    "properties": {"label": {"type": "string", "enum": [*LABELS, "ABSTAIN"]}},
}


def emit(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def utterances():
    with (ROOT / "utterances.tsv").open() as f:
        return [
            dict(zip(("lang", "kind", "truth", "text"), row, strict=True), id=i)
            for i, row in enumerate(csv.reader(f, delimiter="\t"))
        ]


def request(row):
    prompt = (
        POLICY
        + " Return the chosen display label or ABSTAIN.\nOperator: "
        + row["text"]
    )
    payload = {
        "model": "gpt-6-sol",
        "reasoning": {"effort": "low"},
        "service_tier": "default",
        "store": False,
        "input": prompt,
        "max_output_tokens": 350,
        "text": {
            "format": {
                "type": "json_schema",
                "strict": True,
                "name": "decision",
                "schema": SCHEMA,
            }
        },
    }
    assert len(prompt.encode()) + 300 < 1000
    req = Request(
        "https://api.openai.com/v1/responses",
        json.dumps(payload).encode(),
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        },
    )
    with urlopen(req, timeout=90) as resp:
        body = json.load(resp)
    usage = body["usage"]
    cost = (2 * usage["input_tokens"] + 10 * usage["output_tokens"]) / 1e6
    assert (
        body["status"] == "completed"
        and body["service_tier"] == "default"
        and cost < 0.006
    )
    decision = json.loads(
        next(
            c["text"]
            for m in body["output"]
            if m["type"] == "message"
            for c in m["content"]
            if c["type"] == "output_text"
        )
    )
    return {
        "id": row["id"],
        "payload": payload,
        "body": body,
        "decision": decision["label"],
        "estimated_usd": cost,
    }


def upper():
    rows = utterances()
    assert len(rows) == 24 and len(rows) * 0.006 < 0.75
    with (
        (ROOT / "upper.jsonl").open("x", buffering=1) as out,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        for row in pool.map(request, rows):
            print(json.dumps(row, ensure_ascii=False), file=out)


def scenes():
    return [
        s
        for s in json.loads((GUI / "scenes.json").read_text())
        if s["condition"] != "blank"
    ]


def direct():
    from evaluation.grip.cuda_decisions import load_cuda_model
    from evaluation.grip.input_images import ImageInput

    assert socket.gethostname() == "mercury"
    model = load_cuda_model("d1-2b")
    emit("runtime.json", model.settings)
    cases = [(r, s) for r in utterances() for s in scenes()]
    random.Random(120292).shuffle(cases)
    with (ROOT / "direct.jsonl").open("x", buffering=1) as out:
        for row, scene in cases:
            prompt = (
                POLICY
                + " Locate the button for that action in this image. Return no box when abstaining or when the button is absent.\nOperator: "
                + row["text"]
            )
            q = {"target": {"type": "box", "instructions": prompt}}
            data = (GUI / scene["filename"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == scene["sha256"]
            raw = model.predict(q, [ImageInput(data)])
            print(
                json.dumps(
                    {"id": row["id"], "scene": scene["id"], "question": q, "raw": raw},
                    ensure_ascii=False,
                ),
                file=out,
            )


def hit(box, scene):
    if box is None:
        return "ABSTAIN"
    px = (box["left"] + box["right"]) / 2
    py = (box["top"] + box["bottom"]) / 2
    for b in scene["buttons"]:
        x, y, w, h = b["rectangle"]
        if x <= px < x + w and y <= py < y + h:
            return b["button_id"]
    return "outside"


def score():
    rows = utterances()
    vocab = json.loads((ROOT / "lexicon.json").read_text())
    terms = {}
    for row in rows:
        matches = [
            k
            for k, words in vocab.items()
            if any(w in row["text"].lower() for w in words)
        ]
        terms[row["id"]] = matches[0] if len(matches) == 1 else "ABSTAIN"
    upper_raw = lines(ROOT / "upper.jsonl")
    upper_dec = {r["id"]: r["decision"] for r in upper_raw}
    direct_raw = {
        (r["id"], r["scene"]): r["raw"]["answers"]["target"]["box"]
        for r in lines(ROOT / "direct.jsonl")
    }
    cached = {
        (r["scene"], r["target"]): r["raw"]["answers"]["target"]["box"]
        for r in lines(GUI / "raw.jsonl")
        if r["phrasing"] == "label"
    }
    assert len(direct_raw) == 192 and len(upper_dec) == 24
    scores = defaultdict(Counter)
    decisions = []
    for row in rows:
        i = row["id"]
        for name, dec in [("upper", upper_dec[i]), ("dictionary", terms[i])]:
            scores[name]["intent_correct"] += dec == row["truth"]
        for s in scenes():
            visible = s["condition"] == "visible"
            truth = LABELS.get(row["truth"], "ABSTAIN") if visible else "ABSTAIN"
            boxes = {"direct": direct_raw[i, s["id"]]}
            for name, dec in [("upper", upper_dec[i]), ("dictionary", terms[i])]:
                boxes[name] = cached[s["id"], LABELS[dec]] if dec != "ABSTAIN" else None
            outcomes = {name: hit(box, s) for name, box in boxes.items()}
            decisions.append(
                {
                    "id": i,
                    "scene": s["id"],
                    "truth": truth,
                    "upper": upper_dec[i],
                    "dictionary": terms[i],
                    "hits": outcomes,
                }
            )
            for name, action in outcomes.items():
                ok = action == truth
                group = s["condition"]
                scores[name][group] += ok
                scores[name][group + "_" + row["kind"]] += ok
                scores[name][group + "_" + row["lang"]] += ok
    emit("scored.json", decisions)
    emit(
        "summary.json",
        {
            "scores": scores,
            "estimated_usd": sum(r["estimated_usd"] for r in upper_raw),
            "usage": {
                key: sum(r["body"]["usage"][key] for r in upper_raw)
                for key in ["input_tokens", "output_tokens"]
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["upper", "direct", "score"])
    {"upper": upper, "direct": direct, "score": score}[p.parse_args().phase]()
