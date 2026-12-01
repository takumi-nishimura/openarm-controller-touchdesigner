"""Acquire each unique structured API response with one-axis tool counterfactuals."""

import concurrent.futures
import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = (
    "A simulated robot is transporting a held block to a drop goal; orientation is acceptable. "
    "Descend if both absolute goal-minus-block horizontal errors are at most 9 mm; otherwise transport. "
)
QUERY = (
    "A lower model judged each axis. Its score is the chosen verdict's model probability. "
    "Measure exactly one axis to help choose the correct next phase."
)
TOOL = {
    "type": "function",
    "name": "measure_axis",
    "description": "Read one signed goal-minus-block offset in mm.",
    "parameters": {
        "type": "object",
        "properties": {"axis": {"type": "string", "enum": ["x", "y"]}},
        "required": ["axis"],
        "additionalProperties": False,
    },
    "strict": True,
}
FORMAT = {
    "type": "json_schema",
    "name": "phase",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"phase": {"type": "string", "enum": ["descend", "transport"]}},
        "required": ["phase"],
        "additionalProperties": False,
    },
}


def payload(content):
    return {
        "model": "gpt-6-sol",
        "service_tier": "default",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 768,
        "store": False,
        "input": content,
    }


def keyed(p):
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()


def post(item):
    key, p = item
    wire = json.dumps(p, separators=(",", ":")).encode()
    assert len(wire) <= 1850
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=wire,
        headers={
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            body, status = resp.read(), resp.status
    except urllib.error.HTTPError as exc:
        body, status = exc.read(), exc.code
    except OSError as exc:
        return {
            "key": key,
            "payload": p,
            "status": None,
            "body": {"error_type": type(exc).__name__},
        }
    return {"key": key, "payload": p, "status": status, "body": json.loads(body)}


def call_rows(requests, log):
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        result = {}
        for r in pool.map(post, requests.items()):
            print(json.dumps(r), file=log)
            result[r["key"]] = r["body"]
    return result


def tool_axis(body):
    calls = [
        r
        for r in body.get("output", [])
        if r["type"] == "function_call" and r["name"] == "measure_axis"
    ]
    if body.get("status") == "completed" and len(calls) == 1:
        return json.loads(calls[0]["arguments"])["axis"]
    return None


def main():
    subprocess.run(
        ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=HERE, check=True
    )
    states = json.loads((HERE / "states.json").read_text())
    lower = [
        json.loads(line) for line in (HERE / "responses.jsonl").read_text().splitlines()
    ]
    assert len(lower) == 16 and all(r["error"] is None for r in lower)
    by_id = {r["id"]: r["result"]["answers"]["button"] for r in lower}
    assert len(states) * 4 * 0.0117 <= 3
    stage1, records = {}, []
    for x, y in states:
        reports = {}
        for a, v in zip("xy", (x, y), strict=True):
            result = by_id[f"{a}/{v}"]
            reports[a] = {"verdict": result["choice"], "score": result["confidence"]}
        initial = [
            {
                "role": "user",
                "content": BASE + QUERY + " Reports: " + json.dumps(reports),
            }
        ]
        p = payload(initial) | {
            "tools": [TOOL],
            "tool_choice": {"type": "function", "name": "measure_axis"},
            "parallel_tool_calls": False,
        }
        key = keyed(p)
        stage1[key] = p
        records.append({"x": x, "y": y, "reports": reports, "initial_key": key})
    with (HERE / "upper.jsonl").open("x", buffering=1) as log:
        first = call_rows(stage1, log)
        assert all(tool_axis(b) in ("x", "y") for b in first.values()), (
            "Missing tool call"
        )
        stage2 = {}
        for r in records:
            initial = stage1[r["initial_key"]]["input"]
            r["chosen"] = tool_axis(first[r["initial_key"]])
            for a in "xy":
                transcript = initial + [
                    {
                        "type": "function_call",
                        "name": "measure_axis",
                        "call_id": "call_measure",
                        "arguments": json.dumps({"axis": a}),
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_measure",
                        "output": json.dumps({"axis": a, "offset_mm": r[a]}),
                    },
                    {
                        "role": "user",
                        "content": "Choose the next phase using the available information.",
                    },
                ]
                p = payload(transcript) | {
                    "tools": [TOOL],
                    "tool_choice": "none",
                    "text": {"format": FORMAT},
                }
                r[a + "_key"] = keyed(p)
                stage2[keyed(p)] = p
            p = payload(
                BASE
                + "Choose the next phase. Measured offsets (mm): "
                + json.dumps({a: r[a] for a in "xy"})
            ) | {"text": {"format": FORMAT}}
            r["full_key"] = keyed(p)
            stage2[keyed(p)] = p
        (HERE / "routing.json").write_text(json.dumps(records, indent=2) + "\n")
        assert len(stage1) + len(stage2) <= 256
        assert all(
            len(json.dumps(p, separators=(",", ":")).encode()) <= 1850
            for p in stage2.values()
        )
        call_rows(stage2, log)


if __name__ == "__main__":
    main()
