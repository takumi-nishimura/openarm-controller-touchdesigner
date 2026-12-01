"""Run frozen fixed-scene routes and comparison policies on Mercury."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWARM = HERE.parent.parent / "swarm-2026-12-02"
CASES = json.loads((HERE / "requests.json").read_bytes())["cases"]
FAMILIES = {
    "horizontal_translation": ("X", "Y"),
    "vertical_translation": ("Z",),
    "rotation": ("R",),
    "gripper_or_trial_control": ("close", "open", "stop", "wait"),
}
DIRECT = "Which single GUI action advances the task?"


def buttons(case):
    return list(case["request"]["questions"]["button"]["criteria"])


def mapping(case):
    return {
        group: [b for b in buttons(case) if b.startswith(prefixes)]
        for group, prefixes in FAMILIES.items()
    }


def readlog(name):
    return {
        r["sequence"]: r
        for r in (json.loads(l) for l in (HERE / name).read_text().splitlines())
    }


def api(case, arm, direct):
    opts = buttons(case)
    state = case["request"]["state"]
    if arm == "family":
        opts = list(FAMILIES)
        question = "Which single action family contains the best next GUI action for this task?"
        context = json.dumps(mapping(case))
    else:
        question = DIRECT
        context = json.dumps(opts)
        if arm == "advice":
            top = direct[case["sequence"]]["top3"]
            context += (
                "\nAnother model's first, second and third choices: "
                + json.dumps(top)
                + ". You may choose any available action."
            )
    prompt = state + "\n" + question + "\n" + context
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": opts}},
        "required": ["choice"],
        "additionalProperties": False,
    }
    payload = {
        "model": "gpt-6-sol",
        "service_tier": "default",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 512,
        "input": prompt,
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "selection",
                "schema": schema,
                "strict": True,
            }
        },
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    output = {"sequence": case["sequence"], "arm": arm, "payload": payload}
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            raw = json.load(response)
        output["response"] = raw
        words = [
            c["text"]
            for m in raw["output"]
            for c in m.get("content", [])
            if c.get("type") == "output_text"
        ]
        output["choice"] = json.loads("".join(words))["choice"] if words else None
        assert output["choice"] is None or output["choice"] in opts
        usage = raw["usage"]
        output["estimated_usd"] = (
            2 * usage["input_tokens"] + 10 * usage["output_tokens"]
        ) / 1e6
    except (OSError, ValueError, KeyError, TimeoutError) as exc:
        output["error"] = repr(exc)
    output["ms"] = 1000 * (time.perf_counter() - started)
    return output


def gpu(arm, checkpoint):
    import torch
    import transformers

    specs = json.loads((SWARM / "gui/upstream-weights.json").read_text())
    for s in specs["files"]:
        with (checkpoint / s["name"]).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == s["sha256"]
    model = (
        transformers.AutoModel.from_pretrained(
            str(checkpoint),
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
        )
        .to("cuda:0")
        .eval()
    )
    metadata = {
        "revision": specs["revision"],
        "verified_files": len(specs["files"]),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": sys.executable,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(),
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
    }
    (HERE / f"runtime-{arm}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    families = readlog("family.jsonl") if arm == "routed" else {}
    with (HERE / f"{arm}.jsonl").open("x", buffering=1) as f, torch.inference_mode():
        for c in CASES:
            opts = (
                buttons(c)
                if arm == "native"
                else mapping(c).get(families[c["sequence"]].get("choice"), [])
            )
            q = {
                "button": {
                    "type": "choice",
                    "instructions": DIRECT,
                    "criteria": dict.fromkeys(opts, ""),
                }
            }
            start = time.perf_counter()
            row = {
                "sequence": c["sequence"],
                "options": opts,
                "question": q,
                "choice": None,
                "top3": [],
            }
            if opts:
                raw = model.system_one(c["request"]["state"], q)
                torch.cuda.synchronize()
                ans = raw["answers"]["button"]
                assert not raw["usage"].get("truncated") and set(
                    ans["probabilities"]
                ) == set(opts)
                row.update(
                    raw=raw,
                    choice=ans["choice"],
                    top3=sorted(opts, key=ans["probabilities"].get, reverse=True)[:3],
                )
            row["ms"] = 1000 * (time.perf_counter() - start)
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["native", "family", "direct", "routed", "advice"])
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    subprocess.run(
        ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=HERE, check=True
    )
    assert len(CASES) == 11 and all(
        [b for group in mapping(c).values() for b in group] == buttons(c) for c in CASES
    )
    if args.arm in {"native", "routed"}:
        gpu(args.arm, args.checkpoint.resolve())
    else:
        baseline = readlog("native.jsonl") if args.arm == "advice" else {}
        with (
            (HERE / f"{args.arm}.jsonl").open("x", buffering=1) as f,
            ThreadPoolExecutor(max_workers=3) as pool,
        ):
            for result in pool.map(lambda c: api(c, args.arm, baseline), CASES):
                print(json.dumps(result), file=f)
