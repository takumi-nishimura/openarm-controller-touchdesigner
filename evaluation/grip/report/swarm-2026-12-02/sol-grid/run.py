"""Submit fixed image-only comparisons, with an explicit per-request reservation."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from evaluation.grip import benchmark as b

HERE = Path(__file__).resolve().parent
grid = HERE.parent / "grid"
prompts = json.loads((HERE / "prompts.json").read_text())
trials = json.loads((HERE / "requests.json").read_text())
url = "https://api.openai.com/v1/responses"
backend = b.OpenAIResponsesBackend(
    base_url="https://api.openai.com/v1", model="gpt-6-sol"
)
headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}


def run_one(index):
    trial = trials[index]
    q, opts = prompts[trial["mode"]]
    images = []
    for sid, digest in zip(trial["ids"], trial["sha256"], strict=True):
        data = (grid / "original" / f"{sid}.png").read_bytes()
        assert sha256(data).hexdigest() == digest
        images.append(b.ImageInput(data))
    p = backend.build_image_payload(images, question=q)
    p["service_tier"] = "default"
    p["input"][0]["content"][0]["text"] = (
        q
        + "\n"
        + "\n".join(k + ": " + v for k, v in opts.items())
        + '\nReturn a JSON object with only the key "choice".'
    )
    p["text"]["format"]["schema"] = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": list(opts)}},
        "required": ["choice"],
        "additionalProperties": False,
    }
    assert p["max_output_tokens"] == 32
    start = perf_counter()
    status, raw, err, detail = b._post_json(url, p, headers=headers, timeout_s=40)
    body = json.loads(raw) if raw else {}
    answer, refusal = backend.response_content(body)
    choice = None
    if isinstance(answer, str):
        try:
            decoded = json.loads(answer)
            if decoded.get("choice") in opts:
                choice = decoded["choice"]
        except (ValueError, AttributeError):
            pass
    usage = body.get("usage") or {}
    paid = None
    if isinstance(usage.get("input_tokens"), int) and isinstance(
        usage.get("output_tokens"), int
    ):
        paid = (2 * usage["input_tokens"] + 10 * usage["output_tokens"]) / 1e6
    return {
        "index": index,
        "status": status,
        "error": err,
        "detail": detail,
        "ms": (perf_counter() - start) * 1000,
        "id": body.get("id"),
        "model": body.get("model"),
        "service_tier": body.get("service_tier"),
        "response_status": body.get("status"),
        "output": body.get("output"),
        "usage": usage,
        "refusal": refusal,
        "choice": choice,
        "estimated_usd": paid,
    }


def main():
    subprocess.run(
        ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=HERE, check=True
    )
    spent = 0
    with (
        (HERE / "responses.jsonl").open("x", buffering=1) as log,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        for start in range(0, len(trials), 4):
            batch = range(start, min(start + 4, len(trials)))
            if spent + len(batch) * 0.1 > 20:
                break
            stop = False
            for row in pool.map(run_one, batch):
                print(json.dumps(row), file=log)
                paid = row["estimated_usd"]
                spent += paid if paid is not None else 0.1
                stop |= (
                    (paid is not None and paid > 0.1)
                    or (row["status"] == 200 and paid is None)
                    or row["status"] in (400, 401, 403, 404, 429)
                )
            if stop:
                break


if __name__ == "__main__":
    main()
