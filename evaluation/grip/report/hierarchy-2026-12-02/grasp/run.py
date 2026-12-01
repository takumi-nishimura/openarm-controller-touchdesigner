import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from evaluation.grip import benchmark as b

D = Path(__file__).resolve().parent
H = D.parent.parent / "swarm-2026-12-02/overlay-holdout/original"
MODEL = "gpt-6-sol"
OPTIONS = "ABCD"
backend = b.OpenAIResponsesBackend(base_url="https://api.openai.com/v1", model=MODEL)
headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
QUESTION = (
    "A parallel-jaw robot can move to one of four candidate pre-grasp poses for the same box. "
    "Select the candidate most likely to grasp the box, lift it 40 mm, and hold it. "
    "Choose exactly one of A, B, C, D. Return a JSON object with only the key choice."
)
SCORES = (
    "An auxiliary wrist-image classifier estimates whether the robot should close now. "
    "Larger scores favor closing. These estimates can be imperfect. Candidate scores: "
)


def run_one(index, req):
    parts = [{"type": "input_text", "text": QUESTION}]
    if req["scores"] is not None:
        parts.append(
            {
                "type": "input_text",
                "text": SCORES
                + ", ".join(
                    f"{k}={v}" for k, v in zip(OPTIONS, req["scores"], strict=True)
                ),
            }
        )
    if req["arm"] != "scores":
        for key, sid, digest in zip(OPTIONS, req["ids"], req["digests"], strict=True):
            data = (H / (sid + ".png")).read_bytes()
            assert sha256(data).hexdigest() == digest
            parts += [
                {"type": "input_text", "text": "Candidate " + key},
                *b.image_content_parts([b.ImageInput(data)], kind="input_image"),
            ]
    payload = {
        "model": MODEL,
        "reasoning": {"effort": "low"},
        "service_tier": "default",
        "store": False,
        "max_output_tokens": 512,
        "input": [{"role": "user", "content": parts}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "selection",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"choice": {"type": "string", "enum": list(OPTIONS)}},
                    "required": ["choice"],
                    "additionalProperties": False,
                },
            }
        },
    }
    start = perf_counter()
    status, raw, error, detail = b._post_json(
        "https://api.openai.com/v1/responses", payload, headers=headers, timeout_s=100
    )
    body = json.loads(raw or b"{}")
    answer, refusal = backend.response_content(body)
    choice = None
    if isinstance(answer, str):
        try:
            decoded = json.loads(answer)["choice"]
            if decoded in list(OPTIONS):
                choice = decoded
        except (ValueError, TypeError, KeyError):
            pass
    usage = body.get("usage") or {}
    price = (
        (2 * usage["input_tokens"] + 10 * usage["output_tokens"]) / 1e6
        if "input_tokens" in usage and "output_tokens" in usage
        else None
    )
    return dict(
        index=index,
        ms=1000 * (perf_counter() - start),
        http=status,
        error=error,
        detail=detail,
        refusal=refusal,
        choice=choice,
        body=body,
        estimated_usd=price,
    )


def main():
    subprocess.run(
        ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=D, check=True
    )
    requests = json.loads((D / "requests.json").read_text())
    assert len(requests) == 144 and 0.05 * len(requests) <= 8
    spent = 0.0
    with (
        (D / "responses.jsonl").open("x", buffering=1) as log,
        ThreadPoolExecutor(6) as pool,
    ):
        for start in range(0, len(requests), 6):
            batch = list(enumerate(requests[start : start + 6], start))
            if spent + 0.05 * len(batch) > 8:
                break
            stop = False
            for row in pool.map(lambda pair: run_one(*pair), batch):
                print(json.dumps(row), file=log)
                cost = row["estimated_usd"]
                spent += cost if cost is not None else 0.05
                stop |= (
                    cost is None
                    or cost > 0.05
                    or row["http"] in (400, 401, 403, 404, 429)
                )
            if stop:
                break


if __name__ == "__main__":
    main()
