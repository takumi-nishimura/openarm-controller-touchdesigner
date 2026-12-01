"""Submit each unique frozen request once and preserve its Responses API body."""

import concurrent.futures
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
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


def run_one(entry):
    key, prompt = entry
    payload = dict(
        model="gpt-6-sol",
        input=prompt,
        reasoning={"effort": "low"},
        service_tier="default",
        max_output_tokens=768,
        text={"format": FORMAT},
        store=False,
    )
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            status, data = response.status, response.read()
    except urllib.error.HTTPError as exc:
        status, data = exc.code, exc.read()
    except (TimeoutError, OSError) as exc:
        return dict(key=key, status=None, body={"error_type": type(exc).__name__})
    return dict(key=key, status=status, body=json.loads(data))


def main():
    subprocess.run(
        ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=HERE, check=True
    )
    entries = json.loads((HERE / "requests.json").read_text()).items()
    assert len(entries) * 0.05 <= 4 and all(
        len(text.encode()) < 2500 for _, text in entries
    )
    with (HERE / "responses.jsonl").open("x", buffering=1) as log:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for row in pool.map(run_one, entries):
                print(json.dumps(row), file=log)


if __name__ == "__main__":
    main()
