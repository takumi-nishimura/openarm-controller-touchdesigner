"""Use the native d1 decision interface on precommitted two-image requests."""

import json
import socket
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from evaluation.grip.cuda_decisions import load_cuda_model
from evaluation.grip.input_images import ImageInput

HERE = Path(__file__).resolve().parent


def main():
    for line in (HERE / "prereg.sha256").read_text().splitlines():
        expected, p = line.split(maxsplit=1)
        assert sha256((HERE / p).read_bytes()).hexdigest() == expected
    locked = HERE.parent / "sol-grid"
    prompts = json.loads((locked / "prompts.json").read_text())
    requests = json.loads((locked / "requests.json").read_text())
    assert len(requests) == 192
    model = load_cuda_model("d1-2b")
    (HERE / "runtime.json").write_text(
        json.dumps(
            {
                **model.settings,
                "host": socket.gethostname(),
                "model": model.model,
                "utc": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
        + "\n"
    )
    with (HERE / "responses.jsonl").open("x") as stream:
        for index, req in enumerate(requests):
            prompt, options = prompts[req["mode"]]
            media = []
            for sid, expected in zip(req["ids"], req["sha256"], strict=True):
                contents = (HERE.parent / "grid/original" / (sid + ".png")).read_bytes()
                assert sha256(contents).hexdigest() == expected
                media.append(ImageInput(contents))
            start = perf_counter()
            raw = model.predict(
                {
                    "grasp": {
                        "type": "choice",
                        "instructions": prompt,
                        "criteria": options,
                    }
                },
                media,
            )
            assert raw["answers"]["grasp"]["choice"] in options
            print(
                json.dumps(
                    {
                        "index": index,
                        **req,
                        "elapsed_ms": 1000 * (perf_counter() - start),
                        "result": raw,
                    }
                ),
                file=stream,
                flush=True,
            )


if __name__ == "__main__":
    main()
