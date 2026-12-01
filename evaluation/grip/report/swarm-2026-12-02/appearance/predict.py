"""Score independent images without supplying placement IDs or labels."""

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

from evaluation.grip import benchmark as b


def main(root: Path) -> None:
    question = json.loads((root.parents[1] / 'followup-2026-11-30/verbal/d1-settings.json').read_text())['questions']['rule']
    images = json.loads((root / 'images.json').read_text())
    random.Random(1202).shuffle(images)
    backend = b.create_backend('d1-2b')
    (root/'settings.json').write_text(json.dumps(dict(runtime=backend.settings, question=question, choices=b.CHOICE_DESCRIPTIONS), indent=2))
    with (root/'responses.jsonl').open('x', buffering=1) as stream:
        for item in images:
            data = (root/item['color']/(item['sample']+'.png')).read_bytes()
            assert hashlib.sha256(data).hexdigest() == item['sha256']
            answer = backend.predict_images([b.ImageInput(data, 'image/png')], question=question)
            stream.write(json.dumps(dict(**item, **asdict(answer)))+'\n')
            assert answer.status == 'ok'


if __name__ == '__main__':
    import sys

    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent)
