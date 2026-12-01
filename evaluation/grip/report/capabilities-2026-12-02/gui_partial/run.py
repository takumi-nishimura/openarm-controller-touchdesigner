"""Remove one control at a time while preserving all pixels outside its area."""

import json
from collections import Counter
from pathlib import Path

from PIL import Image

from evaluation.grip.benchmark import ImageInput
from evaluation.grip.cuda_decisions import load_cuda_model

HERE = Path(__file__).resolve().parent
GUI = HERE.parent / "gui"
MAP = {
    "閉じる": "grip",
    "開く": "release",
    "X+": "x.plus",
    "X−": "x.minus",
    "停止": "stop",
}


def main():
    model = load_cuda_model("d1-2b")
    scenes = json.loads((GUI / "scenes.json").read_bytes())
    qs = json.loads((GUI / "questions.json").read_bytes())
    upper = [
        json.loads(s)
        for s in (HERE.parent / "gui_route/upper.jsonl").read_text().splitlines()
    ]
    reference = [
        row.split("\t")[2]
        for row in (HERE.parent / "gui_route/utterances.tsv").read_text().splitlines()
    ]
    (HERE / "images").mkdir(exist_ok=True)
    stats = Counter()
    with (HERE / "raw.jsonl").open("x", buffering=1) as out:
        for s in scenes:
            if s["condition"] != "visible":
                continue
            visible = Image.open(GUI / s["filename"]).convert("RGB")
            gone = Image.open(
                GUI / "images" / (str(s["shift"]) + "-absent.png")
            ).convert("RGB")
            for missing in MAP.values():
                entry = next(b for b in s["buttons"] if b["button_id"] == missing)
                x, y, w, h = entry["rectangle"]
                W, H = visible.size
                rect = (
                    round(x * W) - 2,
                    round(y * H) - 2,
                    round((x + w) * W) + 2,
                    round((y + h) * H) + 2,
                )
                img = visible.copy()
                img.paste(gone.crop(rect), rect)
                fn = HERE / "images" / (str(s["shift"]) + "-" + missing + ".png")
                img.save(fn)
                hits = {}
                for target in MAP.values():
                    answers = model.predict(
                        qs[target]["label"], [ImageInput(fn.read_bytes())]
                    )["answers"]
                    box = answers["target"]["box"]
                    hit = None
                    if box:
                        cx = (box["left"] + box["right"]) / 2
                        cy = (box["top"] + box["bottom"]) / 2
                        hit = "outside"
                        for b in s["buttons"]:
                            bx, by, bw, bh = b["rectangle"]
                            if (
                                b["button_id"] != missing
                                and bx <= cx < bx + bw
                                and by <= cy < by + bh
                            ):
                                hit = b["button_id"]
                    hits[target] = hit
                    stats["missing_null" if target == missing else "visible_hit"] += (
                        hit == (None if target == missing else target)
                    )
                    out.write(
                        json.dumps(
                            {
                                "image": fn.name,
                                "target": target,
                                "answers": answers,
                                "hit": hit,
                            }
                        )
                        + "\n"
                    )
                for r in upper:
                    actual = hits.get(MAP.get(r["decision"]))
                    want = MAP.get(reference[r["id"]])
                    gold = None if want == missing else want
                    stats["routed"] += actual == gold
                    stats["routed_n"] += 1
    (HERE / "summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
