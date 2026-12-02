"""Score each visited pose independently so it never competes for a letter."""

import argparse
import json
from io import BytesIO

from PIL import Image, ImageDraw
from run import OFFSETS, ROOT, SRC, ImageInput, cpu_predictor

from evaluation.grip import demo

question = {
    "alignment": {
        "type": "choice",
        "instructions": "Left shows the reference grasp. Right shows the current view. Do the orange box and the gripper have the same relative position in the two images?",
        "criteria": {
            "aligned": "The box is at the reference position relative to the gripper.",
            "offset": "The box is displaced relative to the gripper.",
        },
    }
}


def select_pair(predict, folder):
    answers = {}
    for name in OFFSETS:
        sheet = Image.new("RGB", (480, 170))
        draw = ImageDraw.Draw(sheet)
        for i, p in enumerate(
            [
                SRC / "calibration-0.png",
                folder / f"{name}.png",
            ]
        ):
            with Image.open(p) as im:
                sheet.paste(
                    im.convert("RGB").resize((240, 150), Image.Resampling.LANCZOS),
                    (240 * i, 0),
                )
            draw.text((240 * i + 3, 151), ("REFERENCE", "CURRENT")[i], fill="white")
        buffer = BytesIO()
        sheet.save(buffer, format="PNG")
        answers[name] = predict(question, [ImageInput(buffer.getvalue())])
    probabilities = {
        n: ans["answers"]["alignment"]["probabilities"]["aligned"]
        for n, ans in answers.items()
    }
    pick = max(probabilities, key=probabilities.__getitem__)
    return pick, answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    device = parser.parse_args().device
    predict = (
        demo.load_cuda_model("d1-2b").predict if device == "cuda" else cpu_predictor()
    )
    rows = []
    for case in range(12):
        pick, answers = select_pair(predict, ROOT / "sequential" / f"{case:02}")
        trials = json.loads((ROOT / f"sequential-{pick}" / "results.json").read_text())
        rows.append(
            {
                "case": case,
                "answers": answers,
                "selected": pick,
                "held": trials[case]["physical"]["held"],
            }
        )
        (ROOT / f"pair-scores-{device}.json").write_text(json.dumps(rows, indent=2))
