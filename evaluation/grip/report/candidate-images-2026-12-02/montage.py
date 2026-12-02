"""Select a visited pose from a single labelled contact sheet."""

from pathlib import Path

from PIL import Image, ImageDraw
from run import LETTERS, SRC, ImageInput


def choose(predict, folder: Path, order):
    sheet = Image.new("RGB", (480, 240))
    draw = ImageDraw.Draw(sheet)
    for i, p in enumerate(
        [SRC / "calibration-0.png", *(folder / f"{n}.png" for n in order)]
    ):
        x, y = i % 3 * 160, i // 3 * 120
        with Image.open(p) as im:
            sheet.paste(
                im.convert("RGB").resize((160, 100), Image.Resampling.LANCZOS), (x, y)
            )
        draw.text(
            (x + 3, y + 101), "REFERENCE" if i == 0 else LETTERS[i - 1], fill="white"
        )
    path = folder / "sheet.png"
    sheet.save(path)
    ans = predict(
        {
            "match": {
                "type": "choice",
                "instructions": "Top left is a successful grasp reference. Select the candidate whose orange box position relative to the gripper most closely matches the reference.",
                "criteria": dict(
                    zip(
                        LETTERS,
                        [
                            "top middle",
                            "top right",
                            "bottom left",
                            "bottom middle",
                            "bottom right",
                        ],
                        strict=True,
                    )
                ),
            }
        },
        [ImageInput(path.read_bytes())],
    )
    return order[LETTERS.index(ans["answers"]["match"]["choice"])], ans
