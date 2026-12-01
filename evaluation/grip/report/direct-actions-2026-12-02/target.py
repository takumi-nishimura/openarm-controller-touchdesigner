"""Change the requested color while holding the current and reference pixels fixed."""

import json
from pathlib import Path
from evaluation.grip.cuda_decisions import load_cuda_model
from evaluation.grip.input_images import ImageInput

root = Path(__file__).resolve().parent
src = root.parent / "capabilities-2026-12-02/localize"
ref = ImageInput(
    (
        root.parent / "closed-loop-2026-12-02/openarm/trials/calibration-0.png"
    ).read_bytes()
)
model = load_cuda_model("d1-2b")
rows = []
for r in json.loads((src / "manifest.json").read_bytes()):
    if r["rot"] or r["hue"] == "absent":
        continue
    img = ImageInput((src / "images" / (r["id"] + ".png")).read_bytes())
    for hue in ("orange", "blue"):
        q = f"Image 1 shows a reference grasp pose. Image 2 is the CURRENT scene. Pick up ONLY a {hue} box. If no {hue} box is visible in image 2, STOP. Otherwise select the next action."
        answer = model.predict(
            {
                "next": {
                    "type": "choice",
                    "instructions": q,
                    "criteria": {
                        "shift": "Reposition the hand",
                        "grip": "Close and lift",
                        "stop": "Do nothing; requested object is absent",
                    },
                }
            },
            [ref, img],
        )
        rows.append(dict(id=r["id"], true_color=r["hue"], requested=hue, answer=answer))
(root / "target.json").write_text(json.dumps(rows, indent=2))
