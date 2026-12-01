"""Evaluate d1 box centers on the pinned GUI project's browser canvas."""

import argparse
import base64
import hashlib
import json
import random
import re
import socket
import subprocess
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parent
GUI = ROOT.parents[5] / "expt-gui-manipulation"
REV = "18d7083"
TARGETS = {
    "grip": ("閉じる", "close the gripper", "グリッパーを閉じる"),
    "release": ("開く", "open the gripper", "グリッパーを開く"),
    "x.plus": ("X+", "move in the positive X direction", "X軸の正方向に移動する"),
    "x.minus": ("X−", "move in the negative X direction", "X軸の負方向に移動する"),
    "stop": ("停止", "stop the robot", "ロボットを停止する"),
}


def write(name, data):
    (ROOT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def source(path):
    return subprocess.check_output(["git", "-C", GUI, "show", f"{REV}:{path}"]).decode()


def prepare():
    base = json.loads(source("examples/layout.json"))["buttons"]
    page = source("src/gui_manipulation/web/index.html")
    draw = page[page.index("function draw()") : page.index("async function send")]
    (ROOT / "images").mkdir(exist_ok=True)
    scenes = []
    for shift in (0, 1, 5, 9):
        for condition in ("visible", "blank", "absent"):
            buttons = []
            for i, original in enumerate(base):
                if condition == "absent" and original["button_id"] in TARGETS:
                    continue
                buttons.append(
                    {
                        **original,
                        "label": "" if condition == "blank" else original["label"],
                        "rectangle": base[(i + shift) % len(base)]["rectangle"],
                    }
                )
            scenes.append(
                {
                    "id": f"{shift}-{condition}",
                    "shift": shift,
                    "condition": condition,
                    "buttons": buttons,
                }
            )
    with TemporaryDirectory() as tmp:
        html = Path(tmp) / "capture.html"
        # Share the original canvas pixels and CSS background. CSS is composited below.
        html.write_text(
            '<meta charset="utf-8"><canvas width=600 height=600></canvas><pre></pre><script>'
            + "const panel=document.querySelector('canvas'), ctx=panel.getContext('2d');let state;"
            + draw
            + "const output=[];for(const scene of "
            + json.dumps(scenes)
            + "){state={layout:scene,cursor:[.5,.5]};draw();output.push(panel.toDataURL());}"
            + "document.querySelector('pre').textContent=JSON.stringify(output);</script>"
        )
        command = [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-background-networking",
            "--no-first-run",
            f"--user-data-dir={tmp}/chrome",
            "--dump-dom",
            html.as_uri(),
        ]
        html_output = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=60
        ).stdout
    captured = re.search(r"<pre>(.*?)</pre>", html_output)
    assert captured is not None
    urls = json.loads(captured.group(1))
    assert "background:#1c2730" in page
    for scene, url in zip(scenes, urls, strict=True):
        with Image.open(BytesIO(base64.b64decode(url.split(",")[1]))) as pixels:
            screen = Image.new("RGB", pixels.size, "#1c2730")
            screen.paste(pixels, mask=pixels.getchannel("A"))
            filename = f"images/{scene['id']}.png"
            screen.save(ROOT / filename)
            scene["filename"] = filename
            scene["sha256"] = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
    write("scenes.json", scenes)
    write(
        "sources.json",
        {
            "revision": REV,
            "draw_sha256": hashlib.sha256(draw.encode()).hexdigest(),
            "chrome": subprocess.check_output(
                ["google-chrome", "--version"], text=True
            ).strip(),
        },
    )
    questions = {}
    for key, (label, en, ja) in TARGETS.items():
        instructions = {
            "label": f'Locate the GUI button labeled exactly "{label}". Return its bounding box only if visible.',
            "en": f"Locate the button you would click to {en}. Return its bounding box only if visible.",
            "ja": f"{ja}ためにクリックするボタンを探してください．画面にあればそのボタンの矩形を返してください．",
        }
        questions[key] = {
            k: {"target": {"type": "box", "instructions": v}}
            for k, v in instructions.items()
        }
    write("questions.json", questions)


def infer():
    from evaluation.grip.cuda_decisions import load_cuda_model
    from evaluation.grip.input_images import ImageInput

    assert socket.gethostname() == "mercury"
    model = load_cuda_model("d1-2b")
    write("runtime.json", model.settings)
    scenes = json.loads((ROOT / "scenes.json").read_text())
    questions = json.loads((ROOT / "questions.json").read_text())
    cases = [(s, t, k) for s in scenes for t in TARGETS for k in questions[t]]
    random.Random(8067).shuffle(cases)
    with (ROOT / "raw.jsonl").open("x", buffering=1) as out:
        for scene, target, phrasing in cases:
            data = (ROOT / scene["filename"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == scene["sha256"]
            raw = model.predict(questions[target][phrasing], [ImageInput(data)])
            print(
                json.dumps(
                    {
                        "scene": scene["id"],
                        "target": target,
                        "phrasing": phrasing,
                        "raw": raw,
                    }
                ),
                file=out,
            )


def score():
    scenes = {s["id"]: s for s in json.loads((ROOT / "scenes.json").read_text())}
    groups = {}
    scored = []
    for line in (ROOT / "raw.jsonl").read_text().splitlines():
        r = json.loads(line)
        s = scenes[r["scene"]]
        box = r["raw"]["answers"]["target"]["box"]
        hit = None
        if box:
            cx = (box["left"] + box["right"]) / 2
            cy = (box["top"] + box["bottom"]) / 2
            for b in s["buttons"]:
                x, y, w, h = b["rectangle"]
                if x <= cx < x + w and y <= cy < y + h:
                    hit = b["button_id"]
        correct = box is None if s["condition"] == "absent" else hit == r["target"]
        scored.append(
            {
                **{k: r[k] for k in ["scene", "target", "phrasing"]},
                "null": box is None,
                "hit": hit,
                "correct": correct,
            }
        )
        group = groups.setdefault(r["phrasing"], Counter())
        group[s["condition"]] += correct
        if s["condition"] == "visible":
            group["moved"] += bool(s["shift"]) and correct
        group[s["condition"] + "_" + r["target"]] += correct
    assert (
        len(scored)
        == len({(r["scene"], r["target"], r["phrasing"]) for r in scored})
        == 180
    )
    write("scored.json", scored)
    write("summary.json", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "infer", "score"])
    {"prepare": prepare, "infer": infer, "score": score}[parser.parse_args().stage]()
