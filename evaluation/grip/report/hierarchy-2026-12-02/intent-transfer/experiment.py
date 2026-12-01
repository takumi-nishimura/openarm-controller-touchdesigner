import argparse
import hashlib
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
H = D.parent.parent / "swarm-2026-12-02/overlay-holdout"
I = D.parent / "intent"


def read(p):
    return json.loads(p.read_bytes())


def emit(p, data):
    (D / p).write_text(json.dumps(data, indent=2) + "\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plan():
    src = read(H / "oracle.json")
    by = defaultdict(list)
    for s in src:
        by[s["group"], s["z"]].append(s["sample"])
    groups = sorted({s["group"] for s in src})
    rng = random.Random(120901)
    out = []
    for j, (a, b) in enumerate(zip(groups[::2], groups[1::2], strict=True)):
        for z in [5, -6]:
            items = []
            for i, g in enumerate([a, b]):
                for sid in sorted(by[g, z]):
                    items.append(
                        {
                            "sample": sid,
                            "color": ["orange", "blue"][(i + j) % 2],
                            "group": g,
                        }
                    )
            assert len(items) == 4
            rng.shuffle(items)
            out.append({"pair": j, "height": z, "candidates": items})
    emit("menus.json", out)


def render():
    import mujoco
    from evaluation.grip.scene import build_eval_scene, SceneConfig
    from evaluation.grip.snapshot import restore_integration_state, load_state_snapshot
    from evaluation.grip.camera import write_png_rgb

    model, contract = build_eval_scene(SceneConfig())
    geom = contract.box_geom_id
    original = model.geom_rgba[geom].copy()
    hashes = {}
    with mujoco.Renderer(model, height=300, width=480) as renderer:
        for m in read(D / "menus.json"):
            for s in m["candidates"]:
                sid = s["sample"]
                data = restore_integration_state(
                    model, load_state_snapshot(H / "states" / (sid + ".npz"))
                )
                model.geom_rgba[geom] = original
                renderer.update_scene(data, camera=contract.camera_name)
                pixels = renderer.render()
                import tempfile

                with tempfile.TemporaryDirectory() as temp:
                    ref = write_png_rgb(Path(temp) / "ref.png", pixels)
                    assert (
                        ref.read_bytes()
                        == (H / "original" / (sid + ".png")).read_bytes()
                    )
                if s["color"] == "blue":
                    model.geom_rgba[geom] = original[[2, 1, 0, 3]]
                    renderer.update_scene(data, camera=contract.camera_name)
                    pixels = renderer.render()
                p = write_png_rgb(D / "images" / (sid + ".png"), pixels)
                hashes[sid] = digest(p.read_bytes())
                assert (
                    p.read_bytes() == (H / "original" / (sid + ".png")).read_bytes()
                ) == (s["color"] == "orange")
    assert len(hashes) == 96
    emit("image-hashes.json", hashes)


def perceive():
    from evaluation.grip import benchmark as b
    from evaluation.grip.cuda_decisions import load_cuda_model

    model = load_cuda_model("d1-2b")
    assert model.settings == read(I / "runtime.json")
    emit("runtime.json", model.settings)
    q = read(I / "question.json")
    settings = read(H / "settings.json")
    prior = read(H.parent / "appearance/settings.json")
    assert (
        settings["question"] == prior["question"]
        and settings["choices"] == prior["choices"] == b.CHOICE_DESCRIPTIONS
    )
    close = {
        b.QUESTION_NAME: {
            "type": "choice",
            "instructions": settings["question"],
            "criteria": settings["choices"],
        }
    }
    hashes = read(D / "image-hashes.json")
    with (D / "responses.jsonl").open("x", buffering=1) as out:
        for sid, h in hashes.items():
            data = (D / "images" / (sid + ".png")).read_bytes()
            assert digest(data) == h
            media = [b.ImageInput(data)]
            print(
                json.dumps(
                    {
                        "sample": sid,
                        "sha256": h,
                        "hue": model.predict(q, media),
                        "hold": model.predict(close, media),
                    }
                ),
                file=out,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "render", "perceive"])
    action = parser.parse_args().action
    if action != "plan":
        subprocess.run(
            ["sha256sum", "--check", "--status", "prereg.sha256"], cwd=D, check=True
        )
    {"plan": plan, "render": render, "perceive": perceive}[action]()
