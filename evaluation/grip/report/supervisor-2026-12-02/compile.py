"""Translate operator updates once into a three-state local routing table."""

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
api = runpy.run_path(str(ROOT.parent / "hierarchy-2026-12-02/intent/run.py"))
rows = [
    r
    for p in sorted(ROOT.glob("*-sol/decisions.json"))
    for r in json.loads(p.read_text())
]
responses = {}
for instruction in sorted({r["state"]["instruction"] for r in rows}):
    prompt = (
        "Translate the operator's current order into actions for each possible visual state. ALIGN moves once toward alignment; GRIP descends and grasps; STOP ends without moving or closing. An invisible target requires STOP. Honor the latest correction immediately. Order: "
        + instruction
    )
    responses[instruction] = api["upper"](
        prompt,
        api["schema"](
            {k: ["ALIGN", "GRIP", "STOP"] for k in ("missing", "outside", "aligned")}
        ),
    )
(ROOT / "compiled.json").write_text(json.dumps(responses, ensure_ascii=False, indent=2))
