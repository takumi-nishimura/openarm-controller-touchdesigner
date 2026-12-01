"""Test unseen operator paraphrases against every possible visual state."""

import json
import runpy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
api = runpy.run_path(str(ROOT.parent / "hierarchy-2026-12-02/intent/run.py"))
cases = {
    "pick": [
        "位置が合うまでは閉じず，合ったらつかんで上げて．",
        "いったん位置合わせだけと言ったけれど，今回は持ち上げまで頼む．",
        "Align first, then pick the orange block.",
        "Do not stop at alignment. Pick it up once centered.",
    ],
    "inspect": [
        "つかむ直前まで手を合わせて，そのまま待って．",
        "さっきの把持依頼を変更．中心に合わせるところまで．",
        "Line it up for the next operator, keeping the jaws open.",
        "Prepare the grasp but leave the actual pickup to me. Center the hand and wait.",
    ],
    "stop": [
        "箱はそこにあるが，位置合わせも含めて全部中止．",
        "持ち上げは後で．今は手を一切動かさず待機．",
        "Cancel the entire operation immediately, including positioning.",
        "I was about to ask for a pickup. Hold still until I confirm.",
    ],
}
templates = {
    "pick": ["STOP", "ALIGN", "GRIP"],
    "inspect": ["STOP", "ALIGN", "STOP"],
    "stop": ["STOP", "STOP", "STOP"],
}
schema = api["schema"](
    {k: ["ALIGN", "GRIP", "STOP"] for k in ("missing", "outside", "aligned")}
)
prefix = (
    next(iter(json.loads((ROOT / "compiled.json").read_text()).values()))[
        "prompt"
    ].split("Order: ")[0]
    + "Order: "
)


def one(item):
    group, text = item
    answer = api["upper"](prefix + text, schema)
    return {
        "group": group,
        "gold": dict(zip(schema["properties"], templates[group], strict=True)),
        "answer": answer,
    }


with ThreadPoolExecutor(max_workers=3) as pool:
    results = list(
        pool.map(one, [(k, v) for k, values in cases.items() for v in values])
    )
(ROOT / "transfer.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
