"""Hold the grasp question and physics labels fixed across camera ablations."""

from pathlib import Path
from unittest.mock import patch

from evaluation.grip import benchmark as b

root = Path(__file__).resolve().parent
backend = b.create_backend("d1-2b")
for name, fields in {
    "wrist": ("rgb_path",),
    "head": ("main_rgb_path",),
    "both": ("main_rgb_path", "rgb_path"),
    "reverse": ("rgb_path", "main_rgb_path"),
}.items():
    with (
        patch.dict(b.VIEW_PATHS, {"main-wrist": fields}),
        patch.dict(b.VIEW_QUESTIONS, {"main-wrist": b.GRASP_QUESTION}),
    ):
        b.run_benchmark(
            dataset_dir="out/grip-sol-main-wrist-0vuIBt/views",
            out_dir=root / name,
            backend=backend,
            view_mode="main-wrist",
            split="eval",
        )
