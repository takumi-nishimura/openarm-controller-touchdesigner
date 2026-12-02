"""Collect two-view native probabilities with the previous fixed question."""

import sys
from pathlib import Path
from unittest.mock import patch

from evaluation.grip import benchmark as b

fresh = sys.argv[1] == "fresh"
with patch.dict(b.VIEW_QUESTIONS, {"main-wrist": b.GRASP_QUESTION}):
    b.run_benchmark(
        dataset_dir="out/grip-calibration-115-views"
        if fresh
        else "out/grip-sol-main-wrist-0vuIBt/views",
        out_dir=Path(__file__).parent / ("fresh" if fresh else "dev"),
        backend_name="d1-2b",
        view_mode="main-wrist",
        split="all" if fresh else "dev",
    )
