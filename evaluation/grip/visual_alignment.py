"""Gate descent on repeated fresh visual observations."""

import numpy as np


def align_before_descent(servo, observe, move, *, max_moves=5, residual_limit_m=0.004):
    """Check each new wrist image, including the final one, before releasing descent."""
    for step in range(max_moves + 1):
        box = observe()
        if box is None:
            return "target_missing"
        delta = servo.correction(box)
        if step == max_moves:
            return (
                "aligned"
                if np.linalg.norm(delta) <= residual_limit_m
                else "residual_too_large"
            )
        move(delta)
    raise AssertionError("The last observation must return a decision.")
