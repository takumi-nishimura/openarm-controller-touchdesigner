"""Image-based planar visual servo using a taught box and wrist-camera motion probes."""

from dataclasses import dataclass

import numpy as np


def box_features(box: dict[str, float]) -> np.ndarray:
    """Represent the normalized detector box by horizontal and vertical edges."""
    edges = np.array([box[k] for k in ("left", "right", "top", "bottom")])
    if not np.isfinite(edges).all() or not (
        edges[0] < edges[1] and edges[2] < edges[3]
    ):
        raise ValueError("Invalid detector box.")
    return edges


@dataclass(frozen=True)
class PlanarVisualServo:
    reference: np.ndarray
    jacobian: np.ndarray
    gain: float = 0.8
    max_step_m: float = 0.012
    deadband_m: float = 0.0015

    @classmethod
    def from_probes(cls, boxes: list[dict[str, float]], positions_xy: np.ndarray):
        """Fit image change per measured hand motion around the taught reference."""
        features = np.stack([box_features(box) for box in boxes])
        displacement = positions_xy[1:] - positions_xy[0]
        derivative, _, rank, _ = np.linalg.lstsq(
            displacement, features[1:] - features[0], rcond=None
        )
        if rank < 2 or np.linalg.matrix_rank(derivative) < 2:
            raise ValueError(
                "The calibration did not observe two independent directions."
            )
        return cls(features[0], derivative.T)

    def correction(self, box: dict[str, float] | None) -> np.ndarray:
        """Choose a bounded world XY hand displacement from detector edges alone."""
        if box is None:
            return np.zeros(2)
        error = self.reference - box_features(box)
        delta, *_ = np.linalg.lstsq(self.jacobian, error, rcond=None)
        distance = np.linalg.norm(delta)
        if distance < self.deadband_m:
            return np.zeros(2)
        return delta * min(self.gain, self.max_step_m / distance)
