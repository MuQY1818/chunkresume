"""PACE (Nie et al., 2026): switch at the first valley of the planned joint speed."""

from __future__ import annotations

import numpy as np

from .base import AdaptiveHorizon


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Centered moving average with edge padding, same length as ``x``."""
    if width <= 1 or x.size == 0:
        return x.copy()
    pad = width // 2
    padded = np.pad(x, (pad, width - 1 - pad), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def joint_speed(joints: np.ndarray) -> np.ndarray:
    joints = np.asarray(joints, dtype=np.float64)
    return np.linalg.norm(np.diff(joints, axis=0), axis=1) if len(joints) > 1 else np.zeros(0)


class PACE(AdaptiveHorizon):
    """Execute up to the first speed valley (prominence ``delta``) at or after ``h_min`` actions, else ``h_max``.

    ``delta`` is calibrated per task as the 5th percentile of the valley prominences in the demonstrations.
    """

    def __init__(self, arms, delta: float, d_min: int = 10, width: int = 5, h_min: int = 10, h_max: int = 50):
        self.delta, self.d_min, self.width, self.h_min, self.h_max = float(delta), d_min, width, h_min, h_max
        super().__init__(arms)

    def horizon(self, arm: np.ndarray) -> int:
        from scipy.signal import find_peaks

        upper = max(1, min(self.h_max, len(arm)))
        speed = joint_speed(arm[:, :-1])
        if speed.size == 0:
            return upper
        valleys, _ = find_peaks(-smooth(speed, self.width), distance=self.d_min, prominence=self.delta)
        accepted = [int(i) for i in valleys if int(i) + 1 >= self.h_min]
        return max(1, min(min(accepted) + 1 if accepted else self.h_max, upper))

    def horizons(self, chunk):
        return {name: self.horizon(chunk[:, cols]) for name, cols in self.arms.items()}
