"""TDHD (Su et al., 2026): stop where two rollouts of the policy diverge.

The paper compares chunks sampled from nearby noise. ACT is deterministic, so its adaptation
compares the chunk of the observation with the chunk of a slightly perturbed observation
(images + N(0, eps_img^2), state + N(0, eps_state^2)).
"""

from __future__ import annotations

import numpy as np

from .base import AdaptiveHorizon

XI = 1e-8


def tdhd_horizon(divergence: np.ndarray, s_min: int, s_max: int, theta: float | None, ratio: float | None) -> int:
    """First step ``i >= s_min`` with ``d[i] > theta`` or ``d[i] / d[i-1] > ratio``; else ``s_max``."""
    length = len(divergence)
    if length <= 0:
        return 1
    upper = min(max(1, s_max), length)
    for i in range(max(1, s_min), upper):
        if (theta is not None and divergence[i] > theta) or (
            ratio is not None and divergence[i] / (divergence[i - 1] + XI) > ratio
        ):
            return int(np.clip(i, 1, length))
    return int(np.clip(upper, 1, length))


class TDHD(AdaptiveHorizon):
    def __init__(
        self,
        arms,
        policy,
        theta: float | None,
        ratio: float | None = 1.5,
        s_min: int = 5,
        s_max: int = 30,
        eps_img: float = 2 / 255,
        eps_state: float = 0.01,
    ):
        self.policy, self.theta, self.ratio = policy, theta, ratio
        self.s_min, self.s_max, self.eps_img, self.eps_state = s_min, s_max, eps_img, eps_state
        super().__init__(arms)

    def horizons(self, chunk):
        other = self.policy.perturbed_chunk(self.eps_img, self.eps_state)
        chunk, other = np.asarray(chunk, dtype=np.float64), np.asarray(other, dtype=np.float64)
        out = {}
        for name, cols in self.arms.items():
            joints = slice(cols.start, cols.stop - 1)
            divergence = np.linalg.norm(chunk[:, joints] - other[:, joints], axis=1)
            out[name] = tdhd_horizon(divergence, self.s_min, self.s_max, self.theta, self.ratio)
        return out
