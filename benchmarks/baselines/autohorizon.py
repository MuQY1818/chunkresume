"""AutoHorizon (2026): read the horizon off the action self-attention of pi0.5.

At one denoising step the action-expert attention is averaged over blocks and heads and
row-normalized. Along the low-entropy rows, the expected attended position (a soft pointer)
stops advancing where the chunk stops being planned; a backward pass decides whether the
whole chunk is used.
"""

from __future__ import annotations

import numpy as np

from .base import AdaptiveHorizon


def _forward_horizon(weights: np.ndarray, q: float, tau: float) -> int:
    length = int(weights.shape[0])
    rows = weights / (weights.sum(axis=1, keepdims=True) + 1e-12)
    entropy = -(rows * np.log(rows + 1e-12)).sum(axis=1) / np.log(length)
    keep = entropy <= float(np.quantile(entropy, q))
    pointer = np.maximum.accumulate((rows * np.arange(length, dtype=np.float64)).sum(axis=1))
    plateau = np.zeros(length, dtype=bool)
    plateau[1:] = np.diff(pointer) < tau
    candidates = np.flatnonzero(keep & plateau)
    return length if candidates.size == 0 else int(np.floor(pointer[int(candidates[0])])) + 1


def attention_horizon(attention: np.ndarray, q: float = 0.9, tau: float = 0.3, s_min: int = 1, s_max: int = 50) -> int:
    matrix = np.asarray(attention, dtype=np.float64)
    length = int(matrix.shape[0])
    if length == 1:
        return 1
    q = float(np.clip(q, 0.0, 1.0))
    forward = _forward_horizon(matrix, q, tau)
    backward = _forward_horizon(matrix[::-1, ::-1], q, tau)
    horizon = length if forward + backward >= length else forward
    return int(np.clip(horizon, max(1, s_min), min(s_max, length)))


class AutoHorizon(AdaptiveHorizon):
    def __init__(self, arms, q: float = 0.9, tau: float = 0.3, step: int = 2, s_min: int = 1, s_max: int = 50):
        self.q, self.tau, self.s_min, self.s_max = float(q), float(tau), int(s_min), int(s_max)
        self.denoise_step = int(step)  # the denoising step whose attention is read
        self._attention = None
        super().__init__(arms)

    def sample(self, policy):
        from ..pi05_sampler import AttentionProbe, sample

        with AttentionProbe(policy, self.denoise_step) as probe:
            chunk = sample(policy, policy.noise(1))
        self._attention = probe.matrix
        return chunk

    def horizons(self, chunk):
        h = int(np.clip(attention_horizon(self._attention, self.q, self.tau, self.s_min, self.s_max), 1, 50))
        return {name: h for name in self.arms}
