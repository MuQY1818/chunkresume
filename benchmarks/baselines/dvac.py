"""DVAC (2026): stop where the denoising process of pi0.5 is still uncertain.

For each future step ``k`` the score is the variance, over the last ``l`` Euler steps,
of the clean-action estimate ``x_t - t * v_t``, summed over the action dimensions of an
arm. The horizon is the first step whose score exceeds ``mean + alpha * std`` of the
scores of the last ``window`` queries.
"""

from __future__ import annotations

import numpy as np

from .base import AdaptiveHorizon


class DVAC(AdaptiveHorizon):
    def __init__(self, arms, l_steps: int = 5, alpha: float = 2.0, window: int = 5, n_min: int = 1, n_max: int = 50):
        self.l_steps, self.alpha, self.window = int(l_steps), float(alpha), int(window)
        self.n_min, self.n_max = int(n_min), int(n_max)
        super().__init__(arms)

    def reset(self) -> None:
        super().reset()
        self._buffer = {name: [] for name in self.arms}
        self._scores = None

    def sample(self, policy):
        from ..pi05_sampler import Recorder, sample

        recorder = Recorder()
        chunk = sample(policy, policy.noise(1), recorder=recorder)
        clean = [
            (x - float(t) * v)[0].detach().float().cpu().numpy()
            for x, v, t in zip(recorder.xs[-self.l_steps :], recorder.vs[-self.l_steps :], recorder.ts[-self.l_steps :])
        ]
        variance = np.stack(clean, axis=0).var(axis=0, ddof=0)  # [L, model action dims]
        self._scores = {name: variance[:, cols].sum(axis=1) for name, cols in self.arms.items()}
        return chunk

    def horizons(self, chunk):
        out = {}
        for name in self.arms:
            scores = np.asarray(self._scores[name], dtype=np.float64)
            history = self._buffer[name] + [scores]
            pooled = np.concatenate(history)
            threshold = float(pooled.mean()) + self.alpha * float(pooled.std())
            hit = np.flatnonzero(scores > threshold)
            horizon = self.n_max if hit.size == 0 else max(self.n_min, int(hit[0]))
            out[name] = int(min(horizon, len(scores), self.n_max))
            self._buffer[name] = history[-self.window :]
        return out
