"""ChunkTrust (Huang et al., 2026): choose the horizon whose stitched trajectory is most continuous.

On ACT there are no denoising steps, so only the inter-chunk evidence is used: for each
candidate ``k`` the executed history is stitched to the first ``k`` actions, and the
coefficient of variation of the joint speed scores the seam.
"""

from __future__ import annotations

import numpy as np

from .base import AdaptiveHorizon


class ChunkTrustInter(AdaptiveHorizon):
    def __init__(self, arms, k_list=(10, 20, 30, 50, 100), wh: int = 60, beta: float = 4.0, tsel: float = 0.8):
        self.k_list = tuple(sorted({int(k) for k in k_list}))
        self.wh, self.beta, self.tsel = int(wh), float(beta), float(tsel)
        super().__init__(arms)

    def reset(self) -> None:
        super().reset()
        self._history = {name: [] for name in self.arms}
        self._previous = {name: None for name in self.arms}  # (joints, own horizon) of the last chunk

    def horizons(self, chunk):
        out = {}
        for name, cols in self.arms.items():
            if self._previous[name] is not None:
                joints, h = self._previous[name]
                self._history[name] = (self._history[name] + joints[:h].tolist())[-self.wh :]
            joints = np.asarray(chunk[:, cols], dtype=np.float64)[:, :-1]
            out[name] = self._score(joints, self._history[name])
            self._previous[name] = (joints, out[name])
        return out

    def _score(self, joints: np.ndarray, history: list) -> int:
        length = len(joints)
        if not history:
            return length
        candidates = [k for k in self.k_list if k <= length] or [length]
        scores = []
        for k in candidates:
            past = (
                np.asarray(history[-(self.wh - k) :], dtype=np.float64)
                if self.wh > k
                else np.empty((0, joints.shape[1]))
            )
            stitched = np.vstack([past, joints[:k]]) if len(past) else joints[:k]
            speed = np.linalg.norm(np.diff(stitched, axis=0), axis=1)
            scores.append(speed.std() / (speed.mean() + 1e-8))
        scores = np.asarray(scores)
        quality = np.exp(-self.beta * (scores - scores.min()) / (scores.max() - scores.min() + 1e-8))
        weights = np.exp(quality / self.tsel)
        weights /= weights.sum()
        return int(np.clip(round(float(np.asarray(candidates, dtype=np.float64) @ weights)), 1, length))
