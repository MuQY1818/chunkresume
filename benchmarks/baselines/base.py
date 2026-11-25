"""Adaptive-horizon executors: restart every new chunk, choose per query how many actions to execute."""

from __future__ import annotations

import numpy as np

from chunkresume import ChunkExecutor, Decision


class AdaptiveHorizon(ChunkExecutor):
    """Each query restarts the new chunk at its first action. ``horizons`` returns one
    horizon per arm; both arms execute the smallest one and then query together."""

    def __init__(self, arms: dict[str, slice]) -> None:
        self.arms = arms
        self._h = 1
        super().__init__(query_every=1)

    def horizons(self, chunk: np.ndarray) -> dict[str, int]:
        raise NotImplementedError

    def _decide(self, new: np.ndarray) -> Decision:
        first = self.chunk is None
        self._h = min(int(np.clip(h, 1, len(new))) for h in self.horizons(np.asarray(new)).values())
        return Decision(self.t, True, "first" if first else "restart", 0)

    def _interval(self, new: np.ndarray) -> int:
        return self._h
