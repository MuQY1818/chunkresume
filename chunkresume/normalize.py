"""Action normalization.

ChunkResume compares chunks in the normalized action space of the policy, so that
joints, grippers and units of different scale count alike. The two normalizers
below match the LeRobot conventions ``MEAN_STD`` and ``QUANTILES``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Normalizer(Protocol):
    def __call__(self, actions: np.ndarray) -> np.ndarray: ...

    def inverse(self, values: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Identity:
    """Use raw action units."""

    def __call__(self, actions: np.ndarray) -> np.ndarray:
        return np.asarray(actions, dtype=np.float64)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class MeanStd:
    """``(a - mean) / std`` per dimension (LeRobot ``MEAN_STD``, used by ACT)."""

    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        std = np.asarray(self.std, dtype=np.float64).reshape(-1)
        if mean.shape != std.shape:
            raise ValueError(f"mean and std differ in shape: {mean.shape} vs {std.shape}")
        if np.any(std < 0) or not np.all(np.isfinite(std)):
            raise ValueError("std must be finite and non-negative")
        std = np.where(std == 0.0, 1e-8, std)  # constant joints, as LeRobot's eps
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    def __call__(self, actions: np.ndarray) -> np.ndarray:
        return (np.asarray(actions, dtype=np.float64) - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.std + self.mean


@dataclass(frozen=True)
class Quantiles:
    """``2 (a - q01) / (q99 - q01) - 1`` per dimension (LeRobot ``QUANTILES``, used by pi0.5)."""

    q01: np.ndarray
    q99: np.ndarray

    def __post_init__(self) -> None:
        q01 = np.asarray(self.q01, dtype=np.float64).reshape(-1)
        q99 = np.asarray(self.q99, dtype=np.float64).reshape(-1)
        if q01.shape != q99.shape:
            raise ValueError(f"q01 and q99 differ in shape: {q01.shape} vs {q99.shape}")
        if np.any(q99 < q01):
            raise ValueError("q99 must be >= q01")
        object.__setattr__(self, "q01", q01)
        object.__setattr__(self, "q99", q99)

    def __call__(self, actions: np.ndarray) -> np.ndarray:
        span = self.q99 - self.q01
        span = np.where(span == 0.0, 1e-8, span)
        return 2.0 * (np.asarray(actions, dtype=np.float64) - self.q01) / span - 1.0

    def inverse(self, values: np.ndarray) -> np.ndarray:
        span = self.q99 - self.q01
        span = np.where(span == 0.0, 1e-8, span)
        return (np.asarray(values, dtype=np.float64) + 1.0) * span / 2.0 + self.q01
