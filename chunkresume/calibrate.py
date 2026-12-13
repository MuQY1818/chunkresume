"""Calibration of the motion unit ``u``."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .normalize import Identity, Normalizer


def motion_unit(chunks: Iterable[np.ndarray], normalizer: Normalizer | None = None) -> float:
    """Median distance between consecutive actions of predicted chunks, in normalized space.

    Pass the chunks a policy predicted on a few calibration episodes (any
    executor). ChunkResume switches when the aligned chunks differ by more than
    ``c`` times this distance, so ``c = 6`` means six steps of typical motion.
    """
    normalizer = normalizer if normalizer is not None else Identity()
    steps = [
        np.linalg.norm(np.diff(normalizer(np.asarray(chunk)), axis=0), axis=1) for chunk in chunks if len(chunk) > 1
    ]
    if not steps:
        raise ValueError("motion_unit needs at least one chunk with two or more actions")
    return float(np.median(np.concatenate(steps)))
