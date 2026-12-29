"""The two alignments of ChunkResume.

Both are time-delay estimation: slide one sequence along another and keep the
shift at which they agree best together with the distance left after the shift
(the residual).

* :func:`align_chunks` slides the new chunk along the current chunk. The best
  shift ``delta`` is the estimated total lag, the number of steps by which the
  new chunk starts behind the current command, and ``r_plan`` tells whether
  the plan changed (Eq. 2).
* :func:`align_tracking` slides the recent commands along the measured joint
  positions. The best shift ``lag`` is the estimated tracking lag, and
  ``r_track`` tells whether the arm followed its commands (Eq. 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Distances closer than this are treated as equal.
_TIE = 1e-12


@dataclass(frozen=True)
class ChunkAlignment:
    delta: int | None
    """Estimated total lag: steps by which the new chunk starts behind the current command (``None`` if no shift fits)."""
    r_plan: float
    """Mean normalized distance left after the shift (``nan`` if no shift fits)."""


@dataclass(frozen=True)
class TrackingAlignment:
    lag: int
    """Estimated tracking lag: steps by which the measured position trails the command (0 until the window is filled)."""
    r_track: float
    """Mean distance between the lagged commands and the measured positions (``nan`` until filled)."""


def _mean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def align_chunks(
    new: np.ndarray,
    current: np.ndarray,
    pointer: int,
    *,
    max_shift: int = 15,
    window: int = 10,
) -> ChunkAlignment:
    """Align the start of ``new`` with ``current`` around its next action ``pointer``.

    Both chunks must already be normalized (shape ``[length, dim]``). For each
    shift ``delta`` in ``[-max_shift, max_shift]`` the first ``w`` actions of
    ``new`` are compared with ``current[pointer - delta:]``, where ``w`` is
    ``window`` truncated near the end of ``current``. Shifts that leave
    ``current`` are skipped. Ties go to the smallest ``|delta|`` and then to the
    positive ``delta``.
    """
    new = np.asarray(new, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    length = len(current)
    best: tuple[float, int] | None = None
    for delta in range(max_shift, -max_shift - 1, -1):
        lo = pointer - delta
        if lo < 0 or lo >= length:
            continue
        w = min(window, len(new), length - lo)
        if w <= 0:
            continue
        d = _mean_distance(new[:w], current[lo : lo + w])
        if best is None or d < best[0] - _TIE:
            best = (d, delta)
        elif abs(d - best[0]) <= _TIE and (abs(delta), delta < 0) < (abs(best[1]), best[1] < 0):
            best = (min(best[0], d), delta)
    if best is None:
        return ChunkAlignment(delta=None, r_plan=float("nan"))
    return ChunkAlignment(delta=best[1], r_plan=best[0])


def align_tracking(
    commands: np.ndarray,
    measured: np.ndarray,
    *,
    max_lag: int = 15,
    window: int = 10,
) -> TrackingAlignment:
    """Align the last ``window`` measured positions with the commands that produced them.

    ``commands[k]`` is the command sent at step ``k`` and ``measured[k]`` the
    position reported when it was sent. The lag minimizes the mean absolute
    error over ``[0, max_lag]`` (ties to the smallest lag); ``r_track`` is the
    mean Euclidean error at that lag.
    """
    n = min(len(commands), len(measured))
    if n < window:
        return TrackingAlignment(lag=0, r_track=float("nan"))
    commands = np.asarray(commands[:n], dtype=np.float64)
    target = np.asarray(measured[n - window : n], dtype=np.float64)
    lag, best = 0, None
    for shift in range(max_lag + 1):
        lo = n - shift - window
        if lo < 0:
            continue
        d = float(np.mean(np.abs(commands[lo : lo + window] - target)))
        if best is None or d < best - _TIE:
            lag, best = shift, d
    if n < window + lag:
        return TrackingAlignment(lag=lag, r_track=float("nan"))
    return TrackingAlignment(lag=lag, r_track=_mean_distance(commands[n - window - lag : n - lag], target))
