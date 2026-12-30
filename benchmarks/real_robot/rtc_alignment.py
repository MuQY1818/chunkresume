"""Offline index arithmetic and history estimation for real-robot ChunkResume + RTC."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import dist, isfinite
from statistics import mean, median


@dataclass(frozen=True)
class Guidance:
    target_start: int
    resume_index: int
    applied_shift: int


def guidance_indices(query_index: int, delay: int, sigma: int, current_length: int) -> Guidance | None:
    """Align new row zero to current row i-sigma, and nominal entry to i+d.

    A missing target means an unguided start at new row zero. The shift is
    capped by available history. Delay is supplied in steps, independently of
    wall-clock timing.
    """
    if min(query_index, delay, current_length) < 0 or not 0 <= sigma <= 6:
        raise ValueError("Expected nonnegative indices and sigma in [0, 6]")
    shift = min(query_index, sigma)
    target_start = query_index - shift
    if current_length <= query_index + delay:
        return None
    return Guidance(target_start, delay + shift, shift)


def measure_regression(
    new_joint_degrees: Sequence[Sequence[float]],
    current_joint_degrees: Sequence[Sequence[float]],
    guidance: Guidance,
) -> int | None:
    """Estimate total regression from six arm joints, excluding the gripper.

    Inputs are sequences of six joint angles in degrees. The current chunk
    may end in nonfinite padding, which this offline example removes before
    checking movement. The nine-row comparison starts six actions after
    nominal entry and can shorten at a chunk end.
    """
    new_start = guidance.resume_index + 6
    window = 9
    current_start = guidance.target_start + new_start
    current_length = max(
        (index + 1 for index, row in enumerate(current_joint_degrees) if all(map(isfinite, row))),
        default=0,
    )
    reference = current_joint_degrees[current_start : min(current_start + window, current_length)]
    if len(reference) < 2 or sum(dist(a, b) for a, b in pairwise(reference)) < 3.0:
        return None

    best_shift = None
    best_distance = float("inf")
    # Strict comparison preserves the deployed tie order: 0, +1, -1, ...
    for shift in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8):
        base = guidance.target_start - shift
        row = base + new_start
        overlap = min(window, len(new_joint_degrees) - new_start, current_length - row)
        if base < 0 or overlap <= 0:
            continue
        score = mean(dist(new_joint_degrees[new_start + k], current_joint_degrees[row + k]) for k in range(overlap))
        if score < best_distance:
            best_shift, best_distance = shift, score
    return None if best_shift is None else guidance.applied_shift + best_shift


def update_history(history: tuple[int, ...], measurement: int | None) -> tuple[tuple[int, ...], int]:
    """Return the last three valid estimates and the next integer shift.

    Start each trial with (). Invalid measurements do not enter the history.
    """
    if measurement is not None:
        history = (*history, measurement)
    history = history[-3:]
    sigma = max(0, min(6, round(median(history)))) if history else 0
    return history, sigma
