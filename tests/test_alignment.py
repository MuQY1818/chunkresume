import numpy as np

from chunkresume import align_chunks, align_tracking


def ramp(n, start=0.0, dim=3):
    return np.outer(np.arange(n) + start, np.ones(dim)) * 0.1


def test_recovers_regression():
    current = ramp(50)
    for delta in range(0, 8):
        new = ramp(50, start=20 - delta)  # the new chunk starts delta steps behind index 20
        result = align_chunks(new, current, pointer=20)
        assert result.delta == delta
        assert result.r_plan < 1e-12


def test_new_chunk_ahead_gives_negative_delta():
    result = align_chunks(ramp(50, start=23), ramp(50), pointer=20)
    assert result.delta == -3


def test_no_admissible_shift():
    result = align_chunks(ramp(10), ramp(0), pointer=0)
    assert result.delta is None and np.isnan(result.r_plan)


def test_tie_prefers_small_then_positive_shift():
    flat = np.zeros((40, 2))
    assert align_chunks(flat, flat, pointer=20).delta == 0


def test_tracking_lag_and_residual():
    commands = ramp(40)
    for lag in range(0, 6):
        measured = np.vstack([commands[:1].repeat(lag, 0), commands[: len(commands) - lag]])
        result = align_tracking(commands, measured)
        assert result.lag == lag
        assert result.r_track < 1e-12


def test_tracking_offset_shows_in_residual():
    commands = ramp(40)
    measured = np.vstack([commands[:1].repeat(3, 0), commands[:-3]]) - 0.05
    result = align_tracking(commands, measured)
    assert result.r_track > 0.05


def test_tracking_needs_a_full_window():
    result = align_tracking(ramp(5), ramp(5))
    assert result.lag == 0 and np.isnan(result.r_track)
