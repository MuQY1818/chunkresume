from math import nan

from benchmarks.real_robot.rtc_alignment import Guidance, guidance_indices, measure_regression, update_history


def test_guidance_aligns_resume_to_same_current_row():
    plan = guidance_indices(query_index=10, delay=5, sigma=2, current_length=16)
    assert plan == Guidance(target_start=8, resume_index=7, applied_shift=2)
    assert plan.target_start + plan.resume_index == 15
    assert guidance_indices(1, 5, 6, 20) == Guidance(0, 6, 1)
    assert guidance_indices(10, 5, 2, 15) is None


def test_measurement_after_guidance_and_with_padding():
    current = [(2.0 * k, 0, 0, 0, 0, 0) for k in range(42)]
    plan = Guidance(target_start=8, resume_index=7, applied_shift=2)
    assert measure_regression(current[5:35], current, plan) == 5
    assert measure_regression(current[10:40], current, plan) == 0
    padded_current = current[:24] + [(nan,) * 6] * 18
    assert measure_regression(current[5:35], padded_current, plan) == 5
    assert measure_regression(current[:13], current, plan) is None
    assert measure_regression(current, [(0,) * 6] * 42, plan) is None


def test_equal_alignment_scores_prefer_small_positive_shift():
    current = [(2 * (k % 2), 0, 0, 0, 0, 0) for k in range(42)]
    plan = Guidance(target_start=8, resume_index=7, applied_shift=2)
    assert measure_regression(current[7:37], current, plan) == 3


def test_recent_valid_history_rounding_and_clipping():
    assert update_history((), None) == ((), 0)
    assert update_history((), 4) == ((4,), 4)
    assert update_history((3,), 4) == ((3, 4), 4)
    assert update_history((6, 3, 1), 2) == ((3, 1, 2), 2)
    assert update_history((3, 1, 2), None) == ((3, 1, 2), 2)
    assert update_history((8, 9), 10) == ((8, 9, 10), 6)
    assert update_history((-1, -2), -3) == ((-1, -2, -3), 0)
