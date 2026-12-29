import numpy as np
import pytest

import chunkresume as cr


class LaggingArm:
    """A 1-D task: the arm is where it was commanded ``lag`` steps ago, and the policy plans from the arm."""

    def __init__(self, lag=4, length=50, goal=300):
        self.lag, self.length, self.goal = lag, length, goal
        self.commands = [0.0] * lag

    @property
    def position(self):
        return self.commands[-self.lag]

    def policy(self):
        # The plan is the straight path to the goal at one unit per step, starting at the measured position.
        start = self.position
        return np.minimum(start + np.arange(self.length), self.goal)[:, None].astype(np.float32)

    def run(self, executor, steps=600):
        executor.reset()
        for t in range(steps):
            action = executor.step(self.policy, measured=np.array([self.position]))
            self.commands.append(float(action[0]))
            if self.position >= self.goal:
                return t + 1
        return steps


def test_fixed_horizon_restarts_and_slows_down():
    s, lag = 10, 4
    steps = LaggingArm(lag).run(cr.FixedHorizon(s))
    # Each chunk after the first advances the command by s - lag steps (Proposition 1),
    # and the arm arrives lag steps after its command.
    ideal = 300 / (1 - lag / s)
    assert ideal - s * lag / (s - lag) <= steps - lag <= ideal


def test_chunkresume_keeps_progress():
    restart = LaggingArm(4).run(cr.FixedHorizon(10))
    resume = LaggingArm(4).run(cr.ChunkResume(10, motion_unit=1.0, c=0.0))
    whole = LaggingArm(4).run(cr.FixedHorizon(50))
    assert resume < restart
    assert resume <= whole + 5


def test_resume_index_equals_regression():
    executor = cr.ChunkResume(10, motion_unit=1.0, c=0.0)
    LaggingArm(lag=3).run(executor)
    deltas = {d.resume_index for d in executor.decisions[1:] if d.reason == "plan"}
    assert deltas == {3}


def test_keeps_chunk_when_plan_repeats():
    executor = cr.ChunkResume(10, motion_unit=1.0, c=6.0)
    LaggingArm(lag=3).run(executor)
    reasons = [d.reason for d in executor.decisions]
    assert reasons[0] == "first"
    assert "keep" in reasons and "forced" in reasons
    assert executor.n_switches < executor.n_queries


def test_keep_survives_policy_reusing_its_output_buffer():
    executor = cr.ChunkResume(10, motion_unit=1.0, epsilon=None)
    buffer = np.arange(50, dtype=np.float32)[:, None]
    for _ in range(10):
        executor.step(lambda: buffer)
    buffer += 6
    action = executor.step(lambda: buffer)
    assert executor.decisions[-1].reason == "keep"
    assert executor.decisions[-1].delta == 4
    assert action.item() == 10


def test_tracking_test_caps_the_skip():
    executor = cr.ChunkResume(10, motion_unit=1.0, c=1e9, epsilon=0.0)
    LaggingArm(lag=3).run(executor, steps=120)
    tracked = [d for d in executor.decisions if d.reason == "track"]
    assert tracked and all(d.resume_index <= d.lag + 1 for d in tracked)


def test_motion_unit():
    chunks = [np.outer(np.arange(10), [3.0, 4.0])]
    assert cr.motion_unit(chunks) == pytest.approx(5.0)
    assert cr.motion_unit(chunks, cr.MeanStd(np.zeros(2), np.array([3.0, 4.0]))) == pytest.approx(np.sqrt(2))


def test_rejects_bad_chunks():
    with pytest.raises(ValueError):
        cr.FixedHorizon(10).step(lambda: np.zeros(5))
