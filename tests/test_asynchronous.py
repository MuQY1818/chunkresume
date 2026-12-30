import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import summarize
from benchmarks.asynchronous.__main__ import condition, run_episode
from benchmarks.asynchronous.executor import AsyncExecutor
from benchmarks.asynchronous.rtc import RTCVelocity


def rows(start, length=12):
    return np.arange(start, start + length, dtype=np.float32)[:, None]


@pytest.mark.parametrize("policy,other", [("act", "fixed:10"), ("pi05", "rtc")])
def test_paired_summary_keeps_delays_separate(tmp_path, capsys, policy, other):
    with (tmp_path / "results.jsonl").open("w") as stream:
        for delay in (3, 6):
            for seed in (1, 2):
                for method in ("chunkresume", other):
                    row = {
                        "policy": policy,
                        "task": "carry_pot",
                        "seed": seed,
                        "method": method,
                        "delay": delay,
                        "queries": 4,
                    }
                    row["success"] = seed == 1 or method == "chunkresume"
                    row["steps"] = 50 if method == "chunkresume" else 50 + delay
                    print(json.dumps(row), file=stream)
    summarize.main([str(tmp_path)])
    lines = [line for line in capsys.readouterr().out.splitlines() if "steps on" in line]
    assert len(lines) == 2
    for delay, line in zip((3, 6), lines, strict=True):
        assert "+1 (" in line and line.endswith(f"on 2; -{delay}.0 steps on 1")


@pytest.mark.parametrize("delay", [3, 6])
def test_fixed_long_uses_old_tail_and_enters_at_delay(delay):
    interval = 100 - delay
    executor = AsyncExecutor("fixed", interval, delay)
    submitted = []
    buffer = rows(0, 100)

    def query(guidance):
        assert guidance is None
        submitted.append(executor.t)
        buffer[:] = rows(1000 * (len(submitted) - 1), 100)
        return buffer

    actions = [executor.step(query).item() for _ in range(100 + interval + 1)]
    assert submitted == [0, interval, 2 * interval]
    assert [d.t for d in executor.decisions] == [0, 100, 100 + interval]
    assert [d.resume_index for d in executor.decisions] == [0, delay, delay]
    assert actions[:100] == list(range(100))
    assert actions[100 : 100 + interval] == list(range(1000 + delay, 1100))
    assert actions[-1] == 2000 + delay


def test_chunkresume_aligns_at_arrival_and_forces_before_exhaustion():
    executor = AsyncExecutor("chunkresume", 4, 2, max_shift=4, window=2, motion_unit=1.0)
    chunks = iter((rows(0), rows(2), rows(4)))
    for t in range(11):
        action = executor.step(lambda _: next(chunks), measured=np.array([t]))
        assert action.item() == t
    assert executor.query_times == [0, 4, 8]
    assert [(d.t, d.reason, d.delta, d.resume_index) for d in executor.decisions] == [
        (0, "first", None, 0),
        (6, "keep", 4, None),
        (10, "forced", 6, 6),
    ]


def test_chunkresume_load_uses_tracking_history_during_delay():
    executor = AsyncExecutor("chunkresume", 4, 2, max_shift=4, window=2, motion_unit=1.0)
    chunks = iter((rows(0), rows(1)))
    actions = [executor.step(lambda _: next(chunks), measured=np.array([t if t < 4 else 100])).item() for t in range(7)]
    decision = executor.decisions[-1]
    assert (decision.reason, decision.delta, decision.lag, decision.resume_index) == ("track", 5, 0, 1)
    assert actions == [0, 1, 2, 3, 4, 5, 2]


@pytest.mark.parametrize(
    ("method", "loaded", "shift"),
    [("rtc", False, 0), ("chunkresume+rtc", False, 3), ("chunkresume+rtc", True, 1)],
)
def test_rtc_target_and_entry_use_query_time_shift(method, loaded, shift):
    executor = AsyncExecutor(method, 4, 2, max_shift=4, window=2, motion_unit=1.0)
    calls = []

    def query(guidance):
        calls.append(executor.t)
        if guidance is None:
            return rows(0)
        target, weights = guidance.constraint(rows(1) if method == "chunkresume+rtc" else None)
        suffix = rows(0)[4 - shift :]
        np.testing.assert_array_equal(target[: len(suffix)], suffix)
        np.testing.assert_array_equal(target[len(suffix) :], 0.0)
        full, overlap = 2 + shift, 8 + shift
        np.testing.assert_array_equal(weights[:full], 1.0)
        decay = np.arange(6, 0, -1) / 7
        np.testing.assert_allclose(weights[full:overlap], decay * np.expm1(decay) / np.expm1(1))
        np.testing.assert_array_equal(weights[overlap:], 0.0)
        return rows(100)

    actions = [executor.step(query, measured=np.array([100 if loaded else t])).item() for t in range(7)]
    assert calls == [0, 4]
    assert actions[:6] == list(range(6))
    assert actions[6] == 102 + shift
    assert executor.decisions[-1].resume_index == 2 + shift


def test_rtc_velocity_retargets_first_euler_update_and_masks_padding():
    torch = pytest.importorskip("torch")
    seen = []

    def constraint(clean):
        seen.append(clean.clone())
        return torch.tensor([8.0, 5.0]), torch.tensor([1.0, 0.0])

    hook = RTCVelocity(constraint)
    x = torch.tensor([4.0, 4.0])
    velocity = torch.tensor([1.0, 1.0])
    hook.record(x, velocity, 1.0)
    torch.testing.assert_close(seen[0], torch.tensor([3.0, 3.0]))
    torch.testing.assert_close(velocity, torch.tensor([-49.0, 1.0]))
    velocity = torch.tensor([2.0, 2.0])
    hook.record(x, velocity, 0.5)
    torch.testing.assert_close(velocity, torch.tensor([-8.0, 2.0]))
    assert len(seen) == 1


def test_rejects_short_chunk_and_unused_guidance():
    executor = AsyncExecutor("chunkresume", 4, 2, max_shift=4)
    with pytest.raises(ValueError, match="length >= 10"):
        executor.step(lambda _: rows(0, 9))
    assert executor.n_queries == 0
    executor = AsyncExecutor("rtc", 4, 2)
    for _ in range(4):
        executor.step(lambda _: rows(0))
    with pytest.raises(RuntimeError, match="did not apply"):
        executor.step(lambda _: rows(0))


def test_episode_scores_step_cap_and_reports_in_flight_query():
    class Env:
        task = SimpleNamespace(max_steps=4)

        def reset(self, seed):
            self.step_index = 0
            return SimpleNamespace(state=np.array([0]), success=False)

        def step(self, action):
            np.testing.assert_array_equal(action, [self.step_index])
            self.step_index += 1
            done = self.step_index == 5
            return SimpleNamespace(state=np.array([self.step_index]), success=done), done

    class Policy:
        torch = SimpleNamespace(manual_seed=lambda seed: None)

        def reset(self, seed):
            self.observations = []

        def __call__(self, obs):
            step = int(obs.state[0])
            self.observations.append(step)
            return rows(step)

    policy = Policy()
    executor = AsyncExecutor("fixed", 4, 2)
    for _ in range(2):
        result = run_episode(Env(), policy, executor, seed=2200, extra_steps=1)
        assert policy.observations == [0, 4]
        assert result["steps"] == 5
        assert not result["success"] and result["success_any"]
        assert (result["queries"], result["arrivals"], result["switches"]) == (2, 1, 1)


@pytest.mark.parametrize("delay", [3, 6])
def test_paper_condition_grid(delay):
    assert condition("fixed:10", "act", delay) == ("fixed", 10)
    assert condition("fixed:30", "act", delay) == ("fixed", 30)
    assert condition(f"fixed:{100 - delay}", "act", delay) == ("fixed", 100 - delay)
    assert condition("fixed:15", "pi05", delay) == ("fixed", 15)
    for method in ("chunkresume", "rtc", "chunkresume+rtc"):
        assert condition(method, "pi05", delay) == (method, 15)
    assert condition("chunkresume", "act", delay) == ("chunkresume", 10)
    with pytest.raises(ValueError, match="choose from"):
        condition("fixed:100", "act", delay)
    with pytest.raises(ValueError, match="choose from"):
        condition("rtc", "act", delay)
