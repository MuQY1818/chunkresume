"""Offline protocol checks using synthetic phases, traces, and MuJoCo model fields."""

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.restored import replay
from benchmarks.restored.metrics import effective_regression, pad_response, pass_counts, summary, tracking_lag
from chunkresume import ChunkResume, FixedHorizon


class SyntheticBench:
    def __init__(self):
        self.env = self
        self.sim = SimpleNamespace(model=object())
        self.divergence = 0.0

    def get_wrapper_attr(self, name):
        return getattr(self, name)

    def observation(self):
        return SimpleNamespace(state=np.full(16, self.step_count, dtype=float))

    def reset(self, seed):
        self.step_count = 0
        self.seed = seed
        self.info = {"stage": 2}
        return self.observation()

    def step(self, action):
        self.step_count += 1
        self.sim.state = np.array([self.seed, self.step_count, action[0] + self.divergence])
        self.info["stage"] = 2 if self.step_count < 17 else 3 if self.step_count < 65 else 4
        return self.observation(), self.step_count >= 90


class SyntheticPolicy:
    def reset(self, seed):
        self.queries = []

    def __call__(self, obs):
        self.queries.append(int(obs.state[0]))
        return np.tile(obs.state, (100, 1))


def test_capture_and_verified_prefix_replay(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(replay, "seed_process", lambda seed: None)
    monkeypatch.setattr(replay, "integration_state", lambda sim: sim.state.copy())
    env, policy = SyntheticBench(), SyntheticPolicy()
    point = replay.capture(env, policy, "transfer_gate", 12)
    assert point is not None and point.step == 30
    path = tmp_path / "point.npz"
    point.save(path)
    restored = replay.Point.load(path)
    assert restored.seed == 12
    np.testing.assert_array_equal(restored.prefix, np.zeros((30, 16)))

    executor = ChunkResume(query_every=10)
    replay.restore(env, restored, executor, state_atol=0)
    assert executor.t == 0 and not executor.decisions
    assert len(executor._commands) == executor.window + executor.max_shift
    result = replay.branch(env, policy, FixedHorizon(10), restored, replay.Condition("short", "fixed:10"), 0)
    assert result["completion"] == 35
    assert len(result["commands"]) == 60
    assert policy.queries[0] == restored.step
    assert result["queries"][0] == [0, True]
    env.divergence = 0.01
    with pytest.raises(RuntimeError, match="integration state differs"):
        replay.restore(env, restored, FixedHorizon(10), state_atol=1e-6)


def test_branch_selects_the_pad_move_command_before_teleport(monkeypatch):
    events = []
    env = SyntheticBench()

    class LoggedPolicy(SyntheticPolicy):
        def __call__(self, obs):
            events.append(("query", int(obs.state[0])))
            return super().__call__(obs)

    @contextmanager
    def pad_position(sim, centimetres):
        def move():
            events.append(("move", env.step_count))
            return [[0.0, 0, 0], [-centimetres / 100, 0, 0]]

        yield move

    monkeypatch.setattr(replay, "seed_process", lambda seed: None)
    monkeypatch.setattr(replay, "integration_state", lambda sim: sim.state.copy())
    monkeypatch.setattr(replay, "pad_position", pad_position)
    policy = LoggedPolicy()
    point = replay.capture(env, policy, "transfer_gate", 12)
    assert point is not None
    events.clear()
    branch = replay.branch(env, policy, FixedHorizon(1), point, replay.Condition("pad", "fixed:1", pad_cm=14), 0)
    assert events[5:8] == [("query", 35), ("move", 35), ("query", 36)]
    assert branch["pad_move"][1][0] == -0.14


def test_gain_scales_only_fr3_servo_fields(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "mujoco",
        SimpleNamespace(
            mjtTrn=SimpleNamespace(mjTRN_JOINT=0),
            mjtGain=SimpleNamespace(mjGAIN_FIXED=0),
            mjtBias=SimpleNamespace(mjBIAS_AFFINE=1),
        ),
    )
    names = ("gripper", *replay.ARM_NAMES, "other_gripper")
    model = SimpleNamespace(
        nu=len(names),
        actuator=lambda index: SimpleNamespace(name=names[index]),
        actuator_trntype=np.zeros(len(names)),
        actuator_gaintype=np.zeros(len(names)),
        actuator_biastype=np.ones(len(names)),
        actuator_gainprm=np.full((len(names), 2), 10.0),
        actuator_biasprm=np.tile([0.0, -10.0, -3.0], (len(names), 1)),
        dof_damping=np.full(len(names), 0.21),
    )
    original_gain, original_bias = model.actuator_gainprm.copy(), model.actuator_biasprm.copy()
    with pytest.raises(RuntimeError, match="branch failure"), replay.arm_gains(model, kp=0.5, kv=2):
        np.testing.assert_equal(model.actuator_gainprm[1:-1, 0], 5.0)
        np.testing.assert_equal(model.actuator_biasprm[1:-1, 1], -5.0)
        np.testing.assert_equal(model.actuator_biasprm[1:-1, 2], -6.0)
        np.testing.assert_array_equal(model.actuator_biasprm[[0, -1]], original_bias[[0, -1]])
        np.testing.assert_equal(model.dof_damping, 0.21)
        raise RuntimeError("branch failure")
    np.testing.assert_array_equal(model.actuator_gainprm, original_gain)
    np.testing.assert_array_equal(model.actuator_biasprm, original_bias)


def test_pad_moves_in_world_coordinates_and_is_restored(monkeypatch):
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    model = SimpleNamespace(
        body_pos=np.array([[0.0, 0, 0], [0.3, 0.4, 0], [0.2, 0.1, 0]]),
        body_jntnum=np.zeros(3, dtype=int),
        body_parentid=np.array([0, 0, 1]),
    )
    data = SimpleNamespace(xpos=model.body_pos.copy(), xmat=np.array([np.eye(3), rotation, np.eye(3)]))

    def forward(model, data):
        data.xpos[2] = model.body_pos[1] + rotation @ model.body_pos[2]

    monkeypatch.setitem(
        sys.modules,
        "mujoco",
        SimpleNamespace(
            mjtObj=SimpleNamespace(mjOBJ_BODY=1),
            mj_name2id=lambda model, kind, name: 2 if name == replay.PAD_BODY else -1,
            mj_forward=forward,
        ),
    )
    forward(model, data)
    original = data.xpos[2].copy()
    with replay.pad_position(SimpleNamespace(model=model, data=data), 14) as move:
        before, after = map(np.array, move())
        np.testing.assert_allclose(after - before, [-0.14, 0, 0])
    np.testing.assert_allclose(data.xpos[2], original)


def test_scores_use_paired_passes_and_absolute_limits():
    def row(seed, name, completion):
        return {"task": "transfer_gate", "step": 510, "seed": seed, "condition": name, "completion": completion}

    rows = [
        row(1, "short", 24),
        row(1, "long", 12),
        row(1, "resume", 15),
        row(2, "short", None),
        row(2, "long", 13),
        row(2, "resume", 13),
    ]
    report = summary(rows, "speed")["transfer_gate"]
    assert report["matched_points"] == 1
    assert report["gap_closed"] == 0.75
    assert report["phase_passes"]["resume"] == {"points": 2, "original": 1, "extended": 2}
    assert pass_counts([row(1, "short", 314)], 523)["extended"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        summary(rows[:-1], "speed")


@pytest.mark.parametrize("task,short", [("transfer_gate", 20), ("carry_pot", 10)])
def test_time_fit_keeps_held_out_times_out_of_estimate(task, short):
    rows = []
    for seed in (1, 2, 3):
        for condition in replay.conditions("time", task):
            s = int(condition.name[1:])
            completion = 96 * seed / (1 - 4 / s)
            if s == 30:
                completion = None if seed == 3 else 200 * seed
            if task == "transfer_gate" and seed == 2 and s == 10:
                completion = None
            rows.append(
                {
                    "task": task,
                    "step": 30,
                    "seed": seed,
                    "condition": condition.name,
                    "completion": completion,
                    "switch_lags": [seed, 0],
                }
            )
    report = summary(rows, "time")[task]
    assert report["s10_switches"] == {"count": 6, "positive_fraction": 0.5, "median_lag": 0.5}
    model = report["time_model"]
    assert model["fit_horizons"] == [short, 100]
    assert model["fit_points"] == 2
    assert model["effective_regression_ci95"] == pytest.approx([4, 4])
    assert model["predicted_excess_30_over_100"] == pytest.approx(144 / (1 - 4 / 30) - 150)
    assert model["measured_excess_30_over_100"] == 150
    if task == "transfer_gate":
        curve = report["placement_curve"]
        assert curve["fit_points"] == 1
        assert curve["mean_steps"]["10"]["predicted"] == pytest.approx(160)
    else:
        assert "placement_curve" not in report


def test_switch_lag_uses_signed_offsets_and_excludes_first_query(monkeypatch):
    old = np.arange(100)[:, None]
    assert replay.switch_lag(old, old[6:], 10) == 4
    assert replay.switch_lag(old, old[35:], 10) == -25
    assert replay.switch_lag(old, old, 99) is None
    monkeypatch.setattr(replay, "seed_process", lambda seed: None)
    monkeypatch.setattr(replay, "integration_state", lambda sim: sim.state.copy())
    monkeypatch.setattr(replay.methods, "normalizer_of", lambda policy: np.asarray)
    env, policy = SyntheticBench(), SyntheticPolicy()
    point = replay.capture(env, policy, "transfer_gate", 12)
    result = replay.branch(env, policy, FixedHorizon(10), point, replay.Condition("s10", "fixed:10"), 0)
    # Identical distances for every valid shift: the analysis picks the earliest old row.
    assert result["switch_lags"] == [10] * 5


def test_lag_fit_and_reaction_censoring():
    cmd = np.arange(50, dtype=float)
    observed = cmd - 3
    assert tracking_lag(cmd[:, None], observed[:, None]) == pytest.approx(3)
    assert tracking_lag(cmd[:15, None], observed[:15, None]) is None
    lengths = np.array([60, 90, 120])
    assert effective_regression(lengths / 0.6, lengths / 0.96) == pytest.approx(4)
    assert effective_regression([9], [10]) == 0
    assert effective_regression([], []) is None

    command = np.zeros((13, 14))
    shifted = command.copy()
    shifted[8, 0] = 0.05
    shifted[10, 1] = 0.06
    mismatched = shifted.copy()
    mismatched[4, 0] = 0.1
    baseline = {"commands": command.tolist(), "queries": [[0, True], [10, False]]}
    changed = {"commands": shifted.tolist(), "queries": [[0, True], [10, True]], "pad_move": [[0], [-0.14]]}
    score = pad_response(
        [baseline] * 3,
        [changed, dict(changed, commands=command.tolist()), dict(changed, commands=mismatched.tolist())],
    )
    assert score["reaction_steps"] == [5, None]
    assert score["reaction_cdf"][4:6] == [0.0, 0.5]
    assert score["pre_move_mismatches"] == 1
    assert score["first_query_switch_without_move"] == 0.0
    assert score["first_query_switch_with_move"] == 1.0
