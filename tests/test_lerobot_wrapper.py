"""ChunkResumePolicy, normalizer inverses, measured layouts, the online motion unit and summary()."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import chunkresume as cr
from chunkresume.lerobot import ChunkResumePolicy

torch = pytest.importorskip("torch")

DIM, LAG, CHUNK = 3, 4, 40


@pytest.mark.parametrize(
    "normalizer",
    [cr.Identity(), cr.MeanStd(np.array([1.0, -2.0, 0.5]), np.array([2.0, 0.5, 1.0])),
     cr.Quantiles(np.array([-1.0, 0.0, 2.0]), np.array([1.0, 4.0, 2.0]))],
)
def test_inverse_round_trip(normalizer):
    x = np.random.default_rng(0).normal(size=(7, DIM))
    np.testing.assert_allclose(normalizer.inverse(normalizer(x)), x, atol=1e-6)


class LaggingArm:
    """Joints that follow the command LAG steps late; the policy plans from the measured joints."""

    def __init__(self):
        self.commands = [np.zeros(DIM)] * LAG

    @property
    def joints(self):
        return self.commands[-LAG]

    def plan(self):
        return self.joints + np.arange(CHUNK)[:, None] * np.array([1.0, 0.5, -0.25])

    def send(self, action):
        self.commands.append(np.asarray(action, dtype=np.float64))


class FakePolicy:
    """Stands in for a LeRobot policy: normalized batch in, normalized chunk out."""

    def __init__(self, arm, actions, state):
        self.arm, self.actions, self.state = arm, actions, state
        self.resets = 0

    def reset(self):
        self.resets += 1

    def predict_action_chunk(self, batch):
        return torch.as_tensor(self.actions(self.arm.plan()), dtype=torch.float32)[None]


def test_policy_wrapper_matches_executor():
    actions = cr.MeanStd(np.array([1.0, -2.0, 0.5]), np.array([2.0, 0.5, 1.0]))
    state = cr.MeanStd(np.array([0.0, 1.0, 0.0]), np.array([3.0, 1.0, 0.5]))
    settings = {"normalizer": actions, "epsilon": None}

    arm = LaggingArm()
    policy = FakePolicy(arm, actions, state)
    runner = ChunkResumePolicy(policy, cr.ChunkResume(10, 0.3, **settings), action_normalizer=actions,
                               state_normalizer=state)
    runner.reset()
    sent = []
    for _ in range(120):
        batch = {"observation.state": torch.as_tensor(state(arm.joints), dtype=torch.float32)[None]}
        out = runner.select_action(batch)
        assert tuple(out.shape) == (1, DIM)
        action = actions.inverse(out.numpy()[0])  # what the LeRobot postprocessor does
        arm.send(action)
        sent.append(action)

    reference_arm = LaggingArm()
    reference = cr.ChunkResume(10, 0.3, **settings)
    expected = []
    for _ in range(120):
        chunk = actions.inverse(actions(reference_arm.plan()).astype(np.float32))
        action = reference.step(lambda chunk=chunk: chunk, measured=reference_arm.joints)
        reference_arm.send(action)
        expected.append(action)
    np.testing.assert_allclose(sent, expected, atol=1e-4)
    assert policy.resets == 1
    assert [d.resume_index for d in runner.executor.decisions] == [d.resume_index for d in reference.decisions]
    assert any((d.resume_index or 0) > 0 for d in runner.executor.decisions[1:])


@pytest.mark.parametrize("as_numpy", [False, True])
def test_wrapper_keeps_normalized_chunk_when_policy_reuses_buffer(as_numpy):
    buffer = torch.arange(50, dtype=torch.float16).reshape(1, 50, 1)
    policy = SimpleNamespace(predict_action_chunk=lambda batch: buffer.numpy() if as_numpy else buffer)
    runner = ChunkResumePolicy(policy, cr.ChunkResume(10, 1.0, epsilon=None),
                               action_normalizer=cr.Identity(), state_normalizer=None)
    for _ in range(10):
        runner.select_action({})
    buffer.add_(6)
    action = runner.select_action({})
    assert runner.executor.decisions[-1].reason == "keep"
    assert action.dtype == buffer.dtype and action.device == buffer.device
    assert action.item() == runner.executor.chunk[10, 0] == 10


def test_measured_may_hold_only_tracked_dimensions():
    chunks = [np.tile(np.arange(30.0)[:, None], (1, 4)) + k for k in range(5)]
    runs = []
    for layout in ("full", "tracked"):
        executor = cr.ChunkResume(5, 1.0, tracked=[0, 2])
        it = iter(chunks)
        for t in range(20):
            measured = np.full(4, t - 3.0)
            executor.step(it.__next__, measured=measured if layout == "full" else measured[[0, 2]])
        runs.append([(d.resume_index, d.lag) for d in executor.decisions])
    assert runs[0] == runs[1]
    with pytest.raises(ValueError, match="measured has 3 values"):
        cr.ChunkResume(5, 1.0, tracked=[0, 2]).step(lambda: chunks[0], measured=np.zeros(3))


def test_online_motion_unit_and_summary():
    executor = cr.ChunkResume(10)
    assert np.isnan(executor.motion_unit)
    arm = LaggingArm()
    for _ in range(80):
        arm.send(executor.step(lambda: arm.plan(), measured=arm.joints))
    assert executor.motion_unit == pytest.approx(np.linalg.norm([1.0, 0.5, -0.25]))
    line = executor.summary()
    assert "80 steps" in line and "regression median" in line and "tracking lag median" in line


def test_fixed_index_ablation():
    arm = LaggingArm()
    executor = cr.ChunkResume(10, 0.3, c=0, fixed_index=4)
    for _ in range(80):
        arm.send(executor.step(lambda: arm.plan(), measured=arm.joints))
    assert all(d.resume_index == 4 for d in executor.decisions[1:])


def _checkpoint(tmp_path, norm_map, stats, stats_in="pre", extra_steps=()):
    from safetensors.numpy import save_file

    (tmp_path / "config.json").write_text(json.dumps({"normalization_mapping": {"ACTION": "MEAN_STD"}}))
    save_file({k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}, str(tmp_path / "stats.safetensors"))
    norm = {"registry_name": "normalizer_processor", "config": {"norm_map": norm_map}}
    unnorm = {"registry_name": "unnormalizer_processor", "config": {"norm_map": norm_map}}
    (norm if stats_in == "pre" else unnorm)["state_file"] = "stats.safetensors"
    pre = [*extra_steps, norm]
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"steps": pre}))
    (tmp_path / "policy_postprocessor.json").write_text(json.dumps({"steps": [unnorm]}))
    return tmp_path


@pytest.mark.parametrize("mode,lo,hi", [("MIN_MAX", "min", "max"), ("QUANTILE10", "q10", "q90")])
def test_checkpoint_range_modes_and_postprocessor_stats(tmp_path, mode, lo, hi):
    pytest.importorskip("safetensors")
    from chunkresume.lerobot import action_normalizer

    root = _checkpoint(tmp_path, {"ACTION": mode}, {f"action.{lo}": [-1.0, 0.0], f"action.{hi}": [1.0, 4.0]},
                       stats_in="post")
    np.testing.assert_allclose(action_normalizer(root)(np.array([0.0, 4.0])), [0.0, 1.0])


@pytest.mark.parametrize("name", ["relative_actions_processor", "delta_actions_processor"])
@pytest.mark.parametrize("enabled", [True, False])
def test_relative_action_processors(tmp_path, name, enabled):
    pytest.importorskip("safetensors")

    step = {"registry_name": name, "config": {"enabled": enabled}}
    root = _checkpoint(tmp_path, {"ACTION": "IDENTITY", "STATE": "IDENTITY"}, {}, extra_steps=[step])
    if enabled:
        with pytest.raises(ValueError, match="relative actions"):
            ChunkResumePolicy.from_pretrained(None, root, query_every=10)
    else:
        ChunkResumePolicy.from_pretrained(None, root, query_every=10)


def test_relative_actions_in_checkpoint_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"use_relative_actions": True}))
    with pytest.raises(ValueError, match="relative actions"):
        ChunkResumePolicy.from_pretrained(None, tmp_path, query_every=10)


def test_unsupported_configurations_are_rejected():
    policy = SimpleNamespace(config=SimpleNamespace(use_relative_actions=True))
    with pytest.raises(ValueError, match="relative actions"):
        ChunkResumePolicy(policy, cr.ChunkResume(10), action_normalizer=cr.Identity(), state_normalizer=None)
    for config in ({"n_obs_steps": 2}, {"use_visual_memory": True}, {"adapt_to_pi_aloha": True}):
        with pytest.raises(ValueError, match="does not support"):
            ChunkResumePolicy(SimpleNamespace(config=SimpleNamespace(**config)), cr.ChunkResume(10),
                              action_normalizer=cr.Identity(), state_normalizer=None)
    with pytest.raises(ValueError, match="fixed_index"):
        cr.ChunkResume(10, fixed_index=-1)
    np.testing.assert_allclose(cr.MeanStd(np.zeros(2), np.array([0.0, 2.0])).inverse([0.0, 1.0]), [0.0, 2.0])
