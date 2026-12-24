"""Benchmark entry points without checkpoints, simulators or GPU hardware."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import run
from benchmarks.envs import Observation, _make_duobench_scene
from benchmarks.policies import LeRobotPolicy


@pytest.mark.parametrize(
    "args, error",
    [
        ("--device cuda:-1", "unsupported device"),
        ("--episodes 0", "--episodes"),
        ("--method chunkresume:0", "query interval"),
        ("--method chunkresume::window=0", "window"),
        ("--method dvac", "not available"),
        ("--policy pi05 --task aloha_insertion", "not available"),
        ("--policy pi0 --task aloha_transfer_cube --device cuda", "OpenPI/JAX"),
    ],
)
def test_invalid_runs_fail_before_simulation(monkeypatch, capsys, args, error):
    monkeypatch.setattr(run, "make_env", lambda task: pytest.fail("started simulator"))
    with pytest.raises(SystemExit) as exit_info:
        run.main(["--task", "transfer_gate", "--policy", "act", "--method", "chunkresume", *args.split()])
    assert exit_info.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("fail", [True, False])
def test_episode_records_backend_and_closes_environment(monkeypatch, tmp_path, fail):
    pytest.importorskip("torch")
    env = Mock()
    env.task.max_steps = 4
    obs = Observation(np.zeros(2), {}, "", True)
    env.reset.return_value = obs
    env.step.return_value = (obs, True)
    monkeypatch.setattr(run, "make_env", lambda task: env)
    monkeypatch.setattr(run.device, "resolve", lambda device: "cpu")
    monkeypatch.setattr(run, "load_policy", lambda args: Mock(kind="act", return_value=np.ones((2, 2))))
    argv = ["--task", "carry_pot", "--policy", "act", "--method", "fixed:2", "--episodes", "1", "--out", str(tmp_path)]
    path = tmp_path / "act/carry_pot/fixed_2.jsonl"
    if fail:
        env.step.side_effect = RuntimeError("render failed")
        with pytest.raises(RuntimeError, match="render failed"):
            run.main(argv)
        assert not path.read_text()
    else:
        run.main(argv)
        row = json.loads(path.read_text())
        assert row["device"] == "cpu" and row["success"] and row["seed"] == 2200
    env.close.assert_called_once()


@pytest.mark.parametrize("target", ["cuda:1", "musa:1"])
def test_checkpoint_and_inputs_share_requested_gpu(tmp_path, monkeypatch, target):
    pytest.importorskip("torch")
    (tmp_path / "policy_preprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": "device_processor", "config": {"device": "cuda"}}]})
    )
    cfg = SimpleNamespace(type="act")
    configs = Mock()
    configs.PreTrainedConfig.from_pretrained.return_value = cfg
    factory = Mock()
    factory.make_pre_post_processors.return_value = (None, None)
    monkeypatch.setitem(sys.modules, "lerobot.configs.policies", configs)
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setattr(run.device, "resolve", lambda device: device)
    policy = LeRobotPolicy(tmp_path, device=target)
    policy.policy.to.assert_called_once_with(target)
    overrides = factory.make_pre_post_processors.call_args.kwargs["preprocessor_overrides"]
    assert overrides["device_processor"]["device"] == target


@pytest.mark.parametrize("width,height", [(640, 480), (1920, 1080), (640, 1024)])
def test_duobench_sizes_the_scene_before_compilation(width, height):
    creator = Mock()
    cfg = object()
    visual = SimpleNamespace(offwidth=width, offheight=height)
    creator.create_model.return_value.spec.visual.global_ = visual

    def compile_scene(config, composer):
        assert config is cfg
        settings = composer.spec.visual.global_
        return settings.offwidth, settings.offheight

    creator.create_env_from_model.side_effect = compile_scene
    assert _make_duobench_scene(creator, cfg) == (max(1280, width), max(720, height))
