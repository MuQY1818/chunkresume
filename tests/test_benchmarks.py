"""Benchmark entry points without checkpoints, simulators or GPU hardware."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import paper, run, summarize
from benchmarks.envs import Observation, _make_duobench_scene
from benchmarks.policies import LeRobotPolicy


@pytest.mark.parametrize(
    "task, revision",
    [
        ("aloha_transfer_cube", "27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f"),
        ("aloha_insertion", "e133f1d5f02dac41ee9611fe089b46948aabb23f"),
    ],
)
def test_aloha_act_downloads_revision_with_policy_processors(monkeypatch, tmp_path, task, revision):
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    assert paper.checkpoint("act", task) == tmp_path
    download.assert_called_once_with(f"lerobot/act_aloha_sim_{task.removeprefix('aloha_')}_human", revision=revision)


def _summarize(tmp_path, capsys, results):
    with (tmp_path / "runs.jsonl").open("w") as f:
        for task, seed, methods in results:
            for method, success in methods.items():
                row = {"policy": "act", "task": task, "seed": seed, "method": method, "success": success, "queries": 5}
                print(json.dumps(row), file=f)
    summarize.main([str(tmp_path)])
    return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize("task", ["aloha_insertion", "transfer_cube"])
def test_summary_pairs_explicit_sweeps_by_interval_and_shared_seed(tmp_path, capsys, task):
    lines = _summarize(
        tmp_path,
        capsys,
        [
            (task, 1, {"chunkresume:5": True, "chunkresume:10": False, "fixed:5": False, "fixed:10": False}),
            (task, 2, {"fixed:5": True, "chunkresume:10": True}),
            (task, 3, {"fixed:20": False, "chunkresume:20:c=0": True}),
        ],
    )
    rows = {line.split()[0]: line for line in lines if line.startswith("fixed:")}
    assert "chunkresume:5 +1" in rows["fixed:5"] and rows["fixed:5"].endswith("on 1")
    assert "chunkresume:10 +0" in rows["fixed:10"]
    assert " on " not in rows["fixed:20"]
    assert all(" on " not in line for line in lines if line.startswith("chunkresume"))


def test_summary_separates_benchmarks_and_preserves_duobench_reference(tmp_path, capsys):
    lines = _summarize(
        tmp_path,
        capsys,
        [
            ("aloha_transfer_cube", 1, {"chunkresume": False, "fixed:10": True, "fixed:5": False}),
            ("transfer_cube", 1, {"chunkresume": True, "fixed:10": False, "fixed:100": False}),
            ("transfer_cube", 1, {"chunkresume::c=0": False}),
        ],
    )
    short = [line for line in lines if line.startswith("fixed:10 ")]
    assert len(short) == 2
    assert any("chunkresume -1" in line for line in short)
    assert any("chunkresume +1" in line for line in short)
    assert any(line.startswith("fixed:5 ") and " on " not in line for line in lines)
    for method in ("fixed:100", "chunkresume::c=0"):
        assert any(line.startswith(method + " ") and "chunkresume +1" in line for line in lines)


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
