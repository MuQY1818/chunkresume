"""Synthetic, CPU-only checks. No cameras, checkpoints or robot connection."""

import json
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.real_robot.__main__ import main, make_executor
from benchmarks.real_robot.executor import AsyncRTC


class Trial:
    kind = "pi05"
    supports_rtc = True
    H = 50

    def __init__(self):
        self.now = 0.0
        self.calls = []
        self.records = []
        self.images = {key: np.ones((6, 8, 3), dtype=np.uint8) for key in ("top", "wrist")}

    def observe(self):
        return self.images, np.arange(7)

    def __call__(self, images, state, *, leftover, delay, horizon=20, return_raw=False):
        if not return_raw:
            assert not images["top"].any() and not np.any(state)
            return None
        assert images is self.images
        self.calls.append((leftover, delay, horizon))
        # The first call is slower than subsequent guided predictions.
        self.now += 0.25 if len(self.calls) == 1 else 0.125
        start = 11 * (len(self.calls) - 1)
        actions = np.zeros((self.H, 7))
        actions[:, 0] = 2 * (start + np.arange(self.H))
        actions[:, 6] = 100 * len(self.calls)
        return actions, actions / 100

    def log(self, origin, elapsed, **record):
        self.records.append((origin, elapsed, record))

    def worker(self, resume=True, **kwargs):
        ex = AsyncRTC(
            self,
            self.observe,
            30,
            self.log,
            resume=resume,
            latency_hint=0.125,
            stop=lambda: False,
            clock=lambda: self.now,
            **kwargs,
        )
        ex.reset(True)
        return ex


@pytest.mark.parametrize("resume", [False, True])
def test_raw_guidance_and_interpolated_entry(resume):
    trial = Trial()
    ex = trial.worker(resume)
    assert ex.query_if_due()
    assert trial.calls[0] == (None, 0, 20)
    assert trial.records[0][0] == 0.25
    assert not ex.query_if_due()
    assert ex.target(0.30)[0][0] == pytest.approx(3)
    trial.now = 0.75
    assert ex.query_if_due()
    assert trial.calls[1][1:] == (7, 20)  # ceil(1.5 * warm-up * 30) + 1
    assert trial.calls[1][0][0, 0] == pytest.approx(0.30)
    shift = 4 if resume else 0
    assert ex.sigma == shift
    trial.now = 1.25
    assert ex.query_if_due()
    prefix, delay, horizon = trial.calls[2]
    assert prefix[0, 0] == pytest.approx(2 * (11 + 15 - shift) / 100)
    assert (delay, horizon) == (6 + shift, 20 + shift)
    assert trial.records[2][2]["entry"] == pytest.approx(3.75 + shift)
    assert ex.target(trial.now)[0][0] == pytest.approx(2 * (22 + 3.75 + shift))
    ex.reset(False)
    assert ex.peek(trial.now) is None and ex.sigma == 0 and not ex.history


def test_short_tail_falls_back_to_unguided_observation_time():
    trial = Trial()
    trial.H = 20
    ex = trial.worker()
    assert ex.query_if_due()
    trial.now = 0.75
    assert ex.query_if_due()
    assert trial.calls[1] == (None, 0, 20)
    assert trial.records[1][0] == 0.75
    assert ex.target(2.0)[0] is None
    assert ex.err and not ex.active


def test_worker_discards_inflight_result_after_pause():
    trial = Trial()
    entered, release, stop = Event(), Event(), Event()

    def predict(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return trial(*args, **kwargs)

    ex = trial.worker()
    ex.policy, ex.stop = predict, stop.is_set
    ex.start()
    try:
        assert entered.wait(2)
        ex.reset(False)
    finally:
        release.set()
        stop.set()
        ex.join(2)
    assert not ex.is_alive() and not trial.records and ex.current is None and not ex.err


def test_nonfinite_prediction_pauses_instead_of_reusing_old_chunk():
    trial = Trial()
    ex = trial.worker()
    assert ex.query_if_due()
    trial.now = 0.75
    ex.policy = lambda *args, **kwargs: (np.zeros((50, 7)), np.full((50, 7), np.nan))
    assert not ex.query_if_due()
    assert not ex.active and "Nonfinite" in ex.err and ex.target(trial.now)[0] is None


def test_macbot_launcher_is_fake_by_default_and_restores_factory(tmp_path, monkeypatch):
    config = tmp_path / "local.yaml"
    config.write_text("{}")
    metadata = {"type": "pi05", "output_features": {"action": {"shape": [7]}}}
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    args = ["--policy", str(tmp_path), "--config", str(config), "--method", "chunkresume+rtc"]
    with pytest.raises(SystemExit):
        main([*args, "--hardware"])
    original = object()
    runner = SimpleNamespace(AsyncChunk=original)
    trial = Trial()

    def launch(command):
        assert "--fake" in command and "--autostart" not in command and "--speed" not in command
        assert command[command.index("--rtc-schedule") + 1] == "exp"
        assert runner.AsyncChunk.func is make_executor
        ex = runner.AsyncChunk(trial, trial.observe, 15, trial.log, stop=lambda: False)
        assert ex.resume and ex.rate == 15 and not ex.active
        raise RuntimeError("test shutdown")

    cfg = {"robot": {"type": "rebot_b601"}, "record": {"fps": 30}}
    monkeypatch.setitem(sys.modules, "macbot", SimpleNamespace(__version__="0.3.6", cli=SimpleNamespace(main=launch)))
    monkeypatch.setitem(sys.modules, "macbot.config", SimpleNamespace(load=lambda path: cfg))
    monkeypatch.setitem(sys.modules, "macbot.policy", SimpleNamespace(runner=runner))
    with pytest.raises(RuntimeError, match="test shutdown"):
        main(args)
    assert runner.AsyncChunk is original
