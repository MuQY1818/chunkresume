"""Device selection of the benchmarks (CUDA, MUSA, CPU) and the seeded pi0.5 noise."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks import device as devices
from benchmarks.policies import query_noise

torch = pytest.importorskip("torch")


def test_resolve_cpu_and_auto():
    assert devices.resolve("cpu") == "cpu"
    assert devices.resolve("auto") in {"cuda", "musa", "cpu"}


@pytest.mark.parametrize("name", ["tpu", "cuda:-1", "cuda:", "musa:01", "musa:1:2", "musa:xyz", "cpu:0"])
def test_resolve_rejects_invalid_device_before_import(name):
    with pytest.raises(ValueError, match="unsupported device"):
        devices.resolve(name)


def test_visible_devices_and_auto_priority(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_musa", SimpleNamespace())
    musa = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert devices.resolve() == "cuda"
    assert devices.resolve("cuda:1") == "cuda:1"
    assert devices.resolve("musa:0") == "musa:0"
    for index in ("cuda:2", "musa:1"):
        with pytest.raises(ValueError, match="out of range"):
            devices.resolve(index)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert devices.resolve() == "musa"
    musa.is_available = lambda: False
    assert devices.resolve() == "cpu"
    with pytest.raises(RuntimeError, match="no MUSA"):
        devices.resolve("musa")


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available")
def test_resolve_cuda_without_cuda():
    with pytest.raises(RuntimeError):
        devices.resolve("cuda")


def test_resolve_musa_without_torch_musa():
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="torch_musa"):
            devices.resolve("musa")
    else:
        pytest.skip("torch_musa is installed")


def test_query_noise_is_seeded():
    a = query_noise(2200, 3, (1, 50, 32), "cpu")
    b = query_noise(2200, 3, (1, 50, 32), "cpu")
    c = query_noise(2200, 4, (1, 50, 32), "cpu")
    assert a.dtype == torch.float32 and a.shape == (1, 50, 32)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_legacy_musa_can_use_seeded_cpu_generator(monkeypatch):
    generator = torch.Generator()
    monkeypatch.setattr(torch, "Generator", Mock(side_effect=[RuntimeError("Generator not registered"), generator]))
    sample = Mock()
    monkeypatch.setattr(torch, "randn", sample)
    devices.randn((3,), 42, "musa:1")
    assert generator.initial_seed() == 42
    sample.assert_called_once_with((3,), generator=generator, dtype=torch.float32)
    sample.return_value.to.assert_called_once_with("musa:1")


def test_sampling_error_does_not_retry_on_cpu(monkeypatch):
    generator = torch.Generator()
    monkeypatch.setattr(torch, "Generator", Mock(return_value=generator))
    sample = Mock(side_effect=RuntimeError("out of memory"))
    monkeypatch.setattr(torch, "randn", sample)
    with pytest.raises(RuntimeError, match="out of memory"):
        devices.randn((3,), 42, "musa")
    assert sample.call_count == 1
