"""Device selection of the benchmarks (CUDA, MUSA, CPU) and the seeded pi0.5 noise."""

import pytest

torch = pytest.importorskip("torch")
from benchmarks import device as devices  # noqa: E402
from benchmarks.policies import query_noise  # noqa: E402


def test_resolve_cpu_and_auto():
    assert devices.resolve("cpu") == "cpu"
    assert devices.resolve("auto") in {"cuda", "musa", "cpu"}


def test_resolve_rejects_unknown_device():
    with pytest.raises(ValueError):
        devices.resolve("tpu")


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
