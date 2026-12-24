"""Torch device selection for the benchmarks: NVIDIA CUDA, Moore Threads MUSA or CPU.

MUSA is provided by `torch_musa <https://github.com/MooreThreads/torch_musa>`_,
which registers ``torch.musa`` and the ``"musa"`` device when it is imported.
``resolve`` imports it whenever a MUSA device is requested or detected.
"""

from __future__ import annotations

FAMILIES = ("cuda", "musa", "cpu")


def _musa_available(required: bool) -> bool:
    import torch

    try:
        import torch_musa  # noqa: F401  (registers torch.musa)
    except ImportError:
        if required:
            raise ImportError(
                "device 'musa' needs torch_musa, see https://github.com/MooreThreads/torch_musa"
            ) from None
        return False
    return bool(torch.musa.is_available())


def resolve(device: str = "auto") -> str:
    """Return a usable device string. ``auto`` picks CUDA, then MUSA, then CPU."""
    import torch

    device = str(device)
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if _musa_available(required=False):
            return "musa"
        return "cpu"
    family = device.split(":")[0]
    if family not in FAMILIES:
        raise ValueError(f"unsupported device {device!r}; use auto, cuda[:i], musa[:i] or cpu")
    if family == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {device!r} requested but CUDA is not available")
    if family == "musa" and not _musa_available(required=True):
        raise RuntimeError(f"device {device!r} requested but no MUSA device is available")
    return device


def randn(shape: tuple[int, ...], seed: int, device):
    """Standard normal float32 noise from a generator seeded with ``seed``.

    The noise is drawn on ``device`` when the backend has its own generator (CUDA,
    as in the paper) and otherwise on the CPU and then moved to ``device``.
    """
    import torch

    try:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    except (RuntimeError, TypeError):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
