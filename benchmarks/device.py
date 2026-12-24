"""Torch device selection for the benchmarks: NVIDIA CUDA, Moore Threads MUSA or CPU.

MUSA is provided by `torch_musa <https://github.com/MooreThreads/torch_musa>`_,
which registers ``torch.musa`` and the ``"musa"`` device when it is imported.
``resolve`` imports it whenever a MUSA device is requested or detected.
"""

from __future__ import annotations

import re


def _musa_available(required: bool) -> bool:
    import torch

    try:
        import torch_musa  # noqa: F401  (registers torch.musa)
    except (ImportError, OSError) as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name == "torch_musa":
            if not required:
                return False
            raise ImportError(
                "device 'musa' needs torch_musa, see https://github.com/MooreThreads/torch_musa"
            ) from None
        raise ImportError(f"cannot load torch_musa; check the PyTorch and MUSA SDK versions: {exc}") from exc
    return bool(torch.musa.is_available())


def resolve(device: str = "auto") -> str:
    """Return a usable device string. ``auto`` picks CUDA, then MUSA, then CPU."""
    device = str(device)
    if device == "cpu":
        return device
    if device != "auto" and not re.fullmatch(r"(cuda|musa)(?::(?:0|[1-9][0-9]*))?", device):
        raise ValueError(f"unsupported device {device!r}; use auto, cuda[:i], musa[:i] or cpu")

    import torch

    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if _musa_available(required=False):
            return "musa"
        return "cpu"
    family, _, index = device.partition(":")
    if family == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {device!r} requested but CUDA is not available")
    if family == "musa" and not _musa_available(required=True):
        raise RuntimeError(f"device {device!r} requested but no MUSA device is available")
    if index:
        count = getattr(torch, family).device_count()
        if int(index) >= count:
            raise ValueError(f"device {device!r} out of range: {count} visible {family.upper()} device(s)")
    return device


def randn(shape: tuple[int, ...], seed: int, device):
    """Standard normal float32 noise from a generator seeded with ``seed``.

    The noise is drawn on ``device`` when the backend has its own generator (CUDA,
    as in the paper) and otherwise on the CPU and then moved to ``device``.
    """
    import torch

    try:
        generator = torch.Generator(device=device)
    except (RuntimeError, TypeError) as exc:
        # Older MUSA builds do not register a generator. Never hide a CUDA,
        # allocation or sampling error by silently changing the random stream.
        message = str(exc).lower()
        if str(device).partition(":")[0] != "musa" or not (
            isinstance(exc, NotImplementedError)
            or ("generator" in message and any(s in message for s in ("register", "support", "implement")))
        ):
            raise
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
    generator.manual_seed(seed)
    return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
