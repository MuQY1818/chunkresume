"""RTC's soft prefix and first-step retargeting for the DuoBench sampler."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


class RTCQuery:
    """One RTC prefix in raw action space, optionally retargeted from x - v at t=1."""

    def __init__(
        self,
        current: np.ndarray,
        pointer: int,
        interval: int,
        delay: int,
        estimate_shift: Callable[[np.ndarray], int] | None,
    ) -> None:
        self.current = current
        self.pointer = pointer
        self.interval = interval
        self.delay = delay
        self.estimate_shift = estimate_shift
        self.shift: int | None = None

    @property
    def resume_index(self) -> int:
        if self.shift is None:
            raise RuntimeError("RTC sampler did not apply the query's guidance")
        return self.delay + self.shift

    def constraint(self, first_clean: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        if self.estimate_shift is None:
            self.shift = 0
        elif first_clean is None:
            raise ValueError("adaptive RTC needs the unguided first clean estimate")
        else:
            self.shift = self.estimate_shift(first_clean)
        length = len(self.current)
        suffix = self.current[self.pointer - self.shift :]
        target = np.zeros_like(self.current)
        target[: len(suffix)] = suffix

        full = self.resume_index
        overlap = min(len(suffix), length - self.interval + self.shift)
        weights = np.zeros(length, dtype=np.float32)
        weights[:full] = 1.0
        if overlap > full:
            decay = np.arange(overlap - full, 0, -1) / (overlap - full + 1)
            weights[full:overlap] = decay * np.expm1(decay) / np.expm1(1.0)
        return target, weights


class RTCVelocity:
    """Apply the detached RTC correction before each shared sampler Euler update."""

    def __init__(self, build_constraint: Callable) -> None:
        self.build_constraint = build_constraint
        self.constraint = None

    def record(self, x, velocity, time: float) -> None:
        clean = x - time * velocity
        if self.constraint is None:
            self.constraint = self.build_constraint(clean)
        target, weights = self.constraint
        # In the detached formulation the Jacobian of the clean estimate with
        # respect to x is the identity. The coefficient is capped at 10.
        weight = 10.0 if time == 1.0 else min(10.0, (time**2 + (1.0 - time) ** 2) / (time * (1.0 - time)))
        velocity.sub_(weight * (target - clean) * weights)


def sample(policy, guidance: RTCQuery):
    """Reuse the public benchmark's eager pi0.5 loop with a velocity hook."""
    from lerobot.configs import FeatureType
    from lerobot.utils.constants import ACTION

    from ..pi05_sampler import _denoise, _unnormalize

    torch = policy.torch
    noise = policy.noise()
    dim = int(policy.config.output_features[ACTION].shape[0])
    if guidance.current.shape != (noise.shape[1], dim):
        raise ValueError("RTC requires the current chunk to match the pi0.5 output shape")
    processor = next(
        (step for step in policy.preprocess.steps if ACTION in (getattr(step, "_tensor_stats", None) or {})),
        None,
    )
    if processor is None:
        raise ValueError("RTC needs the checkpoint's action normalizer")

    def constraint(clean):
        raw = None
        if guidance.estimate_shift is not None:
            raw = policy.to_numpy(_unnormalize(policy.postprocess, clean[:, :, :dim]))
        target, row_weights = guidance.constraint(raw)
        target = torch.as_tensor(target, device=noise.device, dtype=noise.dtype)
        normalized = processor._apply_transform(target, ACTION, FeatureType.ACTION, inverse=False)
        padded_target = torch.zeros_like(noise)
        padded_target[:, :, :dim] = normalized
        weights = torch.zeros_like(noise)
        weights[:, :, :dim] = torch.as_tensor(row_weights[:, None], device=noise.device, dtype=noise.dtype)
        return padded_target, weights

    # The shared loop passes its live velocity tensor to the hook before x += dt * v.
    actions = _denoise(policy.policy, policy.last_batch, noise, RTCVelocity(constraint))
    return _unnormalize(policy.postprocess, actions[:, :, :dim])
