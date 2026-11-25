"""AAC (Liang et al., 2026): execute until the action entropy over sampled chunks starts to rise.

pi0.5 samples ``n`` chunks from different noise. ACT is deterministic at inference, so its
adaptation samples ``n`` CVAE latents ``z`` instead (``act_latent.py``). Either way the executed
chunk is the policy's ordinary chunk; the samples only set the horizon.
"""

from __future__ import annotations

import numpy as np

from .base import AdaptiveHorizon


def gaussian_entropy(joints: np.ndarray) -> np.ndarray:
    """Per-step differential entropy of a Gaussian fitted to ``[n, L, d]`` samples (1e-6 ridge)."""
    n, _, dim = joints.shape
    centred = joints - joints.mean(axis=0)
    cov = np.einsum("nld,nle->lde", centred, centred) / float(n) + np.eye(dim) * 1e-6
    return 0.5 * (dim * np.log(2.0 * np.pi * np.e) + np.linalg.slogdet(cov)[1])


def bernoulli_entropy(gripper: np.ndarray) -> np.ndarray:
    p = np.clip((np.asarray(gripper, dtype=np.float64) > 0.5).mean(axis=0), 1e-12, 1.0 - 1e-12)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def magnitude_floor(chunk: np.ndarray, alpha: float) -> int:
    """Shortest prefix whose net joint displacement plus a gripper change exceeds ``alpha``."""
    joints, closed = chunk[:, :-1], chunk[:, -1] > 0.5
    changes = np.zeros(len(chunk))
    if len(chunk) > 1:
        changes[1:] = np.cumsum(closed[1:] != closed[:-1]) > 0
    hit = np.flatnonzero(np.linalg.norm(joints - joints[0], axis=1) + changes > alpha)
    return int(hit[0] + 1) if hit.size else len(chunk)


def aac_horizon(samples: np.ndarray, chunk: np.ndarray, alpha: float) -> int:
    """``max(argmax_h (Ebar_{h+1} - Ebar_h), magnitude floor)`` for one arm."""
    entropy = gaussian_entropy(samples[:, :, :-1]) + bernoulli_entropy(samples[:, :, -1])
    length = len(entropy)
    if length <= 1:
        return 1
    increments = np.diff(np.cumsum(entropy) / np.arange(1, length + 1, dtype=np.float64))
    h_entropy = int(np.argmax(increments)) + 1 if float(np.max(increments)) > 0.0 else length
    return int(np.clip(max(h_entropy, magnitude_floor(chunk, alpha)), 1, length))


class AAC(AdaptiveHorizon):
    def __init__(self, arms, policy, n: int, alpha: float, z_scale: float = 1.0):
        self.policy, self.n, self.alpha, self.z_scale = policy, int(n), float(alpha), float(z_scale)
        self._samples = None
        super().__init__(arms)

    def sample(self, policy):
        """pi0.5: ``n`` chunks from one noise draw; the first is executed."""
        from ..pi05_sampler import sample

        samples = sample(policy, policy.noise(self.n))
        self._samples = samples.detach().float().cpu().numpy()
        return samples[:1]

    def horizons(self, chunk):
        if self.policy.kind == "act":
            samples = self.policy.latent_samples(self.n, self.z_scale)
        else:
            samples = self._samples
        samples, chunk = np.asarray(samples, dtype=np.float64), np.asarray(chunk, dtype=np.float64)
        return {name: aac_horizon(samples[:, :, cols], chunk[:, cols], self.alpha) for name, cols in self.arms.items()}
