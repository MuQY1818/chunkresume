"""ChunkTrust (Huang et al., 2026): choose the horizon whose stitched trajectory is most continuous.

``ChunkTrustAHS`` is the full method on pi0.5. Two pieces of evidence score each candidate
horizon ``k``: the high-frequency energy of the first ``k`` rows of the denoising velocity
(intra-chunk) and the speed variation where the executed history meets the first ``k``
actions (inter-chunk). A Beta posterior per candidate, updated after every query, turns the
evidence into a horizon by Thompson sampling.

On ACT there are no denoising steps, so ``ChunkTrustInter`` uses the inter-chunk evidence only.
"""

from __future__ import annotations

import numpy as np

from .base import AdaptiveHorizon


class ChunkTrustInter(AdaptiveHorizon):
    def __init__(self, arms, k_list=(10, 20, 30, 50, 100), wh: int = 60, beta: float = 4.0, tsel: float = 0.8):
        self.k_list = tuple(sorted({int(k) for k in k_list}))
        self.wh, self.beta, self.tsel = int(wh), float(beta), float(tsel)
        super().__init__(arms)

    def reset(self) -> None:
        super().reset()
        self._history = {name: [] for name in self.arms}
        self._previous = {name: None for name in self.arms}  # (joints, own horizon) of the last chunk

    def horizons(self, chunk):
        out = {}
        for name, cols in self.arms.items():
            if self._previous[name] is not None:
                joints, h = self._previous[name]
                self._history[name] = (self._history[name] + joints[:h].tolist())[-self.wh :]
            joints = np.asarray(chunk[:, cols], dtype=np.float64)[:, :-1]
            out[name] = self._score(joints, self._history[name])
            self._previous[name] = (joints, out[name])
        return out

    def _score(self, joints: np.ndarray, history: list) -> int:
        length = len(joints)
        if not history:
            return length
        candidates = [k for k in self.k_list if k <= length] or [length]
        scores = []
        for k in candidates:
            past = (
                np.asarray(history[-(self.wh - k) :], dtype=np.float64)
                if self.wh > k
                else np.empty((0, joints.shape[1]))
            )
            stitched = np.vstack([past, joints[:k]]) if len(past) else joints[:k]
            speed = np.linalg.norm(np.diff(stitched, axis=0), axis=1)
            scores.append(speed.std() / (speed.mean() + 1e-8))
        scores = np.asarray(scores)
        quality = np.exp(-self.beta * (scores - scores.min()) / (scores.max() - scores.min() + 1e-8))
        weights = np.exp(quality / self.tsel)
        weights /= weights.sum()
        return int(np.clip(round(float(np.asarray(candidates, dtype=np.float64) @ weights)), 1, length))


# ----------------------------------------------------------------------------- pi0.5


def _minmax(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if not np.isfinite(low) or not np.isfinite(high) or high - low <= 1e-12:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def intra_scores(velocity: np.ndarray, k_list, horizon: int, c_cut: float = 0.25, w_tau: int = 3) -> np.ndarray:
    """RMS drift of the high-band energy ratio of the first ``k`` velocity rows over the denoising steps."""
    steps, length, dims = velocity.shape
    padded = np.zeros((steps, horizon, dims))
    padded[:, :length] = velocity
    freqs = np.fft.rfftfreq(horizon)
    high = freqs > c_cut * float(freqs.max())
    window = max(1, min(int(w_tau), steps))
    scores = np.empty(len(k_list))
    for i, k in enumerate(k_list):
        prefix = np.zeros_like(padded)
        prefix[:, :k] = padded[:, :k]
        power = np.abs(np.fft.rfft(prefix, axis=1)) ** 2
        total, upper = power.sum(axis=(1, 2)), power[:, high, :].sum(axis=(1, 2))
        ratio = np.divide(upper, total, out=np.zeros_like(upper), where=total > 1e-15)
        scores[i] = float(np.sqrt(np.mean((ratio - ratio[:window].mean()) ** 2)))
    return scores


def inter_scores(chunk: np.ndarray, history: np.ndarray, k_list, wh: int) -> np.ndarray:
    """Coefficient of variation of the speed along ``history[-(wh - k):] + chunk[:k]``."""
    scores = np.empty(len(k_list))
    for i, k in enumerate(k_list):
        suffix = max(0, wh - k)
        past = history[-suffix:] if suffix > 0 and len(history) else chunk[:0]
        stitched = np.concatenate((past, chunk[:k]), axis=0)
        if len(stitched) < 2:
            scores[i] = 0.0
            continue
        speed = np.linalg.norm(np.diff(stitched, axis=0), axis=1)
        mean = float(speed.mean())
        scores[i] = 0.0 if not np.isfinite(mean) or mean <= 1e-12 else float(speed.std() / mean)
    return scores


class ChunkTrustAHS(AdaptiveHorizon):
    """Defaults are those of the paper; the window ``wh`` is 30 in our runs (50-step chunks)."""

    def __init__(
        self,
        arms,
        policy,
        k_list=(10, 20, 30, 40, 50),
        wh: int = 30,
        alpha: float = 4.0,
        beta: float = 4.0,
        lam: float = 0.5,
        tsel: float = 0.8,
        a0: float = 1.0,
        b0: float = 1.0,
        rho: float = 0.99,
        eta: float = 1.0,
        sigma_k: float = 10.0,
        eps_explore: float = 0.05,
        w_tau: int = 3,
        c_cut: float = 0.25,
        n_max: int = 50,
    ):
        self.policy = policy
        self.k_list = tuple(sorted({int(k) for k in k_list}))
        self.wh, self.alpha, self.beta, self.lam, self.tsel = (
            int(wh),
            float(alpha),
            float(beta),
            float(lam),
            float(tsel),
        )
        self.a0, self.b0, self.rho, self.eta, self.sigma_k = (
            float(a0),
            float(b0),
            float(rho),
            float(eta),
            float(sigma_k),
        )
        self.eps_explore, self.w_tau, self.c_cut, self.n_max = float(eps_explore), int(w_tau), float(c_cut), int(n_max)
        super().__init__(arms)

    def reset(self) -> None:
        super().reset()
        self._a = np.full(len(self.k_list), self.a0)
        self._b = np.full(len(self.k_list), self.b0)
        self._history = np.zeros((0, 0))
        self._previous = None  # (chunk, k, q_mix, mu, explored) of the last query
        self._rng = np.random.default_rng(self.policy.seed)

    def sample(self, policy):
        import torch

        from ..pi05_sampler import Recorder, sample

        recorder = Recorder()
        chunk = sample(policy, policy.noise(1), recorder=recorder)
        velocity = torch.stack(recorder.vs, dim=0).detach().float().cpu().numpy()  # [T, 1, L, max_action_dim]
        self._velocity = velocity[:, 0, :, : chunk.shape[-1]]
        return chunk

    def _update_posterior(self) -> None:
        _, k, q_mix, mu, explored = self._previous
        y = float(q_mix[int(np.searchsorted(self.k_list, k))]) if explored else float(np.sum(mu * q_mix))
        y = float(np.clip(y, 0.0, 1.0))
        centres = np.asarray(self.k_list, dtype=np.float64)
        kernel = np.exp(-((centres - float(k)) ** 2) / (2.0 * self.sigma_k**2))
        kernel = kernel / kernel.sum() if kernel.sum() > 0.0 else np.full_like(kernel, 1.0 / len(kernel))
        self._a = self.rho * self._a + self.eta * kernel * y
        self._b = self.rho * self._b + self.eta * kernel * (1.0 - y)

    def _select(self, q_mix: np.ndarray) -> tuple[int, np.ndarray, bool]:
        draws = np.asarray([self._rng.beta(self._a[i], self._b[i]) for i in range(len(self.k_list))])
        scores = draws * q_mix
        valid = np.isfinite(scores) & (scores > 0.0)
        if valid.any():
            weights = np.zeros_like(scores)
            weights[valid] = scores[valid] ** (1.0 / self.tsel)
            mu = weights / weights.sum() if weights.sum() > 0.0 else np.full_like(weights, 1.0 / len(weights))
        else:
            mu = np.full_like(scores, 1.0 / len(scores))
        explored = bool(self._rng.random() < self.eps_explore)
        if explored:
            return int(self.k_list[int(self._rng.integers(len(self.k_list)))]), mu, explored
        expected = float(np.dot(np.asarray(self.k_list, dtype=np.float64), mu))
        return int(np.clip(int(np.floor(expected + 0.5)), 1, self.n_max)), mu, explored

    def horizons(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float64)
        if self._previous is not None:
            executed = np.asarray(self._previous[0][: self._previous[1]], dtype=np.float64)
            self._history = executed.copy() if len(self._history) == 0 else np.concatenate((self._history, executed))
            self._update_posterior()
        velocity = np.asarray(self._velocity, dtype=np.float64)
        q_intra = np.exp(-self.alpha * _minmax(intra_scores(velocity, self.k_list, len(chunk), self.c_cut, self.w_tau)))
        q_inter = np.exp(-self.beta * _minmax(inter_scores(chunk, self._history, self.k_list, self.wh)))
        lam = 0.0 if len(self._history) == 0 else self.lam
        q_mix = (1.0 - lam) * q_intra + lam * q_inter
        k, mu, explored = self._select(q_mix)
        k = int(np.clip(k, 1, min(self.n_max, len(chunk))))
        self._previous = (chunk, k, q_mix, mu, explored)
        return {name: k for name in self.arms}
