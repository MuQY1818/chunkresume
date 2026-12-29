"""Chunk executors.

An executor sits between a chunking policy and the robot. Call :meth:`step` once
per control step. It asks the policy for a new chunk when one is due, decides
whether and where to enter it, and returns the action to send::

    executor.reset()
    obs = env.reset()
    while not done:
        action = executor.step(lambda: policy(obs), measured=joint_positions(obs))
        obs = env.step(action)

:class:`FixedHorizon` is the standard executor. It queries every ``query_every``
steps and always restarts the new chunk at its first action.
:class:`ChunkResume` queries on the same schedule but resumes the new chunk at
the estimated regression and keeps the current chunk when the new one only
repeats it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .alignment import align_chunks, align_tracking
from .normalize import Identity, Normalizer

Query = Callable[[], np.ndarray]


@dataclass(frozen=True)
class Decision:
    """What the executor did at one query."""

    t: int
    """Control step of the query."""
    switched: bool
    """Whether the new chunk replaced the current one."""
    reason: str
    """``first`` or ``restart`` for :class:`FixedHorizon`; ``first``, ``forced``, ``track``, ``plan``
    or ``keep`` for :class:`ChunkResume`."""
    resume_index: int | None
    """Index of the first executed action of the new chunk (``None`` if kept)."""
    delta: int | None = None
    """Estimated chunk lag: steps by which the new chunk starts behind the current command."""
    r_plan: float = float("nan")
    lag: int | None = None
    """Estimated tracking lag: steps by which the arm trails its commands."""
    r_track: float = float("nan")


class ChunkExecutor:
    """Fixed-interval chunk executor. Subclasses decide how to enter a new chunk."""

    def __init__(self, query_every: int) -> None:
        if query_every < 1:
            raise ValueError(f"query_every must be >= 1, got {query_every}")
        self.query_every = int(query_every)
        self.reset()

    def reset(self) -> None:
        """Start a new episode."""
        self.t = 0
        self.chunk: np.ndarray | None = None
        self.pointer = 0
        self._next_query = 0
        self.decisions: list[Decision] = []

    def step(self, query: Query, measured: np.ndarray | None = None) -> np.ndarray:
        """Return the action for this step, calling ``query()`` if a new chunk is due.

        ``query`` returns a chunk of shape ``[length, action_dim]``. ``measured``
        is the robot state reported at this step; executors that do not track
        the arm ignore it.
        """
        if self.chunk is None or self.pointer >= self._next_query:
            new = np.asarray(query())
            if new.ndim != 2 or len(new) == 0:
                raise ValueError(f"query() must return a [length, dim] chunk, got shape {new.shape}")
            decision = self._decide(new)
            self.decisions.append(decision)
            if decision.switched:
                self.chunk = new.copy()  # The policy may reuse its output buffer on the next query.
                self.pointer = min(int(decision.resume_index), len(new) - 1)
                self._next_query = min(self.pointer + self._interval(new), len(new))
            else:
                self._next_query = self.pointer + self.query_every
        action = np.array(self.chunk[self.pointer])
        self._observe(action, measured)
        self.pointer += 1
        self.t += 1
        return action

    @property
    def n_queries(self) -> int:
        return len(self.decisions)

    @property
    def n_switches(self) -> int:
        return sum(d.switched for d in self.decisions)

    def summary(self) -> str:
        """One line on the queries so far: switches, their reasons, and the regression and lag found.

        Run one episode and print it to see whether your robot regresses at all::

            print(executor.summary())
        """
        reasons: dict[str, int] = {}
        for d in self.decisions:
            reasons[d.reason] = reasons.get(d.reason, 0) + 1
        parts = [f"{self.t} steps", f"{self.n_queries} queries", f"{self.n_switches} switches"]
        parts.append(", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
        deltas = [d.delta for d in self.decisions if d.delta is not None]
        lags = [d.lag for d in self.decisions if d.lag is not None]
        if deltas:
            parts.append(
                f"regression median {np.median(deltas):.1f} steps ({np.mean(np.asarray(deltas) > 0):.0%} of queries > 0)"
            )
        if lags:
            parts.append(f"tracking lag median {np.median(lags):.1f} steps")
        return " | ".join(parts)

    def _decide(self, new: np.ndarray) -> Decision:
        return Decision(self.t, True, "first" if self.chunk is None else "restart", 0)

    def _interval(self, new: np.ndarray) -> int:
        """Steps to execute from a newly entered chunk before the next query."""
        return self.query_every

    def _observe(self, action: np.ndarray, measured: np.ndarray | None) -> None:
        pass


class FixedHorizon(ChunkExecutor):
    """Query every ``query_every`` steps and restart each new chunk at its first action."""


class ChunkResume(ChunkExecutor):
    """Resume each new chunk where the current command is, and switch only when needed.

    At every query after the first, ChunkResume aligns the new chunk with the
    current chunk (chunk lag ``delta``, residual ``r_plan``) and the recent
    commands with the measured positions (tracking lag ``lag``, residual ``r_track``).
    The resume index is then

    ============================  =================================  ==========
    condition (first match)       resume index                       ``reason``
    ============================  =================================  ==========
    fewer than ``query_every``    ``clip(delta, 0, max_shift)``      ``forced``
    actions of the chunk left
    ``r_track > epsilon``         ``clip(delta, 0, lag + 1)``        ``track``
    ``r_plan > c * motion_unit``  ``clip(delta, 0, max_shift)``      ``plan``
    otherwise                     keep the current chunk             ``keep``
    ============================  =================================  ==========

    Args:
        query_every: execution horizon ``s``, the control steps between queries.
        motion_unit: ``u``, the median distance between consecutive actions in the
            normalized action space (see :func:`chunkresume.motion_unit`). ``None``
            estimates it online from the chunks received so far; pass the calibrated
            value to reproduce the paper. The online estimate persists across ``reset()``.
        normalizer: maps actions to the policy's normalized space.
        tracked: indices of the action dimensions that are joint positions with a
            measured counterpart (grippers are usually excluded). Defaults to all.
            ``measured`` may use the full action layout or contain only these dimensions.
        c: plan threshold in units of ``motion_unit``. ``c = 0`` switches at every query.
        epsilon: tracking threshold in the units of the tracked dimensions. The default
            0.07 is in radians; for joints in degrees use about 4.0. ``None`` disables
            the tracking test.
        max_shift: ``J``, the largest regression and lag that are searched.
        window: ``w``, the number of actions or steps compared by each alignment.
        fixed_index: ablation only. Resume every switched chunk at this index instead of
            the aligned one (both residual tests still decide when to switch).
    """

    def __init__(
        self,
        query_every: int,
        motion_unit: float | None = None,
        *,
        normalizer: Normalizer | None = None,
        tracked: Sequence[int] | slice | None = None,
        c: float = 6.0,
        epsilon: float | None = 0.07,
        max_shift: int = 15,
        window: int = 10,
        fixed_index: int | None = None,
    ) -> None:
        if motion_unit is not None and not motion_unit > 0:
            raise ValueError(f"motion_unit must be > 0 or None, got {motion_unit}")
        if c < 0:
            raise ValueError(f"c must be >= 0, got {c}")
        if fixed_index is not None and fixed_index < 0:
            raise ValueError(f"fixed_index must be >= 0, got {fixed_index}")
        self._fixed_unit = None if motion_unit is None else float(motion_unit)
        self._steps: list[np.ndarray] = []  # consecutive-action distances of received chunks (online u)
        self.normalizer = normalizer if normalizer is not None else Identity()
        self.tracked = tracked if tracked is None or isinstance(tracked, slice) else np.asarray(tracked, dtype=int)
        self.c = float(c)
        self.epsilon = None if epsilon is None else float(epsilon)
        self.max_shift = int(max_shift)
        self.window = int(window)
        self.fixed_index = None if fixed_index is None else int(fixed_index)
        super().__init__(query_every)

    @property
    def motion_unit(self) -> float:
        """``u``: the calibrated value, or the online estimate when none was given."""
        if self._fixed_unit is not None:
            return self._fixed_unit
        if not self._steps:
            return float("nan")
        unit = float(np.median(np.concatenate(self._steps)))
        return unit if unit > 0 else float("nan")

    def reset(self) -> None:
        super().reset()
        self._commands: list[np.ndarray] = []
        self._measured: list[np.ndarray] = []

    def _observe(self, action: np.ndarray, measured: np.ndarray | None) -> None:
        if measured is None:
            return
        measured = np.asarray(measured, dtype=np.float64)
        if measured.shape != np.shape(action):
            n_tracked = np.size(action) if self.tracked is None else np.empty(np.size(action))[self.tracked].size
            if self.tracked is None or measured.size != n_tracked:
                raise ValueError(
                    f"measured has {measured.size} values; expected {np.size(action)} (the action layout) "
                    f"or {n_tracked} (only the tracked dimensions)"
                )
            full = np.full(np.shape(action), np.nan)
            full[self.tracked] = measured.reshape(-1)
            measured = full
        keep = self.window + self.max_shift
        self._commands.append(np.asarray(action, dtype=np.float64).copy())
        self._measured.append(measured.copy())
        if len(self._commands) > keep:
            del self._commands[0], self._measured[0]

    def _history(self, rows: list[np.ndarray]) -> np.ndarray:
        if not rows:
            return np.empty((0, 0))
        stacked = np.asarray(rows, dtype=np.float64)
        return stacked if self.tracked is None else stacked[:, self.tracked]

    def _decide(self, new: np.ndarray) -> Decision:
        if self._fixed_unit is None and len(new) > 1 and len(self._steps) < 200:
            self._steps.append(np.linalg.norm(np.diff(self.normalizer(new), axis=0), axis=1))
        track = align_tracking(
            self._history(self._commands), self._history(self._measured), max_lag=self.max_shift, window=self.window
        )
        if self.chunk is None:
            return Decision(self.t, True, "first", 0, lag=track.lag, r_track=track.r_track)

        plan = align_chunks(
            self.normalizer(new),
            self.normalizer(self.chunk),
            self.pointer,
            max_shift=self.max_shift,
            window=self.window,
        )
        full = 0 if plan.delta is None else int(np.clip(plan.delta, 0, self.max_shift))
        stuck = self.epsilon is not None and track.r_track > self.epsilon
        unit = self.motion_unit
        changed = self.c == 0 or not np.isfinite(unit) or plan.r_plan > self.c * unit

        capped = min(full, track.lag + 1)
        if self.fixed_index is not None:
            full = capped = self.fixed_index
        if len(self.chunk) - self.pointer < self.query_every:
            reason, index = "forced", full
        elif stuck:
            reason, index = "track", capped
        elif changed:
            reason, index = "plan", full
        else:
            reason, index = "keep", None
        return Decision(
            self.t,
            index is not None,
            reason,
            index,
            delta=plan.delta,
            r_plan=plan.r_plan,
            lag=track.lag,
            r_track=track.r_track,
        )
