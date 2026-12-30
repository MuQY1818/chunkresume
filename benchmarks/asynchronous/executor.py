"""Control-step timing for the asynchronous DuoBench comparison."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from chunkresume import ChunkResume
from chunkresume.alignment import align_chunks, align_tracking
from chunkresume.executor import Decision

from .rtc import RTCQuery


class AsyncExecutor(ChunkResume):
    """Emulate fixed inference latency without requiring concurrent simulator calls.

    A query uses the observation at submission. Its result stays pending for
    exactly ``delay`` control steps, during which the old chunk keeps executing.
    Decisions are indexed by arrival time; ``query_times`` records submission.
    """

    def __init__(self, method: str, query_every: int, delay: int, *, max_shift: int = 15, **kwargs) -> None:
        if method not in ("fixed", "chunkresume", "rtc", "chunkresume+rtc"):
            raise ValueError(f"unknown asynchronous method {method!r}")
        if not 0 < delay < query_every:
            raise ValueError("delay must be positive and smaller than the query interval")
        self.method = method
        self.delay = delay
        search = max_shift + delay if method == "chunkresume" else max_shift
        super().__init__(query_every, max_shift=search, **kwargs)

    def reset(self) -> None:
        super().reset()
        self.query_times: list[int] = []
        self.pending: tuple[np.ndarray, int | None] | None = None

    @property
    def n_queries(self) -> int:
        return len(self.query_times)

    def _estimate_rtc_shift(self, first_clean: np.ndarray) -> int:
        plan = align_chunks(
            self.normalizer(first_clean),
            self.normalizer(self.chunk),
            self.pointer,
            max_shift=self.max_shift,
            window=self.window,
        )
        shift = min(max(0, plan.delta or 0), self.pointer)
        track = align_tracking(
            self._history(self._commands), self._history(self._measured), max_lag=self.max_shift, window=self.window
        )
        if self.epsilon is not None and track.r_track > self.epsilon:
            shift = min(shift, track.lag + 1)
        return shift

    def _submit(self, query: Callable[[RTCQuery | None], np.ndarray]) -> tuple[np.ndarray, int | None]:
        # Arrival-time alignment already includes the delay in its search.
        budget = self.max_shift if self.method == "chunkresume" else self.delay
        if self.method == "chunkresume+rtc":
            budget += self.max_shift
        guidance = None
        if self.chunk is not None and self.method in ("rtc", "chunkresume+rtc"):
            estimate = self._estimate_rtc_shift if self.method == "chunkresume+rtc" else None
            guidance = RTCQuery(self.chunk, self.pointer, self.query_every, self.delay, estimate)
        new = np.array(query(guidance), copy=True)
        minimum = self.query_every + budget
        if new.ndim != 2 or not new.shape[1] or len(new) < minimum:
            raise ValueError(f"policy must return [length, dim] with length >= {minimum}; got {new.shape}")
        if self.chunk is not None and new.shape != self.chunk.shape:
            raise ValueError(f"policy chunk shape changed from {self.chunk.shape} to {new.shape}")
        index = guidance.resume_index if guidance is not None else None
        self.query_times.append(self.t)
        return new, index

    def step(self, query: Callable[[RTCQuery | None], np.ndarray], measured: np.ndarray | None = None) -> np.ndarray:
        if self.chunk is None:
            self.chunk, _ = self._submit(query)
            self.decisions.append(Decision(self.t, True, "first", 0))
            self._next_query = self.query_every
        elif self.pending is not None and self.t == self.query_times[-1] + self.delay:
            new, index = self.pending
            if self.method == "chunkresume":
                decision = self._decide(new)
            else:
                decision = Decision(self.t, True, self.method, self.delay if index is None else index)
            self.decisions.append(decision)
            if decision.switched:
                self.chunk = new
                self.pointer = int(decision.resume_index)
            self.pending = None
        elif self.t == self._next_query:
            if len(self.chunk) - self.pointer < self.delay:
                raise RuntimeError("current chunk cannot cover the inference delay")
            self.pending = self._submit(query)
            self._next_query += self.query_every

        action = self.chunk[self.pointer].copy()
        if self.method in ("chunkresume", "chunkresume+rtc"):
            self._observe(action, measured)
        self.pointer += 1
        self.t += 1
        return action
