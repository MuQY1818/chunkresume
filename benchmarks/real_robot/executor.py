"""Asynchronous π0.5 execution for the real-robot comparison.

Adapted from macbot's AsyncChunk (Apache-2.0). The worker publishes policy
targets. Camera capture, gripper conversion, motor limits and the watchdog
remain in macbot. Times use the same wall clock as its target() calls.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .rtc_alignment import guidance_indices, measure_regression, update_history


@dataclass(frozen=True)
class Chunk:
    actions: np.ndarray  # six joints in degrees and a gripper output
    raw: np.ndarray  # normalized RTC targets, before postprocessing
    origin: float  # time corresponding to row zero, not necessarily the arrival time
    index: int

    def sample(self, position: float) -> np.ndarray:
        pos = min(max(position, 0.0), len(self.actions) - 1)
        i = min(int(pos), len(self.actions) - 2)
        w = pos - i
        return self.actions[i] * (1 - w) + self.actions[i + 1] * w


class AsyncRTC(threading.Thread):
    """Single inference worker with a nonblocking interpolated target for macbot."""

    def __init__(
        self,
        policy,
        observe,
        rate,
        log,
        *,
        resume,
        latency_hint,
        stop,
        guide=True,
        horizon=20,
        every=15,
        clock=time.time,
    ):
        super().__init__(daemon=True)
        if not guide or not 0 < rate <= 30 or every != 15 or horizon != 20:
            raise ValueError("Expected RTC at up to 30 Hz with query interval 15 and horizon 20")
        if not math.isfinite(latency_hint) or latency_hint <= 0:
            raise ValueError("Supply the measured guided warm-up time in seconds")
        self.policy, self.observe, self.log = policy, observe, log
        self.rate, self.every, self.horizon = rate, every, horizon
        self.resume, self.latency_hint = resume, latency_hint
        self.stop, self.clock = stop, clock
        self.lock = threading.Lock()
        self.generation = self.count = 0
        self.latencies = deque(maxlen=5)
        self.err = None
        self.reset(False)

    def describe(self):
        return "ChunkResume + RTC" if self.resume else "RTC"

    def reset(self, active):
        with self.lock:
            self.generation += 1
            self.active = active
            self.current = None
            self.history = ()
            self.sigma = 0
            self.next_query = 0.0

    def target(self, now):
        with self.lock:
            chunk = self.current
            if chunk is None:
                return None, self.count - 1
            position = (now - chunk.origin) * self.rate
            if not 0 <= position < len(chunk.actions):
                self._fail("RTC target outside the current chunk")
                return None, self.count - 1
            return chunk.sample(position), chunk.index

    def peek(self, now):
        """Gripper lookahead is a preview and may extend past the final row."""
        with self.lock:
            chunk = self.current
        return None if chunk is None else chunk.sample((now - chunk.origin) * self.rate)

    def _fail(self, message):
        # Called with the lock held. macbot pauses the trial when it reads err.
        self.generation += 1
        self.active, self.current, self.err = False, None, message

    def run(self):
        while not self.stop():
            if not self.query_if_due():
                time.sleep(0.005)

    def query_if_due(self):
        """Run at most one query on the inference thread. Never hold the lock during inference."""
        with self.lock:
            requested = self.clock()
            if not self.active or requested < self.next_query:
                return False
            generation, old, sigma = self.generation, self.current, self.sigma
            self.next_query = requested + self.every / self.rate
            estimate = 1.1 * max(self.latencies) if self.latencies else 1.5 * self.latency_hint
        try:
            plan = None
            if old is not None:
                pointer = int((requested - old.origin) * self.rate)
                if not 0 <= pointer < len(old.raw):
                    raise RuntimeError("RTC query outside the current chunk")
                plan = guidance_indices(pointer, math.ceil(estimate * self.rate) + 1, sigma, len(old.raw))
            leftover, delay, horizon = None, 0, self.horizon
            if plan is not None:
                leftover = old.raw[plan.target_start :].copy()
                delay = plan.resume_index
                horizon = max(self.horizon + plan.applied_shift, delay + 8)

            images, state = self.observe()
            if np.shape(state) != (7,) or not np.isfinite(state).all():
                raise ValueError("Expected six measured joint angles and one gripper value")
            actions, raw = self.policy(images, state, leftover=leftover, delay=delay, horizon=horizon, return_raw=True)
            done = self.clock()
            actions, raw = np.array(actions, copy=True), np.array(raw, copy=True)
            if actions.ndim != 2 or actions.shape[1] != 7 or raw.shape != actions.shape or len(actions) <= self.every:
                raise ValueError("Expected matching [H, 7] actions and raw RTC targets, H > 15")
            if not (np.isfinite(actions).all() and np.isfinite(raw).all()):
                raise ValueError("Nonfinite policy output")
            origin = done if old is None else requested
            measurement = None
            if plan is not None:
                origin = old.origin + plan.target_start / self.rate
                if self.resume:
                    measurement = measure_regression(actions[:, :6], old.actions[:, :6], plan)
            entry = (done - origin) * self.rate
            if done < requested or not 0 <= entry < len(actions):
                raise RuntimeError("Stale RTC prediction or clock discontinuity")
            with self.lock:
                if generation != self.generation or not self.active or self.stop():
                    return False
                if old is not None:
                    self.latencies.append(done - requested)
                self.history, self.sigma = update_history(self.history, measurement)
                self.current = Chunk(actions, raw, origin, self.count)
                self.count += 1
            self.log(
                origin,
                (done - requested) * 1000,
                switched=1,
                delay=delay,
                entry=entry,
                p=(origin - old.origin) * self.rate if old else math.nan,
                chunk=actions,
                prev=old.actions if old else np.full(actions.shape, np.nan),
                q_obs=np.asarray(state).copy(),
                resume_shift=plan.applied_shift if plan else 0,
                resume_delta=measurement if measurement is not None else math.nan,
            )
            return True
        except Exception as exc:  # noqa: BLE001 - propagate any camera or inference failure to macbot's pause path
            with self.lock:
                if generation == self.generation:
                    self._fail(str(exc) or type(exc).__name__)
            return False
