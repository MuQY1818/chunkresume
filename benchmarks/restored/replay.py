"""Capture and replay ACT phase starts in the public DuoBench runner."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks import methods
from benchmarks.envs import DUOBENCH_TASKS, DuoBench
from chunkresume import ChunkResume, FixedHorizon

PHASE = {"transfer_gate": 3, "carry_pot": 1}
JOINTS = tuple(range(7)) + tuple(range(8, 15))
EXTRA_STEPS = 300
PAD_DELAY = 5
PAD_BODY = "TransferGateTask_mat_body"
ARM_NAMES = tuple(f"robot{arm}_fr3_joint{joint}" for arm in ("left", "right") for joint in range(1, 8))


def make_environment(task: str) -> DuoBench:
    from gymnasium import Wrapper

    class PhaseInfo(Wrapper):
        def reset(self, **kwargs):
            obs, self.info = super().reset(**kwargs)
            return obs, self.info

        def step(self, action):
            obs, reward, terminated, truncated, self.info = super().step(action)
            return obs, reward, terminated, truncated, self.info

    env = DuoBench(task)
    env.env = PhaseInfo(env.env)
    return env


def seed_process(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)


def integration_state(sim) -> np.ndarray:
    import mujoco

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(sim.model, spec), dtype=np.float64)
    mujoco.mj_getState(sim.model, sim.data, state, spec)
    return state


@dataclass(frozen=True)
class Point:
    task: str
    seed: int
    prefix: np.ndarray
    state: np.ndarray

    @property
    def step(self) -> int:
        return len(self.prefix)

    def save(self, path: Path) -> None:
        with path.open("xb") as stream:
            np.savez_compressed(stream, task=self.task, seed=self.seed, prefix=self.prefix, state=self.state)

    @classmethod
    def load(cls, path: Path) -> Point:
        with np.load(path, allow_pickle=False) as stored:
            task, seed = str(stored["task"].item()), int(stored["seed"].item())
            prefix, state = stored["prefix"], stored["state"]
        if task not in PHASE or not 0 <= seed < 2**32:
            raise ValueError(f"{path}: invalid task or seed")
        if prefix.ndim != 2 or prefix.shape[1] != 16 or not 0 < len(prefix) < DUOBENCH_TASKS[task].max_steps:
            raise ValueError(f"{path}: invalid action prefix")
        if state.ndim != 1 or not len(state) or not np.isfinite(state).all() or not np.isfinite(prefix).all():
            raise ValueError(f"{path}: invalid integration state or actions")
        return cls(task, seed, prefix, state)


def capture(env, policy, task: str, seed: int) -> Point | None:
    """Pick the first eligible 30-step query in the target phase."""
    seed_process(seed)
    obs = env.reset(seed)
    policy.reset(seed)
    executor = FixedHorizon(30)
    actions = []
    point = None
    for step in range(DUOBENCH_TASKS[task].max_steps):
        if point is None and step >= 30 and step % 30 == 0 and env.env.info["stage"] == PHASE[task]:
            sim = env.env.get_wrapper_attr("sim")
            point = Point(task, seed, np.asarray(actions), integration_state(sim))
        action = executor.step(lambda obs=obs: policy(obs), measured=obs.state)
        actions.append(action)
        obs, done = env.step(action)
        if done:
            break
    # The original sampler also required 30 recorded steps after the query.
    return point if point is not None and len(actions) - point.step >= 30 else None


def restore(env, point: Point, executor, state_atol: float):
    """Reset and replay commands to reconstruct both physics and task wrapper state."""
    obs = env.reset(point.seed)
    for action in point.prefix:
        if isinstance(executor, ChunkResume):
            # Start with the replay history, but let the branch make its own first query.
            executor._observe(action, obs.state)
        obs, done = env.step(action)
        if done:
            raise RuntimeError(f"seed {point.seed}: episode ended while restoring step {point.step}")
    sim = env.env.get_wrapper_attr("sim")
    state = integration_state(sim)
    if env.env.info["stage"] != PHASE[point.task] or state.shape != point.state.shape:
        raise RuntimeError(f"seed {point.seed}: restored phase or model differs at step {point.step}")
    if not np.allclose(state, point.state, rtol=0.0, atol=state_atol):
        error = np.max(np.abs(state - point.state))
        raise RuntimeError(f"seed {point.seed}: replay integration state differs by {error:.3g} at step {point.step}")
    return obs, sim


@contextmanager
def arm_gains(model, kp: float, kv: float):
    """Scale the fourteen FR3 position servos and restore the model on exit."""
    if kp == kv == 1:
        yield
        return

    import mujoco

    by_name = {model.actuator(i).name: i for i in range(model.nu)}
    if any(name not in by_name for name in ARM_NAMES):
        raise ValueError("expected fourteen named FR3 arm actuators")
    ids = [by_name[name] for name in ARM_NAMES]
    gain = model.actuator_gainprm[ids, 0].copy()
    bias = model.actuator_biasprm[ids, 1:3].copy()
    if (
        not np.all(model.actuator_trntype[ids] == mujoco.mjtTrn.mjTRN_JOINT)
        or not np.all(model.actuator_gaintype[ids] == mujoco.mjtGain.mjGAIN_FIXED)
        or not np.all(model.actuator_biastype[ids] == mujoco.mjtBias.mjBIAS_AFFINE)
        or not np.all(gain > 0)
        or not np.allclose(bias[:, 0], -gain)
    ):
        raise ValueError("expected FR3 position servos with affine bias")
    try:
        model.actuator_gainprm[ids, 0] = gain * kp
        model.actuator_biasprm[ids, 1:3] = bias * [kp, kv]
        yield
    finally:
        model.actuator_gainprm[ids, 0] = gain
        model.actuator_biasprm[ids, 1:3] = bias


@contextmanager
def pad_position(sim, centimetres: int):
    """Provide a one-shot move for the welded placement pad."""
    if not centimetres:
        yield None
        return

    import mujoco

    model, data = sim.model, sim.data
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PAD_BODY)
    if body < 0 or model.body_jntnum[body] != 0:
        raise ValueError("expected the welded transfer_gate placement pad")
    original = model.body_pos[body].copy()
    moved = False

    def move():
        nonlocal moved
        before = data.xpos[body].copy()
        translation = np.array([-centimetres / 100, 0, 0])
        parent = model.body_parentid[body]
        local = data.xmat[parent].reshape(3, 3).T @ translation if parent else translation
        moved = True
        model.body_pos[body] = original + local
        mujoco.mj_forward(model, data)
        return [before.tolist(), data.xpos[body].tolist()]

    try:
        yield move
    finally:
        if moved:
            model.body_pos[body] = original
            mujoco.mj_forward(model, data)


@dataclass(frozen=True)
class Condition:
    name: str
    method: str
    kp: float = 1.0
    kv: float = 1.0
    pad_cm: int = 0


def conditions(suite: str, task: str) -> list[Condition]:
    methods = {"short": "fixed:10", "long": "fixed:100", "resume": "chunkresume:10"}
    if suite == "speed":
        return [Condition(name, method) for name, method in methods.items()]
    if suite == "time":
        horizons = (10, 20, 30, 100) if task == "transfer_gate" else (10, 30, 100)
        return [Condition(f"s{s}", f"fixed:{s}") for s in horizons]
    if suite == "pad":
        return [
            Condition(f"{name}_{cm}cm", method, pad_cm=cm) for name, method in methods.items() for cm in (0, 14, 20)
        ]
    if suite == "gain":
        gains = {"kp_half": (0.5, 1), "default": (1, 1), "kp_double": (2, 1), "kp_kv_double": (2, 2)}
        result = [
            Condition(f"{name}_{gain}", methods[name], kp, kv)
            for gain, (kp, kv) in gains.items()
            for name in ("short", "long")
        ]
        if task == "transfer_gate":
            for gain in ("kp_half", "default", "kp_double"):
                kp, kv = gains[gain]
                result.extend(
                    [
                        Condition(f"align_{gain}", "chunkresume:10:c=0,epsilon=none", kp, kv),
                        Condition(f"skip3_{gain}", "chunkresume:10:c=0,epsilon=none,fixed_index=3", kp, kv),
                    ]
                )
        return result
    raise ValueError(f"unknown suite: {suite}")


def switch_lag(current: np.ndarray, new: np.ndarray, pointer: int) -> int | None:
    """Offline diagnostic on normalized ACT chunks, with the original fixed overlap and tie order."""
    width = min(10, len(current) - pointer, len(new))
    if width < 3:
        return None
    # The analysis script shifts the old chunk by s. Its sign is opposite to the paper's lag.
    _, shift = min(
        (np.linalg.norm(new[:width] - current[start : start + width], axis=1).mean(), s)
        for s in range(-30, 31)
        if 0 <= (start := pointer + s) <= len(current) - width
    )
    return -shift


def branch(env, policy, executor, point: Point, condition: Condition, state_atol: float) -> dict:
    seed_process(point.seed * 1000)
    executor.reset()
    obs, sim = restore(env, point, executor, state_atol)
    policy.reset(point.seed)
    limit = DUOBENCH_TASKS[point.task].max_steps
    commands, measured = [], []
    completion = pad_move = None
    normalize = methods.normalizer_of(policy) if condition.name == "s10" else None
    switch_lags = []

    def query():
        new = policy(obs)
        if normalize is not None and executor.chunk is not None:
            lag = switch_lag(normalize(executor.chunk), normalize(new), executor.pointer)
            if lag is not None:
                switch_lags.append(lag)
        return new

    with arm_gains(sim.model, condition.kp, condition.kv), pad_position(sim, condition.pad_cm) as move:
        for offset in range(limit + EXTRA_STEPS - point.step):
            action = executor.step(query, measured=obs.state)
            if move is not None and offset == PAD_DELAY:
                # The command at this offset was computed from the pre-move observation.
                pad_move = move()
            obs, done = env.step(action)
            commands.append(np.asarray(action)[list(JOINTS)].tolist())
            measured.append(np.asarray(obs.state)[list(JOINTS)].tolist())
            if completion is None and env.env.info["stage"] > PHASE[point.task]:
                completion = offset + 1
            if done:
                break
    return {
        "task": point.task,
        "seed": point.seed,
        "step": point.step,
        "condition": condition.name,
        "completion": completion,
        "commands": commands,
        "measured": measured,
        "queries": [[decision.t, decision.switched] for decision in executor.decisions],
        "switch_lags": switch_lags,
        "pad_move": pad_move,
    }
