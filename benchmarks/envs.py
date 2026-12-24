"""Simulated benchmarks behind one small interface.

Each environment returns observations as ``(state, images)`` where ``state`` is the
measured joint and gripper vector in the policy's action layout and ``images``
maps camera names to HWC uint8 frames. ``step`` takes one action in the same
layout.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass(frozen=True)
class Task:
    instruction: str
    max_steps: int


@dataclass
class Observation:
    state: np.ndarray
    images: dict[str, np.ndarray]
    instruction: str
    success: bool


# --------------------------------------------------------------------------- DuoBench

DUOBENCH_TASKS = {
    "carry_pot": Task("use two arms to carry the pot at the handle on the stove", 450),
    "transfer_gate": Task(
        "use the right arm to pick up the white box, and hand it over to the left arm through the hoop, "
        "then place it on the green mat with the left arm",
        523,
    ),
    "transfer_cube": Task(
        "grasp the white cube with the right arm, hand it over to the left arm and place it in the white bowl "
        "with the left arm",
        441,
    ),
    "hinge_chest": Task("open the box with the right arm and place the cube inside the box with the left arm", 441),
    "spring_door": Task(
        "use the left arm to open the microwave door, then use the right arm to place the box inside the "
        "microwave, and close the door again",
        807,
    ),
}


class DuoBench:
    """DuoBench (two FR3 arms, 30 Hz joint-position control). Actions: 7 joints + gripper per arm."""

    cameras = ("head", "left_wrist", "right_wrist")
    image_size = (224, 224)
    joint_dims = tuple(range(7)) + tuple(range(8, 15))
    arms: ClassVar[dict[str, slice]] = {"left": slice(0, 8), "right": slice(8, 16)}  # joints, then the gripper

    def __init__(self, task: str) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import gymnasium as gym
        from rcs.envs.base import ControlMode, RelativeTo
        from rcs.sim import SimConfig
        from rcs.sim.composer import ModelComposer

        # DuoBench renders 1280x720 frames while rcs-core defaults to 640x480. On Moore Threads
        # EGL drivers mjr_resizeOffscreen is a no-op, leaving the top and right 2/3 black.
        if not getattr(ModelComposer.get_model, "_min_offscreen", False):
            orig_get_model = ModelComposer.get_model

            def get_model(composer, *args, **kwargs):
                model = orig_get_model(composer, *args, **kwargs)
                model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 1280)
                model.vis.global_.offheight = max(int(model.vis.global_.offheight), 720)
                return model

            get_model._min_offscreen = True
            ModelComposer.get_model = get_model

        self.task = DUOBENCH_TASKS[task]
        module = importlib.import_module(f"duobench.tasks.{task}")
        configs = [v for k, v in vars(module).items() if k.endswith("EnvConfig") and isinstance(v, type)]
        config_cls = next((c for c in configs if c.__name__.lower().startswith(task.replace("_", ""))), configs[-1])
        cfg = config_cls().config()
        cfg.headless = True
        cfg.control_mode = ControlMode.JOINTS
        cfg.relative_to = RelativeTo.NONE
        cfg.sim_cfg = SimConfig(async_control=True, realtime=False, frequency=30)
        cfg.wrapper_cfg.binary_gripper = True
        self.env = gym.make(f"duobench/{task}", cfg=cfg)

    def _observation(self, obs: dict, info: dict) -> Observation:
        state = np.concatenate(
            [
                np.asarray(obs[arm][key], dtype=np.float64).reshape(-1)
                for arm in ("left", "right")
                for key in ("joints", "gripper")
            ]
        )
        images = {cam: np.asarray(obs["frames"][cam]["rgb"]["data"]) for cam in self.cameras}
        return Observation(
            state, images, info.get("instruction", self.task.instruction), bool(info.get("success", False))
        )

    def reset(self, seed: int) -> Observation:
        obs, info = self.env.reset(seed=seed)
        return self._observation(obs, info)

    def step(self, action: np.ndarray) -> tuple[Observation, bool]:
        a = np.asarray(action)
        env_action = {
            arm: {
                "joints": np.asarray(a[s : s + 7], dtype=np.float64),
                "gripper": np.asarray(a[s + 7 : s + 8], dtype=np.float32),
            }
            for arm, s in (("left", 0), ("right", 8))
        }
        obs, _, terminated, truncated, info = self.env.step(env_action)
        observation = self._observation(obs, info)
        return observation, bool(terminated or truncated or observation.success)

    def close(self) -> None:
        self.env.close()


# --------------------------------------------------------------------------- ALOHA

ALOHA_TASKS = {
    "aloha_transfer_cube": Task("Pick up the cube with the right arm and transfer it to the left arm.", 400),
    "aloha_insertion": Task("Insert the peg into the socket.", 400),
}
_ALOHA_IDS = {"aloha_transfer_cube": "gym_aloha/AlohaTransferCube-v0", "aloha_insertion": "gym_aloha/AlohaInsertion-v0"}


class Aloha:
    """gym-aloha (two ViperX arms, 50 Hz). Actions: 6 joints + gripper per arm. Success = reward 4."""

    cameras = ("top",)
    image_size = None  # native 480 x 640, as in the training data
    joint_dims = tuple(range(6)) + tuple(range(7, 13))
    arms: ClassVar[dict[str, slice]] = {"left": slice(0, 7), "right": slice(7, 14)}  # joints, then the gripper

    def __init__(self, task: str) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import gym_aloha  # noqa: F401
        import gymnasium as gym

        self.task = ALOHA_TASKS[task]
        self.env = gym.make(_ALOHA_IDS[task], obs_type="pixels_agent_pos", max_episode_steps=10_000)

    def _observation(self, obs: dict, reward: float) -> Observation:
        return Observation(
            np.asarray(obs["agent_pos"], dtype=np.float64),
            {"top": np.asarray(obs["pixels"]["top"])},
            self.task.instruction,
            reward >= 4,
        )

    def reset(self, seed: int) -> Observation:
        obs, _ = self.env.reset(seed=seed)
        return self._observation(obs, 0.0)

    def step(self, action: np.ndarray) -> tuple[Observation, bool]:
        obs, reward, terminated, truncated, _ = self.env.step(np.asarray(action, dtype=np.float32))
        observation = self._observation(obs, float(reward))
        return observation, bool(terminated or truncated or observation.success)

    def close(self) -> None:
        self.env.close()


def make_env(task: str):
    if task in DUOBENCH_TASKS:
        return DuoBench(task)
    if task in ALOHA_TASKS:
        return Aloha(task)
    raise KeyError(f"unknown task {task!r}; choose from {sorted(DUOBENCH_TASKS) + sorted(ALOHA_TASKS)}")
