"""LeRobot integration: read a checkpoint's normalizers and run ChunkResume inside a LeRobot loop.

The normalizer helpers need ``safetensors`` (``pip install "chunkresume[lerobot]"``).
:class:`ChunkResumePolicy` also needs ``torch`` and a policy with ``predict_action_chunk``
(ACT, pi0, pi0.5, SmolVLA in LeRobot 0.4 and later; Diffusion only with ``n_obs_steps=1``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .executor import ChunkResume
from .normalize import Identity, MeanStd, Normalizer, Quantiles

ACTION = "action"
STATE = "observation.state"


def _checkpoint_dir(pretrained: str | Path) -> Path:
    """A local ``pretrained_model`` directory, downloading a Hugging Face repo id if needed."""
    root = Path(pretrained).expanduser()
    if root.is_dir():
        return root
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise FileNotFoundError(
            f"{pretrained} is not a local directory, and huggingface_hub is not installed to download it"
        ) from e
    return Path(snapshot_download(str(pretrained)))


def _steps(root: Path, name: str) -> list[dict[str, Any]]:
    path = root / name
    return json.loads(path.read_text()).get("steps", []) if path.exists() else []


def _normalizer(pretrained: str | Path, key: str, mapping_key: str) -> Normalizer:
    try:
        from safetensors.numpy import load_file
    except ImportError as e:
        raise ImportError('reading a LeRobot checkpoint needs safetensors: pip install "chunkresume[lerobot]"') from e

    root = _checkpoint_dir(pretrained)
    # the normalizer step's own norm_map wins over config.json; action stats may live only in the postprocessor
    sources = [s for s in _steps(root, "policy_preprocessor.json") if s.get("registry_name") == "normalizer_processor"]
    sources += [s for s in _steps(root, "policy_postprocessor.json") if s.get("registry_name") == "unnormalizer_processor"]
    norm_map = next((s.get("config", {}).get("norm_map") for s in sources if s.get("config", {}).get("norm_map")), None)
    if norm_map is None:
        norm_map = json.loads((root / "config.json").read_text()).get("normalization_mapping", {})
    mode = norm_map.get(mapping_key, "MEAN_STD")
    if mode == "IDENTITY":
        return Identity()
    stats: dict[str, np.ndarray] = {}
    for step in sources:
        if step.get("state_file"):
            stats = load_file(str(root / step["state_file"]))
            if any(k.startswith(f"{key}.") for k in stats):
                break
    if not any(k.startswith(f"{key}.") for k in stats):
        raise FileNotFoundError(f"no {key} statistics in the normalizer steps of {root}")
    pairs = {"MEAN_STD": ("mean", "std"), "QUANTILES": ("q01", "q99"), "QUANTILE10": ("q10", "q90"), "MIN_MAX": ("min", "max")}
    if mode not in pairs:
        raise ValueError(f"unsupported {mapping_key} normalization {mode!r}")
    a, b = (stats[f"{key}.{name}"] for name in pairs[mode])
    return MeanStd(a, b) if mode == "MEAN_STD" else Quantiles(a, b)  # MIN_MAX and QUANTILE10 share the [-1, 1] map


def action_normalizer(pretrained: str | Path) -> Normalizer:
    """The action normalizer of a LeRobot checkpoint (local ``pretrained_model`` directory or Hub repo id).

    Reads the ``normalizer_processor`` step of ``policy_preprocessor.json`` and the
    ``ACTION`` entry of ``config.json``'s ``normalization_mapping``.
    """
    return _normalizer(pretrained, ACTION, "ACTION")


def state_normalizer(pretrained: str | Path) -> Normalizer:
    """The ``observation.state`` normalizer of a LeRobot checkpoint (``STATE`` in ``normalization_mapping``)."""
    return _normalizer(pretrained, STATE, "STATE")


class ChunkResumePolicy:
    """Drop-in replacement for ``policy.select_action`` that executes chunks with ChunkResume.

    LeRobot control loops call ``preprocessor``, then ``policy.select_action``, then
    ``postprocessor``. Replace only the middle call::

        policy = ACTPolicy.from_pretrained(repo_id)
        preprocessor, postprocessor = make_pre_post_processors(policy.config, repo_id)
        runner = ChunkResumePolicy.from_pretrained(policy, repo_id, query_every=10, tracked=range(6))

        runner.reset()
        while not done:
            batch = preprocessor(observation)
            action = postprocessor(runner.select_action(batch))  # instead of policy.select_action(batch)

    Like ``select_action``, it takes the normalized batch and returns a normalized action
    of shape ``[1, action_dim]``, so the rest of the loop stays as it is. Internally it
    asks ``policy.predict_action_chunk`` for a chunk when one is due, maps the chunk and
    ``observation.state`` back to robot units, lets :class:`ChunkResume` decide where
    to enter the chunk, and returns that action of the normalized chunk unchanged.

    The actions must be absolute joint targets, and ``observation.state`` must hold
    the measured joints in the same layout as the actions (or only the ``tracked``
    ones). Only batch size 1 is supported. Inference runs synchronously.
    Configurations that keep state across ``select_action`` calls or change the
    coordinates of the state are rejected: ``n_obs_steps > 1`` (Diffusion's default),
    pi0.5 memory, SmolVLA ``adapt_to_pi_aloha`` and enabled relative actions.
    """

    def __init__(
        self,
        policy: Any,
        executor: ChunkResume,
        *,
        action_normalizer: Normalizer,
        state_normalizer: Normalizer | None,
        state_key: str = STATE,
    ) -> None:
        self.policy = policy
        self.executor = executor
        self.action_normalizer = action_normalizer
        self.state_normalizer = state_normalizer
        self.state_key = state_key
        config = getattr(policy, "config", None)
        unsupported = [
            (getattr(config, "n_obs_steps", 1) > 1, "n_obs_steps > 1 (observation history is kept by select_action)"),
            (getattr(config, "use_visual_memory", False) or getattr(config, "use_proprioceptive_memory", False),
             "pi0.5 memory (its queue advances in select_action)"),
            (getattr(config, "adapt_to_pi_aloha", False), "adapt_to_pi_aloha (state and actions use different coordinates)"),
            (getattr(config, "use_relative_actions", False), "relative actions (absolute joint targets required)"),
        ]
        for bad, what in unsupported:
            if bad:
                raise ValueError(f"ChunkResumePolicy does not support {what}")
        action = getattr(config, "action_feature", None)
        self._action_dim = int(action.shape[0]) if getattr(action, "shape", None) else None
        self._current: Any = None  # private copy of the normalized chunk being executed

    @classmethod
    def from_pretrained(
        cls,
        policy: Any,
        pretrained: str | Path,
        *,
        query_every: int,
        motion_unit: float | None = None,
        tracked: Sequence[int] | slice | None = None,
        state_key: str = STATE,
        **kwargs: Any,
    ) -> ChunkResumePolicy:
        """Build the runner with the normalizers of the checkpoint ``pretrained`` (directory or Hub repo id).

        ``kwargs`` go to :class:`ChunkResume` (``c``, ``epsilon``, ``max_shift``, ``window``).
        """
        root = _checkpoint_dir(pretrained)
        config = root / "config.json"
        if (config.exists() and json.loads(config.read_text()).get("use_relative_actions")) or any(
            s.get("registry_name") in ("relative_actions_processor", "delta_actions_processor")
            and s.get("config", {}).get("enabled")
            for s in _steps(root, "policy_preprocessor.json")
        ):
            raise ValueError(f"{root} predicts relative actions; ChunkResume needs absolute joint targets")
        actions = action_normalizer(root)
        executor = ChunkResume(query_every, motion_unit, normalizer=actions, tracked=tracked, **kwargs)
        return cls(policy, executor, action_normalizer=actions, state_normalizer=state_normalizer(root),
                   state_key=state_key)

    def reset(self) -> None:
        """Call at the start of every episode, as for the policy itself."""
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self.executor.reset()
        self._current = None

    def summary(self) -> str:
        return self.executor.summary()

    def select_action(self, batch: dict[str, Any]) -> Any:
        import torch

        measured = None
        if self.state_key in batch and self.state_normalizer is not None:
            state = _numpy(batch[self.state_key])
            if state.ndim > 1:
                if state.shape[0] != 1:
                    raise ValueError(f"ChunkResumePolicy runs one environment, got batch size {state.shape[0]}")
                state = state.reshape(-1, state.shape[-1])[-1]  # the latest step if the state has a time axis
            n = _size(self.state_normalizer) or self._action_dim  # states may be padded beyond the joints
            measured = self.state_normalizer.inverse(state[:n] if n else state)

        pending = None

        def query() -> np.ndarray:
            nonlocal pending
            with torch.inference_mode():
                chunk = self.policy.predict_action_chunk(batch)
            if chunk.ndim != 3 or chunk.shape[0] != 1:
                raise ValueError(f"expected a chunk of shape [1, length, dim], got {tuple(chunk.shape)}")
            pending = chunk[0]
            normalized = _numpy(pending)
            n = _size(self.action_normalizer)
            return self.action_normalizer.inverse(normalized[:, :n] if n else normalized)

        self.executor.step(query, measured=measured)
        if pending is not None and self.executor.decisions[-1].switched:
            self._current = pending.detach().clone() if isinstance(pending, torch.Tensor) else pending.copy()
        row = self._current[self.executor.pointer - 1]
        return row.unsqueeze(0) if isinstance(row, torch.Tensor) else torch.as_tensor(row)[None]


def _numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().to("cpu").float().numpy()
    return np.asarray(x, dtype=np.float64)


def _size(normalizer: Normalizer) -> int | None:
    """Number of dimensions a normalizer covers (policies may pad actions and states beyond it)."""
    for name in ("mean", "q01"):
        if hasattr(normalizer, name):
            return int(np.size(getattr(normalizer, name)))
    return None
