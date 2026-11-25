"""Helpers for LeRobot checkpoints (needs ``safetensors``)."""

from __future__ import annotations

import json
from pathlib import Path

from .normalize import Identity, MeanStd, Normalizer, Quantiles


def action_normalizer(pretrained_dir: str | Path) -> Normalizer:
    """Build the action normalizer that a LeRobot ``pretrained_model`` directory uses.

    Reads the ``normalizer_processor`` step of ``policy_preprocessor.json`` and the
    ``ACTION`` entry of ``config.json``'s ``normalization_mapping``.
    """
    from safetensors.numpy import load_file

    root = Path(pretrained_dir)
    mode = json.loads((root / "config.json").read_text()).get("normalization_mapping", {}).get("ACTION", "MEAN_STD")
    steps = json.loads((root / "policy_preprocessor.json").read_text()).get("steps", [])
    state_file = next((s.get("state_file") for s in steps if s.get("registry_name") == "normalizer_processor"), None)
    if mode == "IDENTITY":
        return Identity()
    if not state_file:
        raise FileNotFoundError(f"{root}/policy_preprocessor.json has no normalizer_processor state file")
    state = load_file(str(root / state_file))
    if mode == "MEAN_STD":
        return MeanStd(state["action.mean"], state["action.std"])
    if mode == "QUANTILES":
        return Quantiles(state["action.q01"], state["action.q99"])
    raise ValueError(f"unsupported action normalization {mode!r}")
