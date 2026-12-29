"""Settings of the paper experiments: checkpoints, execution horizons and calibrated constants.

Every value here was fixed before the test evaluation. ``motion_unit`` is the
median step of a predicted chunk in the normalized action space, measured on
calibration recordings from separate seeds (``chunkresume.motion_unit``).
"""

from __future__ import annotations

import os
from pathlib import Path

from .envs import ALOHA_TASKS

# Hugging Face repositories and pinned revisions.
DUOBENCH_ACT = {
    "carry_pot": "425dba71bb92e29f23a69aa50439fbf3f8dd7002",
    "transfer_gate": "634b3a1d221f56f312040f2ab5400f032681fa4d",
    "transfer_cube": "e3ffeef1cfa535fd3107444adb9e91d94bf04e14",
    "hinge_chest": "228f18c805d3e9d8c39b6c420b2fc065577c8b6e",
    "spring_door": "3c156b333cf3018f3ccfc56f23276eb1e0ee3126",
}
DUOBENCH_PI05 = ("RobotControlStack/duobench-pi05-sim", "c4f388df7735604bb4c77625216f180ecb86d410")
# LeRobot's processor migration preserves the original ACT weights and normalization statistics.
ALOHA_ACT = {
    "aloha_transfer_cube": ("lerobot/act_aloha_sim_transfer_cube_human", "27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f"),
    "aloha_insertion": ("lerobot/act_aloha_sim_insertion_human", "e133f1d5f02dac41ee9611fe089b46948aabb23f"),
}
# OpenPI checkpoint gs://openpi-assets/checkpoints/pi0_aloha_sim; set PI0_ALOHA_CHECKPOINT to a local copy.
PI0_ALOHA = os.environ.get("PI0_ALOHA_CHECKPOINT", "~/.cache/openpi/openpi-assets/checkpoints/pi0_aloha_sim")

# Execution horizon s of ChunkResume (the short horizon of each policy).
QUERY_EVERY = {"act": 10, "pi05": 15, "pi0": 10}

# Motion unit u per policy and benchmark.
MOTION_UNIT = {
    ("act", "duobench"): 0.06039149859457403,
    ("pi05", "duobench"): 0.04139721394665892,
    ("act", "aloha"): 0.047191,
    ("pi0", "aloha"): 0.053553,
}


def benchmark(task: str) -> str:
    return "aloha" if task in ALOHA_TASKS else "duobench"


def checkpoint(policy: str, task: str) -> Path:
    """Download (once) and return the checkpoint directory used in the paper."""
    if policy == "pi0":
        return Path(PI0_ALOHA).expanduser()
    from huggingface_hub import snapshot_download

    if task in ALOHA_TASKS:
        repo, revision = ALOHA_ACT[task]
    elif policy == "act":
        repo, revision = f"RobotControlStack/duobench-act-sim-{task}", DUOBENCH_ACT[task]
    else:
        repo, revision = DUOBENCH_PI05
    return Path(snapshot_download(repo, revision=revision))
