"""The adaptive-horizon methods compared in Table I, with the parameters used in the paper.

Parameters are the published defaults or were calibrated on seeds that are disjoint from
the evaluation seeds: PACE's prominence from demonstrations, AAC's magnitude floor and TDHD's
threshold from short calibration runs.
"""

from __future__ import annotations

from .aac import AAC
from .chunktrust import ChunkTrustInter
from .pace import PACE
from .tdhd import TDHD

# PACE valley prominence (5th percentile over the demonstrations of each task).
PACE_DELTA = {
    "carry_pot": 0.00038227484630568514,
    "transfer_gate": 1.1920928955078126e-08,
    "transfer_cube": 1.6913227112798345e-08,
    "hinge_chest": 5.048004238721911e-09,
    "spring_door": 5.85372739888802e-09,
    "aloha_transfer_cube": 6.493454758096886e-05,
    "aloha_insertion": 8.220525078802234e-05,
}
# AAC magnitude floor alpha for ACT (latent samples, n = 20) and pi0.5 (noise samples, n = 10).
AAC_ALPHA = {
    "act": {
        "carry_pot": 0.11959542474836976,
        "transfer_gate": 0.1230065009318681,
        "transfer_cube": 0.1514095995637647,
        "hinge_chest": 0.06290357824416058,
        "spring_door": 0.0632224028240324,
        "aloha_transfer_cube": 0.1514095995637647,
        "aloha_insertion": 0.1514095995637647,
    },
    "pi05": {
        "carry_pot": 0.06721353626942919,
        "transfer_gate": 0.055530342566281754,
        "transfer_cube": 0.09048230008653708,
        "hinge_chest": 0.03112674852638743,
        "spring_door": 0.038064993058806076,
    },
}
# TDHD absolute divergence threshold on ACT (the pooled value where a task has no own calibration).
TDHD_THETA = {
    "carry_pot": 0.03722985367601647,
    "transfer_gate": 0.0379774324120001,
    "transfer_cube": 0.03766449659940854,
}
TDHD_THETA_POOLED = 0.03766449659940854


def build(name: str, *, policy, task: str, env):
    kind = getattr(policy, "kind", "pi0")
    arms = env.arms
    if name == "pace":
        return PACE(arms, PACE_DELTA[task])
    if name == "chunktrust" and kind == "act":
        return ChunkTrustInter(arms)
    if name == "aac":
        return AAC(arms, policy, n=20 if kind == "act" else 10, alpha=AAC_ALPHA[kind][task])
    if name == "tdhd" and kind == "act":
        return TDHD(arms, policy, theta=TDHD_THETA.get(task, TDHD_THETA_POOLED))
    raise NotImplementedError(f"{name} is not available for {kind}")
