<div align="center">

<img src="assets/logo.svg" width="88" alt="ChunkResume logo">

# Resume, Don't Restart

### Replanning without Progress Regression in Action-Chunked Robot Policies

[Weijue Bu](https://github.com/MuQY1818)<sup>1,2</sup> &nbsp;·&nbsp; Jingfeng Zhang<sup>1,2†</sup>

<sup>1</sup>Institute of Trustworthy Embodied AI, Fudan University &nbsp;&nbsp; <sup>2</sup>Shanghai Key Laboratory of Multimodal Embodied AI

[![Project page](https://img.shields.io/badge/Project-Page-1f3a68?style=flat-square)](https://muqy1818.github.io/chunkresume)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?style=flat-square)](#)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-2ea44f?style=flat-square)](LICENSE)

<img src="assets/real_robot.gif" width="640" alt="RTC and ChunkResume + RTC placing four cubes, played at 3x speed">

<sub>Real reBot B601 arm, asynchronous π0.5. Same checkpoint, same queries, same real-time chunking guidance; ChunkResume shifts where each new chunk is guided and entered. 3× speed.</sub>

</div>

---

**Replanning is not free, even at zero inference latency.** A position-controlled arm trails its command by a few control steps. The policy sees the arm, not the command, so each new chunk starts a few steps *behind* the action that is being sent. Executing the new chunk from its first action moves the command back at every switch. Shorter horizons switch more often and lose more.

**ChunkResume** enters each new chunk where the current command is. At every query it aligns the new chunk with the current chunk to estimate the regression, and it aligns the recent commands with the measured joints to check that the arm is following. It needs no training, no extra policy query and about 0.15 ms of CPU per query.

<p align="center"><img src="assets/teaser.webp" width="92%" alt="Restarting each new chunk moves the command back; resuming keeps the progress"></p>

## Highlights

- **A mechanism, measured.** On DuoBench the new ACT chunk starts behind at 88% of switches, by a median of four steps. Scaling the servo stiffness changes the lag and the regression together.
- **One rule for every policy.** The same four parameters (`w = 10`, `J = 15`, `c = 6`, `ε = 0.07 rad`) are used for ACT, π0.5 and π0 on both simulated benchmarks.
- **Better than every fixed horizon and six adaptive methods.** On five bimanual DuoBench tasks, ACT with ChunkResume succeeds in 79 of 250 held-out episodes, against 62 for the best fixed horizon and 56 for the best prior method.
- **Works with real-time chunking.** On a real 6-DoF arm with asynchronous π0.5, ChunkResume + RTC finishes 24 of 30 trials against 18 for RTC, and releases the last cube 2.1 s sooner.

## Install

```bash
git clone https://github.com/MuQY1818/chunkresume.git
cd chunkresume
pip install -e .                 # the method: numpy only
pip install -e ".[benchmarks]"   # to reproduce the paper (see benchmarks/)
```

## Quick start

`ChunkResume` replaces the loop that executes a chunk and then queries again. Call `step` once per control step. It queries the policy when a chunk is due, decides whether and where to enter the new chunk, and returns the action to send.

```python
from chunkresume import ChunkResume
from chunkresume.lerobot import action_normalizer

executor = ChunkResume(
    query_every=10,                                  # query interval s
    motion_unit=0.06,                                # u: median step of a predicted chunk (normalized)
    normalizer=action_normalizer("path/to/pretrained_model"),
    tracked=range(6),                                # action dims that are measured joint positions
)

executor.reset()
obs = robot.reset()
while not done:
    action = executor.step(lambda: policy(obs), measured=obs["joint_positions"])
    obs = robot.step(action)
```

`policy(obs)` returns one chunk of shape `[chunk_length, action_dim]` of absolute joint targets. `measured` is the joint and gripper state in the same layout. Calibrate `motion_unit` once from a few recorded chunks:

```python
from chunkresume import motion_unit
u = motion_unit(recorded_chunks, normalizer)
```

Try the mechanism without a robot:

```console
$ python examples/quickstart.py
restart, query every 10 steps         500 steps    50 queries
restart, query every 50 steps         328 steps     7 queries
ChunkResume, query every 10 steps     307 steps    31 queries
```

## How it works

<p align="center"><img src="assets/method.webp" width="100%" alt="ChunkResume overview"></p>

At each query, with `p` the index of the next action of the current chunk, ChunkResume runs two time-delay estimates.

| Alignment | Slides | Shift | Residual |
|---|---|---|---|
| plan | the new chunk along the current chunk (normalized actions) | regression `δ̂` | `r_plan` |
| tracking | the last `w` commands along the measured joints | lag `ℓ̂` | `r_track` |

The resume index follows from the first rule that applies.

| Condition | Resume index | `Decision.reason` |
|---|---|---|
| fewer than `s` actions of the current chunk are left | `clip(δ̂, 0, J)` | `forced` |
| `r_track > ε`: the arm did not follow (load, contact) | `clip(δ̂, 0, ℓ̂ + 1)` | `track` |
| `r_plan > c·u`: the plan changed | `clip(δ̂, 0, J)` | `plan` |
| otherwise: the new chunk only repeats the current one | keep the current chunk | `keep` |

Every query is recorded in `executor.decisions` with the estimates behind it, which makes the method easy to inspect on your own robot.

## Results

Successes within the benchmark step limit on held-out seeds, out of 250 episodes per policy (five DuoBench tasks × 50).

| Method | ACT | π0.5 |
|---|:-:|:-:|
| Short horizon (restart every 10 / 15 steps) | 43 | 37 |
| Mid horizon (30) | 62 | 46 |
| Long horizon (100 / 50) | 54 | 47 |
| Best of PACE, ChunkTrust, AAC, TDHD, AutoHorizon, DVAC | 56 | 49 |
| **ChunkResume** | **79** | **55** |

With asynchronous inference (π0.5, delay of six steps), ChunkResume + RTC succeeds in 70 episodes, against 61 for RTC alone. The paper reports the per-task table, paired confidence intervals, ablations, the ALOHA benchmark and the real-robot study.

## Reproduce the paper

[`benchmarks/`](benchmarks) runs every method of the paper on DuoBench and ALOHA with the paper checkpoints, seeds and calibrated constants.

```bash
python -m benchmarks.run --task transfer_gate --policy act  --method chunkresume
python -m benchmarks.run --task transfer_gate --policy act  --method fixed:100
python -m benchmarks.run --task carry_pot     --policy pi05 --method chunkresume --tokenizer path/to/gemma
python -m benchmarks.summarize results/
```

See [`benchmarks/README.md`](benchmarks/README.md) for the environment setup and the command of every table row.

## Repository layout

```
chunkresume/        the method (numpy only)
  executor.py       FixedHorizon and ChunkResume executors
  alignment.py      the two time-delay estimates
  normalize.py      LeRobot MEAN_STD / QUANTILES action normalization
  calibrate.py      motion unit u
  lerobot.py        read the normalizer of a LeRobot checkpoint
benchmarks/         DuoBench and ALOHA evaluation of the paper
examples/           a dependency-free demonstration of progress regression
tests/              unit tests and a bit-exact comparison with the paper's implementation
```

## Citation

```bibtex
@article{bu2026resume,
  title   = {Resume, Don't Restart: Replanning without Progress Regression in Action-Chunked Robot Policies},
  author  = {Bu, Weijue and Zhang, Jingfeng},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

We build on [DuoBench](https://huggingface.co/RobotControlStack), [LeRobot](https://github.com/huggingface/lerobot), [OpenPI](https://github.com/Physical-Intelligence/openpi) and [gym-aloha](https://github.com/huggingface/gym-aloha), and we thank their authors for releasing code and checkpoints.

## License

[Apache 2.0](LICENSE)
