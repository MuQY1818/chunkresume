<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.png">
  <img src="assets/banner_light.png" width="540" alt="ChunkResume">
</picture>

<h3>Resume, Don't Restart:<br>Replanning without Progress Regression in Action-Chunked Robot Policies</h3>

[Weijue Bu](https://github.com/MuQY1818)<sup>1,2</sup> &nbsp;·&nbsp; Jingfeng Zhang<sup>1,2†</sup> &nbsp;·&nbsp; Jilong Wang<sup>3</sup> &nbsp;·&nbsp; Qiheng Lyu<sup>3</sup> &nbsp;·&nbsp; Xingjun Ma<sup>1,2</sup>

<sup>1</sup>Institute of Trustworthy Embodied AI, Fudan University &nbsp;&nbsp; <sup>2</sup>Shanghai Key Laboratory of Multimodal Embodied AI &nbsp;&nbsp; <sup>3</sup>Moore Threads Academy

<sup>†</sup>Corresponding author

<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/riseai_lab_dark.svg">
  <img src="assets/riseai_lab_light.svg" width="150" alt="RISE-AI Lab">
</picture>

<p>
<a href="https://muqy1818.github.io/chunkresume"><img src="https://img.shields.io/badge/Project-Page-1f3b73?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project page"></a>
<a href="#"><img src="https://img.shields.io/badge/arXiv-coming_soon-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
</p>
<p>
<a href="https://github.com/huggingface/lerobot"><img src="https://img.shields.io/badge/LeRobot-ACT_%7C_%CF%800.5-ffb000?style=flat-square&logo=huggingface&logoColor=white" alt="LeRobot ACT and pi0.5"></a>
<img src="https://img.shields.io/badge/python-3.10+-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
<img src="https://img.shields.io/badge/GPU-CUDA_%7C_MUSA-76b900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA and MUSA">
<img src="https://img.shields.io/badge/core-numpy_only-013243?style=flat-square&logo=numpy&logoColor=white" alt="numpy only">
<img src="https://img.shields.io/badge/training-none-d0652c?style=flat-square" alt="no training">
<img src="https://img.shields.io/badge/overhead-0.15_ms_%2F_query-5d6d7e?style=flat-square" alt="0.15 ms per query">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-2e8b57?style=flat-square" alt="Apache 2.0"></a>
</p>

<a href="#-quick-start"><b>Quick start</b></a> &nbsp;•&nbsp;
<a href="#-how-it-works"><b>How it works</b></a> &nbsp;•&nbsp;
<a href="#-results"><b>Results</b></a> &nbsp;•&nbsp;
<a href="#-reproduce-the-paper"><b>Reproduce</b></a> &nbsp;•&nbsp;
<a href="#-citation"><b>Citation</b></a>

<br>

<img src="assets/real_robot.webp" width="820" alt="RTC and ChunkResume + RTC placing four cubes into a box, from the table and from a rotating turntable, played at 3x speed">

<sub>A real reBot B601 arm runs asynchronous π0.5 with real-time chunking on two tasks: four cubes from the table into a box, and four cubes from a rotating turntable into a box. Within each task, both sides use the same checkpoint, the same queries and the same guidance. ChunkResume additionally shifts the guidance target and the resume index of each new chunk. Played at 3× speed.</sub>

</div>

<br>

> [!TIP]
> **TL;DR.** The observed state of a position-controlled arm lags behind its commanded state, so every new action chunk is planned from a state that the command has already passed. Restarting the new chunk at its first action repeats previously commanded actions at every switch. **ChunkResume** resumes each new chunk at the action that matches the current command. It is a drop-in replacement for the chunk execution loop, with no training and no extra policy query.

<p align="center"><img src="assets/teaser.webp" width="100%" alt="A short and a long execution horizon from the same start, progress regression at each switch, and pooled success"></p>

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

**🔍&nbsp; A mechanism, measured**<br>
On DuoBench, the new ACT chunk starts behind the current command at 88% of switches, by a median of four steps. Scaling the actuator stiffness changes the lag and the regression together.

</td>
<td width="50%" valign="top">

**🧩&nbsp; One rule for every policy**<br>
The same four parameters (`w = 10`, `J = 15`, `c = 6`, `ε = 0.07 rad`) are used for ACT, π0.5 and π0 on two simulated benchmarks.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**📈&nbsp; Higher success than every alternative**<br>
On five bimanual DuoBench tasks, ACT with ChunkResume succeeds in 79 of 250 test episodes, against 62 for the best fixed horizon and 56 for the best prior method.

</td>
<td width="50%" valign="top">

**🤖&nbsp; Works with real-time chunking**<br>
On a real 6-DoF arm with asynchronous π0.5, ChunkResume + RTC releases the last of four cubes 2.1 s sooner than RTC alone in successful trials, and 1.7 s sooner when the cubes ride on a turntable.

</td>
</tr>
</table>

## 🚀 Quick start

```bash
git clone https://github.com/MuQY1818/chunkresume.git && cd chunkresume
pip install -e .              # the method: numpy only
pip install -e ".[lerobot]"   # + LeRobot checkpoints and the LeRobot wrapper
```

**Does your robot regress?** `ChunkResume` replaces the loop that executes a chunk and then queries again. Call `step` once per control step. It queries the policy when a chunk is due, decides whether to switch and where to resume the new chunk, and returns the action to send. Without any calibration, one episode tells you how far each new chunk starts behind the command:

```python
from chunkresume import ChunkResume

executor = ChunkResume(query_every=10, tracked=range(6))  # tracked: joint dims with a measured counterpart
# epsilon defaults to 0.07 rad; for joints in degrees pass epsilon=4.0

executor.reset()
obs = robot.reset()
while not done:
    action = executor.step(lambda: policy(obs), measured=obs["joint_positions"])
    obs = robot.step(action)
print(executor.summary())
```

`python examples/quickstart.py` runs the same loop on a toy arm that lags four steps and prints

```console
restart, query every 10 steps         500 steps    50 queries
restart, query every 50 steps         328 steps     7 queries
ChunkResume, query every 10 steps     307 steps    31 queries

307 steps | 31 queries | 31 switches | plan 29, first 1, track 1 | regression median 4.0 steps (100% of queries > 0) | tracking lag median 4.0 steps
```

**With LeRobot.** `ChunkResumePolicy` replaces `policy.select_action` and leaves the preprocessor and postprocessor of the loop as they are. It works with policies that implement `predict_action_chunk` (ACT, π0, π0.5, SmolVLA, and Diffusion with `n_obs_steps=1`) and reads the normalization from the checkpoint, given as a local directory or a Hub repo id.

```python
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from chunkresume.lerobot import ChunkResumePolicy

policy = ACTPolicy.from_pretrained(repo_id)
preprocessor, postprocessor = make_pre_post_processors(policy.config, repo_id)
runner = ChunkResumePolicy.from_pretrained(policy, repo_id, query_every=10, tracked=range(6))  # degrees: epsilon=4.0

runner.reset()
while not done:
    action = postprocessor(runner.select_action(preprocessor(observation)))  # was policy.select_action
    observation = robot.step(action)
print(runner.summary())
```

**On NVIDIA and Moore Threads GPUs.** The executor itself runs on the CPU in numpy and costs about 0.15 ms per query. `ChunkResumePolicy` returns each action on the device of the policy output, so the policy can stay on any PyTorch device. For a Moore Threads GPU, install the PyTorch build and [torch_musa](https://github.com/MooreThreads/torch_musa) of the MUSA SDK and move the policy as usual:

```python
import torch_musa  # registers the "musa" device

policy = ACTPolicy.from_pretrained(repo_id).to("musa")  # or "cuda"
```

<details>
<summary><b>What your robot needs to provide, and the parameters</b></summary>
<br>

| | |
|---|---|
| `policy(obs)` | one chunk of shape `[chunk_length, action_dim]` of **absolute** joint targets |
| `measured` | the measured joint positions, in the same units as the actions, either in the action layout or only the `tracked` dimensions |
| `tracked` | the action dimensions that are joint positions with a measured counterpart; grippers are usually left out |
| `epsilon` | tracking threshold in the units of the tracked joints. The default `0.07` is in **radians**; for joints in degrees use about `4.0` |
| `motion_unit` | `u`, the median step between consecutive actions in the normalized action space. Left out, it is estimated online from the chunks received; to reproduce the paper, pass the value calibrated on recorded chunks with `chunkresume.motion_unit(chunks, normalizer)` |
| `normalizer` | the action normalization of the policy, read from a LeRobot checkpoint with `chunkresume.lerobot.action_normalizer` or built with `MeanStd` / `Quantiles` (`Identity` uses raw units) |

`executor.decisions` records every query: whether it switched, why, the resume index and the estimated regression and lag.

</details>

### When it helps

- The policy outputs **absolute joint-position targets** that position-controlled joints follow with a lag. Relative or delta actions (for example the end-effector deltas of LIBERO), velocity and torque commands are not supported.
- Chunks are longer than the execution horizon. ChunkResume searches regressions up to `J = 15` steps, so chunks of at least `s + J` actions leave room to resume; with shorter chunks it switches more often because the current chunk runs out.
- The measured joint positions are available at every control step.
- Inference is synchronous in this package. The paper also combines ChunkResume with real-time chunking under asynchronous inference; that implementation is part of our robot stack and not of this release.

## 🧩 How it works

<p align="center"><img src="assets/method.webp" width="100%" alt="ChunkResume overview"></p>

<sub>The diagram uses the paper's notation: `i` for the next action index, `H` for chunk length, `λ̂` for the tracking lag, and `D(δ̂)/u` for the normalized plan residual compared against `c`. In the code, `Decision.r_plan` is unscaled and compared against `c * motion_unit`.</sub>

At each query, with `p` the index of the next action of the current chunk, ChunkResume runs two time-delay estimates.

| Alignment | Slides | Shift | Residual |
|---|---|---|---|
| **chunk** | the new chunk along the current chunk (normalized actions) | regression `δ` | `r_plan` |
| **tracking** | the last `w` commands along the measured joints | lag `ℓ` | `r_track` |

The resume index follows from the first rule that applies.

| Condition | Resume index | `Decision.reason` |
|---|---|---|
| fewer than `s` actions of the current chunk are left | `clip(δ, 0, J)` | `forced` |
| `r_track > ε`: tracking loss (e.g., under a heavy load) | `clip(δ, 0, ℓ + 1)` | `track` |
| `r_plan > c·u`: plan change | `clip(δ, 0, J)` | `plan` |
| otherwise: the new chunk only repeats the current one | keep the current chunk | `keep` |

Every query is recorded in `executor.decisions` together with the estimates behind it, so you can see on your own robot why each switch happened.

<details>
<summary><b>Why does a restart repeat commanded actions?</b></summary>
<br>

The policy is queried with the observed arm state, and a position actuator reaches a command only a few control steps after it was sent. The new chunk is therefore planned from where the arm *is*, while the command has already moved on. Its first actions repeat movement that was already commanded, so restarting it sets the progress back by the tracking lag. A short horizon pays this at every switch, which is why it can be slower than a long one even at zero inference latency. Resuming at the regression `δ` keeps the progress, and the tracking check makes sure that the arm can actually follow before the command runs ahead.

</details>

## 📊 Results

Successes within the benchmark step limit on test seeds, out of 250 episodes per policy (five DuoBench tasks × 50).

| Method | ACT | π0.5 |
|---|:-:|:-:|
| Short horizon (restart every 10 / 15 steps) | 43 | 37 |
| Mid horizon (30) | 62 | 46 |
| Long horizon (100 / 50) | 54 | 47 |
| Best of PACE, ChunkTrust, AAC, TDHD, AutoHorizon, DVAC | 56 | 49 |
| **ChunkResume** | **79** | **55** |

With asynchronous inference (π0.5, delay of six steps), ChunkResume + RTC succeeds in 70 episodes, against 61 for RTC alone. On ALOHA with the released checkpoints, restarting every 10 steps succeeds in 9 of 200 Transfer Cube episodes with ACT and in 115 with π0, against 156 and 143 with ChunkResume. The paper reports the per-task table, paired confidence intervals, ablations and the ALOHA benchmark.

<details>
<summary><b>The five DuoBench tasks</b></summary>
<br>
<p align="center"><img src="assets/tasks.webp" width="100%" alt="The five bimanual DuoBench tasks"></p>
</details>

<details>
<summary><b>Real robot: in both tasks the new chunk falls behind less, and every cube takes less time</b></summary>
<br>
<p align="center"><img src="assets/real_results.webp" width="100%" alt="Real-robot results of RTC and ChunkResume + RTC"></p>
</details>

## 🔁 Reproduce the paper

[`benchmarks/`](benchmarks) reproduces the synchronous simulation experiments with the paper checkpoints, seeds and calibrated constants: the main comparison on DuoBench (Table 3), the ALOHA table (Table 4) and the ablation. It needs its own environment (Linux with EGL, an NVIDIA GPU with CUDA or a Moore Threads GPU with MUSA, DuoBench or gym-aloha), described in [`benchmarks/README.md`](benchmarks/README.md) together with the command of every table row.

```bash
python -m benchmarks.run --task transfer_gate --policy act --method chunkresume
python -m benchmarks.run --task transfer_gate --policy act --method fixed:100
python -m benchmarks.run --task carry_pot --policy pi05 --method chunkresume --tokenizer unsloth/gemma-2b
python -m benchmarks.run --task carry_pot --policy act --method chunkresume::c=0   # an ablation variant
python -m benchmarks.run --task transfer_gate --policy act --method chunkresume --device musa   # Moore Threads GPU
python -m benchmarks.summarize results/
```

The six prior methods are ported in [`benchmarks/baselines`](benchmarks/baselines), and the tests check each port, and ChunkResume itself, step by step against the implementation behind the paper. The restored-state experiments, the changed actuator gains, asynchronous inference and the real-robot runs are not part of this release.

## 📂 Repository layout

```
chunkresume/        the method (numpy only)
  executor.py       FixedHorizon and ChunkResume executors
  alignment.py      the two time-delay estimates
  normalize.py      LeRobot MEAN_STD / QUANTILES action normalization
  calibrate.py      motion unit u
  lerobot.py        LeRobot checkpoint normalizers and the ChunkResumePolicy wrapper
benchmarks/         DuoBench and ALOHA evaluation of the paper, with the six baselines
examples/           a dependency-free demonstration of progress regression
tests/              unit tests and step-by-step comparisons with the paper's implementation
```

## 📝 Citation

```bibtex
@article{bu2026resume,
  title   = {Resume, Don't Restart: Replanning without Progress Regression in Action-Chunked Robot Policies},
  author  = {Bu, Weijue and Zhang, Jingfeng and Wang, Jilong and Lyu, Qiheng and Ma, Xingjun},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## 🙏 Acknowledgements

We build on [DuoBench](https://huggingface.co/RobotControlStack), [LeRobot](https://github.com/huggingface/lerobot), [OpenPI](https://github.com/Physical-Intelligence/openpi) and [gym-aloha](https://github.com/huggingface/gym-aloha), and we thank their authors for releasing code and checkpoints.

<div align="center">
<br>
<sub>Released under the <a href="LICENSE">Apache 2.0 license</a>.</sub>
</div>
