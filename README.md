<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.png">
  <img src="assets/banner_light.png" width="540" alt="ChunkResume">
</picture>

<h3>Resume, Don't Restart:<br>Replanning without Progress Regression in Action-Chunked Robot Policies</h3>

[Weijue Bu](https://github.com/MuQY1818)<sup>1,2</sup> &nbsp;·&nbsp; Jingfeng Zhang<sup>1,2†</sup> &nbsp;·&nbsp; Jilong Wang<sup>3</sup> &nbsp;·&nbsp; Qiheng Lyu<sup>3</sup> &nbsp;·&nbsp; Xingjun Ma<sup>1,2</sup>

<sup>1</sup>Institute of Trustworthy Embodied AI, Fudan University &nbsp;&nbsp; <sup>2</sup>Shanghai Key Laboratory of Multimodal Embodied AI &nbsp;&nbsp; <sup>3</sup>Moore Threads Academy

<sup>†</sup>Corresponding to Jingfeng Zhang <a href="mailto:zjf@fudan.edu.cn">&lt;zjf@fudan.edu.cn&gt;</a>

<p>
<img src="https://img.shields.io/badge/python-3.10+-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
<img src="https://img.shields.io/badge/PyTorch-CUDA_%7C_MUSA-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch on CUDA and MUSA">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-2e8b57?style=flat-square" alt="Apache 2.0"></a>
</p>

<a href="https://arxiv.org/abs/2612.46317"><b>arXiv</b></a> &nbsp;•&nbsp;
<a href="https://arxiv.org/pdf/2612.46317"><b>PDF</b></a> &nbsp;•&nbsp;
<a href="https://muqy1818.github.io/chunkresume/"><b>Project page</b></a> &nbsp;•&nbsp;
<a href="#quick-start"><b>Quick start</b></a> &nbsp;•&nbsp;
<a href="#how-it-works"><b>How it works</b></a> &nbsp;•&nbsp;
<a href="#results"><b>Results</b></a> &nbsp;•&nbsp;
<a href="#reproducing-the-paper"><b>Reproduce</b></a> &nbsp;•&nbsp;
<a href="#citation"><b>Citation</b></a>

<br>

<img src="assets/real_robot.webp" width="820" alt="RTC and ChunkResume + RTC placing four cubes into a box, from the table and from a rotating turntable, played at 3x speed">

<sub>A real reBot B601 arm runs asynchronous π0.5 with real-time chunking (RTC) on two tasks: four cubes from the table into a box, and four cubes from a rotating turntable into a box. Within each task, both methods use the same checkpoint, the same query rate and the same guidance settings. ChunkResume additionally shifts the guidance target and the resume index of each new chunk. Played at 3× speed.</sub>

</div>

<br>

The observed state of a position-controlled arm lags behind its commanded state, so every new action chunk is planned from a state that the command has already passed. Restarting the new chunk at its first action repeats previously commanded actions at every switch. **ChunkResume** resumes each new chunk at the action that matches the current command. It replaces the chunk execution loop and needs no training and no extra policy query.

<p align="center"><img src="assets/teaser.webp" width="100%" alt="A short and a long execution horizon from the same start, progress regression at each switch, and pooled success"></p>

## Highlights

- **The mechanism, measured.** In placement runs of ACT on DuoBench that replan every 10 control steps, the new chunk starts behind the current chunk at 88% of 3165 switches, by a median of four control steps. Scaling the actuator stiffness changes the tracking lag, and the regression follows it.
- **One setting for every policy.** The same parameters (`w = 10`, `J = 15`, `c = 6`, `ε = 0.07 rad`) are used for ACT and π0.5 on DuoBench and for ACT and π0 on ALOHA.
- **Higher success.** On five bimanual DuoBench tasks, ACT with ChunkResume succeeds in 79 of 250 test episodes, against 62 for the best fixed horizon and 56 for the best prior method.
- **Combines with real-time chunking.** On a real 6-DoF arm with asynchronous π0.5, ChunkResume + RTC releases the last of four cubes 2.1 s sooner than RTC alone in successful trials, and 1.7 s sooner when the cubes ride on a turntable.

## Quick start

### 1. Run it without hardware

The method needs only numpy.

```bash
git clone https://github.com/MuQY1818/chunkresume.git && cd chunkresume
pip install -e .
python examples/quickstart.py
```

The example drives a one-joint toy arm that follows its command four steps late and prints

```console
restart, query every 10 steps         500 steps    50 queries
restart, query every 50 steps         328 steps     7 queries
ChunkResume, query every 10 steps     307 steps    31 queries

307 steps | 31 queries | 31 switches | plan 29, first 1, track 1 | regression median 4.0 steps (100% of queries > 0) | tracking lag median 4.0 steps
```

### 2. Put it in your control loop

`ChunkResume` replaces the loop that executes a chunk and then queries again. Call `step` once per control step. It queries the policy when a chunk is due, decides whether to switch and where to resume the new chunk, and returns the action to send. One episode, without any calibration, shows how far each new chunk starts behind the command:

```python
from chunkresume import ChunkResume

executor = ChunkResume(query_every=10, tracked=range(6))  # tracked: joint dims with a measured counterpart
# epsilon defaults to 0.07 rad; for joints in degrees pass epsilon=4.0

executor.reset()
obs = robot.reset()
while not robot.done():  # pseudocode: your episode end condition
    action = executor.step(lambda: policy(obs), measured=obs["joint_positions"])
    obs = robot.step(action)
print(executor.summary())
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

`executor.decisions` records every query: whether it switched, why, the resume index and the estimates behind it.

</details>

### 3. With LeRobot

```bash
pip install -e ".[lerobot]"
```

This extra adds only `safetensors` and `huggingface_hub`, which read the checkpoint normalization. It does not install PyTorch or LeRobot. Install the PyTorch build for your GPU first and then [LeRobot](https://github.com/huggingface/lerobot).

`ChunkResumePolicy` replaces `policy.select_action` and leaves the preprocessor and postprocessor of the loop as they are. It works with policies that implement `predict_action_chunk` (ACT, π0, π0.5, SmolVLA, and Diffusion with `n_obs_steps=1`) and reads the normalization from the checkpoint, given as a local directory or a Hub repo id.

```python
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from chunkresume.lerobot import ChunkResumePolicy

policy = ACTPolicy.from_pretrained(repo_id)
preprocessor, postprocessor = make_pre_post_processors(policy.config, repo_id)
runner = ChunkResumePolicy.from_pretrained(policy, repo_id, query_every=10, tracked=range(6))  # degrees: epsilon=4.0

runner.reset()
while not robot.done():  # pseudocode: your episode end condition
    action = postprocessor(runner.select_action(preprocessor(observation)))  # was policy.select_action
    observation = robot.step(action)
print(runner.summary())
```

### 4. NVIDIA (CUDA) and Moore Threads (MUSA) GPUs

The executor runs on the CPU in numpy (about 0.15 ms per query on one laptop CPU core). The policy and its preprocessor stay on the GPU, and `ChunkResumePolicy` returns each action on the device of the policy output. The policy and the preprocessor have to use the same device.

**CUDA.** LeRobot loads the weights on the `device` saved in the checkpoint config, usually `cuda`, and the saved preprocessor moves inputs to the same device. The example above needs no change.

**MUSA.** Use an environment that already has the PyTorch and [torch_musa](https://github.com/MooreThreads/torch_musa) builds of your MUSA SDK, and keep them when installing LeRobot:

```bash
python -c "import torch, torch_musa; print(torch.musa.is_available())"   # True
python - > musa-constraints.txt <<'PY'   # pin the installed builds, wheels installed from a local path included
import re
from importlib.metadata import distributions
pins = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d.version for d in distributions()}
for name in ("torch", "torchvision", "torch-musa"):   # torch-musa also matches torch_musa; torchvision is skipped if absent
    if name in pins:
        print(f"{name}=={pins[name]}")
PY
pip install lerobot -c musa-constraints.txt
```

LeRobot does not load weights onto `musa` directly. Load them on the CPU, move the policy, and point the saved preprocessor at the same device:

```python
import torch_musa  # registers the "musa" device
from lerobot.configs.policies import PreTrainedConfig

config = PreTrainedConfig.from_pretrained(repo_id)
config.device = "cpu"
policy = ACTPolicy.from_pretrained(repo_id, config=config).to("musa").eval()
config.device = "musa"
preprocessor, postprocessor = make_pre_post_processors(
    config, repo_id, preprocessor_overrides={"device_processor": {"device": "musa"}}
)
```

`benchmarks/policies.py` loads the paper checkpoints in the same way.

### 5. Evaluate one episode

The evaluation code lives in `benchmarks/`, which is not part of the installed package, so run it from the root of the source tree after setting up its environment ([`benchmarks/README.md`](benchmarks/README.md)):

```bash
python -m benchmarks.run --task transfer_gate --policy act --method chunkresume --episodes 1
python -m benchmarks.summarize results/
```

The first command downloads the paper checkpoint, runs test seed 2200 and appends one row to `results/act/transfer_gate/chunkresume.jsonl`.

### When it helps

- The policy outputs **absolute joint-position targets** that position-controlled joints follow with a lag. Relative or delta actions (for example the end-effector deltas of LIBERO), velocity and torque commands are not supported.
- Chunks are longer than the execution horizon. ChunkResume searches regressions up to `J = 15` steps, so chunks of at least `s + J` actions leave room to resume; with shorter chunks it switches more often because the current chunk runs out.
- The measured joint positions are available at every control step.
- The package assumes synchronous inference. The [asynchronous benchmark](benchmarks/asynchronous) emulates fixed inference delays and includes real-time chunking (RTC) for π0.5.

## How it works

<p align="center"><img src="assets/method.webp" width="100%" alt="ChunkResume overview"></p>

<sub>The figure uses the paper's notation: `i` is the next action index, `H` the chunk length, `δ̂` the estimated chunk lag from chunk alignment, `λ̂` the estimated tracking lag from tracking alignment, and `r_plan = min D(σ)/u` the plan residual in units of the motion unit `u`, compared against `c`. In the code, `Decision.r_plan` is not normalized and is compared against `c * motion_unit`, and `Decision.lag` holds `λ̂`.</sub>

For each new chunk, with `i` the index of the next action of the current chunk, ChunkResume first computes four quantities from two time-delay estimates.

| Alignment | Slides | Best shift | Residual |
|---|---|---|---|
| **chunk** | the new chunk along the current chunk (normalized actions) | estimated chunk lag `δ̂` (`Decision.delta`) | plan residual `r_plan` |
| **tracking** | the last `w` commands along the measured joints | estimated tracking lag `λ̂` (`Decision.lag`) | tracking residual `r_track` |

It then switches at the first condition that holds, which also gives the resume index.

| Condition | Resume index | `Decision.reason` |
|---|---|---|
| fewer than `s` actions of the current chunk are left | `clip(δ̂, 0, J)` | `forced` |
| `r_track > ε`: tracking loss (e.g., under a heavy load) | `clip(δ̂, 0, λ̂ + 1)` | `track` |
| `r_plan > c·u`: plan change | `clip(δ̂, 0, J)` | `plan` |
| otherwise: the new chunk only repeats the current one | keep the current chunk | `keep` |

<details>
<summary><b>Why does a restart repeat commanded actions?</b></summary>
<br>

The policy is queried with the observed arm state, and a position actuator reaches a command only a few control steps after it was sent. The new chunk is therefore planned from where the arm *is*, while the command has already moved on. Its first actions repeat movement that was already commanded, so restarting it sets the progress back. A short horizon pays this at every switch, which is why it can be slower than a long one even at zero inference latency. Resuming at the estimated chunk lag `δ̂` keeps the progress, and the tracking check keeps the command from running ahead of an arm that cannot follow.

</details>

## Results

### Simulation: DuoBench

Successes within the benchmark step limit on test seeds 2200–2249, 50 episodes per task and 250 in total. Best total in bold.

**ACT**

| Method | carry_pot | transfer_gate | transfer_cube | hinge_chest | spring_door | Total |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Short horizon (`s = 10`) | 27 | 0 | 1 | 5 | 10 | 43 |
| Mid horizon (`s = 30`) | 27 | 8 | 6 | 7 | 14 | 62 |
| Long horizon (`s = 100`) | 13 | 9 | 8 | 9 | 15 | 54 |
| PACE | 28 | 4 | 4 | 5 | 15 | 56 |
| ChunkTrust | 14 | 5 | 8 | 9 | 14 | 50 |
| AAC | 25 | 2 | 6 | 8 | 10 | 51 |
| TDHD | 27 | 0 | 4 | 6 | 13 | 50 |
| **ChunkResume** | 33 | 16 | 6 | 5 | 19 | **79** |

**π0.5**

| Method | carry_pot | transfer_gate | transfer_cube | hinge_chest | spring_door | Total |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Short horizon (`s = 15`) | 23 | 0 | 1 | 9 | 4 | 37 |
| Mid horizon (`s = 30`) | 17 | 8 | 5 | 12 | 4 | 46 |
| Long horizon (`s = 50`) | 13 | 11 | 4 | 13 | 6 | 47 |
| PACE | 22 | 0 | 1 | 11 | 4 | 38 |
| ChunkTrust | 22 | 9 | 2 | 12 | 4 | 49 |
| AAC | 16 | 0 | 0 | 4 | 0 | 20 |
| TDHD | 25 | 0 | 0 | 6 | 0 | 31 |
| AutoHorizon | 22 | 1 | 1 | 13 | 3 | 40 |
| DVAC | 22 | 1 | 2 | 2 | 3 | 30 |
| **ChunkResume** | 19 | 11 | 5 | 15 | 5 | **55** |

### Real robot

Asynchronous π0.5 on a 6-DoF arm, 30 trials per method and task. "Last release" is the mean time at which the last of four cubes is released in successful trials, and "behind" is the mean number of control steps by which the new chunk trails the current chunk 12 actions after a switch.

| Task | Method | Success | Last release (s) | Behind (steps) |
|---|---|:-:|:-:|:-:|
| Cube | RTC | 18/30 | 28.0 | 1.6 |
| | **ChunkResume + RTC** | **24/30** | **25.9** | **0.4** |
| Turntable | RTC | 25/30 | 25.0 | 1.6 |
| | **ChunkResume + RTC** | **26/30** | **23.3** | **0.5** |

The time saved is significant in both tasks (Mann-Whitney U test, p < 0.001). The success rates do not differ significantly.

### Asynchronous inference and ALOHA

With asynchronous π0.5 and a latency of six control steps, ChunkResume + RTC succeeds in 70 episodes against 61 for RTC alone. On ALOHA Transfer Cube with the released checkpoints, restarting every 10 steps succeeds in 9 of 200 episodes with ACT and in 115 with π0, against 156 and 143 with ChunkResume. The paper gives paired confidence intervals, the ablation and both ALOHA tasks.

<details>
<summary><b>The five DuoBench tasks</b></summary>
<br>
<p align="center"><img src="assets/tasks.webp" width="100%" alt="The five bimanual DuoBench tasks"></p>
</details>

<details>
<summary><b>Real robot: regression and time per cube in both tasks</b></summary>
<br>
<p align="center"><img src="assets/real_results.webp" width="100%" alt="Real-robot results of RTC and ChunkResume + RTC"></p>
</details>

## Reproducing the paper

[`benchmarks/`](benchmarks) reproduces the synchronous simulation experiments with the paper checkpoints, seeds and calibrated constants: the main DuoBench comparison (Table 3), the ALOHA table (Table 5) and the ablation. It needs Linux with EGL rendering, an NVIDIA GPU with CUDA or a Moore Threads GPU with MUSA, and DuoBench or gym-aloha. [`benchmarks/README.md`](benchmarks/README.md) describes the environment and gives the command of every table row. Run the commands from the root of the source tree.

```bash
python -m benchmarks.run --task transfer_gate --policy act --method chunkresume
python -m benchmarks.run --task transfer_gate --policy act --method fixed:100
python -m benchmarks.run --task carry_pot --policy pi05 --method chunkresume --tokenizer unsloth/gemma-2b
python -m benchmarks.run --task carry_pot --policy act --method chunkresume::c=0   # an ablation variant
python -m benchmarks.run --task transfer_gate --policy act --method chunkresume --device musa --episodes 1
python -m benchmarks.summarize results/
```

`--device` (`auto`, `cuda[:i]`, `musa[:i]`, `cpu`) applies to ACT and π0.5, and each JSONL row records the resolved device. π0 runs in [OpenPI](https://github.com/Physical-Intelligence/openpi) on JAX and does not accept `--device`.

The tests compare ChunkResume and the [six baseline ports](benchmarks/baselines) step by step with the implementations used in the paper. Three additional directories cover:

- [Asynchronous DuoBench](benchmarks/asynchronous): ACT and π0.5 with delays of three or six control steps, including RTC and ChunkResume + RTC on π0.5.
- [Restored states](benchmarks/restored): replay from matched ACT states, measure switch lag and completion time, change actuator gains and move the placement mat.
- [Real-robot alignment and runner](benchmarks/real_robot): estimate the RTC shift offline from recent action chunks, or run RTC and ChunkResume + RTC through an optional `macbot[mlx]==0.3.6` adapter.

The additional tests use synthetic inputs. The original state cohorts, trial records and robot control stack are not included.

## Repository layout

```
chunkresume/        the method (numpy only)
  executor.py       FixedHorizon and ChunkResume executors
  alignment.py      the two time-delay estimates
  normalize.py      LeRobot MEAN_STD / QUANTILES action normalization
  calibrate.py      motion unit u
  lerobot.py        LeRobot checkpoint normalizers and the ChunkResumePolicy wrapper
benchmarks/         DuoBench and ALOHA evaluation of the paper, with the six baselines
  asynchronous/     fixed inference latency and RTC
  restored/         ACT replay, interventions and paired analysis
  real_robot/       offline RTC alignment and optional macbot runner
examples/           a dependency-free demonstration of progress regression
tests/              unit tests and step-by-step comparisons with the paper's implementation
```

## Citation

```bibtex
@misc{bu2026resume,
  title         = {Resume, Don't Restart: Replanning without Progress Regression in Action-Chunked Robot Policies},
  author        = {Bu, Weijue and Zhang, Jingfeng and Wang, Jilong and Lyu, Qiheng and Ma, Xingjun},
  year          = {2026},
  eprint        = {2612.46317},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2612.46317},
  url           = {https://arxiv.org/abs/2612.46317}
}
```

## Acknowledgements

We build on [DuoBench](https://huggingface.co/RobotControlStack), [LeRobot](https://github.com/huggingface/lerobot), [OpenPI](https://github.com/Physical-Intelligence/openpi) and [gym-aloha](https://github.com/huggingface/gym-aloha), and we thank their authors for releasing code and checkpoints.

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/teai_dark.png"><img src="assets/teai_light.png" width="300" alt="Institute of Trustworthy Embodied AI, Fudan University"></picture>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/riseai_lab_dark.svg"><img src="assets/riseai_lab_light.svg" width="140" alt="RISE-AI Lab"></picture>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/moore_threads_dark.png"><img src="assets/moore_threads_light.png" width="130" alt="Moore Threads"></picture>
</p>
