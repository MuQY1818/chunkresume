# Benchmarks

This directory covers five bimanual DuoBench tasks (ACT and π0.5), two ALOHA
tasks (ACT and π0), offline RTC alignment, and an optional macbot runner for real-robot experiments. The method
itself is the `chunkresume` package; everything here is evaluation code. The
directory is not installed with the package, so run every command below from the
root of the source tree.

| File | Content |
|---|---|
| `envs.py` | DuoBench and gym-aloha behind one interface |
| `policies.py` | ACT and π0.5 (LeRobot), π0 (OpenPI), with reproducible π0.5 noise |
| `device.py` | device selection: CUDA, MUSA or CPU |
| `pi05_sampler.py` | the π0.5 sampler with the hooks that the π0.5 baselines read |
| `methods.py` | build an executor from a method name |
| `paper.py` | checkpoints, revisions, execution horizons and motion units of the paper |
| `baselines/` | the six adaptive-horizon methods of the main comparison table |
| `run.py` | run one method on one task |
| `summarize.py` | success counts, queries per episode and paired intervals |
| [`asynchronous/`](asynchronous) | DuoBench with fixed inference latency, including RTC |
| [`restored/`](restored) | ACT replay, time model, switch lag, actuator gains and mat perturbations |
| [`real_robot/`](real_robot) | offline history-based RTC alignment and optional macbot runner |

## Setup

DuoBench needs Linux with EGL rendering. We used Ubuntu 24.04, Python 3.12, CUDA 12.8.

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0 torchcodec==0.10.0
pip install -r benchmarks/requirements-duobench.txt
pip install --no-deps duobench==0.1.2 rcs-core==0.7.3
pip install -e .
```

A single episode checks the setup:

```bash
python -m benchmarks.run --task transfer_gate --policy act --method chunkresume --episodes 1
```

Results are appended to `results/<policy>/<task>/<method>.jsonl`. To keep a
repeated run apart from earlier results, point `--out` at a separate directory.

DuoBench downloads its scene assets on first import. To run from a local cache,
set `RCS_PREFIX` and `DUOBENCH_PREFIX` to the two directories that contain the
`assets/` of each package. `get_prefix` in `rcs-core 0.7.3` checks
`assets/scenes/empty_world/scene.xml` under both, and the extracted assets of
DuoBench 0.1.2 usually lack this file. First make sure that the assets of both
versions are fully extracted, then copy this file from the RCS cache to the same
relative path in the DuoBench cache, without overwriting an existing file.
Otherwise every run downloads the assets again. The ACT and π0.5 checkpoints
are downloaded from Hugging Face at the revisions in `paper.py`. π0.5 names the
gated PaliGemma repository for its tokenizer; pass the public copy of the Gemma
tokenizer instead, `--tokenizer unsloth/gemma-2b` (a Hub id or a local path).

### GPU

`--device` selects where ACT and π0.5 run, and each JSONL row records the
resolved device. π0 runs in OpenPI on JAX, so it rejects a PyTorch device. The default `auto` takes an NVIDIA GPU
if CUDA is available, then a Moore Threads GPU if MUSA is available, then the CPU;
`cuda`, `cuda:1`, `musa`, `musa:0` and `cpu` choose one explicitly. The paper's
results were obtained with CUDA.

For a Moore Threads GPU (MUSA), skip the CUDA wheels above. Start from an
environment with the PyTorch and [torch_musa](https://github.com/MooreThreads/torch_musa)
builds that match your MUSA SDK (from the torch_musa release page or the MUSA
PyTorch Docker image), and pass them as constraints so that pip keeps them while
installing the rest:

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
pip install -r benchmarks/requirements-duobench.txt -c musa-constraints.txt
pip install --no-deps duobench==0.1.2 rcs-core==0.7.3
pip install -e .
python -m benchmarks.run --task transfer_gate --policy act --method chunkresume --device musa --episodes 1
```

The checkpoints were saved for CUDA. On other devices `policies.py` loads the
weights on the CPU, moves them to the device and points the LeRobot preprocessor
at it (LeRobot logs a harmless `Device 'cuda' is not available` warning during
the initial CPU load, and π0.5's CPU-to-MUSA transfer takes longer on startup).
`envs.py` also raises MuJoCo's `offwidth`/`offheight` to at least `1280×720`,
because `mjr_resizeOffscreen` is a silent no-op on Moore Threads EGL drivers
when `rcs-core` compiles with its `640×480` default. π0.5 noise is drawn on the
device when its backend provides a seeded generator (true on `torch_musa 2.9.1`)
and on the CPU otherwise.

For ALOHA, `pip install -r benchmarks/requirements-aloha.txt`. π0 runs in
[OpenPI](https://github.com/Physical-Intelligence/openpi); set
`PI0_ALOHA_CHECKPOINT` to the `pi0_aloha_sim` checkpoint.

## Protocol

Episodes use the benchmark step limit of each task (`envs.py`) and continue for
300 more steps, so that a slow success and a failure can be told apart. A
success counts only within the step limit. Seeds 2200–2249 are the test
seeds of the main comparison table. π0.5 draws the noise of query `i` of episode
`seed` from a generator seeded with `(seed * 1000003 + i) mod 2^31`, so all methods
use the same noise at the same query. Their chunks still differ once their
executed actions, and with them the observations, differ.

Simulation and seeding are deterministic, but GPU inference is not bit-exact
across hardware (CUDA or MUSA), drivers or library versions, and can even differ in the last
float32 bit between processes on the same GPU. Such a difference grows in closed
loop, so single episodes can end differently from ours. Success counts over 50
seeds should agree within the paired intervals that `summarize.py` reports.

## Main comparison (Table 3)

One command per cell; repeat for the five tasks `carry_pot transfer_gate
transfer_cube hinge_chest spring_door`.

| Row | ACT | π0.5 |
|---|---|---|
| Short horizon | `--method fixed:10` | `--method fixed:15` |
| Mid horizon | `--method fixed:30` | `--method fixed:30` |
| Long horizon | `--method fixed:100` | `--method fixed:50` |
| PACE | `--method pace` | `--method pace` |
| ChunkTrust | `--method chunktrust` | `--method chunktrust` |
| AAC | `--method aac` | `--method aac` |
| TDHD | `--method tdhd` | `--method tdhd` |
| AutoHorizon | | `--method autohorizon` |
| DVAC | | `--method dvac` |
| ChunkResume | `--method chunkresume` | `--method chunkresume` |

```bash
for task in carry_pot transfer_gate transfer_cube hinge_chest spring_door; do
  python -m benchmarks.run --task $task --policy act --method chunkresume --seed 2200 --episodes 50
done
python -m benchmarks.summarize results/
```

The prior methods use the parameters of their papers or our calibration on
separate seeds; all of them are in `baselines/__init__.py`. Every one restarts each
new chunk at its first action and only chooses how many actions to execute.

On π0.5, AAC, TDHD, ChunkTrust, DVAC and AutoHorizon read the sampling process:
several noise draws, the velocity of every denoising step or the attention of the
action expert. `pi05_sampler.py` re-implements LeRobot's π0.5 sampler with these
hooks, and the executed chunk is the one the hooked sampler returns. On ACT, which
has no denoising steps, ChunkTrust, AAC and TDHD are our adaptations: ChunkTrust
uses the inter-chunk evidence only, AAC samples the CVAE latent, and TDHD perturbs
the observation instead of the noise.

`tests/test_baselines.py` checks every port against the paper's implementation.

## ALOHA

```bash
python -m benchmarks.run --task aloha_transfer_cube --policy act --method chunkresume:10 --seed 1000 --episodes 200 --extra-steps 0
python -m benchmarks.run --task aloha_insertion --policy act --method chunkresume:10 --seed 1000 --episodes 200 --extra-steps 0
python -m benchmarks.run --task aloha_transfer_cube --policy pi0 --method chunkresume:10 --seed 1000 --episodes 200 --extra-steps 0
```

`chunkresume:<s>` and `fixed:<s>` sweep the execution horizon `s`; `--method fixed:100`
(ACT) and `fixed:50` (π0) execute the whole chunk. π0 needs the `openpi` and
`openpi_client` packages of [OpenPI](https://github.com/Physical-Intelligence/openpi).

## Ablation

The four variants of the ablation, on confirmation seeds 3100–3199 of `carry_pot`,
`transfer_gate` and `transfer_cube`. Options after the second colon override the
paper settings of `chunkresume` (see `methods.py`).

| Variant | `--method` |
|---|---|
| Restart at every query | `fixed:10` (ACT), `fixed:15` (π0.5) |
| Resume at every query | `chunkresume::c=0,epsilon=none` |
| ... with the r_track test | `chunkresume::c=0` |
| ChunkResume | `chunkresume` |
| Without the r_track test | `chunkresume::epsilon=none` |
| Fixed resume index | `chunkresume::fixed_index=4` (ACT), `chunkresume::fixed_index=5` (π0.5) |

## Additional experiments

The [asynchronous runner](asynchronous) and [restored-state runner](restored)
use the DuoBench setup above. Run `python -m benchmarks.asynchronous --help`
or `python -m benchmarks.restored --help` for their command-line options.
The latter regenerates evaluation points from seeds you supply. Its `score`
command needs only NumPy. [Real-robot alignment](real_robot) runs offline without a robot driver, and
also includes an optional runner for `macbot[mlx]==0.3.6` (fake I/O by default,
requiring a local π0.5 checkpoint and config). The linked guides include
synthetic checks; these checks do not verify the paper's end-to-end results.
