# Benchmarks

This directory reproduces the simulation experiments of the paper: five bimanual
DuoBench tasks (ACT and π0.5) and two ALOHA tasks (ACT and π0). The method
itself is the `chunkresume` package; everything here is evaluation code.

| File | Content |
|---|---|
| `envs.py` | DuoBench and gym-aloha behind one interface |
| `policies.py` | ACT and π0.5 (LeRobot), π0 (OpenPI), with reproducible pi0.5 noise |
| `methods.py` | build an executor from a method name |
| `paper.py` | checkpoints, revisions, query intervals and motion units of the paper |
| `baselines/` | the six adaptive-horizon methods of Table I |
| `run.py` | run one method on one task |
| `summarize.py` | success counts, queries per episode and paired intervals |

## Setup

DuoBench needs Linux with EGL rendering. We used Ubuntu 24.04, Python 3.12, CUDA 12.8.

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0 torchcodec==0.10.0
pip install -r benchmarks/requirements-duobench.txt
pip install --no-deps duobench==0.1.2 rcs-core==0.7.3
pip install -e .
```

DuoBench downloads its scene assets on first import. The ACT and π0.5 checkpoints
are downloaded from Hugging Face at the revisions in `paper.py`. π0.5 names the
gated PaliGemma repository for its tokenizer; pass a local copy of the Gemma
tokenizer with `--tokenizer`.

For ALOHA, `pip install -r benchmarks/requirements-aloha.txt`. π0 runs in
[OpenPI](https://github.com/Physical-Intelligence/openpi); set
`PI0_ALOHA_CHECKPOINT` to the `pi0_aloha_sim` checkpoint.

## Protocol

Episodes use the benchmark step limit of each task (`envs.py`) and continue for
300 more steps, so that a slow success and a failure can be told apart. A
success counts only within the step limit. Seeds 2200–2249 are the held-out
seeds of Table I. π0.5 draws the noise of query `i` of episode `seed` from a
generator seeded with `seed * 1000003 + i`, so every method sees the same chunk
at the same query.

## Table I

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

> **Status.** PACE and the four ACT rows are ported and match the paper's
> implementation step for step. The pi0.5 versions of ChunkTrust, AAC and TDHD,
> and AutoHorizon and DVAC, read the denoising process of pi0.5 and are still
> being ported.

The prior methods use the parameters of their papers or our calibration on
separate seeds, stored in `baselines/`. On ACT, ChunkTrust, AAC and TDHD are our
adaptations: ACT has no denoising steps, so AAC samples the CVAE latent and
ChunkTrust uses the inter-chunk evidence only.

## ALOHA

```bash
python -m benchmarks.run --task aloha_transfer_cube --policy act --method chunkresume:10 --seed 1000 --episodes 200 --extra-steps 0
python -m benchmarks.run --task aloha_transfer_cube --policy pi0 --method chunkresume:10 --seed 1000 --episodes 200 --extra-steps 0
```

`chunkresume:<s>` and `fixed:<s>` sweep the query interval.
