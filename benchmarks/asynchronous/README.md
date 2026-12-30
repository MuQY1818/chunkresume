# Asynchronous DuoBench comparison

This runner implements the asynchronous simulation conditions of
[ChunkResume](https://arxiv.org/abs/2612.46317). Run it from the repository root
in the DuoBench environment described in [the benchmark setup](../README.md).
The runner reuses its simulator adapter, pinned checkpoints and query noise.
Pass `--checkpoint` to use a local checkpoint directory and, for π0.5, pass
`--tokenizer` if the checkpoint's tokenizer is not accessible.

```bash
python -m benchmarks.asynchronous --help
python -m benchmarks.asynchronous --task carry_pot --policy act --delay 3 --method fixed:97
python -m benchmarks.asynchronous --task transfer_gate --policy act --delay 6 --method chunkresume
python -m benchmarks.asynchronous --task hinge_chest --policy pi05 --delay 3 --method rtc
python -m benchmarks.asynchronous --task hinge_chest --policy pi05 --delay 6 --method chunkresume+rtc
python -m benchmarks.summarize results-asynchronous/
```

Use both `--delay 3` and `--delay 6` for each of `carry_pot`, `transfer_gate`,
`transfer_cube`, `hinge_chest`, and `spring_door`. The default episode range is
seeds 2200–2249.

| Policy | `--method` values |
|---|---|
| ACT | `fixed:10`, `fixed:30`, `fixed:97` at \(d=3\) or `fixed:94` at \(d=6\), `chunkresume` |
| π0.5 | `fixed:15`, `chunkresume`, `rtc`, `chunkresume+rtc` |

The first chunk starts immediately at index zero. Subsequent policy calls use
the observation at submission and their results arrive after exactly `d`
simulated control steps. Fixed horizons and RTC switch at index `d`; the
unguided ChunkResume condition runs its switching tests at arrival and searches
through `15 + d` steps. ChunkResume with RTC aligns the first clean estimate
`x - v` at sampling time 1 to the running chunk at submission. The resulting
shift is clipped to the saved chunk history and search range, and capped at
the tracking lag plus one when the tracking residual exceeds 0.07 rad. This
shift moves the RTC guidance target from the first Euler update onward and
changes the entry index to `d + shift`, with one policy query per submission.

Rows are appended under `--out` (default `results-asynchronous`), grouped by
delay, policy and task. `success` applies the task's published step cap;
`success_any` and `steps` allow the same 300-step extension as the synchronous
runner. `queries` counts submissions; `arrivals` includes the initial result
and excludes any query still in flight at termination. Use a new output
directory for independent reruns. The latency is measured in control steps;
`seconds` reports the actual wall-clock episode runtime on the host.

The summary groups runs by policy and delay. It reports ChunkResume minus
each baseline for ACT and each method minus RTC for π0.5. Run the reference
at the same delay, task and seeds to obtain paired intervals and the median
step difference on episodes where both methods succeed.

The offline checks require no simulator, checkpoints, tokenizer or network.
Install PyTorch to include the guided-velocity calculation in the checks.

```bash
python -m pytest -q tests/test_asynchronous.py
ruff check benchmarks/asynchronous tests/test_asynchronous.py
```

The offline checks verify the executor and guidance equations on synthetic
inputs. They do not establish rollout parity or reproduce the reported
success counts.
