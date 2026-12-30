# Restored-state DuoBench ACT experiments

Run from the repository root after installing the DuoBench evaluation stack in
[`benchmarks/README.md`](../README.md). `--checkpoint` can point to a local ACT
checkpoint; otherwise `capture` and `run` use the matching public paper
checkpoint. `score` needs NumPy and no simulator or checkpoint.

```sh
work=$(mktemp -d)
python -m benchmarks.restored capture --task transfer_gate --seeds 1200 1201 1202 --points "$work/points"
python -m benchmarks.restored run --task transfer_gate --suite speed --points "$work/points" --out "$work/speed.jsonl"
python -m benchmarks.restored score --suite speed "$work/speed.jsonl"
python -m benchmarks.restored run --task transfer_gate --suite time --points "$work/points" --out "$work/time.jsonl"
python -m benchmarks.restored score --suite time "$work/time.jsonl"
python -m benchmarks.restored run --task transfer_gate --suite gain --points "$work/points" --out "$work/gain.jsonl"
python -m benchmarks.restored score --suite gain "$work/gain.jsonl"
python -m benchmarks.restored run --task transfer_gate --suite pad --points "$work/points" --out "$work/pad.jsonl"
python -m benchmarks.restored score --suite pad "$work/pad.jsonl"
python -m pytest -q tests/test_restored.py
```

For co-lift, use `--task carry_pot` when capturing and running `speed`, `time` or
`gain`. Supply the seeds you want to evaluate. A seed yields at most one point:
the first fixed-30 ACT query in placement (stage 3) or co-lift (stage 1) with
30 recorded control steps on either side. Seeds without an eligible query
are skipped. The commands above illustrate regenerating points; the
published cohorts and recorded traces are not bundled. The public ACT
runner and installed simulator may differ numerically from the original
evaluation environment.

Each branch resets to the point's seed, replays its command prefix to rebuild
the simulator and task-stage state, and checks the phase and MuJoCo integration
state before applying any intervention. A branch ends when the environment
ends or it reaches the original limit (523 for placement, 450 for co-lift)
plus 300 steps. The first advance past the restored phase scores a pass;
DuoBench advances the placement phase on box–mat contact.

- `speed`: compares fixed horizons 10 and 100 with ChunkResume queried every
  10 steps, and computes gap closure on three-way passes.
- `time`: fits effective regression at horizons 20 and 100 for placement
  (10 and 100 for co-lift), then predicts the excess at 30 over 100 using
  the long-horizon time. The placement curve also holds out 10 and averages
  the two estimates of the underlying time. Each comparison requires passes
  at all its horizons. The 95% intervals use 1,000 point resamples (seed 0).
  `s10_switches` separately pools all eligible switches, including those
  from unsuccessful runs. It compares ten normalized actions at shifts up
  to 30, excluding the initial query. As in the original offline analysis,
  ties favor the earliest matching row of the old chunk. Positive lag
  means that the new chunk starts behind the current command.
- `gain`: changes arm actuator stiffness by 0.5×, 1×, or 2×, with a fourth
  2× stiffness and 2× damping condition. It reports tracking lag from the
  fixed-10 traces and fits effective regression on paired fixed-10/fixed-100
  passes; the two 95% intervals resample whole points. Placement also compares
  fixed-index-3 resumption with per-query alignment for the stiffness sweep.
- `pad`: shifts the welded mat 14 or 20 cm along world −X before the sixth
  branch action, after that action has been selected. It compares each
  branch's arm commands with its unshifted counterpart at the same offsets.
  Reaction starts at the first joint difference greater than 0.05 rad.
  Pre-move mismatches are counted separately, and no detected reaction stays
  in the CDF denominator.

Protocol: [ChunkResume, arXiv:2612.46317](https://arxiv.org/abs/2612.46317),
restored simulator states, speed and responsiveness, and actuator-gain
intervention.
