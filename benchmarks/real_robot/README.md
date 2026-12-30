# Offline real-robot RTC alignment

`rtc_alignment.py` implements the history-based real-robot variant described in the “Variants of ChunkResume” appendix of [ChunkResume](https://arxiv.org/abs/2612.46317). It requires Python 3.10 or later and has no third-party dependencies. Run the synthetic tests from the repository root with pytest:

```sh
python -m pytest -q tests/test_real_robot.py
ruff check benchmarks/real_robot tests/test_real_robot.py
```

The functions take chunk indices and six arm joint angles in degrees. `guidance_indices` moves the RTC target back by the applied shift and adds that shift to the nominal resume index. `None` denotes insufficient current-chunk coverage for guidance. The history estimator compares up to nine rows starting six actions after nominal entry. It skips near-stationary comparisons and adds the applied shift to the measured residual. The next shift is the rounded median of the last three valid estimates, clipped to `[0, 6]`.

```sh
python - <<'PY'
from benchmarks.real_robot.rtc_alignment import guidance_indices, measure_regression, update_history

current = [(2.0 * step, 0, 0, 0, 0, 0) for step in range(50)]
new = current[7:37]
guidance = guidance_indices(query_index=10, delay=5, sigma=1, current_length=len(current))
if guidance is not None:
    measurement = measure_regression(new, current, guidance)
    history, next_sigma = update_history((1, 3), measurement)
    print(guidance, measurement, history, next_sigma)
PY
```
