# Real-robot RTC alignment

## Offline alignment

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

## Optional macbot 0.3.6 runner

`__main__.py` and `executor.py` adapt `AsyncRTC` to `macbot[mlx]==0.3.6` for running asynchronous π0.5 on a `rebot_b601` setup. Install `macbot[mlx]==0.3.6` in a separate Python 3.12 environment on Apple Silicon.

From the repository root, the default invocation uses fake cameras and a fake arm (still requiring your local seven-output π0.5 `pretrained_model` directory and a matching local macbot YAML config). Pass `--method rtc` to run the RTC baseline:

```sh
python -m benchmarks.real_robot \
  --config /path/to/macbot.yaml \
  --policy /path/to/pretrained_model \
  --method chunkresume+rtc
```

Running on hardware requires explicit `--hardware` and `--gripper` flags pointing to a calibrated binary gripper JSON file. Before starting, verify the camera mapping, joint calibration and limits, and the emergency stop. A local operator must trigger Start. Motion speed is controlled by your macbot config (the paper used `speed=1` with training-matched `top`/`wrist` cameras at 30 Hz). The adapter passes the paper's fixed settings to macbot (`--query-every 15`, `--rtc-schedule exp`, `--rtc-horizon 20`, and `--grip-lead 0.35` s gripper lookahead). `--grip-debounce` defaults to `0.6` s and should match your local calibration.

No checkpoints, configs, robot drivers, or trial data are included in this repository. During the CLI call, the adapter temporarily replaces `macbot.policy.runner.AsyncChunk` and leaves camera capture, gripper conversion, motor limits, and the watchdog to macbot.

Run the deployment unit tests from the repository root:

```sh
python -m pytest -q tests/test_robot_deployment.py
```

These tests use synthetic inputs and fake I/O only. They do not verify real-robot execution or reproduce the paper checkpoints.
