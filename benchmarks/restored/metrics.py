"""Paired phase-pass, actuator-lag and pad-response scores."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from benchmarks.envs import DUOBENCH_TASKS

from .replay import EXTRA_STEPS, PAD_DELAY, conditions


def pass_counts(rows: list[dict], limit: int) -> dict:
    return {
        "points": len(rows),
        "original": sum(r["completion"] is not None and r["step"] + r["completion"] <= limit for r in rows),
        "extended": sum(
            r["completion"] is not None and r["step"] + r["completion"] <= limit + EXTRA_STEPS for r in rows
        ),
    }


def tracking_lag(command, measured) -> float | None:
    """Mean joint L2 distance at lags 0–15, with a quadratic substep estimate."""
    command, measured = np.asarray(command), np.asarray(measured)
    if len(command) != len(measured):
        raise ValueError("command and measured traces must have the same length")
    if len(command) <= 15:
        return None
    error = [np.linalg.norm(measured[lag:] - command[: len(command) - lag], axis=1).mean() for lag in range(16)]
    lag = int(np.argmin(error))
    if 0 < lag < 15:
        left, centre, right = error[lag - 1 : lag + 2]
        curvature = left - 2 * centre + right
        if curvature > 0:
            return float(lag + 0.5 * (left - right) / curvature)
    return float(lag)


def effective_regression(short, long, a: int = 10, b: int = 100) -> float | None:
    """Minimize the paper's squared log-ratio loss for two horizons."""
    short, long = np.asarray(short), np.asarray(long)
    if short.size == 0:
        return None
    # The best common log ratio is the sample mean, projected onto the feasible interval.
    log_ratio = np.mean(np.log(short / long))
    if log_ratio <= 0:
        return 0.0
    upper = a - 1e-3
    if log_ratio >= np.log((1 - upper / b) / (1 - upper / a)):
        return upper
    inverse_ratio = np.exp(-log_ratio)
    return float(-np.expm1(-log_ratio) / (1 / a - inverse_ratio / b))


def time_scores(arms: dict, fit_short: int, *, curve: bool = False) -> dict:
    """Use held-out successes for eligibility only. Resample whole points for the CI."""
    horizons = (10, 20, 30, 100) if curve else (fit_short, 30, 100)
    times = np.array([[r["completion"] for r in arms[f"s{s}"]] for s in horizons], dtype=float)
    times = times[:, np.isfinite(times).all(axis=0)]
    n = times.shape[1]
    report = {"fit_horizons": [fit_short, 100], "fit_points": n}
    if not n:
        return report
    short, long = times[horizons.index(fit_short)], times[-1]
    delta = effective_regression(short, long, fit_short)
    rng = np.random.default_rng(0)
    boot = [effective_regression(short[idx], long[idx], fit_short) for idx in rng.integers(0, n, size=(1000, n))]
    report["effective_regression"] = delta
    report["effective_regression_ci95"] = np.percentile(boot, [2.5, 97.5]).tolist()
    base = long * (1 - delta / 100)
    if curve:
        base = (base + short * (1 - delta / fit_short)) / 2
        report["mean_steps"] = {
            str(s): {
                "measured": float(row.mean()),
                "predicted": float(base.mean() / (1 - delta / s)) if s > delta else None,
            }
            for s, row in zip(horizons, times, strict=True)
        }
    else:
        report["predicted_excess_30_over_100"] = float(np.mean(base / (1 - delta / 30) - long))
        report["measured_excess_30_over_100"] = float(np.mean(times[1] - long))
    return report


def gain_scores(short: list[dict], long: list[dict]) -> dict:
    a = np.array([r["completion"] for r in short], dtype=float)
    b = np.array([r["completion"] for r in long], dtype=float)
    lags = np.array([tracking_lag(r["commands"], r["measured"]) for r in short], dtype=float)
    success = np.isfinite(a) & np.isfinite(b)
    indices = np.random.default_rng(64).integers(0, len(a), size=(2000, len(a)))
    deltas, lag_medians = [], []
    for sample in indices:
        valid = sample[success[sample]]
        if len(valid):
            deltas.append(effective_regression(a[valid], b[valid]))
        valid_lags = lags[sample][np.isfinite(lags[sample])]
        if len(valid_lags):
            lag_medians.append(float(np.median(valid_lags)))
    valid_lags = lags[np.isfinite(lags)]
    return {
        "fit_points": int(success.sum()),
        "effective_regression": effective_regression(a[success], b[success]),
        "effective_regression_ci95": np.percentile(deltas, [2.5, 97.5]).tolist() if deltas else None,
        "lag_points": len(valid_lags),
        "median_tracking_lag": float(np.median(valid_lags)) if len(valid_lags) else None,
        "tracking_lag_ci95": np.percentile(lag_medians, [2.5, 97.5]).tolist() if lag_medians else None,
    }


def pad_response(baseline: list[dict], shifted: list[dict]) -> dict:
    latencies = []
    mismatch = no_move = 0
    switches: list[list[bool]] = [[], []]
    for control, move in zip(baseline, shifted, strict=True):
        if move["pad_move"] is None:
            no_move += 1
            continue
        n = min(len(control["commands"]), len(move["commands"]))
        if n:
            a, b = np.asarray(control["commands"][:n]), np.asarray(move["commands"][:n])
            differs = np.max(np.abs(a - b), axis=1) > 0.05
        else:
            differs = np.empty(0, dtype=bool)
        if differs[:PAD_DELAY].any():
            mismatch += 1
            continue
        detected = np.flatnonzero(differs[PAD_DELAY:])
        latencies.append(int(detected[0]) if detected.size else None)
        queries = [
            next((switch for step, switch in row["queries"] if step >= PAD_DELAY), None) for row in (control, move)
        ]
        if all(query is not None for query in queries):
            for bucket, switched in zip(switches, queries, strict=True):
                bucket.append(switched)
    samples = np.array([np.inf if value is None else value for value in latencies])
    median = np.median(samples) if len(samples) else np.inf
    return {
        "points_compared": len(samples),
        "pre_move_mismatches": mismatch,
        "branches_ended_before_move": no_move,
        "reaction_steps": latencies,
        "median_reaction_steps": float(median) if np.isfinite(median) else None,
        "reaction_cdf": [float(np.mean(samples <= step)) for step in range(151)] if len(samples) else [],
        "first_query_pairs": len(switches[0]),
        "first_query_switch_without_move": float(np.mean(switches[0])) if switches[0] else None,
        "first_query_switch_with_move": float(np.mean(switches[1])) if switches[1] else None,
    }


def summary(rows, suite: str) -> dict:
    grouped = defaultdict(dict)
    for row in rows:
        task, seed, step = row["task"], row["seed"], row["step"]
        group = grouped[task, seed, step]
        if row["condition"] in group:
            raise ValueError(f"duplicate outcome for {(task, seed, step, row['condition'])}")
        group[row["condition"]] = row
    if not grouped:
        raise ValueError("no branch outcomes to score")
    result = {}
    for task in sorted({task for task, _, _ in grouped}):
        names = [condition.name for condition in conditions(suite, task)]
        arms = {name: [] for name in names}
        for key in sorted(key for key in grouped if key[0] == task):
            group = grouped[key]
            if set(group) != set(names):
                raise ValueError(f"{key}: incomplete or incompatible {suite} outcomes")
            for name in names:
                arms[name].append(group[name])
        limit = DUOBENCH_TASKS[task].max_steps
        report = {"phase_passes": {name: pass_counts(arm, limit) for name, arm in arms.items()}}
        if suite == "speed":
            passed = [
                [row["completion"] for row in point]
                for point in zip(arms["short"], arms["long"], arms["resume"], strict=True)
                if all(row["completion"] is not None for row in point)
            ]
            short, long, resume = np.mean(passed, axis=0) if passed else (None, None, None)
            report["matched_completion_steps_mean"] = {"short": short, "long": long, "resume": resume}
            report["matched_points"] = len(passed)
            report["gap_closed"] = float((short - resume) / (short - long)) if passed and short != long else None
        elif suite == "time":
            placement = task == "transfer_gate"
            report["time_model"] = time_scores(arms, 20 if placement else 10)
            lags = [lag for row in arms["s10"] for lag in row["switch_lags"]]
            report["s10_switches"] = {
                "count": len(lags),
                "positive_fraction": float(np.mean(np.asarray(lags) > 0)) if lags else None,
                "median_lag": float(np.median(lags)) if lags else None,
            }
            if placement:
                report["placement_curve"] = time_scores(arms, 20, curve=True)
        elif suite == "gain":
            report["gain"] = {
                name: gain_scores(arms[f"short_{name}"], arms[f"long_{name}"])
                for name in ("kp_half", "default", "kp_double", "kp_kv_double")
            }
            if task == "transfer_gate":
                for name in ("kp_half", "default", "kp_double"):
                    difference = [
                        skip["completion"] - align["completion"]
                        for skip, align in zip(arms[f"skip3_{name}"], arms[f"align_{name}"], strict=True)
                        if skip["completion"] is not None and align["completion"] is not None
                    ]
                    report["gain"][name]["fixed_index_3_minus_alignment_steps"] = difference
        elif suite == "pad":
            report["pad_response"] = {
                f"{name}_{cm}cm": pad_response(arms[f"{name}_0cm"], arms[f"{name}_{cm}cm"])
                for name in ("short", "long", "resume")
                for cm in (14, 20)
            }
        result[task] = report
    return result
