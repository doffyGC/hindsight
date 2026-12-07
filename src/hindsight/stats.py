"""Statistics behind the report (spec section 5).

The unit of analysis is the task. For each configuration and task, the valid runs (infra
failures excluded) are Bernoulli trials: the per-task rate is s/n (RE-01), and configurations
are compared by the mean over tasks of the per-task differences (RE-02). Uncertainty comes from
a hierarchical bootstrap (RE-03): resample tasks with replacement, then, inside each sampled
task, resample every configuration's runs with replacement. The same resamples give the
intervals of pass^k (RE-05) and of cost and duration per solved task (RE-09).

Everything is driven by a seeded `random.Random`, so the same data and seed always give the
same numbers (RNF-08).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

CONFIDENCE = 0.95


@dataclass(frozen=True)
class Attempt:
    """One valid run of a configuration on a task."""

    passed: bool
    cost_usd: float | None = None
    duration_ms: int | None = None


# One task: configuration id -> its valid attempts.
TaskRuns = dict[str, list[Attempt]]
Statistic = tuple[str, str]  # (configuration id, metric)


@dataclass(frozen=True)
class Interval:
    estimate: float | None
    low: float | None
    high: float | None
    undefined: int = 0  # resamples where the statistic could not be computed

    def as_dict(self) -> dict:
        return {
            "estimate": _round(self.estimate),
            "low": _round(self.low),
            "high": _round(self.high),
        }


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of the chance that k fresh attempts all pass (RE-05); needs n >= k."""
    if n < k:
        raise ValueError(f"pass^{k} needs at least {k} attempts, got {n}")
    return math.comb(c, k) / math.comb(n, k)


def verdict(interval: Interval) -> str:
    """RE-04: better or worse only when the whole interval is on one side of zero."""
    if interval.low is None or interval.high is None:
        return "inconclusive"
    if interval.low > 0:
        return "better"
    if interval.high < 0:
        return "worse"
    return "inconclusive"


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def summarize(
    sample: Sequence[TaskRuns], configurations: Sequence[str], reference: str | None, k: int
) -> dict[Statistic, float | None]:
    """Every statistic of the report for one (original or resampled) set of tasks."""
    out: dict[Statistic, float | None] = {}
    rates: dict[str, list[float | None]] = {}
    for config in configurations:
        per_task: list[float | None] = []
        pass_k: list[float] = []
        cost = duration = 0.0
        runs = solved = 0
        for task in sample:
            attempts = task.get(config) or []
            if not attempts:
                per_task.append(None)
                continue
            successes = sum(1 for a in attempts if a.passed)
            per_task.append(successes / len(attempts))
            if len(attempts) >= k:
                pass_k.append(pass_hat_k(len(attempts), successes, k))
            runs += len(attempts)
            solved += successes
            cost += sum(a.cost_usd or 0.0 for a in attempts)
            duration += sum(a.duration_ms or 0 for a in attempts)
        rates[config] = per_task
        out[(config, "pass_rate")] = _mean([r for r in per_task if r is not None])
        out[(config, "pass_k")] = _mean(pass_k)
        out[(config, "cost_per_run")] = cost / runs if runs else None
        out[(config, "cost_per_solve")] = cost / solved if solved else None
        out[(config, "seconds_per_solve")] = duration / 1000 / solved if solved else None
    if reference is not None:
        for config in configurations:
            if config == reference:
                continue
            diffs = [
                b - a
                for a, b in zip(rates[reference], rates[config], strict=True)
                if a is not None and b is not None
            ]
            out[(config, "delta")] = _mean(diffs)
    return out


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def resample(tasks: Sequence[TaskRuns], rng: random.Random) -> list[TaskRuns]:
    """One hierarchical resample (RE-03): tasks with replacement, then runs within each."""
    picked = [tasks[rng.randrange(len(tasks))] for _ in tasks]
    return [
        {config: rng.choices(attempts, k=len(attempts)) for config, attempts in task.items()}
        for task in picked
    ]


def bootstrap(
    tasks: Sequence[TaskRuns],
    statistic: Callable[[Sequence[TaskRuns]], dict[Statistic, float | None]],
    resamples: int,
    seed: int,
) -> dict[Statistic, Interval]:
    """Point estimates and 95% percentile intervals for every statistic."""
    point = statistic(tasks)
    draws: dict[Statistic, list[float]] = {key: [] for key in point}
    rng = random.Random(seed)
    if tasks:
        for _ in range(resamples):
            for key, value in statistic(resample(tasks, rng)).items():
                if value is not None and key in draws:
                    draws[key].append(value)
    alpha = (1 - CONFIDENCE) / 2
    intervals = {}
    for key, estimate in point.items():
        values = sorted(draws[key])
        if estimate is None or not values:
            intervals[key] = Interval(estimate, None, None, resamples - len(values))
            continue
        intervals[key] = Interval(
            estimate,
            _percentile(values, alpha),
            _percentile(values, 1 - alpha),
            resamples - len(values),
        )
    return intervals
