"""Power analysis by simulation (RE-06, RF-13, RF-14).

How large a difference in pass rate would an experiment with T tasks and k repetitions
detect? We simulate many such experiments and count how often the analysis of the report
calls the better configuration better (the 95% interval of the paired difference is above
zero, RE-03/RE-04). The minimum detectable effect (MDE) is the smallest difference detected
in at least 80% of the simulations.

Each simulated task gets a reference pass rate p, drawn from the pilot: a pilot task picked
at random, then p ~ Beta(successes + 1, failures + 1), which keeps the uncertainty of a pilot
with one or two runs per task. Without a pilot every task has p ~ Uniform(0, 1), which the
plan flags. The other configuration solves the task with probability min(1, p + delta): the
effect is added to every task, and tasks near 100% cannot show all of it, as in reality.

The interval of each simulated experiment uses the normal approximation of the hierarchical
bootstrap of RE-03 (variance between tasks plus the resampling variance of the runs within
them), so that thousands of experiments take seconds instead of hours. Checked against the
real bootstrap on pilot-like data: same power at k = 3 (0.67 vs 0.67, 97% of decisions
agree); at k = 1 the approximation is optimistic by about 8 points of power.

Simulations at different effects or sizes reuse the same random numbers (common random
numbers), so detection grows monotonically with the effect and the searches are stable.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

POWER = 0.8
Z = 1.959963984540054  # two-sided 95%
DEFAULT_SIMULATIONS = 1000


@dataclass(frozen=True)
class TaskPrior:
    """What the pilot says about one task: its runs, pooled across configurations."""

    successes: int = 0
    failures: int = 0


UNIFORM = (TaskPrior(),)


def detection_rate(
    priors: Sequence[TaskPrior],
    tasks: int,
    repetitions: int,
    delta: float,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 0,
) -> float:
    """Share of simulated experiments whose 95% interval of the difference is above zero."""
    if not priors or tasks < 1:
        return 0.0
    rng = random.Random(seed)
    k = repetitions
    detected = 0
    for _ in range(simulations):
        sum_d = sum_d2 = within = 0.0
        for _ in range(tasks):
            prior = priors[rng.randrange(len(priors))]
            p = rng.betavariate(prior.successes + 1, prior.failures + 1)
            q = min(1.0, p + delta)
            # Draw every uniform, whatever p and q are, so streams match across effects.
            a = sum([rng.random() < p for _ in range(k)]) / k
            b = sum([rng.random() < q for _ in range(k)]) / k
            d = b - a
            sum_d += d
            sum_d2 += d * d
            within += (a * (1 - a) + b * (1 - b)) / k
        mean = sum_d / tasks
        between = max(0.0, sum_d2 / tasks - mean * mean)
        se = math.sqrt((between + within / tasks) / tasks)
        if mean - Z * se > 0:
            detected += 1
    return detected / simulations


def minimum_detectable_effect(
    priors: Sequence[TaskPrior],
    tasks: int,
    repetitions: int,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 0,
    power: float = POWER,
) -> float | None:
    """Smallest effect, in whole percentage points, detected with `power`; None if even
    +100 pp is not (too few tasks)."""

    def enough(points: int) -> bool:
        rate = detection_rate(priors, tasks, repetitions, points / 100, simulations, seed)
        return rate >= power

    if not enough(100):
        return None
    low, high = 0, 100  # enough(high) is true, enough(low) is false
    while high - low > 1:
        middle = (low + high) // 2
        if enough(middle):
            high = middle
        else:
            low = middle
    return high / 100


def tasks_needed(
    priors: Sequence[TaskPrior],
    repetitions: int,
    effect: float,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 0,
    power: float = POWER,
    max_tasks: int = 400,
) -> int | None:
    """Fewest tasks that detect `effect` with `power`; None if more than `max_tasks`."""

    def enough(tasks: int) -> bool:
        return detection_rate(priors, tasks, repetitions, effect, simulations, seed) >= power

    if not enough(max_tasks):
        return None
    low, high = 1, max_tasks
    if enough(low):
        return low
    while high - low > 1:
        middle = (low + high) // 2
        if enough(middle):
            high = middle
        else:
            low = middle
    return high
