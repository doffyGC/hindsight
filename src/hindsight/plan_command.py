"""`hindsight plan`: what an experiment will cost and what it can detect, before running it.

Cost and time come from the pilot's runs (RF-12); the minimum detectable effect comes from
simulation (RF-13, RE-06, see `hindsight.power`); with `experiment.target_mde`, the plan says
how many tasks each number of repetitions needs (RF-14); and tasks every configuration
solved, or none did, in the pilot are flagged (RF-28). The plan only reads the store.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime

import typer

from hindsight.config import Config
from hindsight.experiment import pending_runs, schedule
from hindsight.power import (
    DEFAULT_SIMULATIONS,
    POWER,
    UNIFORM,
    TaskPrior,
    minimum_detectable_effect,
    tasks_needed,
)
from hindsight.run_command import _fail, _select_tasks, _validate
from hindsight.store import RunRecord, Store, Task

MAX_REPETITIONS = 5


def task_priors(runs: Iterable[RunRecord], task_shas: set[str] | None = None) -> list[TaskPrior]:
    """One prior per pilot task: its valid runs, pooled across configurations."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for run in runs:
        if run.status == "infra" or (task_shas is not None and run.task_sha not in task_shas):
            continue
        counts[run.task_sha][0 if run.status == "passed" else 1] += 1
    return [TaskPrior(s, f) for _, (s, f) in sorted(counts.items())]


def pilot_flags(runs: Iterable[RunRecord], configurations: Sequence[str]) -> dict[str, str]:
    """RF-28: 'ceiling' when every configuration passed every pilot run of a task, 'floor'
    when none passed any."""
    results: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        if run.status != "infra":
            results[run.task_sha][run.configuration_id].append(run.status == "passed")
    flags = {}
    for sha, by_config in results.items():
        if any(not by_config.get(c) for c in configurations):
            continue
        outcomes = [ok for c in configurations for ok in by_config[c]]
        if all(outcomes):
            flags[sha] = "ceiling"
        elif not any(outcomes):
            flags[sha] = "floor"
    return flags


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _wall_seconds(run: RunRecord) -> float | None:
    try:
        started = datetime.fromisoformat(run.started_at)
        finished = datetime.fromisoformat(run.finished_at)
    except ValueError:
        return None
    return (finished - started).total_seconds()


def mde_record(
    priors: Sequence[TaskPrior],
    pilot_runs: int,
    tasks: int,
    repetitions: int,
    seed: int,
    simulations: int = DEFAULT_SIMULATIONS,
) -> dict:
    """The planned MDE as stored with the experiment and shown by the report (RE-08)."""
    from_pilot = bool(priors)
    return {
        "mde": minimum_detectable_effect(
            priors if from_pilot else UNIFORM, tasks, repetitions, simulations, seed
        ),
        "power": POWER,
        "tasks": tasks,
        "repetitions": repetitions,
        "simulations": simulations,
        "source": "pilot" if from_pilot else "uniform prior",
        "pilot_runs": pilot_runs,
    }


def build_plan(cfg: Config, store: Store, simulations: int = DEFAULT_SIMULATIONS) -> dict:
    _validate(cfg)
    assert cfg.experiment is not None
    experiment = cfg.experiment
    tasks: list[Task] = _select_tasks(cfg, store)
    if not tasks:
        raise _fail("No approved tasks. Review them first with 'hindsight review'.")
    shas = {t.commit_sha for t in tasks}
    ids = [c.id for c in cfg.configurations]
    k, seed = experiment.repetitions, experiment.seed
    pilot_name = experiment.pilot or experiment.name
    pilot = [r for r in store.runs(pilot_name) if r.status != "infra"]
    if experiment.pilot and not pilot:
        raise _fail(f"experiment.pilot: no finished runs in experiment {pilot_name!r}.")

    order = schedule(shas, ids, k, seed)
    todo = pending_runs(order, store.runs(experiment.name))
    overall = _mean([r.cost_usd for r in pilot if r.cost_usd is not None])
    cost_per_run = {}
    for config in ids:
        own = _mean([r.cost_usd for r in pilot if r.configuration_id == config and r.cost_usd])
        cost_per_run[config] = own if own is not None else overall
    known = all(v is not None for v in cost_per_run.values())
    total = sum(len(shas) * k * cost_per_run[c] for c in ids) if known else None
    remaining = sum(cost_per_run[r.configuration_id] for r in todo) if known else None
    spent, _ = store.spent(experiment.name)
    seconds = _mean([s for r in pilot if (s := _wall_seconds(r)) is not None])

    priors = task_priors(pilot)
    flags = {sha: f for sha, f in pilot_flags(pilot, ids).items() if sha in shas}
    subjects = {t.commit_sha: t.subject for t in tasks}

    def mde(tasks_count: int, repetitions: int, pool=priors) -> float | None:
        return minimum_detectable_effect(
            pool or UNIFORM, tasks_count, repetitions, simulations, seed
        )

    by_repetitions = {r: mde(len(shas), r) for r in range(1, MAX_REPETITIONS + 1)}
    unflagged = len(shas) - len(flags)
    without_flagged = None
    if flags and unflagged > 0:
        kept = task_priors(pilot, shas - set(flags)) or None
        without_flagged = {"tasks": unflagged, "mde": mde(unflagged, k, kept)}

    recommendation = []
    if experiment.target_mde:
        mean_cost = _mean([v for v in cost_per_run.values() if v is not None])
        for r in range(1, MAX_REPETITIONS + 1):
            needed = tasks_needed(
                priors or UNIFORM, r, experiment.target_mde, max(100, simulations // 2), seed
            )
            runs = needed * len(ids) * r if needed else None
            recommendation.append(
                {
                    "repetitions": r,
                    "tasks": needed,
                    "runs": runs,
                    "cost_usd": round(runs * mean_cost, 2) if runs and mean_cost else None,
                }
            )

    budget = experiment.budget
    return {
        "experiment": experiment.name,
        "pilot": {
            "experiment": pilot_name,
            "runs": len(pilot),
            "tasks": len(priors),
            "source": "pilot" if priors else "uniform prior",
        },
        "design": {
            "tasks": len(shas),
            "configurations": ids,
            "repetitions": k,
            "runs": len(order),
            "runs_to_do": len(todo),
            "parallelism": experiment.parallelism,
        },
        "cost": {
            "per_run": {c: None if v is None else round(v, 4) for c, v in cost_per_run.items()},
            "total_usd": None if total is None else round(total, 2),
            "remaining_usd": None if remaining is None else round(remaining, 2),
            "spent_usd": round(spent, 2),
            "cap_usd": budget.max_usd,
            "cap_runs": budget.max_runs,
            "seconds_per_run": None if seconds is None else round(seconds),
            "remaining_hours": None
            if seconds is None
            else round(seconds * len(todo) / experiment.parallelism / 3600, 1),
        },
        "power": {
            "level": POWER,
            "simulations": simulations,
            "mde": by_repetitions[k] if k <= MAX_REPETITIONS else mde(len(shas), k),
            "by_repetitions": {str(r): v for r, v in by_repetitions.items()},
            "target_mde": experiment.target_mde,
            "recommendation": recommendation,
            "without_flagged": without_flagged,
        },
        "flags": [
            {"sha": sha, "flag": flags[sha], "subject": subjects.get(sha)} for sha in sorted(flags)
        ],
    }


def _pp(value: float | None) -> str:
    return "not detectable" if value is None else f"{value * 100:.0f} pp"


def print_plan(plan: dict) -> None:
    design, cost, power, pilot = plan["design"], plan["cost"], plan["power"], plan["pilot"]
    typer.echo(f"Plan for {plan['experiment']}")
    if pilot["runs"]:
        typer.echo(
            f"  pilot: {pilot['runs']} runs on {pilot['tasks']} tasks "
            f"(experiment {pilot['experiment']})"
        )
    else:
        typer.secho(
            "  no pilot yet: costs are unknown and task difficulty is assumed uniform. "
            "Run a pilot first: hindsight run --no-dry-run --max-runs 20",
            fg="yellow",
        )
    typer.echo(
        f"  {design['tasks']} tasks x {len(design['configurations'])} configurations x "
        f"{design['repetitions']} repetitions = {design['runs']} runs "
        f"({design['runs'] - design['runs_to_do']} done, {design['runs_to_do']} to do)"
    )

    typer.echo("\nCost (Claude Code's estimates)")
    if cost["total_usd"] is not None:
        per_run = ", ".join(f"{c} ${v:.3f}" for c, v in cost["per_run"].items())
        typer.echo(f"  per run: {per_run}")
        cap = f"; cap ${cost['cap_usd']:.2f}" if cost["cap_usd"] is not None else ""
        typer.echo(
            f"  whole experiment: ${cost['total_usd']:.2f}; spent ${cost['spent_usd']:.2f}, "
            f"still to spend ${cost['remaining_usd']:.2f}{cap}"
        )
        if (
            cost["cap_usd"] is not None
            and cost["spent_usd"] + cost["remaining_usd"] > cost["cap_usd"]
        ):
            typer.secho("  the estimate exceeds the cap: 'run' will refuse to start", fg="red")
    else:
        typer.echo("  unknown until the pilot has finished runs")
    if cost["remaining_hours"] is not None:
        typer.echo(
            f"  time: ~{cost['remaining_hours']} h for the runs to do, at parallelism "
            f"{design['parallelism']} ({cost['seconds_per_run'] / 60:.1f} min per run)"
        )

    typer.echo(
        f"\nMinimum detectable effect ({power['level']:.0%} power, "
        f"{power['simulations']} simulations)"
    )
    typer.echo(
        f"  with {design['tasks']} tasks and k = {design['repetitions']}: "
        f"{_pp(power['mde'])} in pass rate"
    )
    typer.echo(
        "  by repetitions: "
        + " · ".join(f"k={r} {_pp(v)}" for r, v in power["by_repetitions"].items())
    )
    if power["target_mde"]:
        typer.echo(f"  to detect {_pp(power['target_mde'])} (experiment.target_mde):")
        for row in power["recommendation"]:
            if row["tasks"] is None:
                typer.echo(f"    k={row['repetitions']}: more than 400 tasks")
                continue
            short = row["tasks"] > design["tasks"]
            cost_text = f", ~${row['cost_usd']:.2f}" if row["cost_usd"] else ""
            typer.secho(
                f"    k={row['repetitions']}: {row['tasks']} tasks, {row['runs']} runs"
                f"{cost_text}" + (f" (only {design['tasks']} approved)" if short else ""),
                fg="yellow" if short else None,
            )
    else:
        typer.echo("  set experiment.target_mde (e.g. 0.2) to see the tasks each k needs")

    if plan["flags"]:
        typer.echo("\nPilot flags: every configuration solved (ceiling) or failed (floor)")
        for flag in plan["flags"]:
            typer.echo(f"  {flag['flag']:<8} {flag['sha'][:9]} {flag['subject'] or ''}")
        without = power["without_flagged"]
        if without:
            typer.echo(
                f"  without them: {without['tasks']} tasks, MDE {_pp(without['mde'])} "
                "(of an effect on the remaining tasks)"
            )
        typer.echo(
            "  they cannot tell configurations apart; to exclude them, list the others in "
            "experiment.tasks or discard them in 'hindsight review'. With few pilot runs per "
            "task, a flag is a hint, not proof."
        )


def plan_experiment(cfg: Config, simulations: int, as_json: bool) -> None:
    if not cfg.store_path.exists():
        raise _fail("No mining results yet; run 'hindsight mine --no-dry-run' first.")
    with Store.open(cfg.store_path) as store:
        plan = build_plan(cfg, store, simulations)
    if as_json:
        typer.echo(json.dumps(plan, indent=2, sort_keys=True))
    else:
        print_plan(plan)
