"""`hindsight run`: plan, prepare and execute an experiment (see `hindsight.experiment`)."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path

import typer

from hindsight import __version__
from hindsight.agent import (
    ClaudeCodeAdapter,
    ToolchainError,
    configuration_hash,
    ensure_toolchain,
    materialize,
    remove_orphan_agent_containers,
)
from hindsight.config import AUTH_ENV, Config
from hindsight.experiment import (
    PlannedRun,
    RunContext,
    budget_stop,
    execute_one,
    mean_cost,
    pending_runs,
    run_all,
    schedule,
)
from hindsight.mining.classify import GoldTestRunner
from hindsight.mining.environment import BuildError, DockerBuilder, DockerUnavailable
from hindsight.mining.snapshot import SnapshotError, export_tree
from hindsight.store import RunRecord, Store, Task


def _fail(message: str) -> typer.Exit:
    typer.secho(message, fg="red", err=True)
    return typer.Exit(code=1)


def _select_tasks(cfg: Config, store: Store) -> list[Task]:
    assert cfg.experiment is not None
    approved = store.accepted_tasks(curation_status="approved")
    if not cfg.experiment.tasks:
        return approved
    chosen = []
    for prefix in cfg.experiment.tasks:
        matches = [t for t in approved if t.commit_sha.startswith(prefix)]
        if len(matches) != 1:
            state = "no approved task" if not matches else "several approved tasks"
            raise _fail(f"experiment.tasks: {state} match {prefix!r}")
        chosen.append(matches[0])
    return chosen


def _validate(cfg: Config) -> None:
    experiment = cfg.experiment
    if experiment is None or not cfg.configurations:
        raise _fail(
            "evals.yaml needs an 'experiment' section and at least one entry in "
            "'configurations' (see examples/evals.sqlglot.yaml)."
        )
    ids = {c.id for c in cfg.configurations}
    if experiment.reference and experiment.reference not in ids:
        raise _fail(f"experiment.reference {experiment.reference!r} is not a configuration id")
    if experiment.budget.max_usd is None and experiment.budget.max_runs is None:
        raise _fail(
            "experiment.budget needs max_usd or max_runs: an experiment without a spending "
            "cap does not run (RNF-01)."
        )


def _prepare_configurations(cfg: Config, store: Store, base: Path) -> tuple[dict, dict]:
    """Copy each configuration's files and hash them; refuse silent changes mid-experiment."""
    assert cfg.experiment is not None
    dirs, hashes = {}, {}
    finished = {r.configuration_id for r in store.runs(cfg.experiment.name) if r.status != "infra"}
    for configuration in cfg.configurations:
        dest = base / "configurations" / configuration.id
        try:
            spec = materialize(configuration, dest)
        except (OSError, ValueError) as exc:
            raise _fail(f"configuration {configuration.id}: {exc}") from exc
        digest = configuration_hash(spec)
        stored = store.configuration_hash(cfg.experiment.name, configuration.id)
        if stored and stored != digest and configuration.id in finished:
            raise _fail(
                f"configuration {configuration.id!r} changed since this experiment started "
                f"(hash {stored} -> {digest}). Restore it, or give the experiment a new name."
            )
        dirs[configuration.id], hashes[configuration.id] = dest, digest
        store.save_configuration(
            cfg.experiment.name,
            configuration.id,
            digest,
            configuration.claude_code_version,
            configuration.model,
            spec,
        )
    return dirs, hashes


def _build_images(cfg: Config, builder: DockerBuilder, tasks: list[Task]) -> dict[str, str]:
    """Task images by sha, rebuilding the ones Docker no longer has (cheap: shared deps)."""
    spec = cfg.environment.spec
    deps_image = None
    if spec.deps_setup.strip():
        context = cfg.workdir / "deps"
        try:
            tree = export_tree(cfg.project.repo, spec.deps_ref, context / "src")
            deps_image = builder.build_deps(context, spec, tree).tag
        except (SnapshotError, BuildError) as exc:
            raise _fail(f"Shared deps image failed: {exc}") from exc
    images = {}
    for task in tasks:
        try:
            built = builder.build(cfg.task_dir(task.commit_sha), task.commit_sha, spec, deps_image)
        except BuildError as exc:
            raise _fail(f"task {task.commit_sha[:9]}: image failed: {exc}") from exc
        if not built.cached:
            typer.echo(f"Rebuilt image for task {task.commit_sha[:9]}")
        images[task.commit_sha] = built.image_id
    return images


def _print_plan(
    cfg: Config, tasks: list[Task], order: list[PlannedRun], todo: list[PlannedRun], store: Store
) -> float | None:
    assert cfg.experiment is not None
    experiment = cfg.experiment
    runs = store.runs(experiment.name)
    spent, count = store.spent(experiment.name)
    mean = mean_cost(runs)
    typer.echo(f"Experiment: {experiment.name}  (auth: {cfg.auth_mode})")
    typer.echo(
        f"  {len(tasks)} tasks x {len(cfg.configurations)} configurations x "
        f"{experiment.repetitions} repetitions = {len(order)} runs"
    )
    typer.echo(f"  configurations: {', '.join(c.id for c in cfg.configurations)}")
    typer.echo(f"  done: {len(order) - len(pending_runs(order, runs))}, to do now: {len(todo)}")
    budget = experiment.budget
    caps = []
    if budget.max_usd is not None:
        caps.append(f"${budget.max_usd:.2f}")
    if budget.max_runs is not None:
        caps.append(f"{budget.max_runs} runs")
    typer.echo(f"  spent so far: ${spent:.2f} in {count} runs; cap: {' and '.join(caps)}")
    if mean is None:
        typer.echo(
            "  estimate: unknown until a few runs finish (start with --max-runs for a pilot)"
        )
    else:
        typer.echo(f"  estimate for this invocation: ${mean * len(todo):.2f} (${mean:.3f} per run)")
    if cfg.auth_mode == "subscription":
        typer.echo("  costs are Claude Code's estimates; a subscription bills usage limits instead")
    return mean


def _progress(record: RunRecord, index: int, total: int) -> None:
    cost = f"${record.cost_usd:.3f}" if record.cost_usd is not None else "-"
    seconds = (record.duration_ms or 0) / 1000
    color = {"passed": "green", "failed": "yellow", "limit": "yellow", "infra": "red"}
    line = (
        f"[{index}/{total}] {record.task_sha[:9]} {record.configuration_id} #{record.repetition}: "
    )
    typer.echo(line, nl=False)
    typer.secho(record.status, fg=color[record.status], nl=False)
    detail = f" ({record.failure})" if record.failure else ""
    typer.echo(f"  {cost}  {seconds:.0f}s{detail}")


def _print_summary(cfg: Config, store: Store) -> None:
    assert cfg.experiment is not None
    by_config: dict[str, Counter] = defaultdict(Counter)
    for record in store.runs(cfg.experiment.name):
        by_config[record.configuration_id][record.status] += 1
    if not by_config:
        return
    typer.echo("\nResults so far (infra failures are retried and never counted):")
    for configuration in cfg.configurations:
        counts = by_config.get(configuration.id, Counter())
        valid = counts["passed"] + counts["failed"] + counts["limit"]
        rate = f"{counts['passed'] / valid:.0%}" if valid else "-"
        typer.echo(
            f"  {configuration.id:<20} passed {counts['passed']:>3}/{valid:<3} ({rate})"
            f"  limit {counts['limit']}  infra {counts['infra']}"
        )


def _planned_mde(cfg: Config, store: Store, task_count: int) -> dict | None:
    """The MDE planned for this experiment (RE-08): computed from the pilot the first time
    one is available, then kept as more runs come in, unless the design (T, k) changes."""
    from hindsight.plan_command import mde_record, task_priors

    assert cfg.experiment is not None
    experiment = cfg.experiment
    previous = store.experiment(experiment.name)
    recorded = previous.spec.get("planned_mde") if previous else None
    if (
        recorded
        and recorded.get("source") == "pilot"
        and recorded.get("tasks") == task_count
        and recorded.get("repetitions") == experiment.repetitions
    ):
        return recorded
    pilot = [r for r in store.runs(experiment.pilot or experiment.name) if r.status != "infra"]
    if not pilot:
        return None  # the first invocation is the pilot itself
    return mde_record(
        task_priors(pilot), len(pilot), task_count, experiment.repetitions, experiment.seed
    )


def run_experiment(cfg: Config, dry_run: bool, max_runs: int | None) -> None:
    _validate(cfg)
    assert cfg.experiment is not None
    experiment = cfg.experiment
    if not cfg.store_path.exists():
        raise _fail("No mining results yet; run 'hindsight mine --no-dry-run' first.")
    if not cfg.environment.test_command:
        raise _fail("environment.test_command is required to evaluate runs.")
    base = cfg.workdir / "experiments" / experiment.name

    with Store.open(cfg.store_path) as store:
        tasks = _select_tasks(cfg, store)
        if not tasks:
            raise _fail("No approved tasks. Review them first with 'hindsight review'.")
        missing = [t.commit_sha[:9] for t in tasks if not (t.statement or "").strip()]
        if missing:
            raise _fail(f"Approved tasks without a statement: {', '.join(missing)}")
        ids = [c.id for c in cfg.configurations]
        order = schedule(
            [t.commit_sha for t in tasks], ids, experiment.repetitions, experiment.seed
        )
        todo = pending_runs(order, store.runs(experiment.name))
        if max_runs is not None:
            todo = todo[:max_runs]
        mean = _print_plan(cfg, tasks, order, todo, store)
        if dry_run:
            typer.echo("\nDry run: nothing was executed. Use --no-dry-run to start.")
            return
        if not todo:
            typer.echo("\nNothing to do: every run of this experiment is finished.")
            _print_summary(cfg, store)
            return
        spent, done_count = store.spent(experiment.name)
        if (
            mean is not None
            and experiment.budget.max_usd is not None
            and spent + mean * len(todo) > experiment.budget.max_usd
        ):
            raise _fail(
                f"The estimate (${spent + mean * len(todo):.2f}) exceeds the cap "
                f"(${experiment.budget.max_usd:.2f}). Raise experiment.budget.max_usd or run "
                "fewer with --max-runs N."
            )
        auth_env = AUTH_ENV[cfg.auth_mode]
        if not os.environ.get(auth_env):
            raise _fail(
                f"{auth_env} is not set (auth.mode: {cfg.auth_mode}). "
                + (
                    "Create a token with 'claude setup-token' and export it."
                    if cfg.auth_mode == "subscription"
                    else "Export your Anthropic API key."
                )
            )

        builder = DockerBuilder(timeout_s=cfg.environment.build_timeout_s)
        try:
            builder.check_available()
        except DockerUnavailable as exc:
            raise _fail(f"{exc}. Start Docker and try again.") from exc
        removed = remove_orphan_agent_containers(builder.runner)
        if removed:
            typer.echo(f"Removed {removed} containers left by an interrupted run.")
        volumes = {}
        for configuration in cfg.configurations:
            try:
                volumes[configuration.id] = ensure_toolchain(
                    builder.runner, configuration.claude_code_version
                )
            except ToolchainError as exc:
                raise _fail(str(exc)) from exc
        needed = {run.task_sha for run in todo}
        images = _build_images(cfg, builder, [t for t in tasks if t.commit_sha in needed])
        config_dirs, hashes = _prepare_configurations(cfg, store, base)
        planned_mde = _planned_mde(cfg, store, len(tasks))
        store.save_experiment(
            experiment.name,
            {
                "tasks": [t.commit_sha for t in tasks],
                "configurations": ids,
                "repetitions": experiment.repetitions,
                "seed": experiment.seed,
                "reference": experiment.reference,
                "budget": {
                    "max_usd": experiment.budget.max_usd,
                    "max_runs": experiment.budget.max_runs,
                    "per_run_timeout_min": experiment.budget.per_run_timeout_min,
                },
                "target_mde": experiment.target_mde,
                "planned_mde": planned_mde,
                "pilot": experiment.pilot,
                "auth_mode": cfg.auth_mode,
            },
            __version__,
        )
        store.commit()

        ctx = RunContext(
            experiment=experiment.name,
            adapter=ClaudeCodeAdapter(
                builder.runner, auth_env=auth_env, bare=cfg.auth_mode == "api_key"
            ),
            tests=GoldTestRunner(
                builder.runner, cfg.environment.test_command, cfg.environment.test_timeout_s
            ),
            volumes=volumes,
            configurations={c.id: c for c in cfg.configurations},
            config_dirs=config_dirs,
            config_hashes=hashes,
            tasks={t.commit_sha: t for t in tasks},
            task_dirs={t.commit_sha: cfg.task_dir(t.commit_sha) for t in tasks},
            images=images,
            runs_dir=base / "runs",
            timeout_s=experiment.budget.per_run_timeout_min * 60,
        )
        state = {"spent": spent, "started": 0, "finished": 0}

        def may_start() -> str | None:
            reason = budget_stop(experiment.budget, state["spent"], done_count + state["started"])
            if reason is None:
                state["started"] += 1
            return reason

        def on_done(record: RunRecord) -> None:
            store.save_run(record)
            store.commit()
            state["spent"] += record.cost_usd or 0
            state["finished"] += 1
            _progress(record, state["finished"], len(todo))

        typer.echo(f"\nRunning {len(todo)} runs, {experiment.parallelism} at a time.")
        try:
            stopped = run_all(
                todo, lambda p: execute_one(ctx, p), experiment.parallelism, may_start, on_done
            )
        except KeyboardInterrupt:
            typer.secho("\nInterrupted. Finished runs are saved; run again to resume.", err=True)
            raise typer.Exit(code=130) from None
        if stopped:
            typer.secho(f"\n{stopped[0].upper()}{stopped[1:]}.", fg="yellow")
            typer.echo("Finished runs are saved; run the same command again to resume.")
        _print_summary(cfg, store)
