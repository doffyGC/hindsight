"""Running an experiment (RF-15 to RF-19, RF-29, RNF-01 to RNF-03, RNF-11).

An experiment runs every configuration on every approved task `repetitions` times. The order
is interleaved (RF-19): each repetition round visits the tasks in a seeded random order and,
within a task, the configurations in a seeded random order, so a change in the API during
the experiment hits all configurations alike and paired runs stay close in time.

Each run is the agent in a throwaway container followed by an evaluation in another one,
without network: the agent's diff is applied to the parent commit, the gold tests are copied
in, and the run passes when every fail-to-pass and pass-to-pass test passes (RF-16).

Runs are saved one by one, so an interrupted experiment resumes where it stopped (RF-18).
Infrastructure failures (Docker, credentials, usage limits) are saved as `infra` and retried
on the next invocation; they never count against a configuration (RNF-11).
"""

from __future__ import annotations

import random
import shutil
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from hindsight.agent import AgentResult, ClaudeCodeAdapter
from hindsight.config import AgentConfiguration, BudgetConfig
from hindsight.mining.classify import GoldTestError, GoldTestRunner, PatchApplyError, Status
from hindsight.store import RunRecord, Task, now

MAX_CONSECUTIVE_INFRA = 3


@dataclass(frozen=True)
class PlannedRun:
    task_sha: str
    configuration_id: str
    repetition: int

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.task_sha, self.configuration_id, self.repetition)


def schedule(
    task_shas: Iterable[str], configuration_ids: Iterable[str], repetitions: int, seed: int
) -> list[PlannedRun]:
    """Every (task, configuration, repetition), interleaved and reproducible for a seed."""
    rng = random.Random(seed)
    tasks, configurations = sorted(task_shas), list(configuration_ids)
    order: list[PlannedRun] = []
    for repetition in range(1, repetitions + 1):
        round_tasks = tasks[:]
        rng.shuffle(round_tasks)
        for task in round_tasks:
            round_configurations = configurations[:]
            rng.shuffle(round_configurations)
            order += [PlannedRun(task, c, repetition) for c in round_configurations]
    return order


def pending_runs(order: list[PlannedRun], finished: Iterable[RunRecord]) -> list[PlannedRun]:
    """Runs still to do: never run, or last attempt failed for infrastructure reasons."""
    done = {(r.task_sha, r.configuration_id, r.repetition) for r in finished if r.status != "infra"}
    return [run for run in order if run.key not in done]


def budget_stop(budget: BudgetConfig, spent_usd: float, runs_done: int) -> str | None:
    """Why no new run may start (RNF-02), or None while there is budget left."""
    if budget.max_usd is not None and spent_usd >= budget.max_usd:
        return f"spending cap reached (${spent_usd:.2f} of ${budget.max_usd:.2f})"
    if budget.max_runs is not None and runs_done >= budget.max_runs:
        return f"run cap reached ({runs_done} of {budget.max_runs} runs)"
    return None


def mean_cost(runs: Iterable[RunRecord]) -> float | None:
    costs = [r.cost_usd for r in runs if r.status != "infra" and r.cost_usd is not None]
    return sum(costs) / len(costs) if costs else None


@dataclass(frozen=True)
class Evaluation:
    status: str  # passed | failed | infra
    failure: str | None
    f2p_passed: int | None = None
    f2p_total: int | None = None
    p2p_failed: int | None = None


def judge(task: Task, results: dict[str, Status]) -> Evaluation:
    """A run passes when every F2P and P2P test passes; a missing test counts as failed."""
    f2p_ok = sum(1 for t in task.f2p_tests if results.get(t) == Status.PASSED)
    p2p_broken = sum(1 for t in task.p2p_tests if results.get(t) != Status.PASSED)
    total = len(task.f2p_tests)
    if f2p_ok == total and p2p_broken == 0:
        return Evaluation("passed", None, f2p_ok, total, 0)
    parts = [f"F2P {f2p_ok}/{total} passed"]
    if p2p_broken:
        parts.append(f"{p2p_broken} P2P tests broke")
    return Evaluation("failed", "; ".join(parts), f2p_ok, total, p2p_broken)


def evaluate(
    tests: GoldTestRunner, image: str, task: Task, task_dir: Path, run_dir: Path, diff: str
):
    """Apply the agent's diff in a fresh container without network and run the gold tests."""
    if not diff.strip():
        return Evaluation("failed", "the agent made no changes", 0, len(task.f2p_tests), None)
    patch_dir = run_dir / "patch"
    patch_dir.mkdir(parents=True, exist_ok=True)
    patch = patch_dir / "agent.patch"
    patch.write_text(diff, encoding="utf-8")
    try:
        results = tests.run(
            image, task_dir, apply_reference=False, label="eval", patch=patch, out_dir=run_dir
        )
    except PatchApplyError:
        return Evaluation("failed", "the agent's diff does not apply", 0, len(task.f2p_tests))
    except GoldTestError as exc:
        if "timed out" in str(exc):
            return Evaluation("failed", f"tests {exc}", 0, len(task.f2p_tests))
        return Evaluation("infra", f"evaluation: {exc}")
    return judge(task, results)


@dataclass
class RunContext:
    """Everything a worker needs; shared by all runs of one invocation."""

    experiment: str
    adapter: ClaudeCodeAdapter
    tests: GoldTestRunner
    volumes: dict[str, str]  # configuration id -> toolchain volume
    configurations: dict[str, AgentConfiguration]
    config_dirs: dict[str, Path]
    config_hashes: dict[str, str]
    tasks: dict[str, Task]
    task_dirs: dict[str, Path]
    images: dict[str, str]  # task sha -> image id
    runs_dir: Path
    timeout_s: float


def execute_one(ctx: RunContext, planned: PlannedRun) -> tuple[RunRecord, bool]:
    """Run the agent and evaluate it; return the record and whether to stop everything."""
    task = ctx.tasks[planned.task_sha]
    configuration = ctx.configurations[planned.configuration_id]
    run_dir = ctx.runs_dir / (
        f"{planned.task_sha[:12]}-{planned.configuration_id}-{planned.repetition}"
    )
    if run_dir.exists():  # leftovers of an attempt that did not finish
        shutil.rmtree(run_dir, ignore_errors=True)
    started = now()
    image = ctx.images[planned.task_sha]
    try:
        agent: AgentResult = ctx.adapter.run(
            image,
            ctx.volumes[planned.configuration_id],
            configuration,
            ctx.config_dirs[planned.configuration_id],
            task.statement or "",
            run_dir,
            ctx.timeout_s,
        )
    except Exception as exc:  # a crash in the harness is never the configuration's fault
        agent = AgentResult("infra", f"harness error: {exc}", "", "")
    if agent.status == "ok":
        evaluation = evaluate(
            ctx.tests, image, task, ctx.task_dirs[planned.task_sha], run_dir, agent.diff
        )
        status, failure = evaluation.status, evaluation.failure
        if status == "failed" and agent.failure:
            failure = f"{failure} (agent: {agent.failure})"
    else:
        evaluation = Evaluation(agent.status, agent.failure)
        status, failure = agent.status, agent.failure
    record = RunRecord(
        experiment=ctx.experiment,
        task_sha=planned.task_sha,
        configuration_id=planned.configuration_id,
        configuration_hash=ctx.config_hashes[planned.configuration_id],
        repetition=planned.repetition,
        status=status,
        failure=failure,
        f2p_passed=evaluation.f2p_passed,
        f2p_total=evaluation.f2p_total,
        p2p_failed=evaluation.p2p_failed,
        input_tokens=agent.input_tokens,
        output_tokens=agent.output_tokens,
        cache_read_tokens=agent.cache_read_tokens,
        cache_write_tokens=agent.cache_write_tokens,
        cost_usd=agent.cost_usd,
        duration_ms=agent.duration_ms,
        num_turns=agent.num_turns,
        claude_code_version=agent.claude_code_version,
        model=agent.model,
        image_digest=image,
        transcript=agent.transcript or None,
        diff=agent.diff or None,
        started_at=started,
        finished_at=now(),
    )
    return record, agent.fatal


def run_all(
    planned: list[PlannedRun],
    worker: Callable[[PlannedRun], tuple[RunRecord, bool]],
    parallelism: int,
    may_start: Callable[[], str | None],
    on_done: Callable[[RunRecord], None],
) -> str | None:
    """Run `planned` with up to `parallelism` workers. `may_start` is asked before each new
    run (budget); `on_done` receives every record in the calling thread (the store is not
    shared between threads). Returns why the experiment stopped early, if it did."""
    queue = list(planned)
    stopped: str | None = None
    consecutive_infra = 0
    in_flight: dict[Future, PlannedRun] = {}
    with ThreadPoolExecutor(max_workers=parallelism) as pool:
        while queue or in_flight:
            while queue and not stopped and len(in_flight) < parallelism:
                reason = may_start()
                if reason:
                    stopped = reason
                    break
                run = queue.pop(0)
                in_flight[pool.submit(worker, run)] = run
            if not in_flight:
                break
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                in_flight.pop(future)
                record, fatal = future.result()
                on_done(record)
                consecutive_infra = consecutive_infra + 1 if record.status == "infra" else 0
                if fatal and not stopped:
                    stopped = f"stopped: {record.failure}"
                elif consecutive_infra >= MAX_CONSECUTIVE_INFRA and not stopped:
                    stopped = f"stopped after {consecutive_infra} infrastructure failures in a row"
            if stopped:
                queue.clear()
    return stopped
