import threading
import time
from collections import Counter
from pathlib import Path

import pytest

from hindsight.config import BudgetConfig
from hindsight.experiment import (
    PlannedRun,
    budget_stop,
    judge,
    mean_cost,
    pending_runs,
    run_all,
    schedule,
)
from hindsight.mining.classify import Status
from hindsight.store import RunRecord, Store, Task


def _record(task="t1", config="a", rep=1, status="passed", cost=0.1) -> RunRecord:
    return RunRecord(
        experiment="e",
        task_sha=task,
        configuration_id=config,
        configuration_hash="h",
        repetition=rep,
        status=status,
        started_at="s",
        finished_at="f",
        cost_usd=cost,
    )


def test_schedule_covers_everything_once_and_is_reproducible() -> None:
    order = schedule(["t1", "t2", "t3"], ["a", "b"], repetitions=2, seed=7)
    assert len(order) == 12 and len({r.key for r in order}) == 12
    assert order == schedule(["t3", "t1", "t2"], ["a", "b"], repetitions=2, seed=7)
    assert order != schedule(["t1", "t2", "t3"], ["a", "b"], repetitions=2, seed=8)


def test_schedule_interleaves_configurations_and_finishes_a_round_first() -> None:
    order = schedule([f"t{i}" for i in range(6)], ["a", "b"], repetitions=3, seed=1)
    for i in range(0, len(order), 2):  # a task's configurations run back to back
        pair = order[i : i + 2]
        assert pair[0].task_sha == pair[1].task_sha
        assert {p.configuration_id for p in pair} == {"a", "b"}
    reps = [r.repetition for r in order]
    assert reps == sorted(reps)  # round 1 ends before round 2 starts
    firsts = Counter(order[i].configuration_id for i in range(0, len(order), 2))
    assert firsts["a"] > 0 and firsts["b"] > 0  # no configuration always goes first


def test_pending_runs_skip_finished_and_retry_infrastructure_failures() -> None:
    order = schedule(["t1"], ["a", "b"], repetitions=1, seed=0)
    finished = [_record(config="a", status="failed"), _record(config="b", status="infra")]
    assert [r.configuration_id for r in pending_runs(order, finished)] == ["b"]


@pytest.mark.parametrize(
    ("budget", "spent", "done", "stops"),
    [
        (BudgetConfig(max_usd=10), 9.99, 100, False),
        (BudgetConfig(max_usd=10), 10.0, 0, True),
        (BudgetConfig(max_runs=5), 0, 5, True),
        (BudgetConfig(max_usd=10, max_runs=5), 1, 4, False),
    ],
)
def test_budget_stop(budget, spent, done, stops) -> None:
    assert (budget_stop(budget, spent, done) is not None) is stops


def test_mean_cost_ignores_infrastructure_failures() -> None:
    runs = [_record(cost=0.1), _record(cost=0.3), _record(status="infra", cost=5.0)]
    assert mean_cost(runs) == pytest.approx(0.2)
    assert mean_cost([]) is None


TASK = Task(
    commit_sha="t1",
    parent_sha="p",
    commit_date="d",
    subject="s",
    f2p_tests=["m::new"],
    p2p_tests=["m::old1", "m::old2"],
)


def test_judge_requires_every_f2p_and_p2p_test() -> None:
    ok = {"m::new": Status.PASSED, "m::old1": Status.PASSED, "m::old2": Status.PASSED}
    assert judge(TASK, ok).status == "passed"
    broke = {**ok, "m::old2": Status.FAILED}
    result = judge(TASK, broke)
    assert (result.status, result.failure) == ("failed", "F2P 1/1 passed; 1 P2P tests broke")
    missing = {"m::old1": Status.PASSED, "m::old2": Status.PASSED}
    assert judge(TASK, missing).failure == "F2P 0/1 passed"


def _worker(statuses: dict[str, str], fatal_on: str | None = None, delay: float = 0.0):
    active, peak, lock = [0], [0], threading.Lock()

    def worker(run: PlannedRun):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(delay)
        with lock:
            active[0] -= 1
        status = statuses.get(run.task_sha, "passed")
        return _record(run.task_sha, run.configuration_id, run.repetition, status), (
            run.task_sha == fatal_on
        )

    return worker, peak


def test_run_all_runs_in_parallel_and_reports_every_record() -> None:
    planned = schedule([f"t{i}" for i in range(4)], ["a", "b"], 1, 0)
    worker, peak = _worker({}, delay=0.05)
    seen = []
    stopped = run_all(planned, worker, 3, lambda: None, seen.append)
    assert stopped is None and len(seen) == 8 and peak[0] == 3


def test_run_all_stops_scheduling_when_the_budget_runs_out() -> None:
    planned = schedule([f"t{i}" for i in range(4)], ["a"], 1, 0)
    started = []

    def may_start():
        if len(started) >= 2:
            return "spending cap reached"
        started.append(1)
        return None

    seen = []
    worker, _ = _worker({})
    assert run_all(planned, worker, 1, may_start, seen.append) == "spending cap reached"
    assert len(seen) == 2


def test_run_all_stops_on_a_fatal_failure() -> None:
    planned = [PlannedRun(f"t{i}", "a", 1) for i in range(5)]
    worker, _ = _worker({"t1": "infra"}, fatal_on="t1")
    seen = []
    assert run_all(planned, worker, 1, lambda: None, seen.append).startswith("stopped")
    assert [r.task_sha for r in seen] == ["t0", "t1"]


def test_run_all_stops_after_repeated_infrastructure_failures() -> None:
    planned = [PlannedRun(f"t{i}", "a", 1) for i in range(6)]
    worker, _ = _worker({f"t{i}": "infra" for i in range(6)})
    seen = []
    assert "3 infrastructure failures" in run_all(planned, worker, 1, lambda: None, seen.append)
    assert len(seen) == 3


def test_store_upgrades_v1_and_replaces_retried_runs(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "h.sqlite"
    sqlite3.connect(path).execute("PRAGMA user_version = 1").connection.close()
    with Store.open(path) as store:
        store.save_run(_record(status="infra", cost=0.0))
        store.save_run(_record(status="passed", cost=0.5))
        assert [r.status for r in store.runs("e")] == ["passed"]
        assert store.spent("e") == (0.5, 1)
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == 2
