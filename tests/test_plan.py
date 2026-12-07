import json
from pathlib import Path

from typer.testing import CliRunner

from hindsight.cli import app
from hindsight.plan_command import pilot_flags, task_priors
from hindsight.power import TaskPrior
from hindsight.store import RunRecord, Store

from .test_report import RESULTS, _fill

runner = CliRunner()


def _run(sha: str, config: str, status: str) -> RunRecord:
    return RunRecord("e", sha, config, "h", 1, status, "2026-01-01T00:00:00", "t")


def test_priors_pool_configurations_and_skip_infrastructure() -> None:
    runs = [_run("a", "x", "passed"), _run("a", "y", "failed"), _run("b", "x", "infra")]
    assert task_priors(runs) == [TaskPrior(1, 1)]


def test_flags_need_every_configuration() -> None:
    runs = [
        _run("a", "x", "passed"),
        _run("a", "y", "passed"),
        _run("b", "x", "failed"),
        _run("b", "y", "limit"),
        _run("c", "x", "passed"),  # y never ran: no flag
        _run("d", "x", "passed"),
        _run("d", "y", "failed"),
    ]
    assert pilot_flags(runs, ["x", "y"]) == {"a": "ceiling", "b": "floor"}


EXPERIMENT = """
experiment:
  name: exp
  repetitions: 2
  seed: 42
  reference: base
  target_mde: 0.3
  parallelism: 2
  budget:
    max_usd: 1
configurations:
  - id: base
    claude_code_version: "2.1.321"
  - id: md
    claude_code_version: "2.1.321"
"""


def _setup(repo: Path, tmp_path: Path) -> Path:
    cfg = tmp_path / "evals.yaml"
    cfg.write_text(f"project:\n  repo: {repo}\nworkdir: work\n{EXPERIMENT}")
    with Store.open(tmp_path / "work" / "hindsight.sqlite") as store:
        _fill(store)
    return cfg


def test_plan_reports_cost_power_and_flags(repo: Path, tmp_path: Path) -> None:
    cfg = _setup(repo, tmp_path)

    result = runner.invoke(app, ["plan", "-c", str(cfg), "--simulations", "200"])

    assert result.exit_code == 0, result.output
    out = result.output
    assert "pilot: 15 runs on 4 tasks" in out
    assert "4 tasks x 2 configurations x 2 repetitions = 16 runs (15 done, 1 to do)" in out
    assert "per run: base $0.100, md $0.100" in out
    assert "whole experiment: $1.60" in out
    assert "the estimate exceeds the cap" in out
    assert "with 4 tasks and k = 2:" in out
    assert "to detect 30 pp" in out and "k=1:" in out
    assert "ceiling  aaa" in out and "floor    ccc" in out

    data = json.loads(
        runner.invoke(app, ["plan", "-c", str(cfg), "--json", "--simulations", "100"]).output
    )
    assert data["pilot"]["source"] == "pilot"
    assert [f["sha"] for f in data["flags"]] == ["aaa", "ccc"]
    assert data["cost"]["remaining_usd"] == 0.1
    assert len(data["power"]["recommendation"]) == 5


def test_plan_without_pilot_assumes_uniform_difficulty(repo: Path, tmp_path: Path) -> None:
    cfg = tmp_path / "evals.yaml"
    cfg.write_text(f"project:\n  repo: {repo}\nworkdir: work\n{EXPERIMENT}")
    with Store.open(tmp_path / "work" / "hindsight.sqlite") as store:
        _fill(store, {sha: {} for sha in RESULTS})

    result = runner.invoke(app, ["plan", "-c", str(cfg), "--simulations", "200"])

    assert result.exit_code == 0, result.output
    assert "no pilot yet" in result.output
    assert "unknown until the pilot" in result.output


def test_target_mde_is_a_fraction(repo: Path, tmp_path: Path) -> None:
    import pytest

    from hindsight.config import ConfigError, load_config

    cfg = tmp_path / "evals.yaml"
    cfg.write_text(
        f"project:\n  repo: {repo}\n" + EXPERIMENT.replace("target_mde: 0.3", "target_mde: 20")
    )
    with pytest.raises(ConfigError, match="fraction"):
        load_config(cfg)


def test_report_shows_the_planned_mde(tmp_path: Path) -> None:
    from hindsight.plan_command import mde_record
    from hindsight.report import analyze, render_html

    with Store.open(tmp_path / "db.sqlite") as store:
        _fill(store)
        record = store.experiment("exp")
        planned = mde_record([TaskPrior(1, 1)], 15, 40, 2, 42, simulations=200)
        store.save_experiment("exp", {**record.spec, "planned_mde": planned}, "0.1.0")
        analysis = analyze(store, "exp", resamples=100)
    assert analysis["method"]["planned_mde"]["source"] == "pilot"
    page = render_html(analysis)
    assert "from a pilot of 15 runs" in page
    assert any("planned to detect" in w for w in analysis["warnings"])
