import json
from pathlib import Path

from typer.testing import CliRunner

from hindsight.cli import app
from hindsight.report import analyze, render_html
from hindsight.store import Outcome, RunRecord, Stage, Store, Task

runner = CliRunner()

# task -> configuration -> statuses of repetitions 1..n
RESULTS = {
    "aaa": {"base": ["passed", "passed"], "md": ["passed", "passed"]},  # ceiling
    "bbb": {"base": ["failed", "failed"], "md": ["passed", "limit"]},
    "ccc": {"base": ["failed", "failed"], "md": ["failed", "failed"]},  # floor
    "ddd": {"base": ["passed", "infra"], "md": ["passed", "failed"]},
}


def _fill(store: Store, results: dict = RESULTS, repetitions: int = 2) -> None:
    for i, sha in enumerate(results):
        store.upsert_task(Task(sha, "p" + sha, f"2026-01-0{i + 1}", f"fix {sha}"))
        store.log(sha, Stage.FAIL_TO_PASS, Outcome.PASSED)
        store.set_curation(sha, "approved", "me")
    store.save_experiment(
        "exp",
        {
            "tasks": list(results),
            "configurations": ["base", "md"],
            "repetitions": repetitions,
            "seed": 42,
            "reference": "base",
            "target_mde": 0.2,
            "auth_mode": "subscription",
        },
        "0.1.0",
    )
    for config in ("base", "md"):
        store.save_configuration("exp", config, f"hash-{config}", "2.1.321", "m", {})
    for sha, by_config in results.items():
        for config, statuses in by_config.items():
            for repetition, status in enumerate(statuses, start=1):
                store.save_run(
                    RunRecord(
                        experiment="exp",
                        task_sha=sha,
                        configuration_id=config,
                        configuration_hash=f"hash-{config}",
                        repetition=repetition,
                        status=status,
                        failure=None if status == "passed" else f"{status} here",
                        cost_usd=None if status == "infra" else 0.1,
                        duration_ms=60_000,
                        claude_code_version="2.1.321",
                        model="m",
                        image_digest=f"img-{sha}",
                        started_at="t",
                        finished_at="t",
                    )
                )


def test_analysis_pairs_tasks_and_ignores_infrastructure(tmp_path: Path) -> None:
    with Store.open(tmp_path / "db.sqlite") as store:
        _fill(store)
        analysis = analyze(store, "exp", resamples=200)

    base, md = analysis["configurations"]
    assert base["runs"] == {"passed": 3, "failed": 4, "limit": 0, "infra": 1}
    # base per task: 1, 0, 0, 1 (the infra run is left out) -> 0.5; md: 1, .5, 0, .5
    assert base["pass_rate"]["estimate"] == 0.5
    assert md["pass_rate"]["estimate"] == 0.5
    assert base["tasks_with_k"] == 3  # ddd has a single valid run
    (comparison,) = analysis["comparisons"]
    assert comparison["delta"]["estimate"] == 0
    assert comparison["verdict"] == "inconclusive"
    assert (comparison["tasks_better"], comparison["tasks_worse"]) == (1, 1)
    flags = {t["sha"]: t["flag"] for t in analysis["tasks"]}
    assert flags == {"aaa": "ceiling", "bbb": None, "ccc": "floor", "ddd": None}
    cell = next(t for t in analysis["tasks"] if t["sha"] == "bbb")["results"]["md"]
    assert cell == {"passed": 1, "valid": 2, "limit": 1, "infra": 0, "failures": ["#2: limit here"]}
    assert analysis["completeness"] == {"planned": 16, "valid": 15, "infra": 1}
    assert any("Partial results" in w for w in analysis["warnings"])
    assert analysis["method"]["target_mde"] == 0.2


def test_html_shows_the_verdict_and_escapes_text(tmp_path: Path) -> None:
    results = {"<b>x": {"base": ["failed"], "md": ["passed"]}}
    with Store.open(tmp_path / "db.sqlite") as store:
        _fill(store, results, repetitions=1)
        page = render_html(analyze(store, "exp", resamples=100))
    assert "<b>x" not in page and "&lt;b&gt;x" in page
    assert "inconclusive" in page and "<svg" in page


def _config(repo: Path, tmp_path: Path) -> Path:
    cfg = tmp_path / "evals.yaml"
    cfg.write_text(f"project:\n  repo: {repo}\nworkdir: work\n")
    return cfg


def test_report_command_is_reproducible(repo: Path, tmp_path: Path) -> None:
    cfg = _config(repo, tmp_path)
    with Store.open(tmp_path / "work" / "hindsight.sqlite") as store:
        _fill(store)
    args = ["report", "-c", str(cfg), "-e", "exp", "--resamples", "300"]

    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    assert "md vs base: inconclusive" in first.output
    html_path = tmp_path / "work" / "reports" / "exp.html"
    json_path = html_path.with_suffix(".json")
    snapshot = (html_path.read_bytes(), json_path.read_bytes())
    assert runner.invoke(app, args).exit_code == 0
    assert (html_path.read_bytes(), json_path.read_bytes()) == snapshot  # RNF-08

    printed = runner.invoke(app, [*args, "--json"])
    assert json.loads(printed.output)["experiment"] == "exp"


def test_report_names_the_known_experiments(repo: Path, tmp_path: Path) -> None:
    cfg = _config(repo, tmp_path)
    with Store.open(tmp_path / "work" / "hindsight.sqlite") as store:
        _fill(store)
    result = runner.invoke(app, ["report", "-c", str(cfg), "-e", "nope"])
    assert result.exit_code == 1
    assert "known: exp" in result.output
