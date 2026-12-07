"""`hindsight run` end to end, with Docker simulated."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hindsight.cli import app
from hindsight.mining.environment import CommandResult
from hindsight.store import Store

from .conftest import commit
from .test_cli import _f2p_config, _f2p_docker, _junit

runner = CliRunner()

INIT = {"type": "system", "subtype": "init", "claude_code_version": "2.1.321", "model": "m"}


def _result(**extra) -> str:
    final = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "total_cost_usd": 0.05,
        "num_turns": 3,
        "duration_ms": 9000,
        "usage": {"input_tokens": 1, "output_tokens": 2},
        **extra,
    }
    return "\n".join(json.dumps(e) for e in (INIT, final)) + "\n"


class FakeRunDocker:
    """Answers the docker commands `run` issues; `outcomes` drives each agent attempt."""

    def __init__(self, outcomes: list[dict]):
        self.outcomes = outcomes
        self.calls: list[list[str]] = []
        self.containers: dict[str, dict] = {}

    def __call__(self, args, timeout) -> CommandResult:
        args = list(args)
        self.calls.append(args)
        if args[:2] == ["docker", "version"]:
            return CommandResult(0, "27")
        if args[:2] == ["docker", "ps"]:
            return CommandResult(0, "")
        if args[:3] == ["docker", "image", "inspect"]:
            return CommandResult(0, "sha256:taskimage")
        if args[:2] == ["docker", "run"] and "--rm" in args:  # toolchain check
            return CommandResult(0, "2.1.321 (Claude Code)")
        if args[:2] == ["docker", "run"]:
            name = args[args.index("--name") + 1]
            if name.startswith("hindsight-agent-run-"):
                outcome = self.outcomes.pop(0)
                self.containers[name] = {
                    "transcript.jsonl": outcome.get("transcript", _result()),
                    "agent-stderr.txt": outcome.get("stderr", ""),
                    "agent-exit": str(outcome.get("exit", 0)),
                    "diff.patch": outcome.get("diff", "diff --git a/x b/x\n"),
                }
                assert "CLAUDE_CODE_OAUTH_TOKEN" in args  # name only, the value stays out
                assert not any(a.startswith("CLAUDE_CODE_OAUTH_TOKEN=") for a in args)
            else:
                self.containers[name] = {
                    "junit.xml": _junit(("test_old", "passed"), ("test_new", "passed")),
                    "test-output.txt": "log",
                }
            return CommandResult(0, "")
        if args[:2] == ["docker", "cp"]:
            name, source = args[2].split(":", 1)
            content = self.containers[name].get(Path(source).name)
            if content is None:
                return CommandResult(1, "no such file")
            Path(args[3]).write_text(content)
            return CommandResult(0, "")
        if args[:2] == ["docker", "rm"]:
            return CommandResult(0, "")
        raise AssertionError(f"unexpected command {args}")

    def agent_runs(self) -> int:
        return sum(
            1
            for c in self.calls
            if c[:2] == ["docker", "run"]
            and "--name" in c
            and c[c.index("--name") + 1].startswith("hindsight-agent-run-")
        )


def _mined(repo: Path, tmp_path: Path, monkeypatch, experiment: str) -> Path:
    from hindsight import cli
    from hindsight.mining.environment import DockerBuilder

    monkeypatch.setattr(cli, "DockerBuilder", lambda timeout_s: DockerBuilder(runner=_f2p_docker()))
    commit(repo, {"pkg/core.py": "x = 2\n", "tests/test_core.py": "def t(): 2\n"}, "fix")
    cfg = _f2p_config(repo, tmp_path)
    assert runner.invoke(app, ["mine", "-c", str(cfg), "--no-dry-run"]).exit_code == 0
    with Store.open(tmp_path / "work" / "hindsight.sqlite") as store:
        task = store.accepted_tasks()[0]
        store.set_statement(task.commit_sha, "x must be two.", "human")
        store.set_curation(task.commit_sha, "approved", "tester")
    (tmp_path / "CLAUDE.md").write_text("Be brief.\n")
    cfg.write_text(cfg.read_text() + experiment)
    return cfg


EXPERIMENT = """
experiment:
  name: pilot
  repetitions: 2
  budget:
    max_runs: 10
configurations:
  - id: plain
    claude_code_version: "2.1.321"
  - id: guided
    claude_code_version: "2.1.321"
    claude_md: CLAUDE.md
"""


def _use(monkeypatch, docker: FakeRunDocker) -> None:
    from hindsight import run_command
    from hindsight.mining.environment import DockerBuilder

    monkeypatch.setattr(run_command, "DockerBuilder", lambda timeout_s: DockerBuilder(docker))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "secret")


def test_dry_run_shows_the_plan_and_runs_nothing(repo, tmp_path, monkeypatch) -> None:
    cfg = _mined(repo, tmp_path, monkeypatch, EXPERIMENT)
    docker = FakeRunDocker([])
    _use(monkeypatch, docker)

    result = runner.invoke(app, ["run", "-c", str(cfg)])

    assert result.exit_code == 0, result.output
    assert "1 tasks x 2 configurations x 2 repetitions = 4 runs" in result.output
    assert "Dry run" in result.output
    assert docker.calls == []


def test_run_executes_evaluates_and_resumes(repo, tmp_path, monkeypatch) -> None:
    cfg = _mined(repo, tmp_path, monkeypatch, EXPERIMENT)
    docker = FakeRunDocker([{}, {"diff": ""}, {}, {}])
    _use(monkeypatch, docker)

    first = runner.invoke(app, ["run", "-c", str(cfg), "--no-dry-run", "--max-runs", "2"])

    assert first.exit_code == 0, first.output
    assert docker.agent_runs() == 2
    with Store.open(tmp_path / "work" / "hindsight.sqlite") as store:
        runs = store.runs("pilot")
    assert sorted(r.status for r in runs) == ["failed", "passed"]
    failed = next(r for r in runs if r.status == "failed")
    assert failed.failure == "the agent made no changes"
    passed = next(r for r in runs if r.status == "passed")
    assert (passed.f2p_passed, passed.f2p_total, passed.p2p_failed) == (1, 1, 0)
    assert passed.claude_code_version == "2.1.321" and passed.cost_usd == 0.05
    assert passed.transcript and passed.diff

    second = runner.invoke(app, ["run", "-c", str(cfg), "--no-dry-run"])

    assert second.exit_code == 0, second.output
    assert docker.agent_runs() == 4  # only the two missing runs
    assert "done: 2, to do now: 2" in second.output
    third = runner.invoke(app, ["run", "-c", str(cfg), "--no-dry-run"])
    assert "Nothing to do" in third.output
    with Store.open(tmp_path / "work" / "hindsight.sqlite") as store:
        planned = store.experiment("pilot").spec["planned_mde"]
    # the first invocation was the pilot; the second planned the MDE from it
    assert (planned["source"], planned["pilot_runs"], planned["tasks"]) == ("pilot", 2, 1)


def test_fatal_credential_error_stops_and_is_retried_later(repo, tmp_path, monkeypatch) -> None:
    cfg = _mined(repo, tmp_path, monkeypatch, EXPERIMENT)
    login = _result(is_error=True, result="Not logged in · Please run /login")
    docker = FakeRunDocker([{"transcript": login, "exit": 1}])
    _use(monkeypatch, docker)

    result = runner.invoke(app, ["run", "-c", str(cfg), "--no-dry-run"])

    assert result.exit_code == 0, result.output
    assert "Not logged in" in result.output and "resume" in result.output
    assert docker.agent_runs() == 1
    with Store.open(tmp_path / "work" / "hindsight.sqlite") as store:
        assert [r.status for r in store.runs("pilot")] == ["infra"]

    docker.outcomes = [{}, {}, {}, {}]
    again = runner.invoke(app, ["run", "-c", str(cfg), "--no-dry-run"])
    assert "to do now: 4" in again.output  # the infra failure is retried


def test_changed_configuration_is_refused(repo, tmp_path, monkeypatch) -> None:
    cfg = _mined(repo, tmp_path, monkeypatch, EXPERIMENT)
    _use(monkeypatch, FakeRunDocker([{}, {}]))
    args = ["run", "-c", str(cfg), "--no-dry-run", "--max-runs", "2"]  # round 1: both ran
    assert runner.invoke(app, args).exit_code == 0
    (tmp_path / "CLAUDE.md").write_text("Be verbose.\n")
    _use(monkeypatch, FakeRunDocker([{}, {}]))

    result = runner.invoke(app, ["run", "-c", str(cfg), "--no-dry-run"])

    assert result.exit_code == 1
    assert "'guided' changed since this experiment started" in result.output


@pytest.mark.parametrize(
    ("experiment", "message"),
    [
        ("", "needs an 'experiment' section"),
        (
            "\nexperiment:\n  name: x\nconfigurations:\n"
            "  - id: a\n    claude_code_version: '2.1.321'\n",
            "spending cap",
        ),
        (
            "\nexperiment:\n  name: x\n  budget:\n    max_runs: 1\nconfigurations:\n"
            "  - id: a\n    claude_code_version: latest\n",
            "exact version",
        ),
    ],
)
def test_invalid_experiments_are_refused(repo, tmp_path, monkeypatch, experiment, message):
    cfg = _mined(repo, tmp_path, monkeypatch, experiment)
    result = runner.invoke(app, ["run", "-c", str(cfg)])
    assert result.exit_code == 1
    assert message in result.output


def test_missing_token_is_refused(repo, tmp_path, monkeypatch) -> None:
    cfg = _mined(repo, tmp_path, monkeypatch, EXPERIMENT)
    _use(monkeypatch, FakeRunDocker([]))
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN")
    result = runner.invoke(app, ["run", "-c", str(cfg), "--no-dry-run"])
    assert result.exit_code == 1 and "claude setup-token" in result.output
