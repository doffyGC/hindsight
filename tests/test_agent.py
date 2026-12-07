import json
from pathlib import Path

import pytest

from hindsight.agent import (
    claude_command,
    configuration_hash,
    ensure_toolchain,
    materialize,
    parse_result,
)
from hindsight.config import AgentConfiguration
from hindsight.mining.environment import CommandResult


def _transcript(*events: dict) -> str:
    return "\n".join(json.dumps(e) for e in events) + "\n"


INIT = {"type": "system", "subtype": "init", "claude_code_version": "2.1.321", "model": "m"}
SUCCESS = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "total_cost_usd": 0.04,
    "num_turns": 4,
    "duration_ms": 20000,
    "usage": {"input_tokens": 8, "output_tokens": 800, "cache_read_input_tokens": 6000},
}


def test_parse_success_reads_metrics_and_versions() -> None:
    result = parse_result(0, _transcript(INIT, SUCCESS), "", "diff", 600)
    assert result.status == "ok" and result.failure is None
    assert (result.claude_code_version, result.model) == ("2.1.321", "m")
    assert (result.cost_usd, result.num_turns, result.output_tokens) == (0.04, 4, 800)
    assert result.cache_read_tokens == 6000


def test_result_is_found_even_if_not_the_last_line() -> None:
    notification = {"type": "system", "subtype": "task_notification"}
    result = parse_result(0, _transcript(INIT, SUCCESS, notification), "", "", 600)
    assert result.cost_usd == 0.04


def test_metrics_add_up_across_stretches_of_one_session() -> None:
    """Waiting for a background task splits a session into several `result` events."""

    def stretch(duration, turns, cost, output, cumulative_output):
        return {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "duration_ms": duration,
            "num_turns": turns,
            "total_cost_usd": cost,  # cumulative
            "usage": {"input_tokens": 1, "output_tokens": output},  # this stretch only
            "modelUsage": {"m": {"inputTokens": 9, "outputTokens": cumulative_output}},
        }

    transcript = _transcript(
        INIT,
        stretch(150_000, 13, 0.10, 3400, 3400),
        {"type": "system", "subtype": "task_notification"},
        stretch(4_000, 2, 0.12, 190, 3590),
    )
    result = parse_result(0, transcript, "", "", 600)
    assert (result.duration_ms, result.num_turns, result.cost_usd) == (154_000, 15, 0.12)
    assert (result.output_tokens, result.input_tokens) == (3590, 9)


def test_timeout_is_a_limit_not_an_error() -> None:
    result = parse_result(124, _transcript(INIT), "", "partial diff", 1200)
    assert (result.status, result.failure) == ("limit", "time limit (20 min)")
    assert result.diff == "partial diff"


def test_max_turns_is_a_limit() -> None:
    final = {"type": "result", "subtype": "error_max_turns", "is_error": True, "errors": []}
    assert parse_result(1, _transcript(INIT, final), "", "", 600).status == "limit"


@pytest.mark.parametrize(
    ("final", "fatal"),
    [
        ({"is_error": True, "result": "Not logged in · Please run /login"}, True),
        ({"is_error": True, "result": "You've hit your usage limit"}, True),
        ({"is_error": True, "result": "API Error: 529 Overloaded"}, False),
        ({"is_error": True, "result": "boom", "api_error_status": 429}, False),
    ],
)
def test_credentials_and_limits_are_infrastructure(final: dict, fatal: bool) -> None:
    final = {"type": "result", "subtype": "success", **final}
    result = parse_result(1, _transcript(INIT, final), "", "", 600)
    assert result.status == "infra"
    assert result.fatal is fatal


def test_missing_result_is_infrastructure() -> None:
    result = parse_result(1, "", "docker: something broke", "", 600)
    assert (result.status, result.failure) == ("infra", "docker: something broke")


def test_agent_error_is_still_evaluated() -> None:
    final = {
        "type": "result",
        "subtype": "error_during_execution",
        "is_error": True,
        "errors": ["tool crashed"],
    }
    result = parse_result(1, _transcript(INIT, final), "", "diff", 600)
    assert (result.status, result.failure) == ("ok", "tool crashed")


def _configuration(**kwargs) -> AgentConfiguration:
    return AgentConfiguration(id="c", claude_code_version="2.1.321", **kwargs)


def test_command_without_bare_relies_on_the_repository(tmp_path: Path) -> None:
    md = tmp_path / "CLAUDE.md"
    md.write_text("x")
    command = claude_command(_configuration(model="m", claude_md=md, max_turns=30), bare=False)
    assert command[:2] == ["claude", "-p"]
    assert "--bare" not in command and "--append-system-prompt-file" not in command
    assert command[command.index("--model") + 1] == "m"
    assert command[command.index("--max-turns") + 1] == "30"
    assert command[command.index("--permission-mode") + 1] == "bypassPermissions"
    assert command[command.index("--disallowedTools") + 1] == "WebFetch,WebSearch"


def test_bare_command_passes_the_configuration_through_flags(tmp_path: Path) -> None:
    md, mcp, skill = tmp_path / "CLAUDE.md", tmp_path / "mcp.json", tmp_path / "s"
    md.write_text("x")
    mcp.write_text("{}")
    configuration = _configuration(claude_md=md, mcp_config=mcp, skills=(skill,))
    command = claude_command(configuration, bare=True)
    assert "--bare" in command
    assert "/hindsight/config/CLAUDE.md" in command
    assert command[command.index("--add-dir") + 1] == "/hindsight/config"
    assert "--strict-mcp-config" in command


def test_materialize_copies_files_and_the_hash_follows_their_content(tmp_path: Path) -> None:
    md = tmp_path / "CLAUDE.md"
    md.write_text("first")
    skills = tmp_path / "skills"
    (skills / "one").mkdir(parents=True)
    (skills / "one" / "SKILL.md").write_text("---\nname: one\n---\n")
    (skills / "notes").mkdir()  # no SKILL.md: not a skill
    configuration = _configuration(claude_md=md, skills=(skills,))

    spec = materialize(configuration, tmp_path / "out")

    assert (tmp_path / "out" / "CLAUDE.md").read_text() == "first"
    assert (tmp_path / "out" / ".claude" / "skills" / "one" / "SKILL.md").exists()
    assert not (tmp_path / "out" / ".claude" / "skills" / "notes").exists()
    before = configuration_hash(spec)
    md.write_text("second")
    assert configuration_hash(materialize(configuration, tmp_path / "out")) != before


def test_materialize_rejects_a_folder_without_skills(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="SKILL.md"):
        materialize(_configuration(skills=(tmp_path / "empty",)), tmp_path / "out")


class FakeToolchainDocker:
    def __init__(self, has_image: bool, version_output: str = "2.1.321 (Claude Code)"):
        self.has_image, self.version_output, self.calls = has_image, version_output, []

    def __call__(self, args, timeout):
        args = list(args)
        self.calls.append(args)
        if args[:3] == ["docker", "image", "inspect"]:
            return CommandResult(0 if self.has_image else 1, "")
        if args[:2] == ["docker", "build"]:
            assert (
                "@anthropic-ai/claude-code@2.1.321" in (Path(args[-1]) / "Dockerfile").read_text()
            )
            self.has_image = True
            return CommandResult(0, "")
        if args[:2] == ["docker", "run"]:
            return CommandResult(0, self.version_output)
        raise AssertionError(args)


def test_toolchain_is_built_once_then_reused() -> None:
    docker = FakeToolchainDocker(has_image=False)
    assert ensure_toolchain(docker, "2.1.321") == "hindsight-agent-2.1.321"
    assert sum(1 for c in docker.calls if c[:2] == ["docker", "build"]) == 1
    ensure_toolchain(docker, "2.1.321")
    assert sum(1 for c in docker.calls if c[:2] == ["docker", "build"]) == 1


def test_toolchain_with_the_wrong_version_is_rejected() -> None:
    from hindsight.agent import ToolchainError

    with pytest.raises(ToolchainError, match="docker volume rm"):
        ensure_toolchain(FakeToolchainDocker(True, "2.0.0 (Claude Code)"), "2.1.321")
