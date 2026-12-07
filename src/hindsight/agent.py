"""Claude Code adapter (spec AR-01): prepare, run one task, return a standard result.

The agent runs in a throwaway container started from the **task image** (the parent commit
with its dependencies installed). Claude Code itself is not baked into that image: a pinned
version is installed once into a Docker volume, `hindsight-agent-<version>`, together with a
Node binary, and mounted read-only. One volume serves every task, so the disk cost does not
grow with the number of tasks.

Inside the container a small script, as root, creates an unprivileged user, places the
configuration under test (CLAUDE.md and skills in the repository, ignored by git so they never
reach the diff), then runs `claude -p` as that user with the statement on stdin and a time
limit, and finally saves the diff of the working tree. Gold tests and the reference patch are
never mounted here.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from hindsight.config import AgentConfiguration
from hindsight.mining.environment import Runner

AGENT_MOUNT = "/opt/hindsight-agent"
AGENT_IMAGE_REPOSITORY = "hindsight-agent"
CONTAINER_PREFIX = "hindsight-agent-run-"
NODE_IMAGE = "node:22-bookworm-slim"
AGENT_UID = 1000

_IN_CONTAINER_SCRIPT = r"""
set -u
mkdir -p /out
id -u agent >/dev/null 2>&1 || useradd -m -u "$HINDSIGHT_UID" -s /bin/bash agent \
  || useradd -m -s /bin/bash agent
cd /work
if [ -f /hindsight/config/CLAUDE.md ]; then cp /hindsight/config/CLAUDE.md /work/CLAUDE.md; fi
if [ -d /hindsight/config/.claude/skills ]; then
  mkdir -p /work/.claude/skills && cp -a /hindsight/config/.claude/skills/. /work/.claude/skills/
fi
# The configuration under test is not part of the agent's work: keep it out of the diff.
printf 'CLAUDE.md\n.claude/\n' >> /work/.git/info/exclude
chown -R agent:agent /work /out
runuser -u agent -- env HOME=/home/agent PATH="/opt/hindsight-agent/bin:$PATH" \
  timeout --kill-after=30 "$HINDSIGHT_TIMEOUT_S" "$@" \
  < /hindsight/in/statement.txt > /out/transcript.jsonl 2> /out/agent-stderr.txt
echo $? > /out/agent-exit
git -c safe.directory='*' add -A >/dev/null 2>&1
git -c safe.directory='*' diff --cached --binary HEAD > /out/diff.patch
exit 0
"""

_INFRA_PATTERNS = re.compile(
    r"(?i)usage limit|rate[ _-]?limit|overloaded|not logged in|please run /login"
    r"|invalid api key|authentication|unauthorized|credit balance|api error: 5\d\d"
)
_FATAL_PATTERNS = re.compile(
    r"(?i)not logged in|please run /login|invalid api key|authentication|unauthorized"
    r"|credit balance|usage limit"
)


def agent_image(version: str) -> str:
    return f"{AGENT_IMAGE_REPOSITORY}:{version}"


def agent_volume(version: str) -> str:
    return f"hindsight-agent-{version}"


def render_agent_dockerfile(version: str) -> str:
    return "\n".join(
        [
            f"FROM {NODE_IMAGE}",
            f"RUN npm install -g --no-fund --no-audit --prefix {AGENT_MOUNT} "
            f"@anthropic-ai/claude-code@{version} \\",
            f" && cp /usr/local/bin/node {AGENT_MOUNT}/bin/node \\",
            f" && {AGENT_MOUNT}/bin/claude --version",
            "",
        ]
    )


class ToolchainError(RuntimeError):
    """Claude Code could not be installed; the message says why."""


def ensure_toolchain(runner: Runner, version: str, timeout_s: float = 900) -> str:
    """Install Claude Code `version` into its volume (once); return the volume name.

    Docker copies the image's content into an empty named volume the first time it is
    mounted, so running the toolchain image once with the volume fills it.
    """
    image, volume = agent_image(version), agent_volume(version)
    check = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{volume}:{AGENT_MOUNT}",
        image,
        f"{AGENT_MOUNT}/bin/claude",
        "--version",
    ]
    if runner(["docker", "image", "inspect", image], 30).returncode != 0:
        with tempfile.TemporaryDirectory(prefix="hindsight-agent-") as context:
            (Path(context) / "Dockerfile").write_text(render_agent_dockerfile(version))
            built = runner(["docker", "build", "-t", image, context], timeout_s)
        if built.returncode != 0:
            tail = " | ".join(built.output.strip().splitlines()[-3:])
            raise ToolchainError(f"could not install Claude Code {version}: {tail}")
    result = runner(check, 120)
    if result.returncode != 0 or version not in result.output:
        raise ToolchainError(
            f"Claude Code {version} does not start from volume {volume}: "
            f"{result.output.strip()[-300:]} (remove it with 'docker volume rm {volume}')"
        )
    return volume


# configuration ------------------------------------------------------------------------


def _skill_dirs(path: Path) -> list[Path]:
    """A skills entry is one skill (has SKILL.md) or a folder of skills."""
    if (path / "SKILL.md").exists():
        return [path]
    return sorted(p for p in path.iterdir() if (p / "SKILL.md").exists())


def materialize(configuration: AgentConfiguration, dest: Path) -> dict:
    """Copy the configuration's files into `dest` (mounted at /hindsight/config).

    Returns the full specification, with file contents, used for the hash and the store.
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    files: dict[str, str] = {}
    if configuration.claude_md is not None:
        shutil.copyfile(configuration.claude_md, dest / "CLAUDE.md")
        files["CLAUDE.md"] = configuration.claude_md.read_text(encoding="utf-8")
    for entry in configuration.skills:
        skills = _skill_dirs(entry)
        if not skills:
            raise ValueError(f"{entry} has no SKILL.md (nor subfolders with one)")
        for skill in skills:
            target = dest / ".claude" / "skills" / skill.name
            if target.exists():
                raise ValueError(f"two skills named {skill.name!r} in {configuration.id}")
            shutil.copytree(skill, target)
            for file in sorted(p for p in skill.rglob("*") if p.is_file()):
                rel = f"skills/{skill.name}/{file.relative_to(skill).as_posix()}"
                files[rel] = hashlib.sha256(file.read_bytes()).hexdigest()
    if configuration.mcp_config is not None:
        shutil.copyfile(configuration.mcp_config, dest / "mcp.json")
        files["mcp.json"] = configuration.mcp_config.read_text(encoding="utf-8")
    return {
        "id": configuration.id,
        "claude_code_version": configuration.claude_code_version,
        "model": configuration.model,
        "disallowed_tools": list(configuration.disallowed_tools),
        "max_turns": configuration.max_turns,
        "extra_args": list(configuration.extra_args),
        "files": files,
    }


def configuration_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def claude_command(configuration: AgentConfiguration, bare: bool) -> list[str]:
    """The `claude -p` invocation.

    With an API key, `--bare` skips CLAUDE.md, skills and MCP discovery, so the configuration
    is passed through flags: CLAUDE.md as an appended system prompt, skills through
    `--add-dir` (bare mode still loads skills from added directories) and MCP servers through
    `--mcp-config`. Without `--bare` (subscription), CLAUDE.md and `.claude/skills` are found
    in the repository, where the container script puts them.
    """
    command = [
        "claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-mode",
        "bypassPermissions",
    ]
    if bare:
        command.append("--bare")
        if configuration.claude_md is not None:
            command += ["--append-system-prompt-file", "/hindsight/config/CLAUDE.md"]
        if configuration.skills:
            command += ["--add-dir", "/hindsight/config"]
    if configuration.model:
        command += ["--model", configuration.model]
    if configuration.max_turns:
        command += ["--max-turns", str(configuration.max_turns)]
    if configuration.mcp_config is not None:
        command += ["--mcp-config", "/hindsight/config/mcp.json", "--strict-mcp-config"]
    if configuration.disallowed_tools:
        command += ["--disallowedTools", ",".join(configuration.disallowed_tools)]
    return command + list(configuration.extra_args)


# result -------------------------------------------------------------------------------


@dataclass
class AgentResult:
    """What one agent attempt produced (spec AR-01), before evaluation."""

    status: str  # "ok" (evaluate the diff), "limit" or "infra"
    failure: str | None
    diff: str
    transcript: str
    claude_code_version: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    cost_usd: float | None = None
    duration_ms: int | None = None
    num_turns: int | None = None
    fatal: bool = False  # stop scheduling: credentials or quota will not recover by retrying


def _json_lines(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


_MODEL_USAGE_KEYS = {
    "input_tokens": "inputTokens",
    "output_tokens": "outputTokens",
    "cache_read_tokens": "cacheReadInputTokens",
    "cache_write_tokens": "cacheCreationInputTokens",
}
_USAGE_KEYS = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "cache_read_tokens": "cache_read_input_tokens",
    "cache_write_tokens": "cache_creation_input_tokens",
}


def _read_metrics(result: AgentResult, finals: list[dict]) -> None:
    """Fill tokens, cost, duration and turns from every `result` event of a session.

    A session emits one `result` per stretch of work: when the agent waits for a background
    task (e.g. a long test run), the task's notification starts another stretch. Cost and
    `modelUsage` are cumulative, so the last event has the totals (`modelUsage` also counts
    subagents); `usage`, `duration_ms` and `num_turns` cover one stretch, so they are summed.
    """
    last = finals[-1]
    result.cost_usd = last.get("total_cost_usd")
    model_usage = last.get("modelUsage") or {}
    for field_name, key in _MODEL_USAGE_KEYS.items():
        if model_usage:
            value = sum(int(m.get(key) or 0) for m in model_usage.values())
        else:
            value = sum(
                int((f.get("usage") or {}).get(_USAGE_KEYS[field_name]) or 0) for f in finals
            )
        setattr(result, field_name, value)
    result.duration_ms = sum(int(f.get("duration_ms") or 0) for f in finals)
    result.num_turns = sum(int(f.get("num_turns") or 0) for f in finals)


def parse_result(exit_code: int | None, transcript: str, stderr: str, diff: str, timeout_s: float):
    events = _json_lines(transcript)
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    final = next((e for e in reversed(events) if e.get("type") == "result"), None)
    result = AgentResult(
        status="ok",
        failure=None,
        diff=diff,
        transcript=transcript,
        claude_code_version=init.get("claude_code_version"),
        model=init.get("model"),
    )
    if final is not None:
        _read_metrics(result, [e for e in events if e.get("type") == "result"])

    if exit_code == 124 or exit_code == 137:
        result.status, result.failure = "limit", f"time limit ({timeout_s / 60:.0f} min)"
        return result
    if final is not None and final.get("subtype") == "error_max_turns":
        result.status, result.failure = "limit", "turn limit"
        return result
    message = ""
    if final is not None and final.get("is_error"):
        errors = final.get("errors") or []
        message = str(final.get("result") or "; ".join(map(str, errors)) or final.get("subtype"))
    elif final is None:
        message = stderr.strip() or "the agent produced no result"
    error_text = f"{message} {stderr}"
    status = final.get("api_error_status") if final else None
    if final is None or (
        final.get("is_error")
        and (_INFRA_PATTERNS.search(error_text) or (isinstance(status, int) and status >= 429))
    ):
        result.status = "infra"
        result.failure = _short(message or stderr or f"agent exit code {exit_code}")
        result.fatal = bool(_FATAL_PATTERNS.search(error_text))
        return result
    if final.get("is_error"):
        # The agent itself gave up or crashed: its diff is still evaluated.
        result.failure = _short(message)
    return result


def _short(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# running ------------------------------------------------------------------------------


class ClaudeCodeAdapter:
    def __init__(self, runner: Runner, auth_env: str, bare: bool) -> None:
        self._run = runner
        self._auth_env = auth_env
        self._bare = bare

    def run(
        self,
        image: str,
        volume: str,
        configuration: AgentConfiguration,
        config_dir: Path,
        statement: str,
        run_dir: Path,
        timeout_s: float,
    ) -> AgentResult:
        """Run the agent once on `statement`; leave its files in `run_dir`."""
        run_dir.mkdir(parents=True, exist_ok=True)
        in_dir = run_dir / "in"
        in_dir.mkdir(exist_ok=True)
        (in_dir / "statement.txt").write_text(statement.strip() + "\n", encoding="utf-8")
        name = f"{CONTAINER_PREFIX}{uuid.uuid4().hex[:10]}"
        args = [
            "docker",
            "run",
            "--name",
            name,
            "-v",
            f"{volume}:{AGENT_MOUNT}:ro",
            "-v",
            f"{in_dir.resolve()}:/hindsight/in:ro",
            "-v",
            f"{config_dir.resolve()}:/hindsight/config:ro",
            "-e",
            self._auth_env,  # value comes from the host environment, never the command line
            "-e",
            f"HINDSIGHT_TIMEOUT_S={int(timeout_s)}",
            "-e",
            f"HINDSIGHT_UID={AGENT_UID}",
            "-e",
            "DISABLE_AUTOUPDATER=1",
            "-e",
            "DISABLE_UPDATES=1",
            "-e",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
            image,
            "bash",
            "-c",
            _IN_CONTAINER_SCRIPT,
            "hindsight-agent",
            *claude_command(configuration, self._bare),
        ]
        try:
            # Generous outer limit: the script enforces the agent's own timeout.
            outcome = self._run(args, timeout_s + 300)
            files = {}
            for source in ("transcript.jsonl", "agent-stderr.txt", "agent-exit", "diff.patch"):
                target = run_dir / source
                copied = self._run(["docker", "cp", f"{name}:/out/{source}", str(target)], 60)
                files[source] = (
                    target.read_text(encoding="utf-8", errors="replace")
                    if copied.returncode == 0 and target.exists()
                    else ""
                )
        finally:
            self._run(["docker", "rm", "-f", name], 60)
        if outcome.returncode != 0 or not files["agent-exit"].strip():
            return AgentResult(
                status="infra",
                failure=_short(f"agent container failed: {outcome.output.strip()[-300:]}"),
                diff="",
                transcript=files["transcript.jsonl"],
            )
        exit_code = int(files["agent-exit"].strip())
        return parse_result(
            exit_code,
            files["transcript.jsonl"],
            files["agent-stderr.txt"],
            files["diff.patch"],
            timeout_s,
        )


def remove_orphan_agent_containers(runner: Runner) -> int:
    listed = runner(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            f"name=^{CONTAINER_PREFIX}",
            "--filter",
            "name=^hindsight-eval-",
        ],
        60,
    )
    ids = listed.output.split() if listed.returncode == 0 else []
    if ids:
        runner(["docker", "rm", "-f", *ids], 120)
    return len(ids)
