"""Loading and validating evals.yaml (spec, section 8)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hindsight.mining.environment import EnvironmentSpec

_AI_TOOLS = (
    "claude|anthropic|codex|openai|chatgpt|copilot|gemini|cursor|deepseek|workbuddy|hunyuan"
    "|aider|windsurf|cline"  # no tools that are also common first names (Devin, Jules)
)
DEFAULT_AI_PATTERNS = [
    rf"(?i)\[({_AI_TOOLS})\]",
    rf"(?im)^co-authored-by:.*\b({_AI_TOOLS})\b",
    r"(?i)\b(produced|generated|written|created|authored)\s+(with|by|using)\s+"
    r"(the\s+)?(help\s+of\s+)?(an?\s+)?(ai|llm|" + _AI_TOOLS + r")\b",
    r"(?i)\bai[- ]assist(ed|ance)\b",
]


class ConfigError(ValueError):
    """Raised when evals.yaml is missing or invalid."""


@dataclass(frozen=True)
class ProjectConfig:
    repo: Path
    since: str | None = None
    test_paths: list[str] = field(default_factory=lambda: ["tests"])


@dataclass(frozen=True)
class TasksConfig:
    include_ai_assisted: bool = False
    stability_runs: int = 2
    statement_sources: tuple[str, ...] = ("issue", "commit", "llm_from_tests")
    min_commit_message_chars: int = 40
    issue_provider: str = "github"  # github | none
    github_repo: str | None = None  # "owner/name"; defaults to the origin remote
    llm_command: str | None = None  # reads the prompt on stdin, prints the statement
    ai_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_AI_PATTERNS))


@dataclass(frozen=True)
class EnvironmentConfig:
    strip_instruction_files: list[str] = field(default_factory=lambda: ["CLAUDE.md", "AGENTS.md"])
    spec: EnvironmentSpec = field(default_factory=EnvironmentSpec)
    build_timeout_s: float = 1800
    test_command: str | None = None  # must write JUnit XML to /out/junit.xml
    test_timeout_s: float = 900


AUTH_MODES = ("api_key", "subscription")
AUTH_ENV = {"api_key": "ANTHROPIC_API_KEY", "subscription": "CLAUDE_CODE_OAUTH_TOKEN"}
DEFAULT_DISALLOWED_TOOLS = ("WebFetch", "WebSearch")  # the fix is one search away


@dataclass(frozen=True)
class BudgetConfig:
    """RNF-01 to RNF-03. At least one of `max_usd` and `max_runs` is required to run."""

    max_usd: float | None = None
    max_runs: int | None = None
    per_run_timeout_min: float = 20


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    repetitions: int = 1
    seed: int = 0
    reference: str | None = None  # configuration the others are compared against
    tasks: tuple[str, ...] = ()  # commit sha prefixes; empty means every approved task
    parallelism: int = 1  # runs (agent + evaluation) at the same time (RF-29)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    target_mde: float | None = None  # a difference in pass rate, as a fraction (0.2 = 20 pp)
    pilot: str | None = None  # experiment whose runs feed `plan`; default: this one


@dataclass(frozen=True)
class AgentConfiguration:
    """One Claude Code setup under test. Paths are resolved against evals.yaml's folder."""

    id: str
    claude_code_version: str
    model: str | None = None
    claude_md: Path | None = None
    skills: tuple[Path, ...] = ()
    mcp_config: Path | None = None
    disallowed_tools: tuple[str, ...] = DEFAULT_DISALLOWED_TOOLS
    max_turns: int | None = None
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Config:
    project: ProjectConfig
    tasks: TasksConfig
    environment: EnvironmentConfig
    workdir: Path
    raw: dict[str, Any]
    auth_mode: str = "subscription"
    experiment: ExperimentConfig | None = None
    configurations: tuple[AgentConfiguration, ...] = ()

    @property
    def store_path(self) -> Path:
        return self.workdir / "hindsight.sqlite"

    def task_dir(self, commit_sha: str) -> Path:
        return self.workdir / "tasks" / commit_sha


def load_config(path: Path) -> Config:
    if not path.exists():
        raise ConfigError(f"{path} not found")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("top level must be a mapping")

    project_raw = raw.get("project") or {}
    if "repo" not in project_raw:
        raise ConfigError("project.repo is required")
    repo = (path.parent / str(project_raw["repo"])).resolve()
    since = project_raw.get("since")
    if since == "auto":
        # TODO: derive from the training cutoff of the configured models (RF-01).
        raise ConfigError("project.since: 'auto' is not implemented yet; use an ISO date")

    tasks_raw = raw.get("tasks") or {}
    env_raw = raw.get("environment") or {}
    strip = env_raw.get("strip_instruction_files")
    return Config(
        project=ProjectConfig(
            repo=repo,
            since=str(since) if since else None,
            test_paths=list(project_raw.get("test_paths") or ["tests"]),
        ),
        tasks=TasksConfig(
            include_ai_assisted=bool(tasks_raw.get("include_ai_assisted", False)),
            ai_patterns=list(tasks_raw.get("ai_patterns") or DEFAULT_AI_PATTERNS),
            stability_runs=_positive_int(tasks_raw, "stability_runs", 2),
            statement_sources=_statement_sources(tasks_raw),
            min_commit_message_chars=_positive_int(tasks_raw, "min_commit_message_chars", 40),
            issue_provider=_issue_provider(tasks_raw),
            github_repo=tasks_raw.get("github_repo"),
            llm_command=tasks_raw.get("llm_command"),
        ),
        environment=EnvironmentConfig(
            strip_instruction_files=(
                list(strip) if strip is not None else ["CLAUDE.md", "AGENTS.md"]
            ),
            spec=_environment_spec(env_raw),
            build_timeout_s=float(env_raw.get("build_timeout_s", 1800)),
            test_command=_test_command(env_raw),
            test_timeout_s=float(env_raw.get("test_timeout_s", 900)),
        ),
        workdir=(path.parent / str(raw.get("workdir", ".hindsight"))).resolve(),
        raw=raw,
        auth_mode=_auth_mode(raw.get("auth") or {}),
        experiment=_experiment(raw.get("experiment")),
        configurations=_configurations(raw.get("configurations"), path.parent),
    )


def _auth_mode(auth_raw: dict[str, Any]) -> str:
    mode = str(auth_raw.get("mode", "subscription"))
    if mode not in AUTH_MODES:
        raise ConfigError(f"auth.mode must be one of {list(AUTH_MODES)}")
    return mode


def _optional_number(section: dict[str, Any], key: str, kind: type) -> Any:
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ConfigError(f"{key} must be a positive number")
    return kind(value)


def _experiment(raw: Any) -> ExperimentConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw.get("name"):
        raise ConfigError("experiment must be a mapping with a name")
    budget_raw = raw.get("budget") or {}
    if not isinstance(budget_raw, dict):
        raise ConfigError("experiment.budget must be a mapping")
    tasks = raw.get("tasks") or []
    if tasks == "all":
        tasks = []
    if not isinstance(tasks, list):
        raise ConfigError("experiment.tasks must be 'all' or a list of commit shas")
    return ExperimentConfig(
        name=str(raw["name"]),
        repetitions=_positive_int(raw, "repetitions", 1),
        seed=int(raw.get("seed", 0)),
        reference=str(raw["reference"]) if raw.get("reference") else None,
        tasks=tuple(str(t) for t in tasks),
        parallelism=_positive_int(raw, "parallelism", 1),
        budget=BudgetConfig(
            max_usd=_optional_number(budget_raw, "max_usd", float),
            max_runs=_optional_number(budget_raw, "max_runs", int),
            per_run_timeout_min=_optional_number(budget_raw, "per_run_timeout_min", float) or 20,
        ),
        target_mde=_target_mde(raw),
        pilot=str(raw["pilot"]) if raw.get("pilot") else None,
    )


def _target_mde(raw: dict[str, Any]) -> float | None:
    value = _optional_number(raw, "target_mde", float)
    if value is not None and value > 1:
        raise ConfigError("experiment.target_mde is a fraction of the pass rate (0.2 = 20 pp)")
    return value


def _path(base: Path, value: Any, key: str) -> Path | None:
    if value in (None, "none", ""):
        return None
    resolved = (base / str(value)).resolve()
    if not resolved.exists():
        raise ConfigError(f"{key}: {resolved} not found")
    return resolved


def _configurations(raw: Any, base: Path) -> tuple[AgentConfiguration, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError("configurations must be a list")
    configurations = []
    for index, item in enumerate(raw):
        where = f"configurations[{index}]"
        if not isinstance(item, dict) or not item.get("id"):
            raise ConfigError(f"{where} must be a mapping with an id")
        version = str(item.get("claude_code_version") or "")
        if not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise ConfigError(f"{where}.claude_code_version must be an exact version like 2.1.321")
        disallowed = item.get("disallowed_tools")
        configurations.append(
            AgentConfiguration(
                id=str(item["id"]),
                claude_code_version=version,
                model=str(item["model"]) if item.get("model") else None,
                claude_md=_path(base, item.get("claude_md"), f"{where}.claude_md"),
                skills=tuple(
                    p
                    for s in item.get("skills") or []
                    if (p := _path(base, s, f"{where}.skills")) is not None
                ),
                mcp_config=_path(base, item.get("mcp_config"), f"{where}.mcp_config"),
                disallowed_tools=(
                    tuple(str(t) for t in disallowed)
                    if disallowed is not None
                    else DEFAULT_DISALLOWED_TOOLS
                ),
                max_turns=_optional_number(item, "max_turns", int),
                extra_args=tuple(str(a) for a in item.get("extra_args") or []),
            )
        )
    ids = [c.id for c in configurations]
    if len(set(ids)) != len(ids):
        raise ConfigError("configuration ids must be unique")
    return tuple(configurations)


def _environment_spec(env_raw: dict[str, Any]) -> EnvironmentSpec:
    defaults = EnvironmentSpec()
    build_env = env_raw.get("build_env") or {}
    if not isinstance(build_env, dict):
        raise ConfigError("environment.build_env must be a mapping")
    packages = env_raw.get("system_packages")
    return EnvironmentSpec(
        base_image=str(env_raw.get("base_image", defaults.base_image)),
        system_packages=(
            tuple(str(p) for p in packages) if packages is not None else defaults.system_packages
        ),
        build_env={str(k): str(v) for k, v in build_env.items()},
        deps_setup=str(env_raw.get("deps_setup", "")),
        deps_ref=str(env_raw.get("deps_ref", defaults.deps_ref)),
        setup=str(env_raw.get("setup", "")),
    )


def _test_command(env_raw: dict[str, Any]) -> str | None:
    command = env_raw.get("test_command")
    if command is None:
        return None
    command = str(command).strip()
    if "/out/junit.xml" not in command:
        raise ConfigError("environment.test_command must write JUnit XML to /out/junit.xml")
    return command


def _positive_int(section: dict[str, Any], key: str, default: int) -> int:
    value = section.get(key, default)
    if not isinstance(value, int) or value < 1:
        raise ConfigError(f"{key} must be a positive integer")
    return value


def _statement_sources(tasks_raw: dict[str, Any]) -> tuple[str, ...]:
    sources = tuple(tasks_raw.get("statement_sources") or ("issue", "commit", "llm_from_tests"))
    unknown = set(sources) - {"issue", "commit", "llm_from_tests"}
    if unknown:
        raise ConfigError(f"tasks.statement_sources has unknown entries: {sorted(unknown)}")
    return sources


def _issue_provider(tasks_raw: dict[str, Any]) -> str:
    provider = str(tasks_raw.get("issue_provider", "github"))
    if provider not in {"github", "none"}:
        raise ConfigError("tasks.issue_provider must be 'github' or 'none' (gitlab is planned)")
    return provider
