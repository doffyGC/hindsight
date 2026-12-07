# Hindsight

> Does your Claude Code configuration actually help, or is the difference just noise?

Hindsight mines a repository's git history into **verifiable eval tasks** and compares
Claude Code configurations (model, CLAUDE.md, skills, MCP servers) with **statistical rigor**.

- **Tasks with an objective answer key.** Only commits whose tests fail on the parent and pass
  on the commit (fail-to-pass) become tasks. The agent never sees those tests.
- **Statistics as a feature.** Paired design, hierarchical bootstrap confidence intervals,
  power analysis before spending, and consistency (pass^k), not single-run averages.
- **Built for individuals.** Local CLI, Docker sandboxes, mandatory budget caps.

## Status

Early development. The V1.0 requirements are defined and a manual end-to-end spike on
[tobymao/sqlglot](https://github.com/tobymao/sqlglot) succeeded. Implemented so far:

| Command | What it does | Status |
| --- | --- | --- |
| `mine` | History → fail-to-pass tasks | Done: candidates, AI filter, snapshots, images, F2P/P2P |
| `review` | Human curation of task statements | Done: approve, edit, discard, leakage hints |
| `plan` | Cost estimate and minimum detectable effect | Done: cost and time from a pilot, MDE by simulation, tasks needed, ceiling/floor flags |
| `run` | Run configurations in sandboxes | Done: interleaved, resumable, budget caps, evaluation |
| `report` | Statistical HTML report | Done: paired difference with bootstrap CI, pass^k, cost per solved task, task matrix, JSON |

## Quick start

```bash
pip install -e ".[dev]"
git clone https://github.com/tobymao/sqlglot.git ../sqlglot
hindsight mine --config examples/evals.sqlglot.yaml                         # dry run: counts only
hindsight mine --config examples/evals.sqlglot.yaml --no-dry-run --limit 5  # snapshots, images, funnel
```

Snapshots and the SQLite store go to `.hindsight/` next to the config file (`workdir` option).
Each task gets `work/` (the parent commit in a fresh one-commit repository, without
instruction files such as CLAUDE.md) and `gold/` (the commit's test files, for the evaluator).
Images come in two layers: a shared `hindsight-deps` image with all dependencies, built once,
and a thin `hindsight-task` image per task (a few MB). Gold tests never enter any image.

Each task is then classified: the gold tests run on the parent commit (before) and with the
commit's changes applied (after, twice), in containers without network. Tests that fail before
and pass in every after run are **fail-to-pass**; tests that pass in both are **pass-to-pass**;
tests whose after outcome changes are flaky and ignored. Only tasks with at least one
fail-to-pass test are kept. Use `--no-build` or `--no-classify` to stop earlier.

Mining is resumable: candidates that already reached the final stage are skipped (`--force`
redoes them). Accepted tasks get a statement from the first usable source in a cascade: the
GitHub issue or PR referenced in the commit, the commit message, or a model that only sees the
tests (`tasks.llm_command`). When a source fails (GitHub rate limit, a rejected token, a broken
`llm_command`), `mine` says why and how many tasks are still without a statement. Fix it and
rerun only that step with `hindsight mine --statements-only`: no new candidates, no Docker
builds (add `--refresh-statements` to rewrite the statements no human has edited). Then a
human curates every statement:

```bash
hindsight review --config examples/evals.sqlglot.yaml
```

`review` shows each task's statement, its fail-to-pass tests and **leakage hints**: names that
the fix introduces but the tests never use, or code copied from the fix. You approve, edit (in
`$EDITOR`), discard, or view the reference fix.

## Running an experiment

Declare what to compare in `experiment` and `configurations` (see the example config), then:

```bash
export CLAUDE_CODE_OAUTH_TOKEN=...   # auth.mode: subscription (or ANTHROPIC_API_KEY for api_key)
hindsight run -c evals.yaml                            # dry run: plan, progress, estimate
hindsight run -c evals.yaml --no-dry-run --max-runs 4  # a pilot
hindsight run -c evals.yaml --no-dry-run               # the rest; run again to resume
```

Before spending, run a cheap pilot and ask what the full experiment can detect:

```bash
hindsight run -c evals.yaml --no-dry-run --max-runs 20   # pilot
hindsight plan -c evals.yaml
```

`plan` estimates cost and time from the pilot's runs, and the **minimum detectable effect**
(MDE): the smallest difference in pass rate that the planned tasks and repetitions would call
*better* in 80% of simulated experiments. Task difficulty comes from the pilot (or a uniform
prior, flagged, without one). With `experiment.target_mde` (e.g. `0.2` for 20 pp) it also
says how many tasks each number of repetitions needs. Tasks that every configuration solved,
or none did, in the pilot are flagged: they cannot tell configurations apart. `run` records
the MDE planned from the pilot with the experiment, and the report shows it next to the
result. To use a pilot from another experiment, set `experiment.pilot` to its name.

Every configuration runs on every approved task `repetitions` times. The order is
interleaved and seeded: each round visits the tasks in random order, and a task's
configurations run back to back in random order, so changes in the API over hours hit them
alike.

Each run is two throwaway containers from the task image:

1. **The agent.** Claude Code, at the pinned version, is installed once into a Docker volume
   and mounted read-only. It runs as an unprivileged user with the statement on stdin and a
   time limit. The configuration's CLAUDE.md and skills are placed in the repository but kept
   out of the diff, and `WebFetch`/`WebSearch` are disabled by default.
2. **The evaluation.** This container has no network. The agent's diff is applied, the gold
   tests are copied in, and the run passes only if every fail-to-pass and pass-to-pass test
   passes.

Every run's diff, transcript, tokens, estimated cost, duration, Claude Code version, model and
configuration hash are stored in SQLite. Runs are saved one at a time, so an interrupted
experiment resumes where it stopped.

Failures fall into three groups:

- **Limit:** the run hit the time or turn cap. It counts as a failure of the configuration.
- **Infrastructure:** Docker failed, the credentials were rejected, or a usage limit was hit.
  These runs are retried later and never count against a configuration. Credential and quota
  errors stop the experiment at once.
- **Budget:** `budget.max_usd` and `budget.max_runs` stop scheduling new runs once reached.
  If the estimate already exceeds the cap, the run refuses to start.

Changing a configuration after it has run is refused; give the experiment a new name.

## Reading the results

```bash
hindsight report -c evals.yaml          # writes <workdir>/reports/<experiment>.html and .json
hindsight report -c evals.yaml --json   # the same aggregated results on stdout
```

The report is recomputed from SQLite alone, never by rerunning the agent, and the same store
always gives byte-identical files. It shows:

- **The comparison.** For each configuration against `experiment.reference`: the mean over
  tasks of the per-task difference in pass rate, with a 95% interval from a hierarchical
  bootstrap (tasks, then runs within each task; 10,000 resamples seeded by
  `experiment.seed`). It says *better* or *worse* only when the whole interval is on one side
  of zero; otherwise *inconclusive*.
- **Per configuration:** pass rate, pass^k (the chance that k fresh runs all pass, unbiased
  estimator), cost per run, and cost and agent time per solved task, each with its interval.
- **Per task:** a task × configuration matrix (hover for the failures), with tasks that every
  configuration always or never solves flagged as ceiling or floor.
- The mining funnel, and everything needed to reproduce the numbers: T, k, B, seed, Claude
  Code versions, models, configuration hashes. Partial experiments and other caveats are
  listed as warnings at the top.

## Development

```bash
pytest
ruff check . && ruff format --check .
```

Commits authored or co-authored by AI tools are excluded from mining by default, so that an
agent is not evaluated on reference solutions written by an agent.

## License

MIT. Repositories mined by Hindsight keep their own licenses; exported tasks include the
attribution those licenses require.
