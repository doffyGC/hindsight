"""`hindsight report`: the statistical report of an experiment (RF-20 to RF-23, RE-01 to RE-09).

Everything is recomputed from the SQLite store, never from the agent (RF-22), and the output
depends only on the store and the number of resamples: no clock, no unseeded randomness, so
the same store gives byte-identical files (RNF-08, CA-04). The analysis is a plain dict that
is written as JSON (RF-23) and rendered as a self-contained HTML page (RF-20, RF-21).
"""

from __future__ import annotations

import html
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from hindsight import __version__
from hindsight.stats import CONFIDENCE, Attempt, Interval, bootstrap, summarize, verdict
from hindsight.store import RunRecord, Store

DEFAULT_RESAMPLES = 10_000
METRICS = ("pass_rate", "pass_k", "cost_per_run", "cost_per_solve", "seconds_per_solve")


class ReportError(Exception):
    """The experiment cannot be reported; the message says what to do."""


@dataclass(frozen=True)
class ReportFiles:
    html: Path
    json: Path


def analyze(store: Store, name: str, resamples: int = DEFAULT_RESAMPLES) -> dict:
    record = store.experiment(name)
    if record is None:
        known = ", ".join(store.experiment_names()) or "none yet"
        raise ReportError(f"No experiment named {name!r} in the store (known: {known}).")
    spec = record.spec
    runs = store.runs(name)
    stored_configs = {c.id: c for c in store.configurations(name)}
    order = list(spec.get("configurations") or [])
    order += sorted({r.configuration_id for r in runs} - set(order))
    reference = spec.get("reference") if spec.get("reference") in order else None
    reference_declared = reference is not None
    if reference is None and len(order) > 1:
        reference = order[0]
    k = int(spec.get("repetitions") or 1)
    seed = int(spec.get("seed") or 0)

    by_task: dict[str, dict[str, list[RunRecord]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        by_task[run.task_sha][run.configuration_id].append(run)
    shas = set(spec.get("tasks") or []) | set(by_task)
    tasks = sorted(
        (store.get_task(sha) for sha in shas),
        key=lambda t: (t.commit_date, t.commit_sha) if t else ("", ""),
    )
    task_info = {t.commit_sha: t for t in tasks if t is not None}
    ordered_shas = [t.commit_sha for t in tasks if t is not None]
    ordered_shas += sorted(shas - set(ordered_shas))

    samples = []
    for sha in ordered_shas:
        attempts = {
            config: [
                Attempt(r.status == "passed", r.cost_usd, r.duration_ms)
                for r in by_task[sha].get(config, [])
                if r.status != "infra"
            ]
            for config in order
        }
        attempts = {c: a for c, a in attempts.items() if a}
        if attempts:
            samples.append(attempts)
    intervals = bootstrap(samples, lambda s: summarize(s, order, reference, k), resamples, seed)

    configurations = []
    for config in order:
        config_runs = [r for r in runs if r.configuration_id == config]
        statuses = Counter(r.status for r in config_runs)
        stored = stored_configs.get(config)
        valid = [r for r in config_runs if r.status != "infra"]
        configurations.append(
            {
                "id": config,
                "hash": stored.hash if stored else None,
                "claude_code_version": stored.claude_code_version if stored else None,
                "model": stored.model if stored else None,
                "versions_seen": sorted({r.claude_code_version for r in valid} - {None}),
                "models_seen": sorted({r.model for r in valid} - {None}),
                "runs": {s: statuses.get(s, 0) for s in ("passed", "failed", "limit", "infra")},
                "tasks": sum(1 for s in samples if config in s),
                "tasks_with_k": sum(1 for s in samples if len(s.get(config, [])) >= k),
                "total_cost_usd": round(sum(r.cost_usd or 0 for r in config_runs), 6),
                "runs_without_cost": sum(1 for r in valid if r.cost_usd is None),
                **{m: intervals[(config, m)].as_dict() for m in METRICS},
            }
        )

    comparisons = []
    for config in order:
        if reference is None or config == reference:
            continue
        delta: Interval = intervals[(config, "delta")]
        paired = [s for s in samples if config in s and reference in s]
        rate = lambda attempts: sum(a.passed for a in attempts) / len(attempts)  # noqa: E731
        diffs = [rate(s[config]) - rate(s[reference]) for s in paired]
        comparisons.append(
            {
                "configuration": config,
                "reference": reference,
                "delta": delta.as_dict(),
                "verdict": verdict(delta),
                "tasks": len(paired),
                "tasks_better": sum(1 for d in diffs if d > 0),
                "tasks_worse": sum(1 for d in diffs if d < 0),
                "tasks_tied": sum(1 for d in diffs if d == 0),
            }
        )

    task_rows = []
    for sha in ordered_shas:
        task = task_info.get(sha)
        cells = {}
        for config in order:
            config_runs = sorted(by_task[sha].get(config, []), key=lambda r: r.repetition)
            valid = [r for r in config_runs if r.status != "infra"]
            cells[config] = {
                "passed": sum(1 for r in valid if r.status == "passed"),
                "valid": len(valid),
                "limit": sum(1 for r in valid if r.status == "limit"),
                "infra": len(config_runs) - len(valid),
                "failures": [
                    f"#{r.repetition}: {r.failure or r.status}"
                    for r in valid
                    if r.status != "passed"
                ],
            }
        ran = [c for c in cells.values() if c["valid"]]
        flag = None
        if len(ran) == len(order) and ran:
            if all(c["passed"] == c["valid"] for c in ran):
                flag = "ceiling"
            elif all(c["passed"] == 0 for c in ran):
                flag = "floor"
        task_rows.append(
            {
                "sha": sha,
                "subject": task.subject if task else None,
                "commit_date": task.commit_date if task else None,
                "results": cells,
                "flag": flag,
            }
        )

    planned = len(spec.get("tasks") or []) * len(spec.get("configurations") or []) * k
    infra_pending = sum(1 for r in runs if r.status == "infra")
    valid_runs = len(runs) - infra_pending
    images = sorted({r.image_digest for r in runs if r.image_digest})
    target_mde = spec.get("target_mde")
    planned_mde = spec.get("planned_mde")

    warnings = []
    if planned and valid_runs < planned:
        warnings.append(
            f"Partial results: {valid_runs} of {planned} planned runs are finished "
            f"({infra_pending} infrastructure failures waiting for a retry). Run "
            "'hindsight run' again to complete the experiment."
        )
    short = [c["id"] for c in configurations if c["tasks_with_k"] < c["tasks"]]
    if short:
        warnings.append(
            f"pass^{k} only uses tasks with at least {k} valid runs; some tasks of "
            f"{', '.join(short)} have fewer."
        )
    if len(order) > 2:
        warnings.append(
            "More than two configurations: each is compared with the reference and the "
            "intervals are not corrected for multiple comparisons (RE-07)."
        )
    if not reference_declared and reference is not None:
        warnings.append(
            f"No experiment.reference was declared; comparing against {reference!r}, the "
            "first configuration."
        )
    if planned_mde and planned_mde.get("mde") is None:
        warnings.append(
            "The plan found no effect this experiment could reliably detect: it needs more "
            "tasks or repetitions (see 'hindsight plan')."
        )
    elif not planned_mde:
        warnings.append(
            "No minimum detectable effect was planned ('hindsight run' records it once a "
            "pilot exists; see 'hindsight plan'). An inconclusive result may only mean the "
            "experiment is too small to see the effect."
        )
    else:
        warnings.append(
            f"The experiment was planned to detect {planned_mde['mde'] * 100:.0f} pp with "
            f"{planned_mde['power']:.0%} power; smaller effects are likely to come out "
            "inconclusive."
        )
    for c in configurations:
        if c["runs_without_cost"]:
            warnings.append(
                f"{c['id']}: {c['runs_without_cost']} runs have no cost estimate (killed before "
                "Claude Code reported it); its costs are underestimated."
            )
        if len(c["versions_seen"]) > 1 or len(c["models_seen"]) > 1:
            warnings.append(
                f"{c['id']}: runs used several Claude Code versions or models "
                f"({', '.join(c['versions_seen'] + c['models_seen'])})."
            )

    return {
        "experiment": name,
        "hindsight_version": record.hindsight_version,
        "report_version": __version__,
        "updated_at": record.updated_at,
        "auth_mode": spec.get("auth_mode"),
        "method": {
            "tasks": len(samples),
            "repetitions": k,
            "resamples": resamples,
            "seed": seed,
            "confidence": CONFIDENCE,
            "reference": reference,
            "target_mde": target_mde,
            "planned_mde": planned_mde,
        },
        "completeness": {"planned": planned, "valid": valid_runs, "infra": infra_pending},
        "image_digests": images,
        "configurations": configurations,
        "comparisons": comparisons,
        "tasks": task_rows,
        "funnel": [
            {
                "stage": str(row.stage),
                "passed": row.passed,
                "discarded": row.discarded,
                "reasons": row.reasons,
            }
            for row in store.funnel()
        ],
        "warnings": warnings,
    }


def write_report(analysis: dict, html_path: Path) -> ReportFiles:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = html_path.with_suffix(".json")
    json_path.write_text(to_json(analysis), encoding="utf-8")
    html_path.write_text(render_html(analysis), encoding="utf-8")
    return ReportFiles(html_path, json_path)


def to_json(analysis: dict) -> str:
    return json.dumps(analysis, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# Rendering -------------------------------------------------------------------------------


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f}%"


def _pp(value: float | None) -> str:
    if value is None:
        return "–"
    points = value * 100
    return f"{'+' if points > 0 else '−' if points < 0 else '±'}{abs(points):.0f} pp"


def _usd(value: float | None) -> str:
    return "–" if value is None else f"${value:.3f}"


def _seconds(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value:.0f} s" if value < 120 else f"{value / 60:.1f} min"


def _with_ci(interval: dict, fmt) -> str:
    if interval["estimate"] is None:
        return '<span class="muted">–</span>'
    if interval["low"] is None:
        return fmt(interval["estimate"])
    return (
        f'{fmt(interval["estimate"])} <span class="ci">[{fmt(interval["low"])}, '
        f"{fmt(interval['high'])}]</span>"
    )


VERDICT_TEXT = {
    "better": "better",
    "worse": "worse",
    "inconclusive": "inconclusive",
}


def _forest(analysis: dict) -> str:
    """Inline SVG: each comparison's difference and 95% interval against zero."""
    comparisons = [c for c in analysis["comparisons"] if c["delta"]["estimate"] is not None]
    if not comparisons:
        return ""
    planned = analysis["method"]["planned_mde"] or {}
    mde = planned.get("mde") or analysis["method"]["target_mde"]
    bounds = [0.25]
    for c in comparisons:
        d = c["delta"]
        bounds += [abs(v) for v in (d["estimate"], d["low"], d["high"]) if v is not None]
    if mde:
        bounds.append(mde)
    span = min(1.0, math.ceil(max(bounds) * 1.1 * 4) / 4)  # a multiple of 25 pp
    width, left, right, row = 640, 150, 20, 34
    height = 30 + row * len(comparisons) + 24
    plot = width - left - right

    def x(value: float) -> float:
        return left + (value + span) / (2 * span) * plot

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="forest" role="img" '
        f'aria-label="Difference in pass rate with 95% intervals">'
    ]
    if mde:
        for sign in (-1, 1):
            parts.append(
                f'<line x1="{x(sign * mde):.1f}" x2="{x(sign * mde):.1f}" y1="14" '
                f'y2="{height - 24}" class="mde"/>'
            )
        parts.append(f'<text x="{x(mde):.1f}" y="10" class="tick" text-anchor="middle">MDE</text>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="14" y2="{height - 24}" class="zero"/>')
    for i, c in enumerate(comparisons):
        y = 30 + row * i + row / 2 - 6
        d = c["delta"]
        cls = c["verdict"]
        parts.append(
            f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="label">'
            f"{_e(c['configuration'])}</text>"
        )
        if d["low"] is not None:
            parts.append(
                f'<line x1="{x(d["low"]):.1f}" x2="{x(d["high"]):.1f}" y1="{y:.1f}" '
                f'y2="{y:.1f}" class="ci-line {cls}"/>'
            )
        parts.append(f'<circle cx="{x(d["estimate"]):.1f}" cy="{y:.1f}" r="5" class="{cls}"/>')
    axis_y = height - 10
    steps = round(span * 4)
    for value in (i / 4 for i in range(-steps, steps + 1)):
        parts.append(
            f'<text x="{x(value):.1f}" y="{axis_y}" text-anchor="middle" class="tick">'
            f"{_pp(value)}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _headline(analysis: dict) -> str:
    if not analysis["comparisons"]:
        return "<p>Only one configuration: nothing to compare.</p>"
    items = []
    for c in analysis["comparisons"]:
        d = c["delta"]
        ci = f" (95% CI {_pp(d['low'])} to {_pp(d['high'])})" if d["low"] is not None else ""
        items.append(
            f'<li><span class="badge {c["verdict"]}">{VERDICT_TEXT[c["verdict"]]}</span> '
            f"<strong>{_e(c['configuration'])}</strong> vs {_e(c['reference'])}: "
            f"{_pp(d['estimate'])} in pass rate{ci}, over {c['tasks']} tasks "
            f"({c['tasks_better']} better, {c['tasks_worse']} worse, {c['tasks_tied']} tied)."
            "</li>"
        )
    return f'<ul class="headline">{"".join(items)}</ul>'


def _configurations_table(analysis: dict) -> str:
    k = analysis["method"]["repetitions"]
    head = (
        "<tr><th>Configuration</th><th>Pass rate</th>"
        f"<th>pass^{k}</th><th>Cost per run</th><th>Cost per solved task</th>"
        "<th>Agent time per solved task</th><th>Runs</th></tr>"
    )
    rows = []
    for c in analysis["configurations"]:
        runs = c["runs"]
        valid = runs["passed"] + runs["failed"] + runs["limit"]
        detail = f"{runs['passed']}/{valid} passed"
        if runs["limit"]:
            detail += f", {runs['limit']} hit a limit"
        if runs["infra"]:
            detail += f", {runs['infra']} infra pending"
        rows.append(
            f"<tr><th scope=row>{_e(c['id'])}</th>"
            f"<td>{_with_ci(c['pass_rate'], _pct)}</td>"
            f"<td>{_with_ci(c['pass_k'], _pct)}</td>"
            f"<td>{_with_ci(c['cost_per_run'], _usd)}</td>"
            f"<td>{_with_ci(c['cost_per_solve'], _usd)}</td>"
            f"<td>{_with_ci(c['seconds_per_solve'], _seconds)}</td>"
            f"<td>{detail}</td></tr>"
        )
    return f"<table><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"


def _task_matrix(analysis: dict) -> str:
    configs = [c["id"] for c in analysis["configurations"]]
    head = "".join(f"<th>{_e(c)}</th>" for c in configs)
    rows = []
    for task in analysis["tasks"]:
        cells = []
        for config in configs:
            cell = task["results"][config]
            if not cell["valid"]:
                pending = f" ({cell['infra']} infra)" if cell["infra"] else ""
                cells.append(f'<td class="cell empty">not run{pending}</td>')
                continue
            rate = cell["passed"] / cell["valid"]
            title = "\n".join(cell["failures"]) or "all passed"
            cells.append(
                f'<td class="cell" style="--rate:{rate:.3f}" title="{_e(title)}">'
                f"{cell['passed']}/{cell['valid']}</td>"
            )
        flag = f'<span class="flag">{task["flag"]}</span>' if task["flag"] else ""
        subject = _e(task["subject"] or "")
        rows.append(
            f"<tr><th scope=row><code>{_e(task['sha'][:9])}</code> "
            f'<span class="subject">{subject}</span>{flag}</th>{"".join(cells)}</tr>'
        )
    return (
        f'<table class="matrix"><thead><tr><th>Task</th>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _funnel(analysis: dict) -> str:
    rows = []
    for row in analysis["funnel"]:
        if not row["passed"] and not row["discarded"]:
            continue
        reasons = "; ".join(f"{_e(r)}: {n}" for r, n in list(row["reasons"].items())[:4])
        rows.append(
            f"<tr><th scope=row>{_e(row['stage'])}</th><td>{row['passed']}</td>"
            f"<td>{row['discarded']}</td><td class='muted'>{reasons}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Stage</th><th>Passed</th><th>Discarded</th>"
        f"<th>Main reasons</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _method(analysis: dict) -> str:
    m = analysis["method"]
    planned = m["planned_mde"] or {}
    if planned.get("mde") is not None:
        mde = (
            f"{_pp(planned['mde']).replace('+', '')} ({planned['power']:.0%} power, "
            f"T = {planned['tasks']}, k = {planned['repetitions']}, "
            + (
                f"from a pilot of {planned['pilot_runs']} runs)"
                if planned["source"] == "pilot"
                else "uniform prior)"
            )
        )
    elif planned:
        mde = f"not detectable with T = {planned['tasks']}, k = {planned['repetitions']}"
    else:
        mde = "not planned"
    target = _pp(m["target_mde"]).replace("+", "") if m["target_mde"] else "not set"
    rows = [
        ("Tasks analysed (T)", m["tasks"]),
        ("Repetitions planned (k)", m["repetitions"]),
        ("Bootstrap resamples (B)", f"{m['resamples']:,}"),
        ("Seed", m["seed"]),
        ("Reference", m["reference"] or "–"),
        ("Planned MDE", mde),
        ("Target MDE", target),
        (
            "Runs",
            f"{analysis['completeness']['valid']} of {analysis['completeness']['planned']} planned",
        ),
        ("Task images", len(analysis["image_digests"])),
        ("Hindsight", f"{analysis['hindsight_version']} (report {analysis['report_version']})"),
        ("Auth", analysis["auth_mode"] or "–"),
    ]
    for c in analysis["configurations"]:
        rows.append(
            (
                f"Configuration {c['id']}",
                f"Claude Code {c['claude_code_version']}, {c['model'] or 'default model'}, "
                f"hash {(c['hash'] or '–')[:12]}",
            )
        )
    body = "".join(f"<tr><th scope=row>{_e(a)}</th><td>{_e(b)}</td></tr>" for a, b in rows)
    return f'<table class="kv"><tbody>{body}</tbody></table>'


_CSS = """
:root{--bg:#fbfbf9;--fg:#1d1d1b;--muted:#6b6b66;--line:#e3e2dc;--card:#fff;
--better:#1f7a4d;--worse:#b3362b;--inconclusive:#8a7a35;--cell:31 122 77;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#161615;--fg:#ececea;
--muted:#9b9b95;--line:#33332f;--card:#1e1e1c;--better:#5cc28f;--worse:#ef7d70;
--inconclusive:#d6c477;--cell:92 194 143;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#161615;--fg:#ececea;--muted:#9b9b95;--line:#33332f;
--card:#1e1e1c;--better:#5cc28f;--worse:#ef7d70;--inconclusive:#d6c477;--cell:92 194 143;
color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,
"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 10px}
.sub,.muted,.ci{color:var(--muted)}.ci{font-size:13px;white-space:nowrap}
.headline{list-style:none;padding:0;margin:18px 0}.headline li{margin:8px 0}
.badge{display:inline-block;padding:1px 8px;border-radius:4px;font-size:12px;font-weight:600;
text-transform:uppercase;letter-spacing:.04em;color:var(--bg)}
.badge.better{background:var(--better)}.badge.worse{background:var(--worse)}
.badge.inconclusive{background:var(--inconclusive)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
thead th{font-weight:600;color:var(--muted);font-size:13px}
.kv th{width:240px;font-weight:500}
.matrix td.cell{text-align:center;font-variant-numeric:tabular-nums;
background:rgb(var(--cell) / calc(var(--rate) * .55 + .04))}
.matrix td.empty{color:var(--muted);text-align:center;font-size:12px}
.subject{color:var(--muted);font-size:13px;margin-left:4px}
.flag{margin-left:8px;font-size:11px;border:1px solid var(--line);border-radius:4px;
padding:0 5px;color:var(--muted)}
.warnings{border-left:3px solid var(--inconclusive);padding:4px 14px;margin:18px 0}
.warnings li{margin:4px 0}
svg.forest{width:100%;max-width:640px;height:auto;display:block}
.forest text{fill:var(--fg);font-size:13px}.forest .tick{fill:var(--muted);font-size:11px}
.forest .zero{stroke:var(--muted);stroke-dasharray:3 3}
.forest .mde{stroke:var(--line);stroke-width:2}
.forest .ci-line{stroke-width:3}.forest circle.better{fill:var(--better)}
.forest circle.worse{fill:var(--worse)}.forest circle.inconclusive{fill:var(--inconclusive)}
.forest .ci-line.better{stroke:var(--better)}.forest .ci-line.worse{stroke:var(--worse)}
.forest .ci-line.inconclusive{stroke:var(--inconclusive)}
code{font-size:13px}
"""


def render_html(analysis: dict) -> str:
    warnings = "".join(f"<li>{_e(w)}</li>" for w in analysis["warnings"])
    cost_note = (
        "Costs are Claude Code's estimates (total_cost_usd); with a subscription, usage limits "
        "are billed instead."
        if analysis["auth_mode"] == "subscription"
        else "Costs are Claude Code's estimates (total_cost_usd)."
    )
    m = analysis["method"]
    k = m["repetitions"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hindsight: {_e(analysis["experiment"])}</title>
<style>{_CSS}</style></head>
<body><main>
<h1>{_e(analysis["experiment"])}</h1>
<p class="sub">Hindsight experiment report · {m["tasks"]} tasks · k = {m["repetitions"]} ·
{analysis["completeness"]["valid"]} runs · data as of {_e(analysis["updated_at"])}</p>
{_headline(analysis)}
{_forest(analysis)}
<p class="muted">Difference in pass rate against the reference, averaged over tasks (paired),
with a 95% interval from a hierarchical bootstrap. A result is called better or worse only
when the whole interval is on one side of zero.</p>
{f'<ul class="warnings">{warnings}</ul>' if warnings else ""}
<h2>Configurations</h2>
<div class="scroll">{_configurations_table(analysis)}</div>
<p class="muted">Pass rate: mean over tasks of the share of runs that passed. pass^{k}: chance
that {k} fresh runs all pass (unbiased estimator). Cost and time
per solved task: everything spent divided by the runs that passed. {cost_note}
Infrastructure failures are retried and never counted.</p>
<h2>Tasks</h2>
<div class="scroll">{_task_matrix(analysis)}</div>
<p class="muted">Runs passed out of valid runs. Hover a cell for the failures. Tasks every
configuration always solves (ceiling) or never solves (floor) cannot tell configurations
apart.</p>
<h2>Mining funnel</h2>
<div class="scroll">{_funnel(analysis)}</div>
<h2>Method and reproducibility</h2>
<div class="scroll">{_method(analysis)}</div>
</main></body></html>
"""
