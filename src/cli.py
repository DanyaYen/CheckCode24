"""CLI entry point for CheckCode24 (`codejudge`)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click
import yaml
from rich.console import Console
from rich.prompt import Confirm, Prompt
from rich.table import Table

from src.analyzer.compare import CompareError, DriftReport, run_compare
from src.analyzer.graph import AnalysisResult, analyze
from src.analyzer.parser import parse_repository
from src.analyzer.repo import analyze_repository
from src.judge.llm_judge import (
    DEFAULT_CACHE_DIR,
    Judgment,
    TokenUsage,
    cost_summary,
    judge_findings,
    split_judgments,
)
from src.judge.drift_judge import DriftVerdict, judge_drift, verdict_to_dict
from src.judge.triage import TriageSignal, TriageUsage, signals_to_dicts, triage
from src import targets, ui
from src.visualizer.html_report import DEFAULT_MAX_NODES, render_report

PROJECT_ROOT = targets.PROJECT_ROOT
DEFAULT_RULES_PATH = PROJECT_ROOT / "rules" / "default_rules.yaml"
# Reports and the LLM cache live in the project (not the cwd), so `codejudge` behaves the
# same from any directory and repeated demo runs always hit the cache.
REPORTS_DIR = PROJECT_ROOT / "reports"
CACHE_DIR = PROJECT_ROOT / DEFAULT_CACHE_DIR
MODES: dict[str, str] = {
    "1": "Full AI Audit (Jev + DeepSeek)",
    "2": "AI Drift Compare (Pre/Post Mar 2025)",
    "3": "Fast Deterministic Only",
}

console = Console()


def _load_env() -> None:
    """Load `.env` from the cwd (if any) and from the project root (works from anywhere)."""
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return
    load_dotenv(find_dotenv(usecwd=True), override=False)
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def load_rules(path: Path) -> dict[str, Any]:
    """Load the YAML rules file (missing file -> empty rules)."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise click.ClickException(f"Rules file {path} must contain a YAML mapping.")
    return data


def _print_summary(result: AnalysisResult, top: int, timings: dict[str, float]) -> None:
    """Render the deterministic Rich terminal summary."""
    console.print()
    ui.repo_panel(console, result)
    console.print(
        f"  [dim]{result.total_edges:,} import edges · {result.cyclic_components} cyclic components · "
        + " · ".join(f"{stage} {secs:.2f}s" for stage, secs in timings.items())
        + "[/dim]"
    )

    table = Table(title=f"Top {min(top, len(result.findings))} hotspots", title_justify="left")
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column("Risk", justify="right", style="bold red", no_wrap=True)
    table.add_column("File:lines", overflow="fold", min_width=28, ratio=3)
    table.add_column("Module", overflow="ellipsis", no_wrap=True, max_width=18)
    table.add_column("In", justify="right", no_wrap=True)
    table.add_column("Out", justify="right", no_wrap=True)
    table.add_column("LOC", justify="right", no_wrap=True)
    table.add_column("Churn", justify="right", no_wrap=True)
    table.add_column("Cyc", justify="right", no_wrap=True)
    table.add_column("Flags", overflow="fold", ratio=2)
    for rank, f in enumerate(result.findings[:top], start=1):
        table.add_row(
            str(rank),
            f"{f.risk_score:.2f}",
            f"{f.file_path}:{f.line_start}-{f.line_end}",
            f.module,
            str(f.fan_in),
            str(f.fan_out),
            str(f.loc),
            str(f.churn),
            str(f.cycles),
            "; ".join(f.flags) or "-",
        )
    console.print(table)

    if result.cycles:
        console.print("[bold]Shortest cycles[/bold]")
        for cyc in result.cycles[: min(top, 5)]:
            hops = " → ".join(f"{e.source} [dim](L{e.line})[/dim]" for e in cyc.edges)
            console.print(f"  [yellow]len {cyc.length}[/yellow] {hops} → {cyc.nodes[0]}")


def _print_judgments(judgments: list[Judgment]) -> None:
    """Render Stage 7 explanations: actionable findings first, healthy hubs compactly."""
    console.print()
    actionable, healthy = split_judgments(judgments)
    for rank, j in enumerate(actionable, start=1):
        tag = {"llm": "LLM", "cache": "cache", "deterministic": "facts"}[j.source]
        check = "" if j.verified else " [red](LLM lines rejected)[/red]"
        console.print(
            f"[bold]#{rank}[/bold] [magenta]{j.severity.upper()}[/magenta] {j.title} "
            f"[dim]({tag})[/dim]\n   [cyan]{j.file_path}:{j.line_start}-{j.line_end}[/cyan]{check}"
        )
        console.print(f"   {j.assessment}")
        console.print(f"   [green]Fix:[/green] {j.recommendation}")
        for note in j.notes:
            console.print(f"   [yellow]⚠ {note}[/yellow]")
    if healthy:
        console.print("[bold]Reviewed & healthy hubs[/bold] [dim](judge: no refactoring needed)[/dim]")
        for j in healthy:
            console.print(f"   [green]✓[/green] [cyan]{j.file_path}[/cyan] — {j.title}")




def _usd(x: float | None) -> str:
    return f"${x:.6f}" if x is not None else "n/a"


def _print_triage(winners: list[str], signals: dict[str, TriageSignal], usage: TriageUsage) -> None:
    """Render the Stage 6a re-ranking table and status."""
    console.print()
    if usage.mode != "jev":
        console.print(f"[bold]Tier-1 triage:[/bold] off ({usage.reason}); using deterministic ranking")
        return
    table = Table(title=f"Tier-1 Jev triage ({usage.model}) · {usage.candidates} candidates",
                  title_justify="left")
    for col, kw in (("#", {"justify": "right"}), ("Det#", {"justify": "right"}),
                    ("File", {"overflow": "fold", "ratio": 3}), ("Smell", {}),
                    ("P(risk)", {"justify": "right"}), ("Sev/3", {"justify": "right"}),
                    ("Conf", {"justify": "right"}), ("Det risk", {"justify": "right"}),
                    ("Priority", {"justify": "right", "style": "bold"}), ("Src", {})):
        table.add_column(col, **kw)
    ordered = winners + sorted(
        (p for p in signals if p not in winners),
        key=lambda p: (-signals[p].combined_priority, p))
    for rank, path in enumerate(ordered[: max(len(winners) + 3, 8)], start=1):
        s = signals[path]
        f = lambda x: "-" if x is None else f"{x:.2f}"
        style = "green" if path in winners else "dim"
        table.add_row(str(rank), str(s.deterministic_rank), path, s.primary_smell or "-",
                      f(s.is_real_arch_risk), f(s.arch_severity), f(s.confidence),
                      f"{s.deterministic_risk:.2f}", f"{s.combined_priority:.2f}", s.source, style=style)
    console.print(table)
    failed = [s for s in signals.values() if s.source == "failed"]
    for s in failed[:3]:
        console.print(f"  [yellow]⚠ triage failed for {s.file_path}: {s.error}[/yellow]")


def _print_costs(t: TriageUsage, u: TokenUsage) -> None:
    """Exact token accounting and USD cost for both tiers."""
    console.print()
    if t.mode == "jev":
        billed = f" · proxy-billed {_usd(t.billed_cost_usd)}" if t.billed_cost_usd is not None else ""
        console.print(
            f"[bold]Tier-1[/bold] ({t.model}): input {t.input_tokens} · output {t.output_tokens} (free) · "
            f"calls {t.calls} · cache hits {t.cache_hits} · failures {t.failures} · "
            f"latency {t.latency_ms} ms (wall {t.wall_ms} ms) · est. cost {_usd(t.est_cost_usd)}{billed}"
        )
    else:
        console.print(f"[bold]Tier-1:[/bold] 0 tokens ({t.reason})")
    if u.mode == "llm":
        console.print(
            f"[bold]Tier-2[/bold] ({u.model}): prompt {u.prompt_tokens} · completion "
            f"{u.completion_tokens} · total {u.total_tokens} · calls {u.llm_calls} · "
            f"cache hits {u.cache_hits} · errors {u.errors} · est. cost {_usd(u.est_cost_usd)}"
        )
    else:
        console.print(f"[bold]Tier-2:[/bold] 0 tokens ({u.reason})")
    costs = cost_summary(t, u)
    a, r, c = costs["analysis_total"], costs["run_live"], costs["cache"]
    note = "" if c["complete"] else f" [yellow](+{c['untracked_cache_hits']} cached result(s) without stored cost)[/yellow]"
    console.print(
        f"[bold]Analysis total:[/bold] {a['tokens']} tokens · {_usd(a['usd'])}{note}  "
        f"[dim]|[/dim]  [bold]This run (live):[/bold] {r['tokens']} tokens · {_usd(r['usd'])} "
        f"[dim]({c['status']}: {c['live_calls']} live call(s), {c['cache_hits']} cache hit(s))[/dim]"
    )

def run_pipeline(
    path: Path, rules: dict[str, Any], timings: dict[str, float] | None = None, status: bool = False,
) -> AnalysisResult:
    """Deterministic Stages 1-5 (shared by `analyze` and both snapshots of `compare`)."""
    timings = timings if timings is not None else {}
    thresholds = rules.get("thresholds") or {}

    def stage(label: str, key: str, fn: Any) -> Any:
        t0 = time.perf_counter()
        if status:
            with _stage(label):
                out = fn()
        else:
            out = fn()
        timings[key] = time.perf_counter() - t0
        return out

    repo_info = stage("1/7 Repository · commit & churn", "repo", lambda: analyze_repository(path))
    parse_result = stage("2/7 Parse · Java / TS / JS / Python / C/C++ dependencies", "parse",
                         lambda: parse_repository(path))
    return stage("3+5/7 Model & Analyze · graph, cycles, rules, risk", "graph+analyze",
                 lambda: analyze(parse_result, repo_info, thresholds=thresholds, rules=rules))


class _stage:
    """Spinner while a stage runs, then one compact `✓ label  1.23s` line."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.status = console.status(f"[bold blue]{label}[/bold blue]…", spinner="dots")

    def __enter__(self) -> _stage:
        self.t0 = time.perf_counter()
        self.status.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.status.__exit__(exc_type, exc, tb)
        secs = time.perf_counter() - self.t0
        mark = "[green]✓[/green]" if exc_type is None else "[red]✗[/red]"
        console.print(f"  {mark} {self.label} [dim]{secs:.2f}s[/dim]")


class SmartGroup(click.Group):
    """`codejudge <path|url>` is shorthand for `codejudge analyze <path|url> --open`."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if args and args[0] not in self.commands and not args[0].startswith("-"):
            ctx.meta["shorthand"] = True
            args = ["analyze", *args]
        return super().parse_args(ctx, args)

    def format_usage(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        formatter.write_usage(ctx.command_path, "[TARGET | COMMAND] [OPTIONS]")


EPILOG = """\b
Examples:
  codejudge                                   interactive menu (pick repo + mode)
  codejudge ../repos/Artemis                  full AI audit, opens the report
  codejudge https://github.com/ls1intum/Artemis   clone (history since 2025-02-01) + audit
  codejudge . --no-llm --no-open              fast deterministic run, no browser
  codejudge compare ../repos/Artemis          AI drift: before vs. after 2025-03-01
"""


@click.group(cls=SmartGroup, invoke_without_command=True, epilog=EPILOG,
             context_settings={"help_option_names": ["-h", "--help"]})
@click.pass_context
def main(ctx: click.Context) -> None:
    """CheckCode24 · Evidence-Based Codebase Judge.

    Run without arguments for an interactive menu, pass a local path or GitHub URL
    for a full audit, or use the `analyze` / `compare` subcommands for scripting.
    """
    _load_env()
    if ctx.invoked_subcommand is None:
        _interactive(ctx)


def _resolve_target(target: str) -> Path:
    try:
        if targets.is_remote(target):
            dest = targets.repos_dir() / targets.repo_name_from_url(target)
            if not dest.exists():
                console.print(f"[bold blue]Cloning[/bold blue] {target} → {ui.file_link(dest)} "
                              f"[dim](history since {targets.CLONE_SHALLOW_SINCE})[/dim]")
            else:
                console.print(f"[dim]Using existing clone {dest}[/dim]")
        return targets.resolve(target)
    except targets.TargetError as exc:
        raise click.ClickException(str(exc)) from exc


def _should_open(ctx: click.Context, flag: bool | None) -> bool:
    """Explicit --open/--no-open wins; otherwise open for shorthand + interactive runs only."""
    if flag is not None:
        return flag
    return bool(ctx.meta.get("shorthand") or ctx.meta.get("interactive"))


def _finish(report: Path, open_it: bool, rows: list[tuple[str, str]], title: str) -> None:
    opened = ui.open_report(report) if open_it else None
    console.print()
    ui.summary_box(console, rows, report, opened, title=title)


def _usd_short(x: float | None) -> str:
    return "n/a" if x is None else f"${x:.4f}"


@main.command("analyze")
@click.argument("target", metavar="TARGET")
@click.option("--top", "top", default=5, show_default=True, type=click.IntRange(min=1),
              help="Number of ranked hotspots to judge.")
@click.option("--out", "out", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="HTML report path (default: reports/<repo>.html).")
@click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path),
              default=None, help="Write the full deterministic analysis as JSON.")
@click.option("--rules", "rules_path", type=click.Path(dir_okay=False, path_type=Path),
              default=DEFAULT_RULES_PATH, help="Rules YAML file.  [default: rules/default_rules.yaml]")
@click.option("--no-llm", is_flag=True, default=False,
              help="Deterministic dry run: no LLM calls; facts-only summaries.")
@click.option("--open/--no-open", "open_flag", default=None,
              help="Open the report in the browser (default: on for `codejudge <target>` "
                   "and the menu, off for `codejudge analyze`).")
@click.option("--cache-dir", "cache_dir", type=click.Path(file_okay=False, path_type=Path),
              default=CACHE_DIR, help="LLM cache directory.  [default: .judge_cache]")
@click.pass_context
def analyze_cmd(
    ctx: click.Context,
    target: str,
    top: int,
    out: Path | None,
    json_out: Path | None,
    rules_path: Path,
    no_llm: bool,
    open_flag: bool | None,
    cache_dir: Path,
) -> None:
    """Rank the architectural hotspots of TARGET (local path or GitHub URL)."""
    path = _resolve_target(target)
    run_analyze(path, top=top, out=out, json_out=json_out, rules_path=rules_path,
                no_llm=no_llm, open_it=_should_open(ctx, open_flag), cache_dir=cache_dir)


def run_analyze(
    path: Path, top: int = 5, out: Path | None = None, json_out: Path | None = None,
    rules_path: Path = DEFAULT_RULES_PATH, no_llm: bool = False, open_it: bool = False,
    cache_dir: Path = CACHE_DIR,
) -> Path:
    """Stages 1-7 for one snapshot; returns the report path."""
    rules = load_rules(rules_path)
    timings: dict[str, float] = {}
    out = out or REPORTS_DIR / f"{path.resolve().name}.html"
    t_all = time.perf_counter()
    ui.brand_header(console, f"Full audit · {path}" if not no_llm else f"Deterministic audit · {path}")

    result = run_pipeline(path, rules, timings, status=True)

    with _stage("6a/7 Triage · Tier-1 Jev" if not no_llm else "6a/7 Triage · deterministic ranking"):
        winners, signals, t_usage = triage(result, top, use_llm=not no_llm, cache_dir=cache_dir)
    with _stage("6b+7/7 Judge & Explain · Tier-2" if not no_llm else "6b+7/7 Explain · fact-only summaries"):
        judgments, usage = judge_findings(
            result, winners, use_llm=not no_llm, cache_dir=cache_dir, triage_signals=signals)
    max_nodes = int((rules.get("limits") or {}).get("max_graph_nodes_rendered", DEFAULT_MAX_NODES))
    with _stage("Report · self-contained HTML (Stage 4 view)"):
        report = render_report(result, judgments, usage, signals, t_usage, out, max_nodes=max_nodes)

    _print_summary(result, top, timings)
    _print_triage([m.file_path for m in winners], signals, t_usage)
    _print_judgments(judgments)
    _print_costs(t_usage, usage)

    if json_out is not None:
        payload = result.to_dict()
        actionable, healthy = split_judgments(judgments)
        payload["judgments"] = [asdict(j) for j in judgments]
        payload["actionable_findings"] = [asdict(j) for j in actionable]
        payload["healthy_hubs"] = [asdict(j) for j in healthy]
        payload["cost"] = cost_summary(t_usage, usage)
        payload["token_usage"] = {**asdict(usage), "total_tokens": usage.total_tokens}
        payload["triage"] = signals_to_dicts(signals)
        payload["triage_usage"] = asdict(t_usage)
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        console.print(f"[green]JSON analysis written to {ui.file_link(json_out)}[/green]")

    actionable, _ = split_judgments(judgments)
    costs = cost_summary(t_usage, usage)
    h = result.health
    rows = [
        ("Health", f"{ui.grade_badge(h.grade if h else None).markup}  {h.score:.1f}/100" if h else "n/a"),
        ("Repository", f"{Path(result.root_path).name} @ {result.commit_sha} · "
                       f"{result.total_files:,} files · {ui.compact(sum(f.loc for f in result.findings))} LOC"),
    ]
    for i, j in enumerate(actionable[:3], start=1):
        rows.append((f"#{i} {j.severity}", f"{j.title} [cyan]{Path(j.file_path).name}:{j.line_start}-{j.line_end}[/cyan]"))
    a, r = costs["analysis_total"], costs["run_live"]
    rows.append(("AI cost", "off (deterministic)" if costs["cache"]["status"] == "off" else
                 f"{_usd_short(a['usd'])} analysis · {_usd_short(r['usd'])} this run "
                 f"[dim]({costs['cache']['status']})[/dim]"))
    rows.append(("Time", f"{time.perf_counter() - t_all:.1f}s"))
    _finish(report, open_it, rows, "Audit complete")
    return report


# ------------------------------------------------------------------ compare


def _num(x: float) -> str:
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.2f}".rstrip("0").rstrip(".")


def _fmt_delta(d: Any, unit: str = "") -> str:
    sign = "+" if d.delta > 0 else ""
    if unit == "%":  # Percent-valued KPIs: show the delta in percentage points.
        return f"{_num(d.before)}% → {_num(d.after)}%  [bold]{sign}{_num(d.delta)} pp[/bold]"
    pct = f" ({sign}{d.pct:g}%)" if d.pct is not None else ""
    return f"{_num(d.before)} → {_num(d.after)}  [bold]{sign}{_num(d.delta)}[/bold]{pct}"


def _print_drift(report: DriftReport) -> None:
    b, h = report.baseline, report.head
    console.print()
    console.print(f"[bold]Architectural drift[/bold] · baseline [cyan]{b.short_sha}[/cyan] "
                  f"({b.date[:10]}, last commit before {report.before_date}) → HEAD "
                  f"[cyan]{h.short_sha}[/cyan] ({h.date[:10]})")
    t = Table(title="Deterministic KPI deltas", title_justify="left")
    t.add_column("KPI")
    t.add_column("Before → After", justify="right")
    labels = {
        "health_score": ("Health score", ""), "files": ("Files", ""), "loc": ("LOC", ""),
        "cycles": ("Cycles (bounded search)", ""), "cyclic_components": ("Cyclic components", ""),
        "files_in_cycles_pct": ("Files in cyclic components", "%"),
        "cross_module_coupling_pct": ("Cross-module coupling", "%"),
        "violations": ("Architecture violations", ""), "modules_in_cycles": ("Modules in cycles", ""),
    }
    for key, (label, unit) in labels.items():
        t.add_row(label, _fmt_delta(report.kpis[key], unit))
    console.print(t)
    console.print(f"  files +{report.files_added} / -{report.files_removed} · {report.files_renamed} moved/renamed · "
                  f"violations +{report.new_violations_total} new / -{report.resolved_violations} resolved")

    t = Table(title="Emerging hotspots", title_justify="left")
    for col, kw in (("#", {"justify": "right"}), ("File:lines", {"overflow": "fold", "ratio": 3}),
                    ("Status", {}), ("Risk", {"justify": "right"}), ("Fan-in", {"justify": "right"}),
                    ("Why", {"overflow": "fold", "ratio": 2})):
        t.add_column(col, **kw)
    for i, e in enumerate(report.emerging_hotspots[:10], start=1):
        t.add_row(str(i), f"{e.file_path}:{e.line_start}-{e.line_end}", e.status,
                  f"{e.risk_before:.1f}→{e.risk_after:.1f}", f"{e.fan_in_before}→{e.fan_in_after}",
                  "; ".join(e.reasons))
    console.print(t)
    for title, mods in (("Improved modules", report.improved_modules),
                        ("Degraded modules", report.degraded_modules),
                        ("Restructured modules", report.restructured_modules)):
        if mods:
            console.print(f"[bold]{title}:[/bold] " + " · ".join(
                f"{m.name} ({'; '.join(m.reasons[:2])})" for m in mods[:4]))
    s = report.signals
    if s is not None:
        console.print(
            f"[bold]Commit signals[/bold] [dim](signals, not proof)[/dim]: "
            f"{s.before.commits_per_week:g} → {s.after.commits_per_week:g} commits/week "
            f"(×{s.frequency_ratio}) · median lines/commit {s.before.median_lines_changed:g} → "
            f"{s.after.median_lines_changed:g} · AI-trailer commits {s.before.ai_hint_commits} → "
            f"{s.after.ai_hint_commits} ({100 * s.after.ai_hint_share:.1f}% after)")
    for note in report.notes:
        console.print(f"  [dim]• {note}[/dim]")


def _print_verdict(v: DriftVerdict) -> None:
    color = {"Improved": "green", "Degraded": "red"}.get(v.verdict, "yellow")
    tag = {"llm": "LLM", "cache": "LLM · cached", "deterministic": "facts"}[v.source]
    console.print()
    console.print(f"[bold {color}]Drift verdict: {v.verdict}[/bold {color}] "
                  f"[dim](confidence {v.confidence} · {tag} · rule-based: {v.deterministic_verdict})[/dim]")
    console.print(f"  [bold]{v.headline}[/bold]")
    console.print(f"  {v.summary}")
    for label, items, c in (("+", v.improvements, "green"), ("−", v.regressions, "red")):
        for it in items:
            ref = f" [cyan]{it.file_path}:{it.line_start}-{it.line_end}[/cyan]" if it.verified else ""
            kpi = f" [dim]({it.kpi})[/dim]" if it.kpi else ""
            console.print(f"  [{c}]{label}[/{c}] {it.claim}{kpi}{ref}")
    console.print(f"  [green]Next step:[/green] {v.recommendation}")
    for u in v.uncertainty:
        console.print(f"  [yellow]? {u}[/yellow]")
    for n in v.notes:
        console.print(f"  [yellow]⚠ {n}[/yellow]")


@main.command("compare")
@click.argument("target", metavar="TARGET")
@click.option("--before", "before", default="2025-03-01", show_default=True,
              help="Cut-off date (YYYY-MM-DD); the baseline is the last commit before it.")
@click.option("--top", "top", default=5, show_default=True, type=click.IntRange(min=1),
              help="Hotspots to judge at HEAD and emerging hotspots to triage.")
@click.option("--out", "out", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="HTML report path (default: reports/<repo>_drift.html).")
@click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Write the drift facts + verdict as JSON.")
@click.option("--rules", "rules_path", type=click.Path(dir_okay=False, path_type=Path),
              default=DEFAULT_RULES_PATH, help="Rules YAML file.  [default: rules/default_rules.yaml]")
@click.option("--no-llm", is_flag=True, default=False,
              help="Deterministic only: no Jev triage, no judge, rule-based drift verdict.")
@click.option("--open/--no-open", "open_flag", default=None,
              help="Open the report in the browser (default: off for scripted runs).")
@click.option("--cache-dir", "cache_dir", type=click.Path(file_okay=False, path_type=Path),
              default=CACHE_DIR, help="LLM cache directory.  [default: .judge_cache]")
@click.pass_context
def compare_cmd(
    ctx: click.Context, target: str, before: str, top: int, out: Path | None,
    json_out: Path | None, rules_path: Path, no_llm: bool, open_flag: bool | None, cache_dir: Path,
) -> None:
    """Compare TARGET at HEAD with its last commit before --before (architectural drift)."""
    path = _resolve_target(target)
    run_compare_cmd(path, before=before, top=top, out=out, json_out=json_out,
                    rules_path=rules_path, no_llm=no_llm, open_it=_should_open(ctx, open_flag),
                    cache_dir=cache_dir, offer_fetch=bool(ctx.meta.get("interactive")))


def run_compare_cmd(
    path: Path, before: str = "2025-03-01", top: int = 5, out: Path | None = None,
    json_out: Path | None = None, rules_path: Path = DEFAULT_RULES_PATH, no_llm: bool = False,
    open_it: bool = False, cache_dir: Path = CACHE_DIR, offer_fetch: bool = False,
) -> Path:
    """Snapshot drift (baseline vs. HEAD) + AI verdict; returns the report path."""
    rules = load_rules(rules_path)
    t_start = time.perf_counter()
    ui.brand_header(console, f"AI drift compare · {path} · before vs. after {before}")
    while True:
        try:
            with console.status("[bold blue]Resolving baseline…[/bold blue]") as st:
                report, _before, head = run_compare(
                    path, before, lambda p: run_pipeline(p, rules),
                    progress=lambda msg: st.update(f"[bold blue]{msg}[/bold blue]"))
            break
        except CompareError as exc:
            if offer_fetch and exc.fetch_args and Confirm.ask(
                    f"[yellow]{exc}[/yellow]\n\nRun the fetch now?", default=True, console=console):
                res = subprocess.run(exc.fetch_args, check=False)
                if res.returncode == 0:
                    continue
            raise click.ClickException(str(exc)) from exc
    det_secs = time.perf_counter() - t_start
    console.print(f"  [green]✓[/green] 1-5/7 deterministic pipeline on baseline + HEAD [dim]{det_secs:.2f}s[/dim]")

    with _stage("6/7 HEAD findings · Jev triage + Tier-2 judge" if not no_llm else "6/7 HEAD findings · deterministic"):
        winners, signals, t_usage = triage(head, top, use_llm=not no_llm, cache_dir=cache_dir)
        judgments, usage = judge_findings(
            head, winners, use_llm=not no_llm, cache_dir=cache_dir, triage_signals=signals)
    with _stage("7/7 Drift verdict · Jev on emerging hotspots + 1 synthesis call" if not no_llm
                else "7/7 Drift verdict · rule-based"):
        verdict, d_signals, dt_usage, d_usage = judge_drift(
            report, head, top, use_llm=not no_llm, cache_dir=cache_dir)

    head_cost, drift_cost = cost_summary(t_usage, usage), cost_summary(dt_usage, d_usage)
    total = {k: (head_cost[k]["usd"] or 0.0) + (drift_cost[k]["usd"] or 0.0)
             for k in ("analysis_total", "run_live")}
    drift_payload: dict[str, Any] = {
        "report": report.to_dict(),
        "verdict": verdict_to_dict(verdict),
        "triage": {p: asdict(sg) for p, sg in sorted(d_signals.items())},
        "cost": drift_cost,
        "cost_total_usd": {k: round(v, 9) for k, v in total.items()},
    }
    out = out or REPORTS_DIR / f"{Path(report.repo_path).name}_drift.html"
    max_nodes = int((rules.get("limits") or {}).get("max_graph_nodes_rendered", DEFAULT_MAX_NODES))
    with _stage("Report · self-contained HTML with AI Drift tab"):
        written = render_report(head, judgments, usage, signals, t_usage, out,
                                max_nodes=max_nodes, drift=drift_payload)

    console.print()
    ui.repo_panel(console, head, title="HEAD")
    _print_drift(report)
    _print_verdict(verdict)
    console.print()
    console.print("[bold]HEAD findings[/bold]")
    _print_costs(t_usage, usage)
    console.print("[bold]Drift verdict[/bold]")
    _print_costs(dt_usage, d_usage)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(drift_payload, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        console.print(f"[green]Drift JSON written to {ui.file_link(json_out)}[/green]")

    k = report.kpis
    style = ui.VERDICT_STYLE.get(verdict.verdict, "bold yellow")
    rows = [
        ("Verdict", f"[{style}]{verdict.verdict}[/{style}] [dim](confidence {verdict.confidence} · "
                    f"{'AI' if verdict.source != 'deterministic' else 'rule-based'})[/dim]"),
        ("Snapshots", f"{report.baseline.short_sha} ({report.baseline.date[:10]}) → "
                      f"{report.head.short_sha} ({report.head.date[:10]})"),
        ("Health", f"{k['health_score'].before:g} → {k['health_score'].after:g} "
                   f"({k['health_score'].delta:+g})"),
        ("Growth", f"{ui.compact(k['files'].before)} → {ui.compact(k['files'].after)} files · "
                   f"{ui.compact(k['loc'].before)} → {ui.compact(k['loc'].after)} LOC"),
        ("Violations", f"+{report.new_violations_total:,} new / −{report.resolved_violations:,} resolved"),
    ]
    if report.emerging_hotspots:
        e = report.emerging_hotspots[0]
        rows.append(("Top emerging", f"{Path(e.file_path).name} [dim]({e.status}, risk "
                                     f"{e.risk_before:.0f}→{e.risk_after:.0f})[/dim]"))
    rows.append(("AI cost", f"{_usd_short(total['analysis_total'])} analysis · "
                            f"{_usd_short(total['run_live'])} this run"))
    rows.append(("Time", f"{time.perf_counter() - t_start:.1f}s"))
    _finish(written, open_it, rows, "Drift compare complete")
    return written


# --------------------------------------------------------------- interactive


def _pick_repo() -> Path:
    found = targets.discover()
    t = Table(title="Repositories", title_justify="left", box=None, padding=(0, 2))
    t.add_column("#", justify="right", style="bold cyan")
    t.add_column("Repository", style="bold")
    t.add_column("Path", style="grey62", overflow="fold")
    t.add_column("History", style="grey62")
    for i, c in enumerate(found, start=1):
        t.add_row(str(i), c.name, str(c.path), "shallow" if c.shallow else "full")
    if found:
        console.print(t)
    else:
        console.print("[dim]No repositories found in ../repos, ./repos or the current directory.[/dim]")
    while True:
        answer = Prompt.ask(
            "[bold]Pick a repo number[/bold], or paste a GitHub URL / local path",
            default="1" if found else None, console=console)
        answer = (answer or "").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(found):
            return found[int(answer) - 1].path
        if answer:
            try:
                return _resolve_target(answer)
            except click.ClickException as exc:
                console.print(f"[red]{exc.message}[/red]")
        else:
            console.print("[red]Please enter a number, URL or path.[/red]")


def _interactive(ctx: click.Context) -> None:
    ctx.meta["interactive"] = True
    ui.brand_header(console, "Interactive mode · Ctrl+C to quit")
    try:
        path = _pick_repo()
        console.print()
        for key, label in MODES.items():
            console.print(f"  [bold cyan]{key}[/bold cyan]  {label}")
        mode = Prompt.ask("[bold]Mode[/bold]", choices=list(MODES), default="1", console=console)
    except (KeyboardInterrupt, EOFError):
        console.print("\n[dim]Bye.[/dim]")
        ctx.exit(0)
    console.print()
    if mode == "2":
        run_compare_cmd(path, open_it=True, offer_fetch=True)
    else:
        run_analyze(path, no_llm=mode == "3", open_it=True)


if __name__ == "__main__":
    main(prog_name="codejudge")
