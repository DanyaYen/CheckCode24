"""CLI entry point for CheckCode24 (`codejudge`)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click
import yaml
from rich.console import Console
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
from src.visualizer.html_report import DEFAULT_MAX_NODES, render_report

DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "rules" / "default_rules.yaml"

console = Console()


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
    total_loc = sum(f.loc for f in result.findings)
    cycles_label = f"{len(result.cycles)}"
    if result.cycle_search_truncated:
        cycles_label += " (search capped)"

    console.print()
    console.print(f"[bold]CheckCode24[/bold] · [cyan]{result.root_path}[/cyan]")
    console.print(
        f"  commit [bold]{result.commit_sha}[/bold] · "
        f"files [bold]{result.total_files}[/bold] · "
        f"LOC [bold]{total_loc}[/bold] · "
        f"edges [bold]{result.total_edges}[/bold] · "
        f"cycles [bold]{cycles_label}[/bold] · "
        f"cyclic components [bold]{result.cyclic_components}[/bold]"
    )
    if result.health is not None:
        console.print(
            f"  health [bold]{result.health.grade}[/bold] ({result.health.score:.1f}/100) · "
            f"modules [bold]{len(result.modules)}[/bold] · "
            f"architecture violations [bold]{len(result.violations)}[/bold]"
        )
    console.print(
        "  [dim]"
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
            with console.status(label):
                out = fn()
        else:
            out = fn()
        timings[key] = time.perf_counter() - t0
        return out

    repo_info = stage("Stage 1: repository & churn…", "repo", lambda: analyze_repository(path))
    parse_result = stage("Stage 2: parsing sources…", "parse", lambda: parse_repository(path))
    return stage("Stages 3+5: graph, cycles, risk scores…", "graph+analyze",
                 lambda: analyze(parse_result, repo_info, thresholds=thresholds, rules=rules))


@click.group()
def main() -> None:
    """Codebase visualization and architectural judging tool."""


@main.command("analyze")
@click.argument(
    "path", type=click.Path(exists=True, file_okay=True, dir_okay=True, path_type=Path)
)
@click.option("--top", "top", default=5, show_default=True, type=click.IntRange(min=1),
              help="Number of ranked hotspots to show.")
@click.option("--out", "out", type=click.Path(dir_okay=False, path_type=Path),
              default=Path("reports/report.html"), show_default=True,
              help="Write the self-contained HTML report to this path (Stage 4).")
@click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path),
              default=None, help="Write the full deterministic analysis as JSON.")
@click.option("--rules", "rules_path", type=click.Path(dir_okay=False, path_type=Path),
              default=DEFAULT_RULES_PATH, show_default=True, help="Rules YAML file.")
@click.option("--no-llm", is_flag=True, default=False,
              help="Deterministic dry run: no LLM calls; facts-only summaries.")
@click.option("--cache-dir", "cache_dir", type=click.Path(file_okay=False, path_type=Path),
              default=DEFAULT_CACHE_DIR, show_default=True, help="LLM judgment cache directory.")
def analyze_cmd(
    path: Path,
    top: int,
    out: Path | None,
    json_out: Path | None,
    rules_path: Path,
    no_llm: bool,
    cache_dir: Path,
) -> None:
    """Analyze the repository at PATH and rank architectural hotspots."""
    rules = load_rules(rules_path)
    timings: dict[str, float] = {}

    result = run_pipeline(path, rules, timings, status=True)
    _print_summary(result, top, timings)

    with console.status("Stage 6a: Tier-1 Jev triage…"):
        t0 = time.perf_counter()
        winners, signals, t_usage = triage(result, top, use_llm=not no_llm, cache_dir=cache_dir)
        triage_secs = time.perf_counter() - t0
    _print_triage([m.file_path for m in winners], signals, t_usage)

    with console.status("Stages 6b-7: Tier-2 judging of triaged hotspots…"):
        t0 = time.perf_counter()
        judgments, usage = judge_findings(
            result, winners, use_llm=not no_llm, cache_dir=cache_dir, triage_signals=signals)
        judge_secs = time.perf_counter() - t0
    _print_judgments(judgments)
    _print_costs(t_usage, usage)

    max_nodes = int((rules.get("limits") or {}).get("max_graph_nodes_rendered", DEFAULT_MAX_NODES))
    report = render_report(result, judgments, usage, signals, t_usage, out, max_nodes=max_nodes)
    console.print(
        f"[green]Report written to {report}[/green] "
        f"[dim](triage {triage_secs:.2f}s · judge {judge_secs:.2f}s)[/dim]"
    )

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
        console.print(f"[green]JSON analysis written to {json_out}[/green]")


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
@click.argument("path", type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path))
@click.option("--before", "before", default="2025-03-01", show_default=True,
              help="Cut-off date (YYYY-MM-DD); the baseline is the last commit before it.")
@click.option("--top", "top", default=5, show_default=True, type=click.IntRange(min=1),
              help="Hotspots to judge at HEAD and emerging hotspots to triage.")
@click.option("--out", "out", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="HTML report path (default: reports/<repo>_drift.html).")
@click.option("--json", "json_out", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Write the drift facts + verdict as JSON.")
@click.option("--rules", "rules_path", type=click.Path(dir_okay=False, path_type=Path),
              default=DEFAULT_RULES_PATH, show_default=True, help="Rules YAML file.")
@click.option("--no-llm", is_flag=True, default=False,
              help="Deterministic only: no Jev triage, no judge, rule-based drift verdict.")
@click.option("--cache-dir", "cache_dir", type=click.Path(file_okay=False, path_type=Path),
              default=DEFAULT_CACHE_DIR, show_default=True, help="LLM cache directory.")
def compare_cmd(
    path: Path, before: str, top: int, out: Path | None, json_out: Path | None,
    rules_path: Path, no_llm: bool, cache_dir: Path,
) -> None:
    """Compare architecture at HEAD with the last commit before --before (snapshot drift)."""
    rules = load_rules(rules_path)
    t_start = time.perf_counter()
    try:
        with console.status("Resolving baseline…") as st:
            report, _before, head = run_compare(
                path, before, lambda p: run_pipeline(p, rules), progress=st.update)
    except CompareError as exc:
        raise click.ClickException(str(exc)) from exc
    det_secs = time.perf_counter() - t_start
    _print_drift(report)

    with console.status("HEAD: Tier-1 triage + Tier-2 judging of top hotspots…"):
        winners, signals, t_usage = triage(head, top, use_llm=not no_llm, cache_dir=cache_dir)
        judgments, usage = judge_findings(
            head, winners, use_llm=not no_llm, cache_dir=cache_dir, triage_signals=signals)
    with console.status("Drift: Tier-1 triage of emerging hotspots + Tier-2 synthesis…"):
        verdict, d_signals, dt_usage, d_usage = judge_drift(
            report, head, top, use_llm=not no_llm, cache_dir=cache_dir)
    _print_verdict(verdict)

    console.print()
    console.print("[bold]HEAD findings[/bold]")
    _print_costs(t_usage, usage)
    console.print("[bold]Drift verdict[/bold]")
    _print_costs(dt_usage, d_usage)
    head_cost, drift_cost = cost_summary(t_usage, usage), cost_summary(dt_usage, d_usage)
    total = {k: (head_cost[k]["usd"] or 0.0) + (drift_cost[k]["usd"] or 0.0)
             for k in ("analysis_total", "run_live")}
    console.print(f"[bold]Compare total:[/bold] analysis {_usd(total['analysis_total'])} · "
                  f"this run (live) {_usd(total['run_live'])} "
                  f"[dim](deterministic stages {det_secs:.1f}s)[/dim]")

    drift_payload: dict[str, Any] = {
        "report": report.to_dict(),
        "verdict": verdict_to_dict(verdict),
        "triage": {p: asdict(sg) for p, sg in sorted(d_signals.items())},
        "cost": drift_cost,
        "cost_total_usd": {k: round(v, 9) for k, v in total.items()},
    }
    out = out or Path("reports") / f"{Path(report.repo_path).name}_drift.html"
    max_nodes = int((rules.get("limits") or {}).get("max_graph_nodes_rendered", DEFAULT_MAX_NODES))
    written = render_report(head, judgments, usage, signals, t_usage, out,
                            max_nodes=max_nodes, drift=drift_payload)
    console.print(f"[green]Drift report written to {written}[/green]")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(drift_payload, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        console.print(f"[green]Drift JSON written to {json_out}[/green]")


if __name__ == "__main__":
    main()
