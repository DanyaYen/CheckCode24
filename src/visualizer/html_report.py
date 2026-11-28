"""Stage 4: Self-contained "Architectural IDE" HTML report.

One HTML file: all analysis data and the source of every rendered node are embedded
as gzip+base64 JSON (decoded in the browser with DecompressionStream); only Cytoscape.js and highlight.js load from a CDN. Two graph views (a macro
Module Map and the File Core of hotspots + neighbors + cycle participants), a cycles
drawer, finding cards and a dark syntax-highlighted code viewer. Output is
deterministic (no timestamps), so identical inputs give identical files.
"""

from __future__ import annotations

import base64
import gzip
import html
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.analyzer.graph import AnalysisResult, NodeMetrics
from src.analyzer.parser import read_source_lines
from src.judge.llm_judge import Judgment, TokenUsage, cost_summary, split_judgments
from src.judge.triage import TriageSignal, TriageUsage

CORE_TOP_K = 40  # Highest-risk nodes always shown.
NEIGHBORS_PER_FINDING = 20  # Direct neighbors added per finding (highest risk first).
DEFAULT_MAX_NODES = 150
CYCLE_NODE_BUDGET = 60  # Extra nodes so the shortest cycles are fully rendered.
MODULE_DRILL_FILES = 6  # Top-risk files per Module Map module, so drill-down is never empty.
MODULE_DRILL_BUDGET = 150
MAX_MAP_MODULES = 40  # Module Map shows the largest modules (by LOC).
DEFAULT_MAP_EDGES = 120  # Initial min-weight filter keeps about this many module edges.
MAX_CYCLES_LISTED = 60
MAX_DEPS_LISTED = 60  # Per direction, in the code viewer's Incoming / Outgoing chips.
# Embedded source per file: judged findings keep a wide window around the cited span;
# other rendered (neighbor) files keep only their head (imports + main declaration).
MAX_EMBEDDED_LINES_FINDING = 1200
MAX_EMBEDDED_LINES_NEIGHBOR = 450
LABEL_TOP_RISK = 15  # File Core: highest-risk rendered nodes labelled by default.
MODULE_MAP_MIN_FILES = 60  # Default to the Module Map above this many files.

CYTOSCAPE_CDN = "https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.30.2/cytoscape.min.js"
HLJS_CDN = "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"
HLJS_CSS_CDN = "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css"


def select_core_nodes(
    analysis: AnalysisResult, finding_paths: list[str], max_nodes: int = DEFAULT_MAX_NODES,
    extra_paths: list[str] | None = None,
) -> list[str]:
    """Deterministically pick the architectural core to render.

    Priority: Top-N findings, then the top CORE_TOP_K by risk, then direct neighbors of
    each finding (by risk), then participants of cycles that touch a finding. Empty
    isolated files (`is_noise`) are never rendered.
    """
    rank = {m.file_path: i for i, m in enumerate(analysis.findings)}
    noise = {m.file_path for m in analysis.findings if m.is_noise}
    graph = analysis.graph

    ordered: list[str] = []
    seen: set[str] = set()

    def add(path: str) -> None:
        if path not in seen and path not in noise and len(ordered) < max_nodes:
            seen.add(path)
            ordered.append(path)

    for path in finding_paths:
        add(path)
    for path in extra_paths or []:  # e.g. drift emerging hotspots (no neighbor expansion)
        if path in rank:
            add(path)
    for m in analysis.findings[:CORE_TOP_K]:
        add(m.file_path)
    for path in finding_paths:
        neighbors = set(graph.predecessors(path)) | set(graph.successors(path))
        for nb in sorted(neighbors, key=lambda p: (rank[p], p))[:NEIGHBORS_PER_FINDING]:
            add(nb)
    finding_set = set(finding_paths)
    for cyc in analysis.cycles:
        if finding_set.intersection(cyc.nodes):
            for node in cyc.nodes:
                add(node)
    return ordered


def map_modules(analysis: AnalysisResult) -> list[str]:
    """Modules shown on the Module Map: the MAX_MAP_MODULES largest by (LOC desc, name)."""
    ranked = sorted(analysis.modules, key=lambda mm: (-mm.loc, mm.name))
    return sorted(mm.name for mm in ranked[:MAX_MAP_MODULES])


def select_render_pool(
    analysis: AnalysisResult,
    finding_paths: list[str],
    shown_modules: list[str],
    max_nodes: int = DEFAULT_MAX_NODES,
    extra_paths: list[str] | None = None,
) -> tuple[list[str], set[str]]:
    """(pool, core): the File Core plus shortest-cycle participants and module drill-down files."""
    core = select_core_nodes(analysis, finding_paths, max_nodes, extra_paths)
    pool = list(core)
    seen = set(core)

    extra = 0
    for cyc in analysis.cycles[:MAX_CYCLES_LISTED]:  # Already sorted shortest first
        missing = [n for n in cyc.nodes if n not in seen]
        if extra + len(missing) > CYCLE_NODE_BUDGET:
            break
        for n in missing:
            seen.add(n)
            pool.append(n)
        extra += len(missing)

    by_module = {mm.name: mm for mm in analysis.modules}
    extra = 0
    for name in shown_modules:
        for path in by_module[name].top_files[:MODULE_DRILL_FILES]:
            if path not in seen and extra < MODULE_DRILL_BUDGET:
                seen.add(path)
                pool.append(path)
                extra += 1
    return pool, set(core)


def _smell_fallback(m: NodeMetrics) -> str:
    """Deterministic smell tag when Jev did not triage the file."""
    if m.cycles > 0:
        return "cyclic_hub"
    if m.fan_in + m.fan_out == 0:
        return "large_file"
    return "coupling_hub"


def _finding_view(
    j: Judgment, rank: int, triage_rank: int, m: NodeMetrics, sig: TriageSignal | None
) -> dict[str, Any]:
    return {
        "rank": rank,
        "triage_rank": triage_rank,
        "file_path": j.file_path,
        "module": m.module,
        "language": m.language,
        "risk": m.risk_score,
        "fan_in": m.fan_in,
        "fan_out": m.fan_out,
        "loc": m.loc,
        "churn": m.churn,
        "cycles": m.cycles,
        "flags": list(m.flags),
        "severity": j.severity,
        "title": j.title,
        "assessment": j.assessment,
        "recommendation": j.recommendation,
        "line_start": j.line_start,
        "line_end": j.line_end,
        "source": j.source,
        "verified": j.verified,
        "notes": list(j.notes),
        "smell_fallback": _smell_fallback(m),
        "triage": _triage_view(sig),
    }


def source_window(total: int, cap: int, start: int, end: int) -> tuple[int, int]:
    """0-based [lo, hi) window of at most `cap` lines that contains start..end if possible.

    Starts at line 1 whenever the cited span fits there (keeps imports visible);
    otherwise the window is centered on the cited span.
    """
    if total <= cap:
        return 0, total
    if end <= cap:
        return 0, cap
    center = (start + end) // 2
    lo = max(0, min(total - cap, center - cap // 2))
    return lo, lo + cap


def build_report_data(
    analysis: AnalysisResult,
    judgments: list[Judgment],
    usage: TokenUsage,
    triage_signals: dict[str, TriageSignal],
    triage_usage: TriageUsage,
    max_nodes: int = DEFAULT_MAX_NODES,
    drift: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the JSON payload embedded in the report (`drift`: optional compare payload)."""
    metrics = {m.file_path: m for m in analysis.findings}
    graph = analysis.graph
    shown_modules = map_modules(analysis)
    drift_focus = _drift_focus(drift)
    pool, core_set = select_render_pool(
        analysis, [j.file_path for j in judgments], shown_modules, max_nodes,
        extra_paths=list(drift_focus))
    pool_set = set(pool)

    actionable, healthy = split_judgments(judgments)
    triage_rank = {j.file_path: i for i, j in enumerate(judgments, start=1)}
    judged = {j.file_path: j for j in judgments}
    healthy_set = {j.file_path for j in healthy}

    cycle_edges = {(e.source, e.target) for c in analysis.cycles for e in c.edges}
    violation_by_edge: dict[tuple[str, str], list[str]] = {}
    for v in analysis.violations:
        violation_by_edge.setdefault((v.source, v.target), []).append(v.rule)
    max_fan_in = max((metrics[p].fan_in for p in pool), default=0)
    by_risk = sorted(pool, key=lambda p: (-metrics[p].risk_score, p))
    labelled = set(by_risk[:LABEL_TOP_RISK]) | set(judged) | set(list(drift_focus)[:8])

    nodes: list[dict[str, Any]] = []
    for path in sorted(pool):
        m = metrics[path]
        j = judged.get(path)
        nodes.append({
            "id": path,
            "label": Path(path).name,
            "module": m.module,
            "language": m.language,
            "risk": m.risk_score,
            "fan_in": m.fan_in,
            "fan_out": m.fan_out,
            "loc": m.loc,
            "churn": m.churn,
            "cycles": m.cycles,
            "core": path in core_set,
            "is_finding": j is not None and path not in healthy_set,
            "is_healthy": path in healthy_set,
            "violation": any(f.startswith("architecture_violation") for f in m.flags),
            "show_label": path in labelled,
            "emerging": path in drift_focus,
            "size": round(18 + (42 * (m.fan_in / max_fan_in) ** 0.5 if max_fan_in else 0), 2),
            "line_start": j.line_start if j else m.primary_symbol_line,
            "line_end": j.line_end if j else m.primary_symbol_line,
        })

    edges: list[dict[str, Any]] = []
    for u, v, d in sorted(graph.edges(data=True), key=lambda e: (e[0], e[1])):
        if u in pool_set and v in pool_set:
            edges.append({
                "id": f"{u}->{v}",
                "source": u,
                "target": v,
                "line": d["line"],
                "raw_import": d["raw_import"],
                "cycle": (u, v) in cycle_edges,
                "violations": sorted(set(violation_by_edge.get((u, v), []))),
            })

    rank_key = {m.file_path: (-m.risk_score, m.file_path) for m in analysis.findings}
    deps: dict[str, dict[str, Any]] = {}
    for path in sorted(pool):
        def listed(items: list[tuple[str, int]]) -> list[dict[str, Any]]:
            items.sort(key=lambda it: (it[0] not in pool_set, rank_key[it[0]]))
            return [{"path": p, "line": ln, "embedded": p in pool_set}
                    for p, ln in items[:MAX_DEPS_LISTED]]
        incoming = [(u, graph.edges[u, path]["line"]) for u in graph.predecessors(path)]
        outgoing = [(v, graph.edges[path, v]["line"]) for v in graph.successors(path)]
        deps[path] = {"in_total": len(incoming), "out_total": len(outgoing),
                      "in": listed(incoming), "out": listed(outgoing)}

    sources: dict[str, dict[str, Any]] = {}
    for path in sorted(pool):
        lines = read_source_lines(analysis.root_path, path)
        j = judged.get(path)
        if j is not None:
            lo, hi = source_window(len(lines), MAX_EMBEDDED_LINES_FINDING, j.line_start, j.line_end)
        elif path in drift_focus:
            lo, hi = source_window(len(lines), MAX_EMBEDDED_LINES_FINDING, *drift_focus[path])
        else:
            lo, hi = source_window(len(lines), MAX_EMBEDDED_LINES_NEIGHBOR, 1, 1)
        sources[path] = {
            "lines": lines[lo:hi],
            "offset": lo,  # Number of leading lines omitted (first embedded line is lo + 1).
            "total": len(lines),
            "truncated": hi - lo < len(lines),
        }

    cycles_shown = [
        {"nodes": list(c.nodes),
         "edges": [{"source": e.source, "target": e.target, "line": e.line,
                    "raw_import": e.raw_import} for e in c.edges]}
        for c in analysis.cycles
        if pool_set.issuperset(c.nodes)
    ][:MAX_CYCLES_LISTED]

    shown = set(shown_modules)
    mod_view = [
        {**asdict(mm), "top_files": [p for p in mm.top_files if p in pool_set]}
        for mm in analysis.modules if mm.name in shown
    ]
    mod_edges = [asdict(e) for e in analysis.module_edges
                 if e.source in shown and e.target in shown]
    weights = sorted((e["weight"] for e in mod_edges), reverse=True)
    default_min_weight = weights[DEFAULT_MAP_EDGES - 1] if len(weights) >= DEFAULT_MAP_EDGES else 1

    total_loc = sum(m.loc for m in analysis.findings)
    return {
        "meta": {
            "root_path": analysis.root_path,
            "repo_name": Path(analysis.root_path).name,
            "commit_sha": analysis.commit_sha,
            "files": analysis.total_files,
            "edges": analysis.total_edges,
            "total_loc": total_loc,
            "modules": len(analysis.modules),
            "modules_shown": len(mod_view),
            "module_edges_total": len(analysis.module_edges),
            "map_default_min_weight": default_min_weight,
            "cycles": len(analysis.cycles),
            "cycle_search_truncated": analysis.cycle_search_truncated,
            "cyclic_components": analysis.cyclic_components,
            "violations": len(analysis.violations),
            "nodes_rendered": len(pool),
            "core_nodes": len(core_set),
            "edges_rendered": len(edges),
            "default_view": "modules" if analysis.total_files > MODULE_MAP_MIN_FILES else "files",
        },
        "health": asdict(analysis.health) if analysis.health else None,
        "cost": cost_summary(triage_usage, usage),
        "triage_usage": asdict(triage_usage),
        "usage": {**asdict(usage), "total_tokens": usage.total_tokens},
        "actionable_findings": [
            _finding_view(j, i, triage_rank[j.file_path], metrics[j.file_path],
                          triage_signals.get(j.file_path))
            for i, j in enumerate(actionable, start=1)
        ],
        "healthy_hubs": [
            _finding_view(j, i, triage_rank[j.file_path], metrics[j.file_path],
                          triage_signals.get(j.file_path))
            for i, j in enumerate(healthy, start=1)
        ],
        "nodes": nodes,
        "edges": edges,
        "deps": deps,
        "cycles": cycles_shown,
        "modules": mod_view,
        "module_edges": mod_edges,
        "violations": [asdict(v) for v in analysis.violations[:200]],
        "sources": sources,
        "drift": _drift_view(drift, pool_set),
    }


def _drift_focus(drift: dict[str, Any] | None) -> dict[str, tuple[int, int]]:
    """{path: (min line, max line)} cited by the drift report, in emerging-hotspot order."""
    if not drift:
        return {}
    spans: dict[str, tuple[int, int]] = {}

    def add(path: Any, ls: Any, le: Any) -> None:
        if isinstance(path, str) and isinstance(ls, int) and isinstance(le, int):
            lo, hi = spans.get(path, (ls, le))
            spans[path] = (min(lo, ls), max(hi, le))

    for h in drift["report"]["emerging_hotspots"]:
        add(h["file_path"], h["line_start"], h["line_end"])
    v = drift.get("verdict") or {}
    for c in (v.get("improvements") or []) + (v.get("regressions") or []):
        if c.get("verified"):
            add(c.get("file_path"), c.get("line_start"), c.get("line_end"))
    return spans


def _drift_view(drift: dict[str, Any] | None, pool_set: set[str]) -> dict[str, Any] | None:
    """Compact drift payload for the "AI Drift" tab (no raw Jev answers)."""
    if not drift:
        return None
    r = drift["report"]
    triage = drift.get("triage") or {}

    def tri(path: str) -> dict[str, Any] | None:
        t = triage.get(path)
        if not t or t.get("source") not in ("jev", "cache"):
            return None
        return {"smell": t.get("primary_smell"), "p_risk": t.get("is_real_arch_risk"),
                "severity": t.get("arch_severity"), "confidence": t.get("confidence")}

    return {
        "before_date": r["before_date"],
        "baseline": r["baseline"], "head": r["head"], "head_dirty": r["head_dirty"],
        "kpis": r["kpis"], "health_components": r["health_components"],
        "files_added": r["files_added"], "files_removed": r["files_removed"],
        "files_renamed": r["files_renamed"],
        "new_violations_total": r["new_violations_total"],
        "resolved_violations": r["resolved_violations"],
        "emerging_hotspots": [{**h, "embedded": h["file_path"] in pool_set, "triage": tri(h["file_path"])}
                              for h in r["emerging_hotspots"]],
        "improved_modules": r["improved_modules"], "degraded_modules": r["degraded_modules"],
        "restructured_modules": r["restructured_modules"],
        "new_violations": r["new_violations"][:10],
        "signals": r["signals"], "notes": r["notes"], "timings": r["timings"],
        "verdict": drift.get("verdict"), "cost": drift.get("cost"),
        "cost_total_usd": drift.get("cost_total_usd"),
    }


def _triage_view(sig: TriageSignal | None) -> dict[str, Any] | None:
    if sig is None:
        return None
    sev_probs: dict[str, float] = {}
    raw = (sig.raw_answers or {}).get("arch_severity") if sig.raw_answers else None
    if isinstance(raw, dict) and isinstance(raw.get("probabilities"), dict):
        for k, v in sorted(raw["probabilities"].items()):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                sev_probs[str(k)] = round(float(v), 4)
    return {
        "source": sig.source,
        "primary_smell": sig.primary_smell,
        "is_real_arch_risk": sig.is_real_arch_risk,
        "arch_severity": sig.arch_severity,
        "severity_probabilities": sev_probs,
        "smell_probabilities": dict(sig.smell_probabilities),
        "needs_deep_llm_judge": sig.needs_deep_llm_judge,
        "confidence": sig.confidence,
        "combined_priority": sig.combined_priority,
        "benign_penalty": sig.benign_penalty,
        "deterministic_rank": sig.deterministic_rank,
        "deterministic_risk": sig.deterministic_risk,
        "error": sig.error,
    }


def _embed_json(data: dict[str, Any]) -> str:
    """JSON safe to place inside a <script type="application/json"> element."""
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    # `\u003c` is a valid JSON escape and stops `</script>` / `<!--` sequences in embedded
    # source code from breaking out of the script element. U+2028/2029 are escaped too.
    return (text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _embed_gzip(data: dict[str, Any]) -> str:
    """Deterministic gzip (mtime=0) + base64 of the JSON payload: ~5x smaller reports.

    Base64 output contains no `<`, `>` or `&`, so it is always safe inside a script element.
    """
    raw = _embed_json(data).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")


def render_report(
    analysis: AnalysisResult,
    judgments: list[Judgment],
    usage: TokenUsage,
    triage_signals: dict[str, TriageSignal],
    triage_usage: TriageUsage,
    out_path: Path,
    max_nodes: int = DEFAULT_MAX_NODES,
    drift: dict[str, Any] | None = None,
) -> Path:
    """Write the self-contained report and return its path."""
    data = build_report_data(analysis, judgments, usage, triage_signals, triage_usage, max_nodes, drift)
    title = f"CheckCode24 · {data['meta']['repo_name']} @ {analysis.commit_sha}"
    page = (
        _TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__CYTOSCAPE__", CYTOSCAPE_CDN)
        .replace("__HLJS_CSS__", HLJS_CSS_CDN)
        .replace("__HLJS__", HLJS_CDN)
        .replace("__DATA__", _embed_gzip(data))
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


# Every dynamic string is inserted with textContent (never innerHTML); highlight.js output is
# re-parsed in an inert document and rebuilt as text nodes, so neither source code nor LLM
# output can inject markup into the report.
_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="__HLJS_CSS__">
<script src="__CYTOSCAPE__"></script>
<script src="__HLJS__"></script>
<style>
:root {
  --navy: #063773; --navy-2: #0a4a94; --navy-ink: #d6e4f7;
  --bg: #eef2f7; --panel: #ffffff; --panel-2: #f8fafc; --line: #dbe2ec; --line-2: #e8edf4;
  --ink: #0f172a; --ink-2: #334155; --muted: #64748b; --faint: #94a3b8;
  --accent: #0a62d0; --accent-soft: #e6f0fd;
  --critical: #b91c1c; --high: #ea580c; --medium: #d97706; --low: #64748b; --ok: #15803d;
  --violet: #6d28d9; --violet-soft: #f1ebfe;
  --code-bg: #1e1e1e; --code-head: #252526; --code-tab: #2d2d30; --code-line: #2a2d2e;
  --code-ink: #d4d4d4; --code-muted: #858585; --code-hl: rgba(255, 196, 0, .13); --code-hl-bar: #ffc400;
  --mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, "Liberation Mono", monospace;
  --sans: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { background: var(--bg); color: var(--ink); font: 13px/1.45 var(--sans); display: flex; flex-direction: column; overflow: hidden; }
button { font: inherit; color: inherit; cursor: pointer; }
.mono { font-family: var(--mono); }
[hidden] { display: none !important; }

/* ---------- executive bar */
.topbar { background: var(--navy); color: #fff; display: flex; align-items: center; gap: 18px; padding: 0 16px; height: 52px; flex-shrink: 0; box-shadow: 0 1px 0 rgba(0,0,0,.25); }
.brand { display: flex; align-items: center; gap: 9px; font-weight: 700; font-size: 15px; letter-spacing: .2px; white-space: nowrap; }
.brand-mark { width: 26px; height: 26px; border-radius: 6px; background: #fff; color: var(--navy); display: grid; place-items: center; font-size: 11px; font-weight: 800; }
.repo { display: flex; align-items: center; gap: 8px; min-width: 0; }
.repo-name { font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 240px; }
.sha { font: 12px var(--mono); background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.18); padding: 1px 7px; border-radius: 5px; color: var(--navy-ink); }
.divider { width: 1px; height: 26px; background: rgba(255,255,255,.18); }
.health { display: flex; align-items: center; gap: 8px; background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16); border-radius: 8px; padding: 3px 10px 3px 3px; }
.health:hover, .ai-pill:hover { background: rgba(255,255,255,.15); }
.grade { width: 30px; height: 30px; border-radius: 6px; display: grid; place-items: center; font-weight: 800; font-size: 17px; color: #fff; }
.g-A { background: #15803d; } .g-B { background: #4d7c0f; } .g-C { background: #b45309; } .g-D { background: #c2410c; } .g-F { background: #b91c1c; } .g-none { background: #475569; }
.health-text { display: flex; flex-direction: column; line-height: 1.15; text-align: left; }
.health-text b { font-size: 13px; } .health-text span { font-size: 11px; color: var(--navy-ink); }
.stats { display: flex; gap: 14px; color: var(--navy-ink); white-space: nowrap; overflow: hidden; }
.stats b { color: #fff; font-weight: 600; }
.spacer { flex: 1; }
.ai-pill { display: flex; align-items: center; gap: 8px; border-radius: 999px; border: 1px solid rgba(255,255,255,.22); background: rgba(255,255,255,.08); padding: 5px 12px; white-space: nowrap; }
.ai-dot { width: 8px; height: 8px; border-radius: 50%; background: #4ade80; box-shadow: 0 0 0 3px rgba(74,222,128,.2); }
.ai-dot.cached { background: #60a5fa; box-shadow: 0 0 0 3px rgba(96,165,250,.22); }
.ai-dot.off { background: #94a3b8; box-shadow: none; }
.ai-cost { font: 600 12px var(--mono); }
.ai-tag { font-size: 10px; text-transform: uppercase; letter-spacing: .6px; background: rgba(255,255,255,.16); border-radius: 4px; padding: 1px 5px; }

/* ---------- popover */
.popover { position: fixed; z-index: 50; background: var(--panel); color: var(--ink); border: 1px solid var(--line); border-radius: 10px; box-shadow: 0 12px 32px rgba(15,23,42,.18); padding: 12px 14px; min-width: 260px; max-width: 520px; max-height: 70vh; overflow: auto; }
.popover h4 { margin: 0 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: .6px; color: var(--muted); }
.ptable { border-collapse: collapse; width: 100%; font-size: 12px; }
.ptable th, .ptable td { padding: 4px 8px; text-align: right; border-bottom: 1px solid var(--line-2); white-space: nowrap; }
.ptable th:first-child, .ptable td:first-child { text-align: left; }
.ptable th { color: var(--muted); font-weight: 600; font-size: 11px; }
.ptable tr.total td { font-weight: 700; border-bottom: 0; }
.pnote { margin-top: 8px; font-size: 11.5px; color: var(--muted); max-width: 460px; }
.pbar { height: 6px; background: var(--line-2); border-radius: 3px; overflow: hidden; width: 90px; display: inline-block; vertical-align: middle; }
.pbar > i { display: block; height: 100%; background: var(--high); }
.dep-list { display: flex; flex-direction: column; min-width: 340px; }
.dep-item { display: flex; align-items: center; gap: 8px; padding: 5px 6px; border-radius: 6px; border: 0; background: none; text-align: left; width: 100%; }
.dep-item:hover:not(:disabled) { background: var(--accent-soft); }
.dep-item:disabled { cursor: default; opacity: .55; }
.dep-name { font: 12px var(--mono); flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dep-mod { font-size: 11px; color: var(--muted); white-space: nowrap; }
.dep-line { font: 11px var(--mono); color: var(--accent); background: var(--accent-soft); border-radius: 4px; padding: 0 5px; border: 0; }

/* ---------- layout */
.workspace { flex: 1; display: grid; grid-template-columns: 410px 1fr; min-height: 0; }
.sidebar { background: var(--panel); border-right: 1px solid var(--line); display: flex; flex-direction: column; min-height: 0; }
.tabs { display: flex; gap: 2px; padding: 0 10px; border-bottom: 1px solid var(--line); background: var(--panel-2); flex-shrink: 0; }
.tab { border: 0; background: none; padding: 10px 10px 9px; font-weight: 600; color: var(--muted); border-bottom: 2px solid transparent; margin-bottom: -1px; display: flex; align-items: center; gap: 6px; }
.tab:hover { color: var(--ink); }
.tab.active { color: var(--navy); border-bottom-color: var(--navy); }
.count { font-size: 11px; background: var(--line-2); color: var(--ink-2); border-radius: 999px; padding: 0 7px; font-weight: 600; }
.tab.active .count { background: var(--navy); color: #fff; }
.pane { flex: 1; overflow-y: auto; padding: 12px; min-height: 0; }
.pane-head { font-size: 11px; color: var(--muted); margin: 0 2px 10px; }
.main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }

/* ---------- finding cards */
.card { position: relative; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 11px 12px 11px 16px; margin-bottom: 10px; cursor: pointer; transition: border-color .12s, box-shadow .12s; overflow: hidden; }
.card::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--sev, var(--low)); }
.card:hover { border-color: #b9c6d8; box-shadow: 0 2px 10px rgba(15,23,42,.06); }
.card.active { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(10,98,208,.18); }
.sev-critical { --sev: var(--critical); } .sev-high { --sev: var(--high); } .sev-medium { --sev: var(--medium); } .sev-low { --sev: var(--low); }
.card-head { display: flex; align-items: center; gap: 8px; margin-bottom: 5px; }
.rank { font: 700 12px var(--mono); color: var(--faint); }
.sev-label { font-size: 10.5px; font-weight: 700; letter-spacing: .6px; text-transform: uppercase; color: var(--sev); background: color-mix(in srgb, var(--sev) 11%, white); border-radius: 4px; padding: 1px 6px; }
.loc-badge { margin-left: auto; font: 11px var(--mono); color: var(--accent); background: var(--accent-soft); border: 1px solid #cfe0f8; border-radius: 5px; padding: 1px 6px; max-width: 210px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.loc-badge.unverified { color: #92400e; background: #fef3c7; border-color: #fde68a; }
.card-title { font-weight: 650; font-size: 13.5px; line-height: 1.3; color: var(--ink); }
.card-path { font: 11px var(--mono); color: var(--muted); margin-top: 2px; word-break: break-all; }
.tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.tag { font-size: 11px; font-weight: 600; border-radius: 999px; padding: 1px 8px; border: 1px solid var(--line); color: var(--ink-2); background: var(--panel-2); white-space: nowrap; }
.tag.smell { background: var(--violet-soft); border-color: #ddd0fb; color: var(--violet); }
.tag.shift-up { background: #e8f7ee; border-color: #bfe7cd; color: #166534; }
.tag.shift-down { background: #fdf0e7; border-color: #f7d3b8; color: #9a3412; }
.tag.src { color: var(--muted); font-weight: 500; }
.sevbar { display: flex; align-items: center; gap: 8px; margin-top: 8px; font-size: 11.5px; color: var(--muted); }
.sevbar .track { flex: 1; height: 6px; border-radius: 3px; background: var(--line-2); overflow: hidden; }
.sevbar .fill { height: 100%; border-radius: 3px; background: linear-gradient(90deg, #f59e0b, #dc2626); }
.sevbar b { font: 600 11.5px var(--mono); color: var(--ink-2); }
details.dist { margin-top: 6px; font-size: 11.5px; }
details.dist summary { cursor: pointer; color: var(--accent); font-weight: 600; list-style: none; user-select: none; }
details.dist summary::-webkit-details-marker { display: none; }
details.dist summary::before { content: "▸ "; } details.dist[open] summary::before { content: "▾ "; }
.dist-body { margin-top: 6px; padding: 8px; background: var(--panel-2); border: 1px solid var(--line-2); border-radius: 8px; display: grid; gap: 4px; }
.dist-row { display: grid; grid-template-columns: 118px 1fr 42px; align-items: center; gap: 8px; }
.dist-row .track { height: 5px; background: var(--line-2); border-radius: 3px; overflow: hidden; }
.dist-row .track i { display: block; height: 100%; background: var(--violet); }
.dist-row span:last-child { font-family: var(--mono); text-align: right; color: var(--ink-2); }
.dist-sep { font-size: 10.5px; text-transform: uppercase; letter-spacing: .5px; color: var(--faint); margin-top: 4px; }
.metrics { display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; margin: 10px 0 8px; }
.metric { background: var(--panel-2); border: 1px solid var(--line-2); border-radius: 6px; text-align: center; padding: 3px 0; }
.metric b { display: block; font: 600 12.5px var(--mono); color: var(--ink); }
.metric span { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: .4px; }
.assess { color: var(--ink-2); margin: 0; }
.fix { margin-top: 8px; padding: 7px 9px; border-radius: 7px; background: #ecfdf3; color: #14532d; font-size: 12.5px; border: 1px solid #c9efd8; }
.fix b { margin-right: 4px; }
.flags { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 8px; }
.flag { font: 10.5px var(--mono); color: var(--muted); background: var(--panel-2); border: 1px solid var(--line-2); border-radius: 4px; padding: 0 5px; }
.flag.viol { color: var(--violet); border-color: #ddd0fb; background: var(--violet-soft); }
.note { margin-top: 5px; font-size: 11.5px; color: #92400e; }
.empty { color: var(--muted); text-align: center; padding: 28px 12px; border: 1px dashed var(--line); border-radius: 10px; }
details.healthy { margin-top: 14px; border: 1px solid var(--line); border-radius: 10px; background: var(--panel-2); }
details.healthy > summary { cursor: pointer; padding: 9px 12px; font-weight: 600; color: var(--ok); list-style: none; display: flex; align-items: center; gap: 8px; }
details.healthy > summary::-webkit-details-marker { display: none; }
details.healthy > summary::after { content: "▸"; margin-left: auto; color: var(--muted); } details.healthy[open] > summary::after { content: "▾"; }
.hub { display: flex; gap: 8px; align-items: flex-start; padding: 8px 12px; border-top: 1px solid var(--line-2); cursor: pointer; }
.hub:hover { background: #fff; }
.hub .ok { color: var(--ok); font-weight: 700; }
.hub-title { font-weight: 600; font-size: 12.5px; } .hub-path { font: 11px var(--mono); color: var(--muted); word-break: break-all; }

/* ---------- cycles + rules lists */
.cyc { border: 1px solid var(--line); border-left: 4px solid #dc2626; border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; cursor: pointer; background: var(--panel); }
.cyc:hover { border-color: #f3b4b4; border-left-color: #dc2626; }
.cyc.active { box-shadow: 0 0 0 2px rgba(220,38,38,.2); }
.cyc-head { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; font-size: 12px; }
.cyc-len { font-weight: 700; font-size: 10.5px; text-transform: uppercase; letter-spacing: .5px; color: #b91c1c; background: #fdecec; border-radius: 4px; padding: 1px 6px; }
.hop { display: flex; align-items: center; gap: 6px; padding: 2px 4px; border-radius: 4px; font: 11.5px var(--mono); }
.hop:hover { background: #fdf2f2; }
.hop .arrow { color: #dc2626; } .hop .name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.hop .ln { color: var(--accent); }
.vcard { border: 1px solid var(--line); border-left: 4px solid var(--violet); border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; cursor: pointer; background: var(--panel); }
.vcard:hover { border-color: #ddd0fb; }
.viol-rule { font-weight: 700; color: var(--violet); font-size: 12px; }
.viol-edge { font: 11.5px var(--mono); color: var(--ink-2); word-break: break-all; margin-top: 3px; }

/* ---------- drift tab */
.tabs.compact { padding: 0 4px; gap: 0; }
.tabs.compact .tab { padding-left: 6px; padding-right: 6px; gap: 4px; font-size: 12.5px; }
.tab { white-space: nowrap; }
#pane-drift { overflow-x: hidden; }
.kgrid > * { min-width: 0; }
.kcard .kd { white-space: normal; }
.tab-drift .count { background: #fff1e6; color: #9a3412; }
.tab-drift.active .count { background: #ea580c; color: #fff; }
.dsec { font-size: 10.5px; font-weight: 700; letter-spacing: .6px; text-transform: uppercase; color: var(--faint); margin: 16px 2px 7px; }
.verdict { border: 1px solid var(--line); border-radius: 10px; padding: 12px 13px; background: var(--panel); position: relative; overflow: hidden; }
.verdict::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--vc); }
.v-Improved { --vc: #15803d; --vs: #e8f7ee; } .v-Degraded { --vc: #b91c1c; --vs: #fdecec; } .v-Mixed { --vc: #b45309; --vs: #fef3c7; }
.v-badge { display: inline-block; font-weight: 800; font-size: 12px; letter-spacing: .4px; text-transform: uppercase; color: var(--vc); background: var(--vs); border-radius: 5px; padding: 2px 8px; }
.v-head { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.v-title { font-weight: 650; font-size: 13.5px; margin: 8px 0 4px; }
.v-list { margin: 8px 0 0; padding: 0; list-style: none; display: grid; gap: 5px; }
.v-list li { display: grid; grid-template-columns: 14px 1fr; gap: 6px; font-size: 12.5px; color: var(--ink-2); }
.v-list .sym { font-weight: 800; } .v-list .plus { color: #15803d; } .v-list .minus { color: #b91c1c; }
.cite { font: 11px var(--mono); color: var(--accent); background: var(--accent-soft); border: 1px solid #cfe0f8; border-radius: 4px; padding: 0 5px; margin-left: 4px; cursor: pointer; white-space: nowrap; }
.cite:hover { background: #dbe8fb; }
.kpi-tag { font: 10.5px var(--mono); color: var(--muted); margin-left: 4px; }
.unc { margin: 8px 0 0; padding-left: 16px; font-size: 11.5px; color: #92400e; }
.kgrid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.kcard { border: 1px solid var(--line); border-radius: 8px; padding: 7px 9px; background: var(--panel); }
.kcard .kl { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .4px; }
.kcard .kv { font: 650 15px var(--mono); color: var(--ink); }
.kcard .kb { font: 11px var(--mono); color: var(--faint); }
.kcard .kd { font: 600 11.5px var(--mono); }
.kd.good { color: #15803d; } .kd.bad { color: #b91c1c; } .kd.neutral { color: var(--ink-2); }
.etable { width: 100%; border-collapse: collapse; font-size: 12px; table-layout: fixed; }
.etable th:nth-child(2), .etable td:nth-child(2) { width: 52px; }
.etable th:nth-child(3), .etable td:nth-child(3) { width: 66px; }
.etable th { font-size: 10.5px; color: var(--muted); text-align: left; font-weight: 600; padding: 3px 4px; border-bottom: 1px solid var(--line); }
.etable td { padding: 5px 4px; border-bottom: 1px solid var(--line-2); vertical-align: top; }
.etable tr.row { cursor: pointer; } .etable tr.row:hover td { background: var(--accent-soft); }
.etable .fname { font: 11.5px var(--mono); color: var(--ink); word-break: break-all; }
.etable .fwhy { font-size: 11px; color: var(--muted); }
.etable .num { font: 11px var(--mono); white-space: nowrap; text-align: right; }
.st { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .4px; border-radius: 4px; padding: 0 5px; white-space: nowrap; }
.st-new { color: #9a3412; background: #fff1e6; } .st-grew { color: #b91c1c; background: #fdecec; } .st-renamed { color: #6d28d9; background: var(--violet-soft); }
.mrow { border: 1px solid var(--line); border-left: 4px solid var(--mc); border-radius: 8px; padding: 6px 9px; margin-bottom: 6px; background: var(--panel); }
.m-improved { --mc: #15803d; } .m-degraded { --mc: #b91c1c; } .m-restructured { --mc: #94a3b8; }
.mrow .mn { font: 600 12px var(--mono); } .mrow .mr { font-size: 11.5px; color: var(--muted); }
.sig { width: 100%; border-collapse: collapse; font-size: 12px; }
.sig td, .sig th { padding: 3px 4px; border-bottom: 1px solid var(--line-2); text-align: right; }
.sig td:first-child, .sig th:first-child { text-align: left; color: var(--muted); }
.sig th { font-size: 10.5px; color: var(--muted); font-weight: 600; }

/* ---------- graph panel */
.graph-panel { position: relative; flex: 1 1 58%; min-height: 160px; display: flex; flex-direction: column; background: var(--panel); }
.toolbar { display: flex; align-items: center; gap: 10px; padding: 7px 10px; border-bottom: 1px solid var(--line); background: var(--panel-2); flex-shrink: 0; flex-wrap: wrap; }
.seg { display: inline-flex; border: 1px solid var(--line); border-radius: 7px; overflow: hidden; background: var(--panel); }
.seg button { border: 0; background: none; padding: 4px 11px; font-weight: 600; font-size: 12px; color: var(--muted); }
.seg button + button { border-left: 1px solid var(--line); }
.seg button.on { background: var(--navy); color: #fff; }
.seg button:not(.on):hover { background: var(--accent-soft); color: var(--ink); }
.crumbs { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); min-width: 0; }
.crumbs button { border: 0; background: none; color: var(--accent); font-weight: 600; padding: 0; }
.crumbs .cur { font: 600 12px var(--mono); color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 260px; }
.search { border: 1px solid var(--line); border-radius: 7px; padding: 4px 9px; font: inherit; width: 180px; background: var(--panel); color: var(--ink); }
.search:focus { outline: 2px solid rgba(10,98,208,.25); border-color: var(--accent); }
.weight { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
.weight input { width: 110px; accent-color: var(--navy); }
.weight b { font: 600 12px var(--mono); color: var(--ink); min-width: 22px; }
.icon-btn { border: 1px solid var(--line); background: var(--panel); border-radius: 7px; padding: 4px 9px; font-weight: 600; font-size: 12px; color: var(--ink-2); }
.icon-btn:hover { background: var(--accent-soft); }
#graph { flex: 1; min-height: 0; }
.legend { position: absolute; left: 10px; bottom: 10px; background: rgba(255,255,255,.94); border: 1px solid var(--line); border-radius: 8px; padding: 5px 9px; font-size: 11px; color: var(--ink-2); display: flex; gap: 12px; align-items: center; pointer-events: none; }
.sw { display: inline-block; vertical-align: middle; margin-right: 4px; }
.sw.line { width: 16px; height: 0; border-top: 2.5px solid #dc2626; }
.sw.line.viol { border-top: 2px dashed var(--violet); }
.sw.ramp { width: 38px; height: 8px; border-radius: 4px; background: linear-gradient(90deg, #7fb3f5, #f6c453, #dc2626); }
.sw.ring { width: 10px; height: 10px; border-radius: 50%; border: 2.5px solid #0f172a; }
.sw.ring.ok { border-color: var(--ok); }
.status { position: absolute; right: 10px; bottom: 10px; background: rgba(255,255,255,.94); border: 1px solid var(--line); border-radius: 8px; padding: 5px 9px; font-size: 11px; color: var(--ink-2); max-width: 46%; pointer-events: none; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.splitter { height: 6px; background: var(--line); cursor: row-resize; flex-shrink: 0; position: relative; }
.splitter::after { content: ""; position: absolute; left: 50%; top: 2px; width: 36px; height: 2px; margin-left: -18px; background: #aab6c7; border-radius: 1px; }
.splitter:hover, .splitter.drag { background: #c3cede; }

/* ---------- code viewer */
.code-panel { flex: 1 1 42%; min-height: 120px; display: flex; flex-direction: column; background: var(--code-bg); color: var(--code-ink); }
.code-head { display: flex; align-items: stretch; background: var(--code-head); border-bottom: 1px solid #111; flex-shrink: 0; min-height: 36px; }
.code-tab { display: flex; align-items: center; gap: 8px; padding: 0 14px; background: var(--code-bg); border-top: 1px solid var(--code-hl-bar); min-width: 0; max-width: 62%; }
.lang { font: 700 9.5px var(--mono); text-transform: uppercase; padding: 1px 5px; border-radius: 3px; background: #3a3d41; color: #9cdcfe; letter-spacing: .4px; }
.code-path { font: 12px var(--mono); color: #e7e7e7; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; direction: rtl; text-align: left; }
.code-range { font: 11px var(--mono); color: #ffd866; white-space: nowrap; }
.code-chips { margin-left: auto; display: flex; align-items: center; gap: 6px; padding: 0 10px; }
.chip { border: 1px solid #3c3c3c; background: #2d2d30; color: #cccccc; border-radius: 999px; padding: 2px 10px; font-size: 11.5px; font-weight: 600; }
.chip:hover:not(:disabled) { background: #37373d; border-color: #555; color: #fff; }
.chip:disabled { opacity: .4; cursor: default; }
.chip .arr { color: #4fc1ff; margin-right: 3px; }
.code-sub { font-size: 11.5px; color: var(--code-muted); padding: 4px 14px; border-bottom: 1px solid #2b2b2b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex-shrink: 0; background: var(--code-bg); }
.code { position: relative; flex: 1; overflow: auto; font: 12.5px/19px var(--mono); padding: 4px 0 24px; min-height: 0; }
.code .hljs { background: transparent; padding: 0; }
.cl { display: flex; white-space: pre; min-width: max-content; }
.cl .n { flex: 0 0 4.8em; text-align: right; padding-right: 1.4em; color: #6e7681; user-select: none; position: sticky; left: 0; background: var(--code-bg); }
.cl .t { padding-right: 24px; }
.cl:hover { background: var(--code-line); } .cl:hover .n { background: var(--code-line); }
.cl.hl { background: var(--code-hl); box-shadow: inset 3px 0 0 var(--code-hl-bar); }
.cl.hl .n { color: #ffd866; background: #2f2b1d; }
.code-empty { color: var(--code-muted); padding: 22px; font-family: var(--sans); }
.code ::selection { background: #264f78; }
.code::-webkit-scrollbar { width: 12px; height: 12px; } .code::-webkit-scrollbar-thumb { background: #424242; border: 3px solid var(--code-bg); border-radius: 6px; } .code::-webkit-scrollbar-corner { background: var(--code-bg); }

@media (max-width: 900px) {
  body { overflow: auto; }
  .workspace { grid-template-columns: 1fr; }
  .sidebar { max-height: 46vh; border-right: 0; border-bottom: 1px solid var(--line); }
  .stats { display: none; }
  .graph-panel { min-height: 360px; } .code-panel { min-height: 320px; }
}
</style>
</head>
<body>
<script id="report-data" type="application/octet-stream" data-encoding="gzip+base64">__DATA__</script>

<header class="topbar">
  <div class="brand"><div class="brand-mark">C24</div>CheckCode24</div>
  <div class="divider"></div>
  <div class="repo"><span id="repo-name" class="repo-name"></span><span id="repo-sha" class="sha"></span></div>
  <button id="health" class="health" type="button" style="border:1px solid rgba(255,255,255,.16)">
    <span id="grade" class="grade g-none">–</span>
    <span class="health-text"><b id="health-score"></b><span>Codebase health</span></span>
  </button>
  <div id="stats" class="stats"></div>
  <div class="spacer"></div>
  <button id="ai-pill" class="ai-pill" type="button" title="AI efficiency — click for the Tier-1 / Tier-2 token breakdown">
    <span id="ai-dot" class="ai-dot"></span><span id="ai-models"></span><span id="ai-cost" class="ai-cost"></span><span id="ai-tag" class="ai-tag"></span>
  </button>
</header>

<div id="popover" class="popover" hidden></div>

<div class="workspace">
  <aside class="sidebar">
    <nav class="tabs" id="side-tabs">
      <button class="tab active" data-tab="findings" type="button">Findings <span id="n-findings" class="count">0</span></button>
      <button class="tab" data-tab="cycles" type="button">Cycles <span id="n-cycles" class="count">0</span></button>
      <button class="tab" data-tab="rules" type="button" id="tab-rules">Rules <span id="n-rules" class="count">0</span></button>
      <button class="tab tab-drift" data-tab="drift" type="button" id="tab-drift" hidden>AI Drift <span id="drift-period" class="count"></span></button>
    </nav>
    <div class="pane" id="pane-findings"></div>
    <div class="pane" id="pane-cycles" hidden></div>
    <div class="pane" id="pane-rules" hidden></div>
    <div class="pane" id="pane-drift" hidden></div>
  </aside>

  <section class="main">
    <div class="graph-panel" id="graph-panel">
      <div class="toolbar">
        <div class="seg" id="view-seg">
          <button type="button" data-view="modules">Module Map</button>
          <button type="button" data-view="files">File Core</button>
        </div>
        <div class="crumbs" id="crumbs"></div>
        <div class="spacer"></div>
        <label class="weight" id="weight-box" title="Hide module dependencies with fewer imports than this">≥ <input id="weight" type="range" min="1" step="1"> <b id="weight-val"></b> imports</label>
        <input id="search" class="search" type="search" placeholder="Filter nodes…" autocomplete="off" spellcheck="false">
        <div class="seg" id="layout-seg">
          <button type="button" data-layout="force">Force</button>
          <button type="button" data-layout="hier">Hierarchical</button>
        </div>
        <button id="fit" class="icon-btn" type="button" title="Reset highlight and fit">Fit</button>
      </div>
      <div id="graph"></div>
      <div class="legend" id="legend"></div>
      <div class="status" id="status"></div>
    </div>
    <div class="splitter" id="splitter" title="Drag to resize"></div>
    <div class="code-panel" id="code-panel">
      <div class="code-head">
        <div class="code-tab"><span id="code-lang" class="lang" hidden></span><span id="code-path" class="code-path">No file selected</span><span id="code-range" class="code-range"></span></div>
        <div class="code-chips">
          <button id="chip-in" class="chip" type="button" disabled><span class="arr">←</span>Incoming (0)</button>
          <button id="chip-out" class="chip" type="button" disabled><span class="arr">→</span>Outgoing (0)</button>
        </div>
      </div>
      <div id="code-sub" class="code-sub">Select a finding, a cycle, or a graph node to view its source.</div>
      <div id="code" class="code"></div>
    </div>
  </section>
</div>

<script>
(async function () {
  "use strict";
  // All dynamic text goes through textContent. The only parsed markup is highlight.js
  // output (itself HTML-escaped), parsed into an inert DOMParser document and rebuilt
  // node by node with textContent, keeping nothing but sanitized class names.
  async function loadData() {
    const node = document.getElementById("report-data");
    const text = node.textContent.trim();
    if (node.dataset.encoding !== "gzip+base64") return JSON.parse(text);
    const bin = atob(text), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return JSON.parse(await new Response(stream).text());
  }
  let DATA;
  try {
    DATA = await loadData();
  } catch (err) {
    const msg = document.createElement("div");
    msg.style.cssText = "position:fixed;inset:0;display:grid;place-items:center;background:#fff;font:15px system-ui;z-index:9999";
    msg.textContent = "Could not decode the embedded report data (" + err + "). Please open this report in a current Chrome, Edge, Firefox or Safari.";
    document.body.appendChild(msg);
    return;
  }
  const META = DATA.meta;
  const $ = function (id) { return document.getElementById(id); };
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }
  function fmtInt(n) { return Number(n || 0).toLocaleString("en-US"); }
  function fmtCompact(n) {
    n = Number(n || 0);
    if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + "M";
    if (n >= 1e4) return (n / 1e3).toFixed(n >= 1e5 ? 0 : 1) + "k";
    return fmtInt(n);
  }
  function fmtUsd(x) {
    if (x === null || x === undefined) return "n/a";
    if (x === 0) return "$0";
    if (x < 0.0001) return "<$0.0001";
    if (x < 0.1) return "$" + x.toFixed(4);
    return "$" + x.toFixed(2);
  }
  function baseName(p) { const i = p.lastIndexOf("/"); return i >= 0 ? p.slice(i + 1) : p; }
  function lerp(a, b, t) { return Math.round(a + (b - a) * t); }
  function riskColor(t) {  // 0..1 -> blue, amber, red
    t = Math.max(0, Math.min(1, t));
    const A = [127, 179, 245], B = [246, 196, 83], C = [220, 38, 38];
    const s = t < 0.5 ? [A, B, t * 2] : [B, C, (t - 0.5) * 2];
    return "rgb(" + lerp(s[0][0], s[1][0], s[2]) + "," + lerp(s[0][1], s[1][1], s[2]) + "," + lerp(s[0][2], s[1][2], s[2]) + ")";
  }
  const SMELLS = { god_module: "God Module", coupling_hub: "Coupling Hub", fragile_logic: "Fragile Logic",
                   benign_boilerplate: "Boilerplate", cyclic_hub: "Cyclic Hub", large_file: "Large File" };
  const SEV_LEVELS = ["clean", "minor smell", "hotspot", "severe"];
  function smellName(k) { return SMELLS[k] || String(k || "").replace(/_/g, " "); }
  function family(model) {
    if (!model) return null;
    const m = String(model).toLowerCase();
    const known = [["jev", "Jev"], ["deepseek", "DeepSeek"], ["claude", "Claude"], ["gpt", "GPT"], ["gemini", "Gemini"], ["qwen", "Qwen"], ["llama", "Llama"], ["mistral", "Mistral"]];
    for (const k of known) if (m.indexOf(k[0]) >= 0) return k[1];
    return model;
  }

  // ---------------------------------------------------------------- indexes
  const NODES = {}; DATA.nodes.forEach(function (n) { NODES[n.id] = n; });
  const MODULES = {}; DATA.modules.forEach(function (m) { MODULES[m.name] = m; });
  const FINDINGS = DATA.actionable_findings, HEALTHY = DATA.healthy_hubs;
  const BY_PATH = {};
  FINDINGS.forEach(function (f) { BY_PATH[f.file_path] = f; });
  HEALTHY.forEach(function (f) { BY_PATH[f.file_path] = f; });

  // ---------------------------------------------------------------- popover
  const pop = $("popover");
  let popAnchor = null;
  function closePopover() { pop.hidden = true; popAnchor = null; }
  function openPopover(anchor, build) {
    if (popAnchor === anchor) { closePopover(); return; }
    pop.replaceChildren();
    build(pop);
    pop.hidden = false;
    popAnchor = anchor;
    const r = anchor.getBoundingClientRect();
    const w = pop.offsetWidth, h = pop.offsetHeight;
    let left = Math.min(r.left, window.innerWidth - w - 8);
    let top = r.bottom + 6;
    if (top + h > window.innerHeight - 8) top = Math.max(8, r.top - h - 6);
    pop.style.left = Math.max(8, left) + "px";
    pop.style.top = top + "px";
  }
  document.addEventListener("mousedown", function (e) {
    if (!pop.hidden && !pop.contains(e.target) && popAnchor && !popAnchor.contains(e.target)) closePopover();
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") closePopover(); });
  window.addEventListener("resize", closePopover);
  function table(head, rows, totalLast) {
    const t = el("table", "ptable");
    const tr = el("tr"); head.forEach(function (h) { tr.appendChild(el("th", "", h)); }); t.appendChild(tr);
    rows.forEach(function (r, i) {
      const row = el("tr", totalLast && i === rows.length - 1 ? "total" : "");
      r.forEach(function (c) { row.appendChild(el("td", "", c)); });
      t.appendChild(row);
    });
    return t;
  }

  // ---------------------------------------------------------------- executive bar
  $("repo-name").textContent = META.repo_name;
  $("repo-name").title = META.root_path;
  $("repo-sha").textContent = META.commit_sha;
  const H = DATA.health;
  if (H) {
    $("grade").textContent = H.grade;
    $("grade").className = "grade g-" + H.grade;
    $("health-score").textContent = H.score.toFixed(1) + " / 100";
  } else { $("health-score").textContent = "n/a"; }
  const COMP = { cycles: ["Files in cyclic components", 30], hotspots: ["Files over hotspot thresholds", 25],
                 module_cycles: ["Modules in cross-module cycles", 20], coupling: ["Cross-module import share", 15],
                 violations: ["Architecture-violating edges", 10] };
  $("health").addEventListener("click", function () {
    if (!H) return;
    openPopover($("health"), function (p) {
      p.appendChild(el("h4", "", "Health " + H.score.toFixed(1) + " · grade " + H.grade));
      const rows = Object.keys(COMP).map(function (k) {
        const c = H.components[k] || { ratio: 0, penalty: 0 };
        return [COMP[k][0], (c.ratio * 100).toFixed(1) + "%", "−" + c.penalty.toFixed(1) + " / " + COMP[k][1]];
      });
      rows.push(["Score", "", H.score.toFixed(1)]);
      p.appendChild(table(["Component", "Ratio", "Penalty"], rows, true));
      p.appendChild(el("div", "pnote", "100 minus five bounded, deterministic penalties. A ≥ 85 · B ≥ 70 · C ≥ 55 · D ≥ 40 · else F."));
    });
  });
  const stats = $("stats");
  [[fmtInt(META.files), "files"], [fmtCompact(META.total_loc), "LOC"], [fmtInt(META.modules), "modules"],
   [fmtInt(META.cycles) + (META.cycle_search_truncated ? "+" : ""), "cycles"]].forEach(function (kv, i) {
    const s = el("span"); s.appendChild(el("b", "", kv[0])); s.appendChild(document.createTextNode(" " + kv[1]));
    stats.appendChild(s);
  });
  if (META.violations) {
    const s = el("span"); s.appendChild(el("b", "", fmtInt(META.violations))); s.appendChild(document.createTextNode(" violations"));
    stats.appendChild(s);
  }

  // AI efficiency pill: headline = analysis_total (true cost of this report), never a cached $0.
  const COST = DATA.cost, T1 = DATA.triage_usage, T2 = DATA.usage;
  (function () {
    const fams = [T1.mode === "jev" ? family(T1.model) : null, T2.mode === "llm" ? family(T2.model) : null].filter(Boolean);
    const status = COST.cache.status;
    $("ai-dot").className = "ai-dot" + (status === "off" ? " off" : status === "cached" ? " cached" : "");
    if (status === "off") {
      $("ai-models").textContent = "AI off";
      $("ai-cost").textContent = "deterministic";
      $("ai-tag").textContent = T2.reason || T1.reason || "no LLM";
      return;
    }
    const tot = COST.analysis_total.usd;
    $("ai-models").textContent = fams.join(" + ");
    $("ai-cost").textContent = (COST.cache.complete ? "" : "≥ ") + fmtUsd(tot);
    $("ai-tag").textContent = status === "cached" ? "cached · $0 this run" : status === "partial" ? "partly cached" : "live";
  })();
  $("ai-pill").addEventListener("click", function () {
    openPopover($("ai-pill"), function (p) {
      p.appendChild(el("h4", "", "AI efficiency · two-tier"));
      function tierRows(view) {
        const a = COST[view].tier1, b = COST[view].tier2;
        return [
          ["Tier-1 " + (T1.mode === "jev" ? T1.model : "off"), fmtInt(a.input_tokens), fmtInt(a.output_tokens), fmtUsd(a.usd)],
          ["Tier-2 " + (T2.mode === "llm" ? T2.model : "off"), fmtInt(b.input_tokens), fmtInt(b.output_tokens), fmtUsd(b.usd)],
          ["Total", fmtInt(COST[view].tokens), "", fmtUsd(COST[view].usd)],
        ];
      }
      p.appendChild(el("div", "pnote", "Analysis total: everything this report cost to produce, including the original cost of cached results."));
      p.appendChild(table(["", "In tok", "Out tok", "USD"], tierRows("analysis_total"), true));
      p.appendChild(el("div", "pnote", "This run (live): new spend in this invocation."));
      p.appendChild(table(["", "In tok", "Out tok", "USD"], tierRows("run_live"), true));
      const rows = [];
      if (T1.mode === "jev") rows.push(["Tier-1 triage", fmtInt(T1.candidates), fmtInt(T1.calls), fmtInt(T1.cache_hits), fmtInt(T1.failures)]);
      else rows.push(["Tier-1 triage", "–", "0", "0", T1.reason || "off"]);
      if (T2.mode === "llm") rows.push(["Tier-2 judge", fmtInt(FINDINGS.length + HEALTHY.length), fmtInt(T2.llm_calls), fmtInt(T2.cache_hits), fmtInt(T2.errors)]);
      else rows.push(["Tier-2 judge", "–", "0", "0", T2.reason || "off"]);
      p.appendChild(el("div", "pnote", "Calls"));
      p.appendChild(table(["", "Items", "Live", "Cached", "Failed"], rows, false));
      const notes = [];
      if (T1.billed_cost_usd !== null && T1.billed_cost_usd !== undefined) notes.push("Tier-1 proxy-billed (live): " + fmtUsd(T1.billed_cost_usd) + ".");
      if (T1.analysis_billed_cost_usd !== null && T1.analysis_billed_cost_usd !== undefined) notes.push("Tier-1 proxy-billed (analysis): " + fmtUsd(T1.analysis_billed_cost_usd) + ".");
      if (T1.mode === "jev") notes.push("Jev output tokens are free; Tier-1 wall time " + fmtInt(T1.wall_ms) + " ms.");
      if (!COST.cache.complete) notes.push(COST.cache.untracked_cache_hits + " cached result(s) predate cost tracking, so the total is a lower bound.");
      if (notes.length) p.appendChild(el("div", "pnote", notes.join(" ")));
    });
  });

  // ---------------------------------------------------------------- code viewer
  const codeBox = $("code"), tokCache = {};
  const LANG = { java: "java", typescript: "typescript", javascript: "javascript", python: "python", cpp: "cpp" };
  const SAFE_CLASS = /^[A-Za-z0-9_-]+$/;
  function tokenize(path, lines, language) {
    if (tokCache[path]) return tokCache[path];
    let out = null;
    const lang = LANG[language];
    if (window.hljs && lang && hljs.getLanguage(lang)) {
      try {
        const highlighted = hljs.highlight(lines.join("\n"), { language: lang, ignoreIllegals: true }).value;
        const doc = new DOMParser().parseFromString("<pre>" + highlighted + "</pre>", "text/html");
        const pre = doc.body.firstChild;
        out = [[]];
        (function walk(node, cls) {
          node.childNodes.forEach(function (ch) {
            if (ch.nodeType === 3) {
              ch.nodeValue.split("\n").forEach(function (part, i) {
                if (i > 0) out.push([]);
                if (part) out[out.length - 1].push([cls, part]);
              });
            } else if (ch.nodeType === 1) {
              const own = ch.tagName === "SPAN"
                ? (ch.getAttribute("class") || "").split(/\s+/).filter(function (c) { return SAFE_CLASS.test(c); }).join(" ")
                : "";
              walk(ch, own ? (cls ? cls + " " + own : own) : cls);
            }
          });
        })(pre, "");
        if (out.length !== lines.length) out = null;  // Never misalign line numbers.
      } catch (err) { out = null; }
    }
    if (!out) out = lines.map(function (t) { return [["", t]]; });
    tokCache[path] = out;
    return out;
  }
  let current = null;  // {path, start, end}
  function showCode(path, start, end, sub) {
    const src = DATA.sources[path], node = NODES[path], dep = DATA.deps[path];
    current = { path: path, start: start, end: end };
    $("code-path").textContent = "‎" + path;
    $("code-path").title = path;
    $("code-range").textContent = start ? "L" + start + (end && end !== start ? "–" + end : "") : "";
    const lang = node ? node.language : null;
    codeBox.className = LANG[lang] ? "code language-" + LANG[lang] : "code";
    $("code-lang").hidden = !lang; $("code-lang").textContent = lang === "typescript" ? "ts" : lang === "javascript" ? "js" : lang === "python" ? "py" : (lang || "");
    const inN = dep ? dep.in_total : 0, outN = dep ? dep.out_total : 0;
    setChip($("chip-in"), "←", "Incoming (" + fmtInt(inN) + ")", inN);
    setChip($("chip-out"), "→", "Outgoing (" + fmtInt(outN) + ")", outN);
    const off = src ? (src.offset || 0) : 0;
    let note = "";
    if (src && src.truncated) {
      note = "  ·  embedded lines " + fmtInt(off + 1) + "–" + fmtInt(off + src.lines.length) + " of " + fmtInt(src.total);
      if (start && (start <= off || start > off + src.lines.length)) note += " (L" + start + " not embedded)";
    }
    $("code-sub").textContent = (sub || "") + note;
    codeBox.replaceChildren();
    if (!src) {
      codeBox.appendChild(el("div", "code-empty", "Source not embedded: this file is outside the rendered architectural core."));
      return;
    }
    const toks = tokenize(path, src.lines, lang);
    const frag = document.createDocumentFragment();
    let target = null;
    toks.forEach(function (lineToks, i) {
      const n = off + i + 1, row = el("div", "cl");
      if (start && n >= start && n <= (end || start)) { row.classList.add("hl"); if (n === start) target = row; }
      row.appendChild(el("span", "n", n));
      const t = el("span", "t hljs");
      lineToks.forEach(function (tk) { if (tk[0]) t.appendChild(el("span", tk[0], tk[1])); else t.appendChild(document.createTextNode(tk[1])); });
      row.appendChild(t);
      frag.appendChild(row);
    });
    codeBox.appendChild(frag);
    codeBox.scrollLeft = 0;
    codeBox.scrollTop = target ? Math.max(0, target.offsetTop - codeBox.clientHeight / 3) : 0;
  }
  function setChip(btn, arrow, label, n) {
    btn.replaceChildren(el("span", "arr", arrow), document.createTextNode(label));
    btn.disabled = !n;
  }
  function depPopover(btn, dir) {
    if (!current) return;
    const dep = DATA.deps[current.path]; if (!dep) return;
    const items = dep[dir], total = dir === "in" ? dep.in_total : dep.out_total;
    const here = current.path;
    openPopover(btn, function (p) {
      p.appendChild(el("h4", "", (dir === "in" ? "Imported by " : "Imports ") + fmtInt(total) + " file" + (total === 1 ? "" : "s")));
      const list = el("div", "dep-list");
      items.forEach(function (it) {
        const b = el("button", "dep-item"); b.type = "button";
        const nd = NODES[it.path];
        b.appendChild(el("span", "dep-name", it.path)); b.title = it.path;
        b.appendChild(el("span", "dep-mod", nd ? nd.module : ""));
        const ln = el("span", "dep-line", "L" + it.line);
        ln.title = dir === "in" ? "import line in " + baseName(it.path) : "import line in " + baseName(here);
        b.appendChild(ln);
        if (dir === "in") {
          // Walk to the importer, at its import line.
          b.disabled = !it.embedded;
          b.addEventListener("click", function () { closePopover(); openFile(it.path, it.line, it.line, "imports " + baseName(here) + " at L" + it.line); });
        } else {
          b.disabled = !it.embedded;
          b.addEventListener("click", function (e) {
            closePopover();
            if (e.target === ln || !it.embedded) openFile(here, it.line, it.line, "imports " + it.path);
            else openFile(it.path);
          });
          if (!it.embedded) { b.disabled = false; b.title = it.path + " (not embedded) — click to show the import line"; }
        }
        list.appendChild(b);
      });
      if (total > items.length) list.appendChild(el("div", "pnote", "+" + fmtInt(total - items.length) + " more (highest-risk first)."));
      p.appendChild(list);
    });
  }
  $("chip-in").addEventListener("click", function () { depPopover($("chip-in"), "in"); });
  $("chip-out").addEventListener("click", function () { depPopover($("chip-out"), "out"); });

  // ---------------------------------------------------------------- graph
  const state = { view: META.default_view, module: null, cycle: null, layout: "force",
                  minWeight: META.map_default_min_weight || 1, query: "" };
  const cy = cytoscape({
    container: $("graph"), minZoom: 0.05, maxZoom: 4,
    style: [
      { selector: "node", style: {
          "width": "data(size)", "height": "data(size)", "background-color": "data(color)",
          "label": "", "font-size": 9, "color": "#1e293b", "font-family": "Inter, system-ui, sans-serif",
          "text-valign": "bottom", "text-margin-y": 3, "border-width": 1, "border-color": "#64748b",
          "text-wrap": "ellipsis", "text-max-width": 150,
          "text-background-color": "#ffffff", "text-background-opacity": 0.8, "text-background-padding": 1 } },
      // File labels: on by default only for findings + highest-risk nodes; others on hover / focus.
      { selector: "node[?show_label], node.lbl, node.hoodlbl, node.hover, node.focus, node.match, node.hl", style: { "label": "data(label)" } },
      { selector: "node.hover", style: { "z-index": 30, "font-size": 11, "text-max-width": 400 } },
      { selector: "node[kind = 'module']", style: {
          "shape": "round-rectangle", "width": "data(mw)", "height": "data(mh)", "label": "data(label)",
          "text-wrap": "wrap", "text-valign": "center", "font-size": 13, "font-weight": 600, "line-height": 1.3,
          "text-background-opacity": 0, "color": "#0f172a", "border-width": 1.5, "border-color": "#1e3a5f",
          "text-max-width": 400 } },
      { selector: "node[kind = 'module'][?in_cycle]", style: { "border-color": "#b91c1c", "border-width": 2 } },
      { selector: "node[?is_finding]", style: { "border-width": 3, "border-color": "#0f172a", "font-weight": "bold" } },
      { selector: "node[?is_healthy]", style: { "border-width": 3, "border-color": "#15803d" } },
      { selector: "node[?emerging]", style: { "border-color": "#ea580c", "border-width": 3, "border-style": "double" } },
      { selector: "node[?violation]", style: { "border-style": "dashed", "border-color": "#6d28d9", "border-width": 3 } },
      { selector: "edge", style: {
          "width": "data(w)", "line-color": "#c3cfdf", "target-arrow-color": "#c3cfdf",
          "target-arrow-shape": "triangle", "arrow-scale": 0.7, "curve-style": "bezier", "opacity": 0.9 } },
      { selector: "edge.cycle", style: { "line-color": "#dc2626", "target-arrow-color": "#dc2626", "z-index": 10 } },
      { selector: "edge.viol", style: { "line-color": "#6d28d9", "target-arrow-color": "#6d28d9", "line-style": "dashed", "z-index": 11 } },
      { selector: ".faded", style: { "opacity": 0.1, "text-opacity": 0.15 } },
      { selector: "node.focus", style: { "border-color": "#0a62d0", "border-width": 5 } },
      { selector: "node.match", style: { "border-color": "#0a62d0", "border-width": 4 } },
      { selector: "edge.hl", style: { "line-color": "#dc2626", "target-arrow-color": "#dc2626", "width": 4, "z-index": 20, "opacity": 1 } },
      { selector: "node.hl", style: { "border-color": "#dc2626", "border-width": 5 } },
    ],
  });
  const maxModLoc = Math.max(1, ...DATA.modules.map(function (m) { return m.loc; }));
  const maxModRisk = Math.max(1, ...DATA.modules.map(function (m) { return m.avg_risk; }));
  const maxW = Math.max(1, ...DATA.module_edges.map(function (e) { return e.weight; }));
  const weight = $("weight");
  weight.max = String(Math.max(1, Math.min(maxW, 200)));
  weight.value = String(Math.min(state.minWeight, Number(weight.max)));
  state.minWeight = Number(weight.value);

  function fileNode(n) {
    return { group: "nodes", data: Object.assign({}, n, { kind: "file", color: riskColor(n.risk / 100) }) };
  }
  function fileEdges(set) {
    return DATA.edges.filter(function (e) { return set.has(e.source) && set.has(e.target); }).map(function (e) {
      const cls = (e.cycle ? "cycle " : "") + (e.violations.length ? "viol" : "");
      return { group: "edges", data: Object.assign({}, e, { kind: "file", w: e.cycle ? 2.5 : 1 }), classes: cls.trim() };
    });
  }
  function elementsFor() {
    if (state.view === "modules") {
      const nodes = DATA.modules.map(function (m) {
        return { group: "nodes", data: {
          id: "mod:" + m.name, name: m.name, kind: "module",
          label: m.name + "\n" + fmtInt(m.files) + " files · " + fmtCompact(m.loc) + " LOC",
          size: Math.round(40 + 70 * Math.sqrt(m.loc / maxModLoc)),
          mw: Math.round(Math.max(64 + 110 * Math.sqrt(m.loc / maxModLoc), m.name.length * 8.2 + 22)),
          mh: Math.round(40 + 46 * Math.sqrt(m.loc / maxModLoc)), color: riskColor(m.avg_risk / maxModRisk),
          in_cycle: m.in_cycle, violation: m.violations > 0, risk: m.avg_risk } };
      });
      const edges = DATA.module_edges.filter(function (e) { return e.weight >= state.minWeight; }).map(function (e) {
        return { group: "edges", classes: (e.mutual ? "cycle " : "") + (e.violations ? "viol" : ""), data: {
          id: "me:" + e.source + "->" + e.target, source: "mod:" + e.source, target: "mod:" + e.target, kind: "module",
          weight: e.weight, mutual: e.mutual, scc: e.cycle, violations: e.violations,
          w: 1 + 7 * Math.log(1 + e.weight) / Math.log(1 + maxW) } };
      });
      return nodes.concat(edges);
    }
    let ids;
    if (state.view === "module") ids = DATA.nodes.filter(function (n) { return n.module === state.module; }).map(function (n) { return n.id; });
    else if (state.view === "cycle") ids = DATA.cycles[state.cycle].nodes.slice();
    else ids = DATA.nodes.filter(function (n) { return n.core; }).map(function (n) { return n.id; });
    const set = new Set(ids);
    return ids.map(function (id) { return fileNode(NODES[id]); }).concat(fileEdges(set));
  }
  function layoutOptions() {
    const n = cy.nodes().length;
    if (state.view === "cycle") return { name: "circle", animate: false, padding: 50 };
    if (state.layout === "hier") return { name: "breadthfirst", directed: true, animate: false, padding: 30, spacingFactor: state.view === "modules" ? 1.25 : 1.05, avoidOverlap: true };
    if (state.view === "modules") return { name: "cose", animate: false, randomize: false, padding: 30, nodeRepulsion: function () { return 400000; },
      idealEdgeLength: function () { return 150; }, edgeElasticity: function () { return 60; }, nodeOverlap: 40, gravity: 0.6, numIter: 2000, componentSpacing: 120 };
    return { name: "cose", animate: false, randomize: false, padding: 40, nodeRepulsion: function () { return n > 80 ? 16000 : 22000; },
      idealEdgeLength: function () { return 115; }, nodeOverlap: 24, componentSpacing: 90, gravity: 0.8, numIter: 1800 };
  }
  function runLayout() {
    if (!cy.nodes().length) return;
    cy.layout({ name: "circle", animate: false }).run();
    cy.layout(layoutOptions()).run();
    cy.fit(undefined, 36);
    if (cy.zoom() > 1.6) { cy.zoom(1.6); cy.center(); }
  }
  function render() {
    closePopover();
    cy.startBatch();
    cy.elements().remove();
    cy.add(elementsFor());
    if (cy.nodes().length <= 25) cy.nodes().addClass("lbl");  // Small views (cycles, tiny modules): label everything.
    cy.endBatch();
    runLayout();
    applySearch();
    updateChrome();
  }
  function setView(view, arg) {
    state.view = view;
    state.module = view === "module" ? arg : null;
    state.cycle = view === "cycle" ? arg : null;
    render();
  }
  function updateChrome() {
    const top = state.view === "modules" ? "modules" : (state.view === "module" ? "modules" : "files");
    document.querySelectorAll("#view-seg button").forEach(function (b) { b.classList.toggle("on", b.dataset.view === top && state.view !== "cycle"); });
    document.querySelectorAll("#layout-seg button").forEach(function (b) { b.classList.toggle("on", b.dataset.layout === state.layout); });
    $("layout-seg").style.visibility = state.view === "cycle" ? "hidden" : "visible";
    $("weight-box").hidden = state.view !== "modules";
    $("weight-val").textContent = String(state.minWeight);
    const crumbs = $("crumbs"); crumbs.replaceChildren();
    if (state.view === "module" || state.view === "cycle") {
      const back = el("button", "", state.view === "module" ? "Module Map" : "File Core"); back.type = "button";
      back.addEventListener("click", function () { setView(state.view === "module" ? "modules" : "files"); });
      crumbs.appendChild(back); crumbs.appendChild(el("span", "", "›"));
      crumbs.appendChild(el("span", "cur", state.view === "module" ? state.module : "Cycle " + (state.cycle + 1) + " · length " + DATA.cycles[state.cycle].nodes.length));
    }
    const legend = $("legend"); legend.replaceChildren();
    function item(sw, text) { const s = el("span"); s.appendChild(sw); s.appendChild(document.createTextNode(text)); legend.appendChild(s); }
    const ramp = function () { return el("span", "sw ramp"); };
    if (state.view === "modules") {
      item(ramp(), "avg risk"); item(el("span", "sw line"), "mutual dependency (2-module cycle)");
      legend.appendChild(el("span", "", "size = LOC · width = imports · click to drill down"));
    } else {
      item(ramp(), "risk"); item(el("span", "sw line"), "circular dependency");
      item(el("span", "sw ring"), "finding");
      if (HEALTHY.length) item(el("span", "sw ring ok"), "healthy hub");
      if (DATA.violations.length) item(el("span", "sw line viol"), "rule violation");
      legend.appendChild(el("span", "", "size = fan-in"));
    }
    setStatus(defaultStatus());
  }
  function defaultStatus() {
    if (state.view === "modules") {
      const shown = cy.edges().length, total = DATA.module_edges.length;
      return META.modules_shown + " of " + META.modules + " modules · " + shown + " of " + total + " dependencies (≥ " + state.minWeight + " imports)";
    }
    if (state.view === "module") {
      const m = MODULES[state.module];
      return state.module + " · " + cy.nodes().length + " of " + fmtInt(m ? m.files : 0) + " files rendered · " + fmtInt(m ? m.internal_edges : 0) + " internal imports";
    }
    if (state.view === "cycle") return "Every hop is an import edge; click a node or edge to open the import line.";
    return META.core_nodes + " of " + fmtInt(META.files) + " files (hotspots + neighbors + cycle participants) · " + cy.edges().length + " edges";
  }
  function setStatus(text) { $("status").textContent = text; }

  const MAX_HOOD_LABELS = 12;
  function clearHighlight() { cy.elements().removeClass("faded focus hl"); cy.nodes().removeClass("hoodlbl"); }
  function focusNode(id) {
    const n = cy.getElementById(id);
    if (n.empty()) return false;
    const hood = n.closedNeighborhood();
    cy.batch(function () { cy.elements().removeClass("focus hl").addClass("faded"); cy.nodes().removeClass("hoodlbl"); hood.removeClass("faded"); n.addClass("focus");
      // Label the focused node's neighbors, but only the highest-risk few on big hubs.
      hood.nodes().sort(function (a, b) { return (b.data("risk") || 0) - (a.data("risk") || 0) || (a.id() < b.id() ? -1 : 1); })
        .slice(0, MAX_HOOD_LABELS).addClass("hoodlbl"); });
    cy.animate({ fit: { eles: hood, padding: 60 }, duration: 300, complete: capZoom });
    return true;
  }
  function capZoom() { if (cy.zoom() > 1.6) cy.zoom({ level: 1.6, position: cy.extent() && { x: (cy.extent().x1 + cy.extent().x2) / 2, y: (cy.extent().y1 + cy.extent().y2) / 2 } }); }
  function inView(id) { return !cy.getElementById(id).empty(); }
  function ensureVisible(path) {
    if (inView(path)) return true;
    const n = NODES[path];
    if (!n) return false;
    if (n.core) { setView("files"); return true; }
    if (MODULES[n.module]) { setView("module", n.module); return true; }
    return false;
  }

  cy.on("tap", "node", function (evt) {
    const d = evt.target.data();
    if (d.kind === "module") { setView("module", d.name); return; }
    openFile(d.id);
  });
  cy.on("tap", "edge", function (evt) {
    const d = evt.target.data();
    if (d.kind === "module") {
      setStatus(d.source.slice(4) + " → " + d.target.slice(4) + " · " + fmtInt(d.weight) + " imports" + (d.mutual ? " · mutual (cycle)" : "") + (d.violations ? " · " + d.violations + " rule violation(s)" : ""));
      return;
    }
    openFile(d.source, d.line, d.line, "imports " + d.target + (d.cycle ? "  ·  part of a circular dependency" : "") + (d.violations.length ? "  ·  violates " + d.violations.join(", ") : ""));
  });
  cy.on("tap", function (evt) { if (evt.target === cy) { clearHighlight(); applySearch(); setStatus(defaultStatus()); } });
  cy.on("mouseover", "node", function (evt) {
    const d = evt.target.data();
    if (d.kind === "module") {
      const m = MODULES[d.name];
      setStatus(m.name + " · " + fmtInt(m.files) + " files · " + fmtInt(m.loc) + " LOC · avg risk " + m.avg_risk.toFixed(1) + " · in " + fmtInt(m.fan_in) + " / out " + fmtInt(m.fan_out) + (m.in_cycle ? " · in a module cycle" : ""));
    } else {
      evt.target.addClass("hover");
      setStatus(d.id + " · risk " + d.risk.toFixed(1) + " · in " + d.fan_in + " · out " + d.fan_out + " · " + fmtInt(d.loc) + " LOC");
    }
  });
  cy.on("mouseout", "node", function (evt) { evt.target.removeClass("hover"); setStatus(defaultStatus()); });

  document.querySelectorAll("#view-seg button").forEach(function (b) {
    b.addEventListener("click", function () { setView(b.dataset.view); });
  });
  document.querySelectorAll("#layout-seg button").forEach(function (b) {
    b.addEventListener("click", function () { state.layout = b.dataset.layout; runLayout(); applySearch(); updateChrome(); });
  });
  weight.addEventListener("input", function () { state.minWeight = Number(weight.value); $("weight-val").textContent = weight.value; });
  weight.addEventListener("change", function () { render(); });
  $("fit").addEventListener("click", function () { clearHighlight(); $("search").value = ""; state.query = ""; applySearch(); cy.animate({ fit: { eles: cy.elements(), padding: 36 }, duration: 250 }); });

  function applySearch() {
    const q = state.query;
    cy.nodes().removeClass("match");
    if (!q) { cy.elements().removeClass("faded"); setStatus(defaultStatus()); return null; }
    const hits = cy.nodes().filter(function (n) {
      const d = n.data();
      return String(d.kind === "module" ? d.name : d.id).toLowerCase().indexOf(q) >= 0;
    });
    cy.batch(function () { cy.elements().addClass("faded"); hits.removeClass("faded").addClass("match"); hits.edgesWith(hits).removeClass("faded"); });
    setStatus(hits.length + " match" + (hits.length === 1 ? "" : "es") + " for “" + q + "”" + (hits.length ? " · Enter to open the first" : ""));
    return hits;
  }
  $("search").addEventListener("input", function (e) { state.query = e.target.value.trim().toLowerCase(); applySearch(); });
  $("search").addEventListener("keydown", function (e) {
    if (e.key !== "Enter") return;
    const hits = applySearch();
    if (!hits || !hits.length) return;
    const first = hits.sort(function (a, b) { return (b.data("risk") || 0) - (a.data("risk") || 0); })[0];
    const d = first.data();
    if (d.kind === "module") setView("module", d.name); else openFile(d.id);
  });

  // splitter between graph and code
  (function () {
    const sp = $("splitter"), gp = $("graph-panel"), cp = $("code-panel");
    let drag = false;
    sp.addEventListener("mousedown", function (e) { drag = true; sp.classList.add("drag"); e.preventDefault(); });
    window.addEventListener("mousemove", function (e) {
      if (!drag) return;
      const box = gp.parentElement.getBoundingClientRect();
      const frac = Math.max(0.2, Math.min(0.8, (e.clientY - box.top) / box.height));
      gp.style.flex = "0 0 " + (frac * 100) + "%"; cp.style.flex = "1 1 auto";
    });
    window.addEventListener("mouseup", function () { if (drag) { drag = false; sp.classList.remove("drag"); cy.resize(); } });
  })();

  // ---------------------------------------------------------------- sidebar
  document.querySelectorAll("#side-tabs .tab").forEach(function (t) {
    t.addEventListener("click", function () { showTab(t.dataset.tab); });
  });
  function showTab(name) {
    document.querySelectorAll("#side-tabs .tab").forEach(function (t) { t.classList.toggle("active", t.dataset.tab === name); });
    ["findings", "cycles", "rules", "drift"].forEach(function (k) { $("pane-" + k).hidden = k !== name; });
  }
  const cards = {};
  function setActiveCard(path) {
    Object.keys(cards).forEach(function (p) { cards[p].classList.toggle("active", p === path); });
    if (path && cards[path]) cards[path].scrollIntoView({ block: "nearest" });
  }
  function locate(path) {
    // In the Module Map, point at the file's module instead of leaving the macro view.
    if (state.view === "modules") {
      const n = NODES[path];
      if (n && !cy.getElementById("mod:" + n.module).empty()) { focusNode("mod:" + n.module); return; }
    }
    if (ensureVisible(path)) focusNode(path);
  }
  function openFinding(f) {
    showTab("findings");
    setActiveCard(f.file_path);
    locate(f.file_path);
    showCode(f.file_path, f.line_start, f.line_end, "#" + f.rank + "  " + f.title);
  }
  function openFile(path, start, end, sub) {
    const f = BY_PATH[path];
    if (f && start === undefined && FINDINGS.indexOf(f) >= 0) { openFinding(f); return; }
    const n = NODES[path];
    const s = start || (f ? f.line_start : n ? n.line_start : 1), e = end || (start ? start : f ? f.line_end : s);
    setActiveCard(f ? path : null);
    locate(path);
    showCode(path, s, e, sub || (f ? (FINDINGS.indexOf(f) >= 0 ? "#" + f.rank + "  " : "✓ healthy hub  ") + f.title
      : n ? "risk " + n.risk.toFixed(1) + "  ·  fan-in " + n.fan_in + "  ·  fan-out " + n.fan_out + "  ·  " + n.module : ""));
  }

  function shiftPill(f) {
    const tr = f.triage;
    if (!tr || (tr.source !== "jev" && tr.source !== "cache")) return null;
    const from = tr.deterministic_rank, to = f.triage_rank;
    const p = el("span", "tag " + (to < from ? "shift-up" : to > from ? "shift-down" : ""),
      "Jev " + (to < from ? "↑" : to > from ? "↓" : "=") + " #" + from + " → #" + to);
    p.title = "Deterministic risk rank #" + from + " → Jev triage priority rank #" + to + " (priority " + tr.combined_priority.toFixed(1) + ")";
    return p;
  }
  function distRow(label, v) {
    const r = el("div", "dist-row");
    r.appendChild(el("span", "", label));
    const tr = el("div", "track"), i = el("i"); i.style.width = Math.round(Math.max(0, Math.min(1, v)) * 100) + "%"; tr.appendChild(i);
    r.appendChild(tr); r.appendChild(el("span", "", v.toFixed(2)));
    return r;
  }
  function buildCard(f) {
    const card = el("div", "card sev-" + (f.severity || "low"));
    const head = el("div", "card-head");
    head.appendChild(el("span", "rank", "#" + f.rank));
    head.appendChild(el("span", "sev-label", f.severity));
    const loc = el("span", "loc-badge" + (f.verified ? "" : " unverified"),
      (f.verified ? "✓ " : "⚠ ") + baseName(f.file_path) + ":" + f.line_start + "-" + f.line_end);
    loc.title = f.verified ? "Line range verified against the file on disk" : "Model line range rejected; showing the deterministic range";
    head.appendChild(loc);
    card.appendChild(head);
    card.appendChild(el("div", "card-title", f.title));
    card.appendChild(el("div", "card-path", f.file_path));

    const tags = el("div", "tags");
    const tr = f.triage, jev = tr && (tr.source === "jev" || tr.source === "cache");
    const smell = el("span", "tag smell", smellName(jev ? tr.primary_smell : f.smell_fallback));
    smell.title = jev ? "Jev primary smell" : "Deterministic smell (no Jev triage)";
    tags.appendChild(smell);
    const sp = shiftPill(f); if (sp) tags.appendChild(sp);
    tags.appendChild(el("span", "tag src", f.source === "llm" ? family(T2.model) || "LLM" : f.source === "cache" ? (family(T2.model) || "LLM") + " · cached" : "deterministic"));
    tags.appendChild(el("span", "tag src", "risk " + f.risk.toFixed(1)));
    card.appendChild(tags);

    if (jev && tr.arch_severity !== null) {
      const bar = el("div", "sevbar");
      bar.appendChild(el("span", "", "Jev severity"));
      const track = el("div", "track"), fill = el("div", "fill");
      fill.style.width = Math.round(tr.arch_severity / 3 * 100) + "%"; track.appendChild(fill);
      bar.appendChild(track); bar.appendChild(el("b", "", tr.arch_severity.toFixed(2) + " / 3"));
      card.appendChild(bar);
      const det = el("details", "dist");
      det.appendChild(el("summary", "", "Jev distribution"));
      const body = el("div", "dist-body");
      body.appendChild(distRow("P(real risk)", tr.is_real_arch_risk || 0));
      if (tr.needs_deep_llm_judge !== null) body.appendChild(distRow("P(needs deep review)", tr.needs_deep_llm_judge));
      if (tr.confidence !== null) body.appendChild(distRow("confidence", tr.confidence));
      const sp2 = Object.keys(tr.severity_probabilities || {});
      if (sp2.length) {
        body.appendChild(el("div", "dist-sep", "Severity levels"));
        sp2.sort().forEach(function (k) { body.appendChild(distRow(k + " · " + (SEV_LEVELS[Number(k)] || k), tr.severity_probabilities[k])); });
      }
      const sm = Object.keys(tr.smell_probabilities || {});
      if (sm.length) {
        body.appendChild(el("div", "dist-sep", "Smells"));
        sm.sort(function (a, b) { return tr.smell_probabilities[b] - tr.smell_probabilities[a] || (a < b ? -1 : 1); })
          .forEach(function (k) { body.appendChild(distRow(smellName(k), tr.smell_probabilities[k])); });
      }
      body.appendChild(el("div", "dist-sep", "Priority " + tr.combined_priority.toFixed(1) + " = 0.55 × risk " + tr.deterministic_risk.toFixed(1) + " + Jev blend" + (tr.benign_penalty ? " − boilerplate penalty " + tr.benign_penalty.toFixed(1) : "")));
      det.appendChild(body);
      det.addEventListener("click", function (e) { e.stopPropagation(); });
      card.appendChild(det);
    } else if (tr && tr.source === "failed") {
      card.appendChild(el("div", "note", "Jev triage failed for this file: " + (tr.error || "unknown error")));
    }

    const metrics = el("div", "metrics");
    [["fan-in", f.fan_in], ["fan-out", f.fan_out], ["LOC", f.loc], ["churn", f.churn], ["cycles", f.cycles]].forEach(function (kv) {
      const c = el("div", "metric"); c.appendChild(el("b", "", fmtCompact(kv[1]))); c.appendChild(el("span", "", kv[0])); metrics.appendChild(c);
    });
    card.appendChild(metrics);
    card.appendChild(el("p", "assess", f.assessment));
    const fix = el("div", "fix"); fix.appendChild(el("b", "", "Fix")); fix.appendChild(document.createTextNode(f.recommendation)); card.appendChild(fix);
    if (f.flags.length) {
      const flags = el("div", "flags");
      f.flags.forEach(function (fl) { flags.appendChild(el("span", "flag" + (fl.indexOf("architecture_violation") === 0 ? " viol" : ""), fl)); });
      card.appendChild(flags);
    }
    f.notes.forEach(function (n) { card.appendChild(el("div", "note", "⚠ " + n)); });
    card.addEventListener("click", function () { openFinding(f); });
    cards[f.file_path] = card;
    return card;
  }

  const pf = $("pane-findings");
  $("n-findings").textContent = String(FINDINGS.length);
  pf.appendChild(el("div", "pane-head", FINDINGS.length
    ? (T1.mode === "jev" ? "Ranked by Jev-blended priority" : "Ranked by deterministic risk") + " · line ranges checked against " + META.commit_sha
    : "No actionable findings."));
  if (!FINDINGS.length) pf.appendChild(el("div", "empty", HEALTHY.length ? "The judge reviewed every triaged hotspot and found no refactoring needed." : "Nothing to report."));
  FINDINGS.forEach(function (f) { pf.appendChild(buildCard(f)); });
  if (HEALTHY.length) {
    const d = el("details", "healthy");
    const s = el("summary"); s.appendChild(el("span", "", "✓ Reviewed & Healthy Hubs")); s.appendChild(el("span", "count", HEALTHY.length));
    d.appendChild(s);
    HEALTHY.forEach(function (f) {
      const row = el("div", "hub");
      row.appendChild(el("span", "ok", "✓"));
      const body = el("div");
      body.appendChild(el("div", "hub-title", f.title));
      body.appendChild(el("div", "hub-path", f.file_path + " · fan-in " + f.fan_in + " · risk " + f.risk.toFixed(1)));
      row.appendChild(body);
      row.title = f.assessment;
      row.addEventListener("click", function () { openFile(f.file_path); });
      d.appendChild(row);
    });
    pf.appendChild(d);
  }

  // cycles drawer
  const pc = $("pane-cycles");
  $("n-cycles").textContent = fmtInt(META.cycles) + (META.cycle_search_truncated ? "+" : "");
  pc.appendChild(el("div", "pane-head", META.cycles
    ? fmtInt(META.cycles) + (META.cycle_search_truncated ? "+ (search capped)" : "") + " circular dependencies in " + META.cyclic_components + " cyclic component(s) · " + DATA.cycles.length + " shortest listed"
    : "No circular dependencies detected."));
  const cycEls = [];
  DATA.cycles.forEach(function (c, i) {
    const box = el("div", "cyc");
    const head = el("div", "cyc-head");
    head.appendChild(el("span", "cyc-len", "length " + c.nodes.length));
    head.appendChild(el("span", "", Array.from(new Set(c.nodes.map(function (p) { return NODES[p] ? NODES[p].module : "?"; }))).join(" · ")));
    box.appendChild(head);
    c.edges.forEach(function (e) {
      const hop = el("div", "hop");
      hop.appendChild(el("span", "name", baseName(e.source)));
      hop.appendChild(el("span", "arrow", "→"));
      hop.appendChild(el("span", "name", baseName(e.target)));
      hop.appendChild(el("span", "ln", "L" + e.line));
      hop.title = e.source + ":" + e.line + "  imports  " + e.raw_import;
      hop.addEventListener("click", function (ev) { ev.stopPropagation(); highlightCycle(i, e); });
      box.appendChild(hop);
    });
    box.addEventListener("click", function () { highlightCycle(i, c.edges[0]); });
    cycEls.push(box);
    pc.appendChild(box);
  });
  function highlightCycle(i, edge) {
    const c = DATA.cycles[i];
    cycEls.forEach(function (b, k) { b.classList.toggle("active", k === i); });
    const all = c.nodes.every(inView);
    if (!all || (state.view !== "files" && state.view !== "cycle" && state.view !== "module")) setView("cycle", i);
    const ids = new Set(c.nodes);
    cy.batch(function () {
      cy.elements().removeClass("focus hl match").addClass("faded");
      c.nodes.forEach(function (id) { cy.getElementById(id).removeClass("faded").addClass("hl"); });
      c.edges.forEach(function (e) { cy.getElementById(e.source + "->" + e.target).removeClass("faded").addClass("hl"); });
    });
    cy.animate({ fit: { eles: cy.nodes().filter(function (n) { return ids.has(n.id()); }), padding: 70 }, duration: 300, complete: capZoom });
    setActiveCard(null);
    showCode(edge.source, edge.line, edge.line, "cycle " + (i + 1) + ": " + baseName(edge.source) + " imports " + baseName(edge.target) + " at L" + edge.line + "  ·  " + c.nodes.map(baseName).join(" → ") + " → " + baseName(c.nodes[0]));
    setStatus("Cycle " + (i + 1) + " · " + c.nodes.length + " files · " + c.edges.length + " import edges");
  }

  // rules (architecture violations)
  const prl = $("pane-rules");
  $("n-rules").textContent = fmtInt(META.violations);
  if (!META.violations) {
    $("tab-rules").hidden = true;
  } else {
    prl.appendChild(el("div", "pane-head", fmtInt(META.violations) + " import edge(s) break rules in default_rules.yaml" + (META.violations > DATA.violations.length ? " · first " + DATA.violations.length + " listed" : "")));
    DATA.violations.forEach(function (v) {
      const box = el("div", "vcard");
      box.appendChild(el("div", "viol-rule", v.rule));
      box.appendChild(el("div", "pnote", v.reason));
      box.appendChild(el("div", "viol-edge", v.source + ":" + v.line + "  →  " + v.target));
      box.addEventListener("click", function () { openFile(v.source, v.line, v.line, "violates " + v.rule + ": imports " + v.target); });
      prl.appendChild(box);
    });
  }

  // ---------------------------------------------------------------- drift (compare)
  const DRIFT = DATA.drift;
  function openDriftFile(path, start, end, sub) {
    const n = NODES[path];
    if (n && n.core && state.view !== "files") setView("files");
    openFile(path, start, end, sub);
  }
  function citeChip(path, ls, le, sub) {
    const c = el("button", "cite", baseName(path) + ":" + ls + (le && le !== ls ? "–" + le : ""));
    c.type = "button"; c.title = path + " · lines " + ls + "–" + le + " (verified against HEAD)";
    c.addEventListener("click", function (ev) { ev.stopPropagation(); openDriftFile(path, ls, le, sub); });
    return c;
  }
  function monthYear(iso) {
    const d = new Date(iso + "T00:00:00Z");
    return isNaN(d) ? iso : d.toLocaleDateString("en-US", { month: "short", year: "numeric", timeZone: "UTC" });
  }
  function renderDrift() {
    const pd = $("pane-drift");
    $("tab-drift").hidden = false;
    $("side-tabs").classList.add("compact");
    $("drift-period").textContent = monthYear(DRIFT.before_date).replace(/ (\d\d)(\d\d)$/, " '$2");
    $("tab-drift").title = "AI Drift (Pre/Post " + monthYear(DRIFT.before_date) + ")";
    const b = DRIFT.baseline, h = DRIFT.head;
    pd.appendChild(el("div", "pane-head", "Baseline " + b.short_sha + " (" + b.date.slice(0, 10) + ", last commit before " + DRIFT.before_date + ") → HEAD " + h.short_sha + " (" + h.date.slice(0, 10) + ")" + (DRIFT.head_dirty ? " · uncommitted changes included" : "")));

    // Verdict
    const v = DRIFT.verdict;
    if (v) {
      const box = el("div", "verdict v-" + v.verdict.split(" ")[0]);
      const head = el("div", "v-head");
      head.appendChild(el("span", "v-badge", v.verdict));
      head.appendChild(el("span", "tag", "confidence " + v.confidence));
      head.appendChild(el("span", "tag src", v.source === "llm" ? (family(DRIFT.cost && DRIFT.cost.analysis_total.tier2.model) || "LLM") : v.source === "cache" ? (family(DRIFT.cost && DRIFT.cost.analysis_total.tier2.model) || "LLM") + " · cached" : "deterministic"));
      const rb = el("span", "tag src", "rule-based: " + v.deterministic_verdict);
      rb.title = (v.deterministic_reasons || []).join(" · ");
      head.appendChild(rb);
      box.appendChild(head);
      box.appendChild(el("div", "v-title", v.headline));
      box.appendChild(el("p", "assess", v.summary));
      const ul = el("ul", "v-list");
      function items(list, cls, sym) {
        (list || []).forEach(function (it) {
          const li = el("li"); li.appendChild(el("span", "sym " + cls, sym));
          const body = el("span", "", it.claim);
          if (it.kpi) body.appendChild(el("span", "kpi-tag", it.kpi));
          if (it.verified && it.file_path) body.appendChild(citeChip(it.file_path, it.line_start, it.line_end, (sym === "+" ? "improvement: " : "regression: ") + it.claim));
          li.appendChild(body); ul.appendChild(li);
        });
      }
      items(v.improvements, "plus", "+"); items(v.regressions, "minus", "−");
      box.appendChild(ul);
      const fix = el("div", "fix"); fix.appendChild(el("b", "", "Next step")); fix.appendChild(document.createTextNode(v.recommendation)); box.appendChild(fix);
      const unc = el("ul", "unc");
      (v.uncertainty || []).forEach(function (u) { unc.appendChild(el("li", "", u)); });
      box.appendChild(unc);
      (v.notes || []).forEach(function (n) { box.appendChild(el("div", "note", "⚠ " + n)); });
      pd.appendChild(box);
    }

    // KPI delta cards: +1 = higher is better, -1 = lower is better, 0 = neutral growth.
    pd.appendChild(el("div", "dsec", "Deterministic KPI deltas"));
    const grid = el("div", "kgrid");
    [["health_score", "Health score", "", 1], ["violations", "Arch. violations", "", -1],
     ["files_in_cycles_pct", "Files in cycles", "%", -1], ["cross_module_coupling_pct", "Cross-module coupling", "%", -1],
     ["cycles", "Cycles (bounded)", "", -1], ["cyclic_components", "Cyclic components", "", -1],
     ["modules_in_cycles", "Modules in cycles", "", -1], ["files", "Files", "", 0], ["loc", "LOC", "", 0]].forEach(function (k) {
      const d = DRIFT.kpis[k[0]]; if (!d) return;
      const c = el("div", "kcard");
      c.appendChild(el("div", "kl", k[1]));
      const fmt = function (x) { return k[2] ? x.toFixed(2) + k[2] : (Math.abs(x) >= 10000 ? fmtCompact(x) : fmtInt(x)); };
      c.appendChild(el("div", "kv", k[0] === "health_score" ? d.after.toFixed(1) : fmt(d.after)));
      const row = el("div");
      row.appendChild(el("span", "kb", "from " + (k[0] === "health_score" ? d.before.toFixed(1) : fmt(d.before)) + "  "));
      const sign = d.delta > 0 ? "+" : "";
      const tone = k[3] === 0 || d.delta === 0 ? "neutral" : ((d.delta > 0) === (k[3] > 0) ? "good" : "bad");
      row.appendChild(el("span", "kd " + tone, sign + (k[2] ? d.delta.toFixed(2) + " pp" : k[0] === "health_score" ? d.delta.toFixed(1) : fmt(d.delta)) + (d.pct !== null && !k[2] && k[0] !== "health_score" ? " (" + sign + d.pct + "%)" : "")));
      c.appendChild(row);
      grid.appendChild(c);
    });
    pd.appendChild(grid);
    pd.appendChild(el("div", "pane-head", "files +" + fmtInt(DRIFT.files_added) + " / −" + fmtInt(DRIFT.files_removed) + " · " + fmtInt(DRIFT.files_renamed) + " moved · violations +" + fmtInt(DRIFT.new_violations_total) + " new / −" + fmtInt(DRIFT.resolved_violations) + " resolved"));

    // Emerging hotspots
    pd.appendChild(el("div", "dsec", "Emerging hotspots"));
    const t = el("table", "etable");
    const hr = el("tr"); ["File", "Risk", "Fan-in"].forEach(function (x, i) { const th = el("th", "", x); if (i) th.style.textAlign = "right"; hr.appendChild(th); });
    t.appendChild(hr);
    DRIFT.emerging_hotspots.forEach(function (e) {
      const tr = el("tr", "row");
      const td = el("td");
      const top = el("div"); top.appendChild(el("span", "st st-" + e.status, e.status)); top.appendChild(document.createTextNode(" "));
      top.appendChild(el("span", "fname", baseName(e.file_path)));
      td.appendChild(top);
      const why = (e.triage && e.triage.smell ? "Jev: " + e.triage.smell.replace(/_/g, " ") + " · " : "") + e.reasons.join(" · ");
      td.appendChild(el("div", "fwhy", why));
      td.title = e.file_path + ":" + e.line_start + "–" + e.line_end;
      tr.appendChild(td);
      tr.appendChild(el("td", "num", e.risk_before.toFixed(0) + "→" + e.risk_after.toFixed(0)));
      tr.appendChild(el("td", "num", fmtInt(e.fan_in_before) + "→" + fmtInt(e.fan_in_after)));
      tr.addEventListener("click", function () { openDriftFile(e.file_path, e.line_start, e.line_end, "emerging hotspot (" + e.status + ") · " + e.reasons.join(" · ")); });
      t.appendChild(tr);
    });
    pd.appendChild(t);

    // Module drift
    const groups = [["improved", "Improved", DRIFT.improved_modules], ["degraded", "Degraded", DRIFT.degraded_modules], ["restructured", "Restructured (split / merged, not like-for-like)", DRIFT.restructured_modules]];
    if (groups.some(function (g) { return g[2].length; })) pd.appendChild(el("div", "dsec", "Module drift"));
    groups.forEach(function (g) {
      g[2].forEach(function (m) {
        const r = el("div", "mrow m-" + g[0]);
        const hd = el("div"); hd.appendChild(el("span", "st " + (g[0] === "improved" ? "st-grew" : "st-new"), g[0])); hd.lastChild.className = "st"; hd.lastChild.style.color = g[0] === "improved" ? "#15803d" : g[0] === "degraded" ? "#b91c1c" : "#475569";
        hd.appendChild(document.createTextNode(" ")); hd.appendChild(el("span", "mn", m.name));
        r.appendChild(hd);
        r.appendChild(el("div", "mr", m.reasons.join(" · ") || "no change"));
        if (MODULES[m.name]) { r.style.cursor = "pointer"; r.addEventListener("click", function () { setView("module", m.name); }); }
        pd.appendChild(r);
      });
    });

    // Commit signals
    const s = DRIFT.signals;
    if (s) {
      pd.appendChild(el("div", "dsec", "Commit / PR signals (not proof)"));
      const st = el("table", "sig");
      const h0 = el("tr"); ["", "before", "after"].forEach(function (x) { h0.appendChild(el("th", "", x)); }); st.appendChild(h0);
      [["window", s.before.start + " … " + s.before.end + (s.before.truncated ? " *" : ""), s.after.start + " … " + s.after.end],
       ["commits / week", s.before.commits_per_week, s.after.commits_per_week],
       ["median lines / commit", s.before.median_lines_changed, s.after.median_lines_changed],
       ["authors", s.before.authors, s.after.authors],
       ["co-authored commits", s.before.co_authored_commits, s.after.co_authored_commits],
       ["AI-trailer commits", s.before.ai_hint_commits + " (" + (100 * s.before.ai_hint_share).toFixed(1) + "%)", s.after.ai_hint_commits + " (" + (100 * s.after.ai_hint_share).toFixed(1) + "%)"]].forEach(function (row) {
        const tr = el("tr"); row.forEach(function (x) { tr.appendChild(el("td", "", String(x))); }); st.appendChild(tr);
      });
      pd.appendChild(st);
      const unc = el("ul", "unc"); s.uncertainty.forEach(function (u) { unc.appendChild(el("li", "", u)); }); pd.appendChild(unc);
    }
    if (DRIFT.notes.length) {
      pd.appendChild(el("div", "dsec", "Notes"));
      DRIFT.notes.forEach(function (n) { pd.appendChild(el("div", "pnote", "• " + n)); });
    }
    if (DRIFT.cost) {
      const a = DRIFT.cost.analysis_total, r = DRIFT.cost.run_live;
      pd.appendChild(el("div", "pnote", "Drift AI cost: Tier-1 " + fmtInt(a.tier1.input_tokens) + " in · Tier-2 " + fmtInt(a.tier2.input_tokens) + " in / " + fmtInt(a.tier2.output_tokens) + " out · $" + (a.usd || 0).toFixed(6) + " (this run $" + (r.usd || 0).toFixed(6) + ")"));
    }
  }

  // ---------------------------------------------------------------- boot
  render();
  if (DRIFT) renderDrift();
  if (FINDINGS.length) openFinding(FINDINGS[0]);
  else if (HEALTHY.length) openFile(HEALTHY[0].file_path);
  if (DRIFT) {
    showTab("drift");
    const e0 = DRIFT.emerging_hotspots[0];
    if (e0) openDriftFile(e0.file_path, e0.line_start, e0.line_end, "emerging hotspot (" + e0.status + ") · " + e0.reasons.join(" · "));
  }
})();
</script>
</body>
</html>
"""
