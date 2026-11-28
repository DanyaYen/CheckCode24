"""Bonus Stage 6-7: evidence-grounded AI drift verdict (before vs. after a cut-off date).

Tier 1: Jev triage on the top emerging hotspots only (cached per file + commit).
Tier 2: ONE `JUDGE_MODEL` synthesis call over the deterministic before/after deltas
(no source code, no unranked files), `temperature=0`, strict JSON. Every file:line the
model cites is validated against the HEAD file on disk; unverifiable references are
stripped. Results are cached by `sha256(baseline_sha + head_sha + facts)`. Without an
LLM, a transparent deterministic verdict is used instead.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.analyzer.compare import DriftReport
from src.analyzer.graph import AnalysisResult, NodeMetrics
from src.analyzer.parser import read_source_lines
from src.judge.llm_judge import (
    DEFAULT_CACHE_DIR,
    MAX_CITATION_SPAN,
    JudgeConfig,
    TokenUsage,
    _call_llm,
    _clean_str,
    _cost,
    _LLMUnavailable,
    _parse_json_object,
)
from src.judge.triage import TriageSignal, TriageUsage, triage

PROMPT_VERSION = "drift-v1"
VERDICTS: tuple[str, ...] = ("Improved", "Mixed / Trade-off", "Degraded")
CONFIDENCES: tuple[str, ...] = ("low", "medium", "high")
MAX_COMPLETION_TOKENS = 1100
MAX_ITEMS = 5
# Health-score movement (points) needed for a one-sided deterministic verdict.
VERDICT_HEALTH_DELTA = 3.0

SYSTEM_PROMPT = (
    "You are a principal software architect assessing ARCHITECTURAL DRIFT of one repository "
    "between a baseline snapshot and HEAD. Judge ONLY from the deterministic JSON facts "
    "provided; do not invent files, symbols, numbers, or line ranges.\n"
    "Rules (mandatory):\n"
    "- Be balanced: drift is not automatically bad. Growth alone is not degradation; compare "
    "size-normalized signals (percentages, ratios, health penalties) before absolute counts.\n"
    "- Name concrete improvements AND regressions, each backed by a KPI key from `kpis` / "
    "`health_penalties` or by an entry copied exactly from `evidence`.\n"
    "- Commit-history signals (frequency, size, co-author/AI trailers) are weak signals: never "
    "claim that code was or was not written by AI. You may only say whether the signals "
    "coincide with the structural changes, with explicit uncertainty.\n"
    "- risk_score values are normalized per snapshot; treat risk deltas as relative.\n"
    "- `deterministic_verdict` is a rule-based baseline; you may disagree if the facts justify it.\n"
    "Respond with exactly one JSON object and nothing else, with keys:\n"
    '  "verdict": one of "Improved", "Mixed / Trade-off", "Degraded";\n'
    '  "confidence": one of "low", "medium", "high";\n'
    '  "headline": max 90 characters;\n'
    '  "summary": at most 4 sentences citing KPI deltas;\n'
    '  "improvements": up to 5 objects {"claim": str, "kpi": KPI key or null, '
    '"file_path": str or null, "line_start": int or null, "line_end": int or null};\n'
    '  "regressions": same shape as improvements;\n'
    '  "uncertainty": 2-4 short strings on what the facts cannot show;\n'
    '  "recommendation": at most 3 sentences, the single most valuable next refactoring step.\n'
    "Every file_path/line_start/line_end you give must be copied from one `evidence` entry "
    f"(span at most {MAX_CITATION_SPAN} lines); otherwise set them to null."
)


@dataclass
class Citation:
    claim: str
    kpi: str | None = None
    file_path: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    verified: bool = False


@dataclass
class DriftVerdict:
    verdict: str
    confidence: str
    headline: str
    summary: str
    improvements: list[Citation]
    regressions: list[Citation]
    uncertainty: list[str]
    recommendation: str
    source: str  # "llm" | "cache" | "deterministic"
    deterministic_verdict: str
    deterministic_reasons: list[str]
    notes: list[str] = field(default_factory=list)


# -------------------------------------------------------------- deterministic


def _kpi(report: DriftReport, key: str) -> tuple[float, float, float]:
    d = report.kpis[key]
    return d.before, d.after, d.delta


def deterministic_verdict(report: DriftReport) -> tuple[str, list[str], list[str], list[str]]:
    """(verdict, reasons, improvements, regressions) from size-normalized KPIs only."""
    hb, ha, hd = _kpi(report, "health_score")
    better: list[str] = []
    worse: list[str] = []

    def judge(key: str, label: str, lower_is_better: bool = True, tol: float = 0.0) -> None:
        b, a, d = _kpi(report, key)
        if abs(d) <= tol:
            return
        text = f"{label} {b:g} → {a:g}"
        ((better if (d < 0) == lower_is_better else worse)).append(text)

    judge("files_in_cycles_pct", "files in cyclic components (%)", tol=0.5)
    judge("cross_module_coupling_pct", "cross-module coupling (%)", tol=0.5)
    for comp, v in sorted(report.health_components.items()):
        if abs(v["delta"]) >= 0.5:
            (better if v["delta"] < 0 else worse).append(
                f"{comp} penalty {v['before']:g} → {v['after']:g}")
    if report.new_violations_total or report.resolved_violations:
        net = report.new_violations_total - report.resolved_violations
        if net > 0:
            worse.append(f"{report.new_violations_total} new vs {report.resolved_violations} resolved rule violations")
        elif net < 0:
            better.append(f"{report.resolved_violations} resolved vs {report.new_violations_total} new rule violations")

    reasons = [f"health {hb:g} → {ha:g} ({hd:+g})"]
    if hd >= VERDICT_HEALTH_DELTA and len(worse) <= 1:
        verdict = "Improved"
    elif hd <= -VERDICT_HEALTH_DELTA and len(better) <= 1:
        verdict = "Degraded"
    else:
        verdict = "Mixed / Trade-off"
    reasons.append(f"{len(better)} improving vs {len(worse)} worsening size-normalized signals")
    return verdict, reasons, better, worse


# ------------------------------------------------------------------- facts


def _evidence(report: DriftReport) -> list[dict[str, Any]]:
    ev: list[dict[str, Any]] = []
    for h in report.emerging_hotspots:
        ev.append({"file_path": h.file_path, "line_start": h.line_start, "line_end": h.line_end,
                   "what": f"emerging hotspot ({h.status}): " + "; ".join(h.reasons)})
    for v in report.new_violations[:10]:
        ev.append({"file_path": v["source"], "line_start": v["line"], "line_end": v["line"],
                   "what": f"new violation {v['rule']}: imports {v['target']}"})
    for e in report.new_cycle_edges[:6]:
        ev.append({"file_path": e["source"], "line_start": e["line"], "line_end": e["line"],
                   "what": f"new cycle edge: imports {e['target']}"})
    return ev


def build_facts(report: DriftReport, signals: dict[str, TriageSignal], top: int,
                model: str | None) -> dict[str, Any]:
    """The only facts the synthesis model sees (also the cache key material)."""
    verdict, reasons, better, worse = deterministic_verdict(report)
    s = report.signals
    hotspots = []
    for h in report.emerging_hotspots[:max(top, 5)]:
        sig = signals.get(h.file_path)
        hotspots.append({
            "file_path": h.file_path, "status": h.status, "previous_path": h.previous_path,
            "module": h.module, "risk": [h.risk_before, h.risk_after],
            "fan_in": [h.fan_in_before, h.fan_in_after], "loc": [h.loc_before, h.loc_after],
            "cycles_after": h.cycles_after, "new_violations": h.new_violations,
            "evidence_lines": [h.line_start, h.line_end],
            "jev_triage": sig.for_judge() if sig else None,
        })

    def mod(m: Any) -> dict[str, Any]:
        return {"name": m.name, "drift_score": m.drift_score, "reasons": m.reasons}

    return {
        "prompt_version": PROMPT_VERSION,
        "model": model,
        "baseline": {"sha": report.baseline.sha, "date": report.baseline.date},
        "head": {"sha": report.head.sha, "date": report.head.date},
        "cutoff": report.before_date,
        "kpis": {k: {"before": d.before, "after": d.after, "delta": d.delta, "pct": d.pct}
                 for k, d in report.kpis.items()},
        "health_penalties": report.health_components,
        "files": {"added": report.files_added, "removed": report.files_removed,
                  "moved_or_renamed": report.files_renamed},
        "violations": {"new": report.new_violations_total, "resolved": report.resolved_violations},
        "emerging_hotspots": hotspots,
        "modules": {"improved": [mod(m) for m in report.improved_modules[:5]],
                    "degraded": [mod(m) for m in report.degraded_modules[:5]],
                    "restructured": [mod(m) for m in report.restructured_modules[:5]]},
        "commit_signals": None if s is None else {
            "before": {k: getattr(s.before, k) for k in (
                "start", "end", "commits_per_week", "median_lines_changed", "authors",
                "co_authored_commits", "ai_hint_commits", "ai_hint_share", "truncated")},
            "after": {k: getattr(s.after, k) for k in (
                "start", "end", "commits_per_week", "median_lines_changed", "authors",
                "co_authored_commits", "ai_hint_commits", "ai_hint_share")},
            "frequency_ratio": s.frequency_ratio, "median_size_ratio": s.size_ratio,
            "uncertainty": s.uncertainty,
        },
        "deterministic_verdict": {"verdict": verdict, "reasons": reasons,
                                  "improving": better, "worsening": worse},
        "evidence": _evidence(report),
        "notes": report.notes,
    }


def cache_key(report: DriftReport, facts: dict[str, Any]) -> str:
    blob = report.baseline.sha + "\n" + report.head.sha + "\n" + json.dumps(facts, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------- validation

_REF_RE = re.compile(r"[\w./@-]+\.(?:java|kt|tsx?|jsx?|mjs|py)(?::L?(\d+)(?:\s*[-–.]{1,2}\s*L?(\d+))?)?")


class _LineCounter:
    def __init__(self, root: str, known: set[str]) -> None:
        self.root, self.known, self._n = root, known, {}

    def lines(self, path: str) -> int:
        if path not in self.known:
            return 0
        if path not in self._n:
            self._n[path] = len(read_source_lines(self.root, path))
        return self._n[path]


def _verify_ref(path: str, ls: Any, le: Any, files: _LineCounter) -> bool:
    n = files.lines(path)
    ok_int = all(isinstance(x, int) and not isinstance(x, bool) for x in (ls, le))
    return bool(n) and ok_int and 1 <= ls <= le <= n and le - ls + 1 <= MAX_CITATION_SPAN


def _scrub_text(text: str, files: _LineCounter, known_names: set[str]) -> tuple[str, int]:
    """Remove file references in prose that do not resolve to a real HEAD file / line."""
    removed = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal removed
        ref = m.group(0)
        path = ref.split(":", 1)[0]
        cand = [p for p in files.known if p == path or p.endswith("/" + path)]
        if len(cand) != 1 and path.rsplit("/", 1)[-1] not in known_names:
            removed += 1
            return "[unverified reference removed]"
        if m.group(1) and len(cand) == 1:
            ls = int(m.group(1))
            le = int(m.group(2)) if m.group(2) else ls
            if not _verify_ref(cand[0], ls, le, files):
                removed += 1
                return path.rsplit("/", 1)[-1]  # Keep the (real) file name, drop bad lines.
        return ref

    return _REF_RE.sub(repl, text), removed


def validate_verdict(raw: dict[str, Any], analysis: AnalysisResult, facts: dict[str, Any],
                     fallback: DriftVerdict, source: str) -> DriftVerdict:
    """Validate an LLM verdict against HEAD files on disk; strip anything unverifiable."""
    notes: list[str] = []
    known = set(analysis.graph.nodes)
    files = _LineCounter(analysis.root_path, known)
    names = {p.rsplit("/", 1)[-1] for p in known}
    evidence = {e["file_path"] for e in facts["evidence"]}
    kpi_keys = set(facts["kpis"]) | set(facts["health_penalties"])

    verdict = raw.get("verdict")
    match = next((v for v in VERDICTS if isinstance(verdict, str)
                  and verdict.strip().lower().split(" ")[0] == v.lower().split(" ")[0]), None)
    if match is None:
        notes.append(f"invalid verdict {verdict!r} replaced with deterministic verdict")
        match = fallback.verdict
    conf = raw.get("confidence")
    conf = conf.strip().lower() if isinstance(conf, str) else None
    if conf not in CONFIDENCES:
        conf = "low"
        notes.append("invalid confidence replaced with 'low'")

    scrubbed = 0

    def text(key: str, max_len: int, default: str) -> str:
        nonlocal scrubbed
        value = _clean_str(raw.get(key), max_len)
        if value is None:
            notes.append(f"missing {key} replaced")
            return default
        value, n = _scrub_text(value, files, names)
        scrubbed += n
        return value

    def items(key: str) -> list[Citation]:
        nonlocal scrubbed
        out: list[Citation] = []
        rows = raw.get(key)
        for row in (rows if isinstance(rows, list) else [])[:MAX_ITEMS]:
            if not isinstance(row, dict):
                continue
            claim = _clean_str(row.get("claim"), 400)
            if claim is None:
                continue
            claim, n = _scrub_text(claim, files, names)
            scrubbed += n
            c = Citation(claim=claim)
            kpi = row.get("kpi")
            if isinstance(kpi, str) and kpi in kpi_keys:
                c.kpi = kpi
            path, ls, le = row.get("file_path"), row.get("line_start"), row.get("line_end")
            if isinstance(path, str) and path:
                if path in evidence and _verify_ref(path, ls, le, files):
                    c.file_path, c.line_start, c.line_end, c.verified = path, ls, le, True
                else:
                    notes.append(f"citation {path}:{ls!r}-{le!r} rejected (not a verified evidence span)")
            out.append(c)
        return out

    headline = text("headline", 120, fallback.headline)
    summary = text("summary", 1400, fallback.summary)
    recommendation = text("recommendation", 900, fallback.recommendation)
    improvements, regressions = items("improvements"), items("regressions")
    unc_raw = raw.get("uncertainty")
    uncertainty = [u for u in (_clean_str(x, 300) for x in (unc_raw if isinstance(unc_raw, list) else []))
                   if u][:4] or fallback.uncertainty
    if scrubbed:
        notes.append(f"{scrubbed} unverifiable file reference(s) stripped from the text")
    return DriftVerdict(
        verdict=match, confidence=conf, headline=headline, summary=summary,
        improvements=improvements, regressions=regressions, uncertainty=uncertainty,
        recommendation=recommendation, source=source,
        deterministic_verdict=fallback.deterministic_verdict,
        deterministic_reasons=fallback.deterministic_reasons, notes=notes,
    )


def _fallback(report: DriftReport) -> DriftVerdict:
    verdict, reasons, better, worse = deterministic_verdict(report)
    hb, ha, hd = _kpi(report, "health_score")
    top = report.emerging_hotspots[0] if report.emerging_hotspots else None
    regs = [Citation(claim=w) for w in worse[:MAX_ITEMS]]
    if top is not None:
        regs.insert(0, Citation(claim=f"Top emerging hotspot ({top.status}): " + "; ".join(top.reasons),
                                file_path=top.file_path, line_start=top.line_start,
                                line_end=top.line_end, verified=True))
    return DriftVerdict(
        verdict=verdict, confidence="low",
        headline=f"{verdict}: health {hb:g} → {ha:g} ({hd:+g})",
        summary=(f"Deterministic comparison of {report.baseline.short_sha} ({report.baseline.date[:10]}) "
                 f"with {report.head.short_sha} ({report.head.date[:10]}): " + "; ".join(reasons) + "."),
        improvements=[Citation(claim=b) for b in better[:MAX_ITEMS]],
        regressions=regs[:MAX_ITEMS],
        uncertainty=(report.signals.uncertainty[:2] if report.signals else [])
        + ["No AI synthesis was run; this verdict is a fixed rule over size-normalized KPIs."],
        recommendation=("Start with the top emerging hotspot: review its new dependencies and "
                        "the rule-violating imports cited above."),
        source="deterministic", deterministic_verdict=verdict, deterministic_reasons=reasons,
    )


# ------------------------------------------------------------------ driver


def _emerging_metrics(report: DriftReport, analysis: AnalysisResult) -> list[NodeMetrics]:
    by_path = {m.file_path: m for m in analysis.findings}
    return [by_path[h.file_path] for h in report.emerging_hotspots if h.file_path in by_path]


def judge_drift(
    report: DriftReport,
    head: AnalysisResult,
    top: int,
    use_llm: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    config: JudgeConfig | None = None,
) -> tuple[DriftVerdict, dict[str, TriageSignal], TriageUsage, TokenUsage]:
    """Tier-1 triage of emerging hotspots + one grounded Tier-2 synthesis call."""
    cfg = config or JudgeConfig.from_env()
    candidates = _emerging_metrics(report, head)
    _, signals, t_usage = triage(head, top, use_llm=use_llm, cache_dir=cache_dir,
                                 candidates=candidates)
    fallback = _fallback(report)
    facts = build_facts(report, signals, top, cfg.model)

    reason: str | None = None
    if not use_llm:
        reason = "--no-llm"
    elif not cfg.api_key:
        reason = "no LLM_API_KEY / OPENAI_API_KEY set"
    elif not cfg.model:
        reason = "no JUDGE_MODEL / LLM_MODEL set"
    if reason is not None:
        return fallback, signals, t_usage, TokenUsage(mode="deterministic", model=None, reason=reason)

    usage = TokenUsage(mode="llm", model=cfg.model)
    cache_path = cache_dir / "drift_cache.json"
    try:
        cache: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(cache, dict):
            cache = {}
    except (OSError, json.JSONDecodeError):
        cache = {}
    key = cache_key(report, facts)

    entry = cache.get(key)
    if isinstance(entry, dict) and isinstance(entry.get("raw"), dict):
        usage.cache_hits = 1
        in_tok, out_tok = int(entry.get("input_tokens") or 0), int(entry.get("output_tokens") or 0)
        usage.analysis_prompt_tokens, usage.analysis_completion_tokens = in_tok, out_tok
        usage.analysis_est_cost_usd = _cost(cfg, in_tok, out_tok)
        usage.est_cost_usd = 0.0 if usage.analysis_est_cost_usd is not None else None
        return (validate_verdict(entry["raw"], head, facts, fallback, "cache"),
                signals, t_usage, usage)

    import openai

    client = openai.OpenAI(api_key=cfg.api_key, base_url=cfg.base_url, timeout=90.0, max_retries=2)
    llm_facts = {k: v for k, v in facts.items() if k not in ("prompt_version", "model")}
    prompt = "Deterministic drift facts:\n" + json.dumps(llm_facts, indent=1, sort_keys=True)
    try:
        content, p_tok, c_tok = _call_llm(client, cfg.model, prompt, SYSTEM_PROMPT, MAX_COMPLETION_TOKENS)
    except (_LLMUnavailable, openai.APIError) as exc:
        usage.errors = 1
        fallback.notes.append(f"LLM unavailable: {str(exc)[:200]}")
        return fallback, signals, t_usage, usage

    usage.llm_calls = 1
    usage.prompt_tokens, usage.completion_tokens = p_tok, c_tok
    usage.analysis_prompt_tokens, usage.analysis_completion_tokens = p_tok, c_tok
    usage.est_cost_usd = usage.analysis_est_cost_usd = _cost(cfg, p_tok, c_tok)
    raw = _parse_json_object(content)
    if raw is None:
        usage.errors = 1
        fallback.notes.append("LLM returned non-JSON output; using deterministic verdict")
        return fallback, signals, t_usage, usage

    cache[key] = {"raw": raw, "input_tokens": p_tok, "output_tokens": c_tok,
                  "cost": usage.est_cost_usd, "model": cfg.model,
                  "baseline_sha": report.baseline.sha, "head_sha": report.head.sha}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(cache_path)
    return validate_verdict(raw, head, facts, fallback, "llm"), signals, t_usage, usage


def verdict_to_dict(v: DriftVerdict) -> dict[str, Any]:
    return asdict(v)
