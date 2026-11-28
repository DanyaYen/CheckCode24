"""Stage 6b & 7: Evidence-grounded deep architectural judgment and explanation.

For each Top-N hotspot, only deterministic facts plus a bounded, numbered code
excerpt are sent to `JUDGE_MODEL` through the OpenAI-compatible CHECK24 proxy
(`temperature=0`, strict JSON). Every returned line range is verified against the
real file before use; results are cached in `.judge_cache/cache.json` keyed by
`sha256(commit_sha + file_path + facts)`. Without an API key/model, or with
`--no-llm`, deterministic summaries are produced instead so reports still render.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.analyzer.graph import AnalysisResult, NodeMetrics
from src.analyzer.parser import read_source_lines
from src.judge.triage import TriageSignal

PROMPT_VERSION = "judge-v4"
EXCERPT_LINES = 220
MAX_LINE_CHARS = 300  # Bound tokens on minified / generated lines.
MAX_COMPLETION_TOKENS = 700
# Cited spans wider than this are rejected as unfocused (the prompt asks for 5-45 lines).
MAX_CITATION_SPAN = 60
SEVERITIES: tuple[str, ...] = ("critical", "high", "medium", "low")
DEFAULT_CACHE_DIR = Path(".judge_cache")

SYSTEM_PROMPT = (
    "You are a senior software architect reviewing one file of a large codebase. "
    "Judge ONLY from the deterministic facts and the numbered code excerpt provided; "
    "do not invent files, symbols, or line numbers. "
    "The facts may include `jev_triage`, a cheap Tier-1 classifier's signal "
    "(primary_smell, arch_severity 0-3, is_real_arch_risk probability, confidence); "
    "treat it as a hint to verify, not as ground truth.\n"
    "Verification rules (mandatory):\n"
    "- Focus on architecture and maintainability (responsibilities, coupling, cohesion), "
    "grounded in the facts.\n"
    "- Before claiming any bug, missing check, unguarded value, or broken invariant, re-read "
    "the exact cited lines and confirm the code really lacks it; existing guards such as "
    "min()/max() clamps, early returns, try/except, or assertions mean the claim is false.\n"
    "- If you cannot point to lines that prove a logic claim, do not make it.\n"
    "- Your line range must contain the code your assessment describes.\n"
    "Citation rules (mandatory):\n"
    "- Cite ONE focused span of 5-45 lines that is the strongest evidence for your title: "
    "e.g. the constructor or field block listing the injected dependencies, the import "
    "lines that create a cycle or layer violation, or the single method that mixes "
    "responsibilities.\n"
    "- Never cite the whole excerpt, the whole file, or the license/package header; a span "
    f"wider than {MAX_CITATION_SPAN} lines is rejected automatically.\n"
    "- `line_end` is where the cited block (method, constructor, field list) actually ends; "
    "never use the last line of the excerpt as a default end point.\n"
    "- `primary_symbol_line` marks where the main class/function is declared; use it as an "
    "anchor, not as a default.\n"
    "Respond with exactly one JSON object and nothing else, with keys:\n"
    '  "severity": one of "critical", "high", "medium", "low";\n'
    '  "title": short headline, max 80 characters;\n'
    '  "assessment": at most 3 sentences explaining the architectural risk, citing the facts;\n'
    '  "recommendation": at most 3 sentences with a concrete refactoring step;\n'
    '  "line_start", "line_end": integers, the focused 5-45 line span (inclusive) within '
    'the excerpt that proves the assessment.'
)


@dataclass
class Judgment:
    """A verified judgment for one hotspot (LLM, cache, or deterministic)."""

    file_path: str
    severity: str
    title: str
    assessment: str
    recommendation: str
    line_start: int
    line_end: int
    source: str  # "llm" | "cache" | "deterministic"
    verified: bool  # True when the line range passed validation against the file
    notes: list[str] = field(default_factory=list)


@dataclass
class TokenUsage:
    """Exact token accounting for one run."""

    mode: str  # "llm" | "deterministic"
    model: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    errors: int = 0
    est_cost_usd: float | None = None
    reason: str | None = None  # Why deterministic mode was used, if it was.
    # analysis_*: tokens/cost needed to produce this report, including cached judgments
    # (their original usage is stored in each cache entry). Fields above are run-live.
    analysis_prompt_tokens: int = 0
    analysis_completion_tokens: int = 0
    analysis_est_cost_usd: float | None = None
    untracked_cache_hits: int = 0  # Cache hits from entries without stored accounting

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class JudgeConfig:
    """LLM settings resolved from the environment (AGENTS.md names first, then aliases)."""

    api_key: str | None
    base_url: str | None
    model: str | None
    price_in_per_m: float | None
    price_out_per_m: float | None

    @classmethod
    def from_env(cls) -> JudgeConfig:
        try:
            from dotenv import find_dotenv, load_dotenv

            load_dotenv(find_dotenv(usecwd=True), override=False)
        except ImportError:
            pass
        return cls(
            api_key=_env("LLM_API_KEY", "OPENAI_API_KEY"),
            base_url=_env("OPENAI_BASE_URL"),
            model=_env("JUDGE_MODEL", "LLM_MODEL"),
            price_in_per_m=_env_float("JUDGE_PRICE_INPUT_PER_M"),
            price_out_per_m=_env_float("JUDGE_PRICE_OUTPUT_PER_M"),
        )


def _env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value and value != "your_team_key_here":
            return value
    return None


def _env_float(name: str) -> float | None:
    raw = _env(name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


# --------------------------------------------------------------------------- facts


def _cycle_import_lines(analysis: AnalysisResult, file_path: str) -> list[int]:
    """Import lines in `file_path` that participate in a detected cycle (sorted)."""
    lines = {e.line for c in analysis.cycles for e in c.edges if e.source == file_path}
    return sorted(lines)


def build_facts(
    m: NodeMetrics,
    excerpt_sha: str,
    model: str | None,
    jev_triage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The only facts the LLM sees (also the cache key material)."""
    return {
        "jev_triage": jev_triage,
        "file_path": m.file_path,
        "language": m.language,
        "module": m.module,
        "primary_symbol": m.primary_symbol,
        "primary_symbol_line": m.primary_symbol_line,
        "fan_in": m.fan_in,
        "fan_out": m.fan_out,
        "churn_commits": m.churn,
        "loc": m.loc,
        "total_lines": m.line_end,
        "cycles": m.cycles,
        "in_cyclic_component": m.in_cyclic_component,
        "risk_score": m.risk_score,
        "flags": list(m.flags),
        "excerpt_sha256": excerpt_sha,
        "model": model,
        "prompt_version": PROMPT_VERSION,
    }


def cache_key(commit_sha: str, file_path: str, facts: dict[str, Any]) -> str:
    """sha256(commit_sha + file_path + canonical facts JSON)."""
    blob = commit_sha + "\n" + file_path + "\n" + json.dumps(facts, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def numbered_excerpt(lines: list[str], limit: int = EXCERPT_LINES) -> str:
    """First `limit` lines, numbered from 1, with long lines truncated."""
    width = len(str(min(len(lines), limit))) or 1
    out: list[str] = []
    for i, line in enumerate(lines[:limit], start=1):
        text = line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " …"
        out.append(f"{i:>{width}}| {text}")
    return "\n".join(out)


# ---------------------------------------------------------------- deterministic


def _det_severity(m: NodeMetrics) -> str:
    if m.risk_score >= 90 and m.cycles > 0:
        return "critical"
    if m.risk_score >= 80:
        return "high"
    if m.risk_score >= 60:
        return "medium"
    return "low"


def deterministic_judgment(m: NodeMetrics, analysis: AnalysisResult) -> Judgment:
    """Fact-only summary used when the LLM is disabled, unavailable, or fails."""
    cyc_lines = _cycle_import_lines(analysis, m.file_path) or sorted(
        {v.line for v in analysis.violations if v.source == m.file_path})
    if cyc_lines:
        line_start = cyc_lines[0]
        line_end = max(ln for ln in cyc_lines if ln < line_start + 45)  # focused span
    else:
        line_start = max(1, min(m.primary_symbol_line, m.line_end))
        line_end = min(m.line_end, line_start + 25)

    parts: list[str] = []
    if m.fan_in >= m.fan_out and m.fan_in > 0:
        parts.append(f"{m.fan_in} file{'s' if m.fan_in != 1 else ''} depend{'' if m.fan_in != 1 else 's'} on it")
    if m.fan_out > 0:
        parts.append(f"it depends on {m.fan_out} file{'s' if m.fan_out != 1 else ''}")
    if m.churn > 0:
        parts.append(f"changed in {m.churn} recent commit{'s' if m.churn != 1 else ''}")
    parts.append(f"{m.loc} LOC")
    if m.cycles > 0:
        parts.append(f"part of {m.cycles} circular dependency chain(s)")
    elif m.in_cyclic_component:
        parts.append("inside a circular dependency component")

    recs: list[str] = []
    if m.cycles > 0 or m.in_cyclic_component:
        recs.append("Break the cycle by extracting the shared contract into an interface "
                    "or moving the cross-cutting code into a lower-level module.")
    if m.fan_in > 0 and m.fan_in >= m.fan_out:
        recs.append("Stabilize this hub: keep its public API narrow and avoid adding new "
                    "responsibilities here.")
    if m.fan_out >= m.fan_in and m.fan_out > 0:
        recs.append("Reduce outgoing coupling via dependency injection or a facade.")
    if not recs:
        recs.append("Review whether this file's size and change rate justify splitting it.")

    symbol = m.primary_symbol or Path(m.file_path).name
    kind = "Cyclic hub" if m.cycles > 0 else ("Coupling hotspot" if m.fan_in + m.fan_out else "Large file")
    return Judgment(
        file_path=m.file_path,
        severity=_det_severity(m),
        title=f"{kind}: {symbol}",
        assessment=f"Risk {m.risk_score:.1f}/100: " + ", ".join(parts) + ".",
        recommendation=" ".join(recs[:2]),
        line_start=line_start,
        line_end=line_end,
        source="deterministic",
        verified=True,
    )


# ----------------------------------------------------------------- validation


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating code fences or stray prose around it."""
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJECT_RE.search(text)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def _clean_str(value: Any, max_len: int) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    if not value:
        return None
    return value if len(value) <= max_len else value[: max_len - 1] + "…"


def validate_judgment(
    raw: dict[str, Any],
    m: NodeMetrics,
    real_line_count: int,
    fallback: Judgment,
    source: str,
) -> Judgment:
    """Verify an LLM judgment against the real file; replace anything invalid.

    `line_start`/`line_end` must be ints (not bools) with
    1 <= line_start <= line_end <= min(real_line_count, EXCERPT_LINES):
    the model cannot legitimately cite lines it never saw. Spans wider than
    MAX_CITATION_SPAN lines are rejected as unfocused.
    """
    notes: list[str] = []

    severity = raw.get("severity")
    severity = severity.strip().lower() if isinstance(severity, str) else None
    if severity not in SEVERITIES:
        notes.append("invalid severity replaced with deterministic severity")
        severity = fallback.severity

    title = _clean_str(raw.get("title"), 120)
    assessment = _clean_str(raw.get("assessment"), 1200)
    recommendation = _clean_str(raw.get("recommendation"), 1200)
    if title is None:
        notes.append("missing title replaced")
        title = fallback.title
    if assessment is None:
        notes.append("missing assessment replaced")
        assessment = fallback.assessment
    if recommendation is None:
        notes.append("missing recommendation replaced")
        recommendation = fallback.recommendation

    visible = min(real_line_count, EXCERPT_LINES)
    ls, le = raw.get("line_start"), raw.get("line_end")
    lines_ok = (
        isinstance(ls, int) and not isinstance(ls, bool)
        and isinstance(le, int) and not isinstance(le, bool)
        and 1 <= ls <= le <= visible
    )
    if lines_ok and le - ls + 1 > MAX_CITATION_SPAN:
        notes.append(
            f"LLM line range {ls}..{le} rejected as unfocused ({le - ls + 1} lines > "
            f"{MAX_CITATION_SPAN}); using deterministic range"
        )
        line_start, line_end, verified = fallback.line_start, fallback.line_end, False
    elif lines_ok:
        line_start, line_end, verified = int(ls), int(le), True
    else:
        notes.append(
            f"LLM line range {ls!r}..{le!r} rejected (file has {real_line_count} lines, "
            f"excerpt 1..{visible}); using deterministic range"
        )
        line_start, line_end, verified = fallback.line_start, fallback.line_end, False

    return Judgment(
        file_path=m.file_path,
        severity=severity,
        title=title,
        assessment=assessment,
        recommendation=recommendation,
        line_start=line_start,
        line_end=line_end,
        source=source,
        verified=verified,
        notes=notes,
    )


# ---------------------------------------------------------------------- cache


class JudgeCache:
    """Local JSON cache at `<cache_dir>/cache.json` (sorted keys, atomic writes)."""

    def __init__(self, cache_dir: Path) -> None:
        self.path = cache_dir / "cache.json"
        self._data: dict[str, Any] = {}
        self._dirty = False
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except (OSError, json.JSONDecodeError):
                self._data = {}

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self._data.get(key)
        return entry if isinstance(entry, dict) else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        self._data[key] = value
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)
        self._dirty = False


# ------------------------------------------------------------------------ LLM


class _LLMUnavailable(Exception):
    """Raised on errors that make further calls pointless (auth, connection)."""


def _call_llm(
    client: Any, model: str, user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT, max_tokens: int = MAX_COMPLETION_TOKENS,
) -> tuple[str, int, int]:
    """One chat completion; returns (content, prompt_tokens, completion_tokens)."""
    import openai

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    try:
        try:
            resp = client.chat.completions.create(
                **kwargs, response_format={"type": "json_object"}
            )
        except openai.BadRequestError:
            # Some proxied models reject response_format; the prompt still demands JSON.
            resp = client.chat.completions.create(**kwargs)
    except (openai.AuthenticationError, openai.PermissionDeniedError,
            openai.APIConnectionError, openai.NotFoundError) as exc:
        raise _LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc

    content = (resp.choices[0].message.content or "") if resp.choices else ""
    usage = getattr(resp, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return content, prompt_tokens, completion_tokens


def _user_prompt(facts: dict[str, Any], excerpt: str, total_lines: int) -> str:
    shown = min(total_lines, EXCERPT_LINES)
    llm_facts = {k: v for k, v in facts.items()
                 if k not in ("excerpt_sha256", "model", "prompt_version")}
    return (
        "Deterministic facts:\n"
        + json.dumps(llm_facts, indent=2, sort_keys=True)
        + f"\n\nCode excerpt (lines 1..{shown} of {total_lines}):\n"
        + excerpt
    )


def judge_findings(
    analysis: AnalysisResult,
    selected: list[NodeMetrics],
    use_llm: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    config: JudgeConfig | None = None,
    triage_signals: dict[str, TriageSignal] | None = None,
) -> tuple[list[Judgment], TokenUsage]:
    """Stage 6b + 7: judge the selected Top-N findings (in the given order).

    Always returns one Judgment per selected finding. `triage_signals` (from Stage 6a)
    are passed to the model inside the facts block.
    """
    cfg = config or JudgeConfig.from_env()
    top = selected
    triage_signals = triage_signals or {}

    reason: str | None = None
    if not use_llm:
        reason = "--no-llm"
    elif not cfg.api_key:
        reason = "no LLM_API_KEY / OPENAI_API_KEY set"
    elif not cfg.model:
        reason = "no JUDGE_MODEL / LLM_MODEL set"

    if reason is not None:
        usage = TokenUsage(mode="deterministic", model=None, reason=reason)
        return [deterministic_judgment(m, analysis) for m in top], usage

    import openai

    client = openai.OpenAI(api_key=cfg.api_key, base_url=cfg.base_url, timeout=60.0, max_retries=2)
    cache = JudgeCache(cache_dir)
    usage = TokenUsage(mode="llm", model=cfg.model)
    judgments: list[Judgment] = []
    llm_down: str | None = None
    cached_cost = 0.0  # Original USD cost of judgments served from the cache

    for m in top:
        fallback = deterministic_judgment(m, analysis)
        lines = read_source_lines(analysis.root_path, m.file_path)
        if not lines:
            fallback.notes.append("source file unreadable; LLM skipped")
            judgments.append(fallback)
            continue

        excerpt = numbered_excerpt(lines)
        excerpt_sha = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
        sig = triage_signals.get(m.file_path)
        facts = build_facts(m, excerpt_sha, cfg.model, sig.for_judge() if sig else None)
        key = cache_key(analysis.commit_sha, m.file_path, facts)

        cached = cache.get(key)
        if cached is not None:
            usage.cache_hits += 1
            in_tok, out_tok, cost = _cached_usage(cached, cfg)
            if in_tok is None:
                usage.untracked_cache_hits += 1  # Pre-accounting entry: original cost unknown.
            else:
                usage.analysis_prompt_tokens += in_tok
                usage.analysis_completion_tokens += out_tok or 0
                if cost is not None:
                    cached_cost += cost
            judgments.append(validate_judgment(cached, m, len(lines), fallback, source="cache"))
            continue

        if llm_down is not None:
            fallback.notes.append(f"LLM unavailable: {llm_down}")
            judgments.append(fallback)
            continue

        try:
            content, p_tok, c_tok = _call_llm(client, cfg.model, _user_prompt(facts, excerpt, len(lines)))
        except _LLMUnavailable as exc:
            llm_down = str(exc)[:200]
            usage.errors += 1
            fallback.notes.append(f"LLM unavailable: {llm_down}")
            judgments.append(fallback)
            continue
        except openai.APIError as exc:
            usage.errors += 1
            fallback.notes.append(f"LLM error: {type(exc).__name__}")
            judgments.append(fallback)
            continue

        usage.llm_calls += 1
        usage.prompt_tokens += p_tok
        usage.completion_tokens += c_tok

        raw = _parse_json_object(content)
        if raw is None:
            usage.errors += 1
            fallback.notes.append("LLM returned non-JSON output; using deterministic summary")
            judgments.append(fallback)
            continue

        judgment = validate_judgment(raw, m, len(lines), fallback, source="llm")
        judgments.append(judgment)
        # Cache the model's raw fields; hits are re-validated exactly like fresh calls.
        cache.put(key, {
            "severity": raw.get("severity"),
            "title": raw.get("title"),
            "assessment": raw.get("assessment"),
            "recommendation": raw.get("recommendation"),
            "line_start": raw.get("line_start"),
            "line_end": raw.get("line_end"),
            # Original per-call accounting, so cached re-runs still report the true cost.
            "input_tokens": p_tok,
            "output_tokens": c_tok,
            "cost": _cost(cfg, p_tok, c_tok),
            "model": cfg.model,
        })

    cache.save()
    usage.analysis_prompt_tokens += usage.prompt_tokens
    usage.analysis_completion_tokens += usage.completion_tokens
    usage.est_cost_usd = _cost(cfg, usage.prompt_tokens, usage.completion_tokens)
    if usage.est_cost_usd is not None or cached_cost:
        usage.analysis_est_cost_usd = round((usage.est_cost_usd or 0.0) + cached_cost, 9)
    return judgments, usage


def _cached_usage(entry: dict[str, Any], cfg: JudgeConfig) -> tuple[int | None, int | None, float | None]:
    """(input_tokens, output_tokens, cost) stored in a cache entry; legacy key names accepted.

    Cost falls back to the configured prices when only token counts were stored.
    Returns (None, None, None) for entries written before accounting was cached.
    """
    in_tok = entry.get("input_tokens", entry.get("prompt_tokens"))
    out_tok = entry.get("output_tokens", entry.get("completion_tokens"))
    if not isinstance(in_tok, int) or isinstance(in_tok, bool):
        return None, None, None
    out = out_tok if isinstance(out_tok, int) and not isinstance(out_tok, bool) else 0
    cost = entry.get("cost", entry.get("cost_usd"))
    if not isinstance(cost, (int, float)) or isinstance(cost, bool):
        cost = _cost(cfg, in_tok, out)
    return in_tok, out, (float(cost) if cost is not None else None)


def _cost(cfg: JudgeConfig, prompt_tokens: int, completion_tokens: int) -> float | None:
    """USD estimate at the configured catalogue prices (None if prices are not set)."""
    if cfg.price_in_per_m is None or cfg.price_out_per_m is None:
        return None
    return round(
        prompt_tokens / 1e6 * cfg.price_in_per_m + completion_tokens / 1e6 * cfg.price_out_per_m, 9
    )


def judgments_to_dicts(judgments: list[Judgment]) -> list[dict[str, Any]]:
    return [asdict(j) for j in judgments]


ACTIONABLE_SEVERITIES: frozenset[str] = frozenset({"critical", "high", "medium"})


def is_healthy_hub(j: Judgment) -> bool:
    """The Tier-2 judge reviewed the file and rated it `low` (no refactoring needed).

    Deterministic fallbacks are never "healthy": nobody actually reviewed them.
    """
    return j.source in ("llm", "cache") and j.severity not in ACTIONABLE_SEVERITIES


def split_judgments(judgments: list[Judgment]) -> tuple[list[Judgment], list[Judgment]]:
    """(actionable_findings, healthy_hubs), both keeping the triage order."""
    actionable = [j for j in judgments if not is_healthy_hub(j)]
    healthy = [j for j in judgments if is_healthy_hub(j)]
    return actionable, healthy


def _usd_sum(*values: float | None) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present), 9) if present else None


def cost_summary(triage_usage: Any, usage: TokenUsage) -> dict[str, Any]:
    """Two views of AI spend: `analysis_total` (everything needed to produce this report,
    including the original cost of cached results) and `run_live` (spent in this invocation).
    """
    t, u = triage_usage, usage
    t_on, u_on = t.mode == "jev", u.mode == "llm"

    def tier1(live: bool) -> dict[str, Any]:
        inp = t.input_tokens if live else t.analysis_input_tokens
        out = t.output_tokens if live else t.analysis_output_tokens
        return {"model": t.model if t_on else None, "input_tokens": inp, "output_tokens": out,
                "usd": (t.est_cost_usd if live else t.analysis_est_cost_usd) if t_on else 0.0,
                "billed_usd": (t.billed_cost_usd if live else t.analysis_billed_cost_usd)}

    def tier2(live: bool) -> dict[str, Any]:
        inp = u.prompt_tokens if live else u.analysis_prompt_tokens
        out = u.completion_tokens if live else u.analysis_completion_tokens
        return {"model": u.model if u_on else None, "input_tokens": inp, "output_tokens": out,
                "usd": (u.est_cost_usd if live else u.analysis_est_cost_usd) if u_on else 0.0}

    def view(live: bool) -> dict[str, Any]:
        a, b = tier1(live), tier2(live)
        return {"tier1": a, "tier2": b,
                "tokens": a["input_tokens"] + a["output_tokens"] + b["input_tokens"] + b["output_tokens"],
                "usd": _usd_sum(a["usd"], b["usd"])}

    calls = (t.calls if t_on else 0) + (u.llm_calls if u_on else 0)
    hits = (t.cache_hits if t_on else 0) + (u.cache_hits if u_on else 0)
    if not t_on and not u_on:
        status = "off"
    elif calls == 0 and hits > 0:
        status = "cached"
    elif hits > 0:
        status = "partial"
    else:
        status = "live"
    return {
        "analysis_total": view(live=False),
        "run_live": view(live=True),
        "cache": {"status": status, "live_calls": calls, "cache_hits": hits,
                  "untracked_cache_hits": u.untracked_cache_hits + getattr(t, "untracked_cache_hits", 0),
                  "complete": (u.untracked_cache_hits + getattr(t, "untracked_cache_hits", 0)) == 0},
    }
