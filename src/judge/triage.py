"""Stage 6a: Ultra-cheap Tier-1 hotspot triage via the TypeSafe Decisions API (Jev).

A candidate pool of the top deterministically ranked files is sent to
`TRIAGE_MODEL` (default `jev-1.14`) at `TYPESAFE_DECISIONS_URL`: ONE request per
candidate (requests run in parallel), each asking 4 atomic typed questions about
a compact JSON `state` of deterministic facts + a bounded code excerpt.

Jev's calibrated answers are blended with the deterministic `risk_score` by a
transparent formula, the pool is re-ranked with a `file_path` tie-breaker, and
only the Top-N winners go on to the Tier-2 judge. Results are cached in
`.judge_cache/triage_cache.json`; on `--no-llm` or an unreachable endpoint the
deterministic ranking is used unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from src.analyzer.graph import AnalysisResult, NodeMetrics
from src.analyzer.parser import read_source_lines

QUESTIONS_VERSION = "triage-v1"
EXCERPT_LINES = 150
MAX_LINE_CHARS = 240
MAX_WORKERS = 8
REQUEST_TIMEOUT_S = 60.0
DEFAULT_MODEL = "jev-1.14"
DEFAULT_CACHE_DIR = Path(".judge_cache")

SEVERITY_CRITERIA: list[str] = [
    "clean or trivial boilerplate",
    "minor maintainability smell",
    "clear architectural hotspot needing refactoring",
    "severe structural bottleneck or mixed-responsibility god module",
]
SMELL_CRITERIA: dict[str, str] = {
    "god_module": "mixes multiple unrelated responsibilities",
    "coupling_hub": "excessive fan-in/fan-out or cyclic dependency bottleneck",
    "fragile_logic": "complex error-prone control flow or brittle heuristics",
    "benign_boilerplate": "mostly config, data definitions, or thin wiring",
}
QUESTIONS: dict[str, dict[str, Any]] = {
    "is_real_arch_risk": {
        "type": "noul",
        "instructions": (
            "Does this file represent a genuine architectural or maintainability risk "
            "(e.g., god class, mixed responsibilities, fragile coupling) rather than benign "
            "boilerplate, config, DTO, or simple glue?"
        ),
    },
    "arch_severity": {
        "type": "score",
        "instructions": "How severe is this file's architectural or maintainability problem?",
        "criteria": SEVERITY_CRITERIA,
    },
    "primary_smell": {
        "type": "choice",
        "instructions": "Which single smell best describes this file's main problem?",
        "criteria": SMELL_CRITERIA,
    },
    "needs_deep_llm_judge": {
        "type": "noul",
        "instructions": "Should a senior architect spend deep review time inspecting this file first?",
    },
}

# Clean hubs Jev is confident are boilerplate lose up to 20 priority points, so they do
# not crowd out real smells: penalty = 20 * P(benign_boilerplate) when P >= 0.70.
BENIGN_PENALTY_THRESHOLD = 0.70
BENIGN_PENALTY_MAX = 20.0

# Neutral prior for candidates whose individual Jev call failed (keeps them comparable).
NEUTRAL_RISK_PROB = 0.5
NEUTRAL_SEVERITY = 1.5


@dataclass
class TriageSignal:
    """Jev's structured answer for one candidate, plus the blended priority."""

    file_path: str
    deterministic_risk: float
    deterministic_rank: int
    is_real_arch_risk: float | None = None
    arch_severity: float | None = None  # Jev's calibrated score (expected value), 0..3
    arch_severity_score: int | None = None  # Most likely severity level 0..3
    primary_smell: str | None = None
    smell_probabilities: dict[str, float] = field(default_factory=dict)
    needs_deep_llm_judge: float | None = None
    confidence: float | None = None  # min(score confidence, choice confidence)
    combined_priority: float = 0.0
    benign_penalty: float = 0.0
    source: str = "deterministic"  # "jev" | "cache" | "failed" | "deterministic"
    error: str | None = None
    raw_answers: dict[str, Any] | None = None

    def for_judge(self) -> dict[str, Any] | None:
        """Compact signal placed inside the Tier-2 judge's facts block."""
        if self.source not in ("jev", "cache"):
            return None
        return {
            "primary_smell": self.primary_smell,
            "arch_severity": self.arch_severity,
            "is_real_arch_risk": self.is_real_arch_risk,
            "confidence": self.confidence,
        }


@dataclass
class TriageUsage:
    """Exact Tier-1 accounting."""

    mode: str  # "jev" | "deterministic"
    model: str | None
    candidates: int = 0
    calls: int = 0
    cache_hits: int = 0
    failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0  # Sum of per-call latencies
    wall_ms: int = 0  # Wall-clock time of the parallel batch
    est_cost_usd: float | None = None  # input_tokens * TRIAGE_PRICE_INPUT_PER_M (output free)
    billed_cost_usd: float | None = None  # Sum of `usage.cost` reported by the proxy
    reason: str | None = None
    # analysis_*: everything needed to produce this report, including cached results
    # (their original cost is stored in the cache entry). The fields above are run-live.
    analysis_input_tokens: int = 0
    analysis_output_tokens: int = 0
    analysis_est_cost_usd: float | None = None
    analysis_billed_cost_usd: float | None = None
    untracked_cache_hits: int = 0  # Cache hits whose entry lacks stored usage


@dataclass(frozen=True)
class TriageConfig:
    api_key: str | None
    url: str | None
    model: str
    price_in_per_m: float | None

    @classmethod
    def from_env(cls) -> TriageConfig:
        try:
            from dotenv import find_dotenv, load_dotenv

            load_dotenv(find_dotenv(usecwd=True), override=False)
        except ImportError:
            pass
        key = os.environ.get("LLM_API_KEY", "").strip()
        price = os.environ.get("TRIAGE_PRICE_INPUT_PER_M", "").strip()
        try:
            price_f: float | None = float(price) if price else None
        except ValueError:
            price_f = None
        return cls(
            api_key=key if key and key != "your_team_key_here" else None,
            url=os.environ.get("TYPESAFE_DECISIONS_URL", "").strip() or None,
            model=os.environ.get("TRIAGE_MODEL", "").strip() or DEFAULT_MODEL,
            price_in_per_m=price_f,
        )


# ------------------------------------------------------------------ scoring


def combined_priority(deterministic_risk: float, risk_prob: float, severity: float) -> float:
    """0.55 * deterministic risk + 45 * (0.5 * P(real risk) + 0.5 * severity / 3), 0..100."""
    return round(0.55 * deterministic_risk + 45.0 * (0.5 * risk_prob + 0.5 * (severity / 3.0)), 2)


def benign_penalty(smell_probabilities: dict[str, float]) -> float:
    p = smell_probabilities.get("benign_boilerplate", 0.0)
    return round(BENIGN_PENALTY_MAX * p, 2) if p >= BENIGN_PENALTY_THRESHOLD else 0.0


def _r4(x: Any) -> float | None:
    return round(float(x), 4) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def parse_answers(answers: dict[str, Any]) -> dict[str, Any]:
    """Validate Jev's typed answers into plain fields; raises ValueError if malformed."""
    risk = _r4((answers.get("is_real_arch_risk") or {}).get("noul"))
    deep = _r4((answers.get("needs_deep_llm_judge") or {}).get("noul"))
    sev = answers.get("arch_severity") or {}
    smell = answers.get("primary_smell") or {}
    if risk is None or not 0.0 <= risk <= 1.0:
        raise ValueError("is_real_arch_risk.noul missing or out of [0, 1]")

    # Jev's `score` is the expected value of its score distribution (a float such as 1.33
    # when uncertain, an int only when certain), i.e. already the calibrated severity.
    severity = _r4(sev.get("score"))
    if severity is None or not 0.0 <= severity <= 3.0:
        raise ValueError(f"arch_severity.score {sev.get('score')!r} missing or out of [0, 3]")
    probs = sev.get("probabilities") or {}
    try:
        # Most likely level; ties resolve to the lower (less severe) level.
        score = min((-float(v), int(k)) for k, v in probs.items())[1] if probs else round(severity)
    except (TypeError, ValueError):
        score = round(severity)

    choice = smell.get("choice")
    if choice not in SMELL_CRITERIA:
        raise ValueError(f"primary_smell.choice {choice!r} not in allowed options")
    smell_probs = {k: _r4(v) or 0.0 for k, v in sorted((smell.get("probabilities") or {}).items())}

    confs = [c for c in (_r4(sev.get("confidence")), _r4(smell.get("confidence"))) if c is not None]
    return {
        "is_real_arch_risk": risk,
        "arch_severity": severity,
        "arch_severity_score": score,
        "primary_smell": choice,
        "smell_probabilities": smell_probs,
        "needs_deep_llm_judge": deep,
        "confidence": min(confs) if confs else None,
    }


# -------------------------------------------------------------------- state


def build_state(m: NodeMetrics, lines: list[str]) -> str:
    """Compact JSON state: deterministic facts + first EXCERPT_LINES numbered lines."""
    excerpt = "\n".join(
        f"{i}| {ln if len(ln) <= MAX_LINE_CHARS else ln[:MAX_LINE_CHARS] + ' …'}"
        for i, ln in enumerate(lines[:EXCERPT_LINES], start=1)
    )
    state = {
        "file_path": m.file_path,
        "module": m.module,
        "fan_in": m.fan_in,
        "fan_out": m.fan_out,
        "loc": m.loc,
        "churn": m.churn,
        "cycles": m.cycles,
        "flags": list(m.flags),
        "code_excerpt": f"lines 1..{min(len(lines), EXCERPT_LINES)} of {len(lines)}\n{excerpt}",
    }
    return json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def triage_cache_key(commit_sha: str, file_path: str, state: str, model: str) -> str:
    """sha256(commit_sha + file_path + facts_hash + model)."""
    facts_hash = hashlib.sha256((QUESTIONS_VERSION + "\n" + state).encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{commit_sha}\n{file_path}\n{facts_hash}\n{model}".encode()).hexdigest()


class _Cache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = {}
        self.dirty = False
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                self.data = loaded if isinstance(loaded, dict) else {}
            except (OSError, json.JSONDecodeError):
                self.data = {}

    def save(self) -> None:
        if not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)


# ---------------------------------------------------------------------- API


class _EndpointDown(Exception):
    """Connection/auth failure: the endpoint is unusable for this run."""


def _ask_jev(client: httpx.Client, cfg: TriageConfig, state: str) -> tuple[dict[str, Any], int]:
    """POST one decision request; returns (response JSON, latency ms)."""
    t0 = time.perf_counter()
    try:
        resp = client.post(
            cfg.url or "",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            json={"model": cfg.model, "state": state, "questions": QUESTIONS},
        )
    except httpx.TransportError as exc:
        raise _EndpointDown(f"{type(exc).__name__}: {exc}") from exc
    latency = int(round((time.perf_counter() - t0) * 1000))
    if resp.status_code in (401, 403, 404):
        raise _EndpointDown(f"HTTP {resp.status_code}: {resp.text[:200]}")
    if resp.status_code != 200:
        raise ValueError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.json(), latency


def triage(
    analysis: AnalysisResult,
    top_n: int,
    use_llm: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    config: TriageConfig | None = None,
    candidates: list[NodeMetrics] | None = None,
) -> tuple[list[NodeMetrics], dict[str, TriageSignal], TriageUsage]:
    """Stage 6a: return (Top-N winners in triage order, signals for the pool, usage).

    `candidates` overrides the default pool (top `max(4 * top_n, 20)` by risk), e.g. with
    the emerging hotspots of a drift comparison; their given order is the deterministic rank.
    """
    cfg = config or TriageConfig.from_env()
    if candidates is not None:
        pool = [m for m in candidates if not m.is_noise]
    else:
        eligible = [m for m in analysis.findings if not m.is_noise]
        pool = eligible[:min(len(eligible), max(top_n * 4, 20))]
    signals = {
        m.file_path: TriageSignal(m.file_path, m.risk_score, rank)
        for rank, m in enumerate(pool, start=1)
    }

    reason: str | None = None
    if not use_llm:
        reason = "--no-llm"
    elif not cfg.api_key:
        reason = "no LLM_API_KEY set"
    elif not cfg.url:
        reason = "no TYPESAFE_DECISIONS_URL set"
    if reason is not None:
        return pool[:top_n], signals, TriageUsage(mode="deterministic", model=None, reason=reason)

    usage = TriageUsage(mode="jev", model=cfg.model, candidates=len(pool))
    cache = _Cache(cache_dir / "triage_cache.json")

    todo: list[tuple[NodeMetrics, str, str]] = []  # (metrics, state, cache key)
    for m in pool:
        state = build_state(m, read_source_lines(analysis.root_path, m.file_path))
        key = triage_cache_key(analysis.commit_sha, m.file_path, state, cfg.model)
        entry = cache.data.get(key)
        if isinstance(entry, dict) and isinstance(entry.get("answers"), dict):
            try:
                _apply(signals[m.file_path], entry["answers"], "cache")
                usage.cache_hits += 1
                cu = entry.get("usage") or {}
                if not isinstance(cu.get("input_tokens"), int):
                    usage.untracked_cache_hits += 1  # Entry predates cached accounting.
                usage.analysis_input_tokens += int(cu.get("input_tokens") or 0)
                usage.analysis_output_tokens += int(cu.get("output_tokens") or 0)
                if isinstance(cu.get("cost"), (int, float)):
                    usage.analysis_billed_cost_usd = (usage.analysis_billed_cost_usd or 0.0) + float(cu["cost"])
                continue
            except ValueError:
                pass  # Corrupt entry: ask again.
        todo.append((m, state, key))

    endpoint_down: str | None = None
    last_error: str | None = None
    if todo:
        t0 = time.perf_counter()
        with httpx.Client(timeout=REQUEST_TIMEOUT_S) as client, \
                ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool_exec:
            futures = [(m, key, pool_exec.submit(_ask_jev, client, cfg, state)) for m, state, key in todo]
            # Collect in submission (deterministic) order regardless of completion order.
            for m, key, fut in futures:
                sig = signals[m.file_path]
                try:
                    body, latency = fut.result()
                except _EndpointDown as exc:
                    endpoint_down = endpoint_down or str(exc)
                    sig.source, sig.error = "failed", str(exc)[:200]
                    usage.failures += 1
                    continue
                except (ValueError, httpx.HTTPError) as exc:
                    sig.source, sig.error = "failed", str(exc)[:200]
                    last_error = sig.error
                    usage.failures += 1
                    continue
                usage.calls += 1
                usage.latency_ms += latency
                u = body.get("usage") or {}
                usage.input_tokens += int(u.get("input_tokens") or 0)
                usage.output_tokens += int(u.get("output_tokens") or 0)
                if isinstance(u.get("cost"), (int, float)):
                    usage.billed_cost_usd = (usage.billed_cost_usd or 0.0) + float(u["cost"])
                try:
                    _apply(sig, body.get("answers") or {}, "jev")
                except ValueError as exc:
                    sig.source, sig.error = "failed", f"malformed answers: {exc}"
                    sig.raw_answers = body.get("answers")
                    last_error = sig.error
                    usage.failures += 1
                    continue
                cache.data[key] = {"answers": body.get("answers"), "model": body.get("model"),
                                   "usage": u}
                cache.dirty = True
        usage.wall_ms = int(round((time.perf_counter() - t0) * 1000))
        cache.save()

    usage.analysis_input_tokens += usage.input_tokens
    usage.analysis_output_tokens += usage.output_tokens
    if usage.billed_cost_usd is not None:
        usage.analysis_billed_cost_usd = (usage.analysis_billed_cost_usd or 0.0) + usage.billed_cost_usd
    if cfg.price_in_per_m is not None:
        usage.est_cost_usd = round(usage.input_tokens / 1e6 * cfg.price_in_per_m, 9)
        usage.analysis_est_cost_usd = round(usage.analysis_input_tokens / 1e6 * cfg.price_in_per_m, 9)
    if usage.billed_cost_usd is not None:
        usage.billed_cost_usd = round(usage.billed_cost_usd, 9)
    if usage.analysis_billed_cost_usd is not None:
        usage.analysis_billed_cost_usd = round(usage.analysis_billed_cost_usd, 9)

    succeeded = [s for s in signals.values() if s.source in ("jev", "cache")]
    if not succeeded:
        usage.mode = "deterministic"
        usage.reason = (f"TypeSafe endpoint unavailable ({endpoint_down})" if endpoint_down
                        else f"all Jev calls failed ({last_error})")
        for s in signals.values():
            s.combined_priority = 0.0
        return pool[:top_n], signals, usage

    for s in signals.values():
        if s.source in ("jev", "cache"):
            s.benign_penalty = benign_penalty(s.smell_probabilities)
            base = combined_priority(
                s.deterministic_risk, s.is_real_arch_risk or 0.0, s.arch_severity or 0.0)
            s.combined_priority = round(max(0.0, base - s.benign_penalty), 2)
        else:  # Individual failure: neutral prior so the file stays comparable.
            s.combined_priority = combined_priority(
                s.deterministic_risk, NEUTRAL_RISK_PROB, NEUTRAL_SEVERITY)

    ranked = sorted(pool, key=lambda m: (-signals[m.file_path].combined_priority, m.file_path))
    return ranked[:top_n], signals, usage


def _apply(sig: TriageSignal, answers: dict[str, Any], source: str) -> None:
    parsed = parse_answers(answers)
    for k, v in parsed.items():
        setattr(sig, k, v)
    sig.source = source
    sig.raw_answers = answers


def signals_to_dicts(signals: dict[str, TriageSignal]) -> list[dict[str, Any]]:
    """Signals ordered by deterministic rank (stable for JSON export)."""
    return [asdict(s) for s in sorted(signals.values(), key=lambda s: s.deterministic_rank)]
