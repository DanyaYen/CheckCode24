"""Bonus: deterministic architectural drift between a baseline snapshot and HEAD.

The baseline is the last commit before a cut-off date (`git rev-list -n 1 --before`).
It is checked out into a temporary, detached `git worktree` (always removed in a
`finally`), and the EXACT same Stage 1-5 pipeline runs on both snapshots. Everything
here is deterministic: sorted joins, explicit tie-breakers, rounded deltas.

Commit-history signals (frequency, size, co-author / AI trailers) are reported as
signals with explicit uncertainty, never as proof of how code was written.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.analyzer.graph import AnalysisResult, ModuleMetrics, NodeMetrics
from src.analyzer.parser import SUPPORTED_EXTENSIONS

GIT_TIMEOUT_S = 600
EMERGING_LIMIT = 15
MODULE_DRIFT_LIMIT = 8
# A module counts as improved / degraded when its drift score moves at least this much.
MODULE_DRIFT_MIN = 2.0
# Modules whose file count shrank/grew beyond this factor were split / merged: their
# metrics are not like-for-like, so they are listed as "restructured" instead.
RESTRUCTURE_FACTOR = 2.0
# Extra history (before the cut-off) suggested for `git fetch --shallow-since`, so the
# baseline's churn window and the "before" commit-signal window are populated.
SUGGESTED_HISTORY_DAYS = 180
# Commit trailers / messages hinting at AI assistance. Signals only: absence proves nothing.
AI_HINT_RE = re.compile(
    r"co-authored-by:[^\n]*(copilot|claude|anthropic|chatgpt|openai|gpt-|cursor|codeium|"
    r"windsurf|devin|codex|gemini|aider|tabnine|amazon q|coderabbit)"
    r"|generated (with|by) [^\n]*(copilot|claude|chatgpt|cursor|codex|gemini|aider|ai\b)",
    re.IGNORECASE,
)
CO_AUTHOR_RE = re.compile(r"^co-authored-by:", re.IGNORECASE | re.MULTILINE)


class CompareError(Exception):
    """User-facing error (bad repo, unreachable baseline, shallow clone).

    `fetch_args` is set when deepening a shallow clone would fix it.
    """

    def __init__(self, message: str, fetch_args: list[str] | None = None) -> None:
        super().__init__(message)
        self.fetch_args = fetch_args


# ----------------------------------------------------------------------- git


def _git(repo: Path, *args: str, timeout: int = GIT_TIMEOUT_S) -> str:
    try:
        res = subprocess.run(
            ["git", "-c", "core.quotePath=false", *args], cwd=str(repo),
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CompareError(f"git {args[0]} failed: {exc}") from exc
    if res.returncode != 0:
        raise CompareError(f"git {' '.join(args[:3])} failed: {res.stderr.strip()[:300]}")
    return res.stdout


def git_root(path: Path) -> Path:
    try:
        return Path(_git(path, "rev-parse", "--show-toplevel").strip()).resolve()
    except CompareError as exc:
        raise CompareError(f"{path} is not inside a git repository") from exc


def _parse_date(before: str) -> date:
    try:
        return date.fromisoformat(before)
    except ValueError as exc:
        raise CompareError(f"--before must be an ISO date (YYYY-MM-DD), got {before!r}") from exc


def _fetch_args(root: Path, before: str) -> list[str]:
    since = (_parse_date(before) - timedelta(days=SUGGESTED_HISTORY_DAYS)).isoformat()
    return ["git", "-C", str(root), "fetch", f"--shallow-since={since}", "origin"]


def _fetch_hint(root: Path, before: str) -> str:
    return " ".join(_fetch_args(root, before))


@dataclass(frozen=True)
class Snapshot:
    sha: str
    short_sha: str
    date: str  # Committer date, ISO 8601
    subject: str


def _snapshot(root: Path, rev: str) -> Snapshot:
    out = _git(root, "log", "-1", "--format=%H%x1f%h%x1f%cI%x1f%s", rev).strip()
    sha, short, when, subject = (out.split("\x1f") + ["", "", "", ""])[:4]
    return Snapshot(sha=sha, short_sha=short, date=when, subject=subject[:160])


def resolve_baseline(root: Path, before: str) -> Snapshot:
    """Last commit on HEAD's history before `before`; clear error if the clone is too shallow."""
    _parse_date(before)
    sha = _git(root, "rev-list", "-n", "1", f"--before={before}", "HEAD").strip()
    shallow = _git(root, "rev-parse", "--is-shallow-repository").strip() == "true"
    if not sha:
        oldest = _git(root, "log", "--format=%cI", "--reverse", "-n", "1", "HEAD").strip()
        if shallow:
            raise CompareError(
                f"This clone is shallow and its oldest commit ({oldest[:10]}) is after "
                f"{before}, so no baseline snapshot can be resolved.\n"
                f"Deepen the history, then re-run:\n  {_fetch_hint(root, before)}",
                fetch_args=_fetch_args(root, before),
            )
        raise CompareError(f"No commit before {before} on HEAD (repository starts {oldest[:10]}).")
    return _snapshot(root, sha)


@contextmanager
def baseline_worktree(root: Path, sha: str) -> Iterator[Path]:
    """Detached temporary worktree at `sha`; always removed (and pruned) afterwards."""
    tmp = Path(tempfile.mkdtemp(prefix="codejudge-baseline-"))
    wt = tmp / "wt"
    added = False
    try:
        _git(root, "worktree", "add", "--detach", "--quiet", str(wt), sha)
        added = True
        yield wt
    finally:
        if added:
            try:
                _git(root, "worktree", "remove", "--force", str(wt), timeout=120)
            except CompareError:
                pass
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            _git(root, "worktree", "prune", timeout=60)
        except CompareError:
            pass


def working_tree_dirty(root: Path) -> bool:
    return bool(_git(root, "status", "--porcelain", "--untracked-files=no").strip())


def rename_map(root: Path, base_sha: str, head_sha: str, prefix: str) -> dict[str, str]:
    """{new_path: old_path} for files git detects as renamed/moved (paths relative to prefix)."""
    pre_glob = (prefix.rstrip("/") + "/") if prefix else ""
    globs = [f"{pre_glob}*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS)]
    out = _git(root, "diff", "--name-status", "-M50%", "-l20000", "--diff-filter=R",
               base_sha, head_sha, "--", *globs)
    renames: dict[str, str] = {}
    pre = (prefix.rstrip("/") + "/") if prefix else ""
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0].startswith("R"):
            old, new = parts[1], parts[2]
            if old.startswith(pre) and new.startswith(pre):
                renames[new[len(pre):]] = old[len(pre):]
    return {k: renames[k] for k in sorted(renames)}


def match_moves(before_paths: set[str], after_paths: set[str], renames: dict[str, str]) -> dict[str, str]:
    """Extend git's rename map with unique-basename moves git missed (content changed > 50%).

    A HEAD-only file is matched to a baseline-only file only when its basename is unique
    on BOTH sides, e.g. `core/repository/UserRepository.java` ->
    `account/repository/UserRepository.java`. Deterministic: pure set logic.
    """
    known_old = set(renames.values())
    added = sorted(p for p in after_paths - before_paths if p not in renames)
    removed = sorted(p for p in before_paths - after_paths if p not in known_old)

    def by_name(paths: list[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for p in paths:
            out.setdefault(p.rsplit("/", 1)[-1], []).append(p)
        return out

    rm, ad = by_name(removed), by_name(added)
    moves = dict(renames)
    for name, news in ad.items():
        olds = rm.get(name, [])
        if len(news) == 1 and len(olds) == 1 and name not in ("index.ts", "index.js", "__init__.py"):
            moves[news[0]] = olds[0]
    return {k: moves[k] for k in sorted(moves)}


# ------------------------------------------------------------- commit signals


@dataclass
class WindowStats:
    label: str
    start: str
    end: str
    days: float
    commits: int
    commits_per_week: float
    authors: int
    avg_lines_changed: float  # (insertions + deletions) per non-merge commit
    median_lines_changed: float
    co_authored_commits: int
    ai_hint_commits: int
    ai_hint_share: float
    truncated: bool  # Window reaches past the available (shallow) history


@dataclass
class CommitSignals:
    before: WindowStats
    after: WindowStats
    frequency_ratio: float | None
    size_ratio: float | None  # Median lines changed per commit, after / before (robust to outliers)
    ai_hint_examples: list[dict[str, str]]  # Up to 5 (short_sha, date, matched trailer)
    uncertainty: list[str]


_RECORD = "\x1e"
_FIELD = "\x1f"


def _window(root: Path, rev_range: list[str], label: str, start: datetime, end: datetime,
            truncated: bool) -> tuple[WindowStats, list[dict[str, str]]]:
    out = _git(root, "log", "--no-merges", f"--format={_RECORD}%h{_FIELD}%cI{_FIELD}%ae{_FIELD}%B{_FIELD}",
               "--shortstat", *rev_range)
    sizes: list[int] = []
    authors: set[str] = set()
    co = ai = 0
    examples: list[dict[str, str]] = []
    for rec in out.split(_RECORD)[1:]:
        parts = rec.split(_FIELD)
        if len(parts) < 5:
            continue
        short, when, author, body, stat = parts[0], parts[1], parts[2], parts[3], parts[4]
        authors.add(author.lower())
        ins = re.search(r"(\d+) insertion", stat)
        dels = re.search(r"(\d+) deletion", stat)
        sizes.append((int(ins.group(1)) if ins else 0) + (int(dels.group(1)) if dels else 0))
        if CO_AUTHOR_RE.search(body):
            co += 1
        m = AI_HINT_RE.search(body)
        if m:
            ai += 1
            if len(examples) < 5:
                examples.append({"sha": short, "date": when[:10], "hint": m.group(0)[:120]})
    days = max((end - start).total_seconds() / 86400.0, 1.0)
    n = len(sizes)
    srt = sorted(sizes)
    median = float(srt[n // 2]) if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2.0 if n else 0.0
    return WindowStats(
        label=label, start=start.date().isoformat(), end=end.date().isoformat(),
        days=round(days, 1), commits=n, commits_per_week=round(n / days * 7.0, 2),
        authors=len(authors), avg_lines_changed=round(sum(sizes) / n, 1) if n else 0.0,
        median_lines_changed=median, co_authored_commits=co, ai_hint_commits=ai,
        ai_hint_share=round(ai / n, 4) if n else 0.0, truncated=truncated,
    ), examples


def commit_signals(root: Path, base: Snapshot, head: Snapshot, prefix: str) -> CommitSignals:
    """Compare commit activity after the baseline with an equally long window before it."""
    b_dt = datetime.fromisoformat(base.date)
    h_dt = datetime.fromisoformat(head.date)
    span = max(h_dt - b_dt, timedelta(days=1))
    oldest_raw = _git(root, "log", "--format=%cI", "--reverse", base.sha).split("\n", 1)[0].strip()
    oldest = datetime.fromisoformat(oldest_raw) if oldest_raw else b_dt
    start_before = b_dt - span
    truncated = start_before < oldest
    if truncated:
        start_before = oldest
    path_args = ["--", prefix] if prefix else []
    after, ex_after = _window(root, [f"{base.sha}..{head.sha}", *path_args], "after", b_dt, h_dt, False)
    before, _ = _window(root, [f"--since={start_before.astimezone(timezone.utc).isoformat()}",
                               base.sha, *path_args], "before", start_before, b_dt, truncated)

    unc = [
        "Commit metrics describe process, not quality; they cannot show who or what wrote the code.",
        "AI hints only match explicit trailers/messages (e.g. 'Co-authored-by: Copilot'); most "
        "AI-assisted commits carry no trailer, so a zero count proves nothing.",
        "Squash-merged PRs collapse many changes into one commit, inflating lines-per-commit.",
    ]
    if truncated:
        unc.append(
            f"The 'before' window covers only {before.days:.0f} of {span.days} days because the "
            "clone's history is shallow; rates are normalized per week but are less reliable.")
    freq = round(after.commits_per_week / before.commits_per_week, 2) if before.commits_per_week else None
    size = round(after.median_lines_changed / before.median_lines_changed, 2) if before.median_lines_changed else None
    return CommitSignals(before=before, after=after, frequency_ratio=freq, size_ratio=size,
                         ai_hint_examples=ex_after, uncertainty=unc)


# --------------------------------------------------------------- drift metrics


@dataclass
class Delta:
    before: float
    after: float
    delta: float
    pct: float | None


def _delta(before: float, after: float, nd: int = 2) -> Delta:
    pct = round((after - before) / before * 100.0, 1) if before else None
    return Delta(round(before, nd), round(after, nd), round(after - before, nd), pct)


@dataclass
class EmergingHotspot:
    file_path: str
    previous_path: str | None  # Set when git detected a rename/move
    status: str  # "new" | "grew" | "renamed"
    module: str
    risk_before: float
    risk_after: float
    risk_delta: float
    fan_in_before: int
    fan_in_after: int
    fan_out_after: int
    loc_before: int
    loc_after: int
    churn_after: int
    cycles_after: int
    new_violations: int
    line_start: int  # Primary symbol line at HEAD (traceable anchor)
    line_end: int
    emerging_score: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class ModuleDrift:
    name: str
    status: str  # "new" | "removed" | "improved" | "degraded" | "stable"
    files_before: int
    files_after: int
    loc_before: int
    loc_after: int
    avg_risk_before: float
    avg_risk_after: float
    violations_before: int
    violations_after: int
    in_cycle_before: bool
    in_cycle_after: bool
    fan_out_before: int
    fan_out_after: int
    drift_score: float  # Positive = worse
    reasons: list[str] = field(default_factory=list)


@dataclass
class DriftReport:
    repo_path: str
    before_date: str
    baseline: Snapshot
    head: Snapshot
    head_dirty: bool
    kpis: dict[str, Delta]
    health_components: dict[str, dict[str, float]]  # component -> {before, after, delta} penalties
    files_added: int
    files_removed: int
    files_renamed: int
    emerging_hotspots: list[EmergingHotspot]
    improved_modules: list[ModuleDrift]
    degraded_modules: list[ModuleDrift]
    restructured_modules: list[ModuleDrift]
    new_violations: list[dict[str, Any]]  # At HEAD, not present at baseline (up to 25)
    resolved_violations: int
    new_cycle_edges: list[dict[str, Any]]  # Cycle edges at HEAD not in the baseline (up to 25)
    signals: CommitSignals | None
    timings: dict[str, float]
    notes: list[str] = field(default_factory=list)
    new_violations_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cross_ratio(a: AnalysisResult) -> float:
    cross = sum(e.weight for e in a.module_edges)
    return cross / a.total_edges if a.total_edges else 0.0


def _kpis(b: AnalysisResult, a: AnalysisResult) -> dict[str, Delta]:
    hb = b.health.score if b.health else 0.0
    ha = a.health.score if a.health else 0.0
    return {
        "health_score": _delta(hb, ha, 1),
        "files": _delta(b.total_files, a.total_files, 0),
        "loc": _delta(sum(f.loc for f in b.findings), sum(f.loc for f in a.findings), 0),
        "edges": _delta(b.total_edges, a.total_edges, 0),
        "cycles": _delta(len(b.cycles), len(a.cycles), 0),
        "cyclic_components": _delta(b.cyclic_components, a.cyclic_components, 0),
        "files_in_cycles_pct": _delta(
            100.0 * sum(f.in_cyclic_component for f in b.findings) / max(len(b.findings), 1),
            100.0 * sum(f.in_cyclic_component for f in a.findings) / max(len(a.findings), 1), 2),
        "cross_module_coupling_pct": _delta(100.0 * _cross_ratio(b), 100.0 * _cross_ratio(a), 2),
        "violations": _delta(len(b.violations), len(a.violations), 0),
        "modules": _delta(len(b.modules), len(a.modules), 0),
        "modules_in_cycles": _delta(sum(m.in_cycle for m in b.modules),
                                    sum(m.in_cycle for m in a.modules), 0),
    }


def _health_components(b: AnalysisResult, a: AnalysisResult) -> dict[str, dict[str, float]]:
    cb = b.health.components if b.health else {}
    ca = a.health.components if a.health else {}
    out: dict[str, dict[str, float]] = {}
    for k in sorted(set(cb) | set(ca)):
        pb = cb.get(k, {}).get("penalty", 0.0)
        pa = ca.get(k, {}).get("penalty", 0.0)
        out[k] = {"before": round(pb, 2), "after": round(pa, 2), "delta": round(pa - pb, 2)}
    return out


def _evidence_span(lines: list[int], m: NodeMetrics) -> tuple[int, int]:
    """Focused (<= 45 line) span: the given import lines, else the primary declaration."""
    if lines:
        start = lines[0]
        return start, max(ln for ln in lines if ln < start + 45)
    start = max(1, min(m.primary_symbol_line, m.line_end))
    return start, min(m.line_end, start + 30)


def _emerging(
    b: AnalysisResult, a: AnalysisResult, renames: dict[str, str], new_viol_count: dict[str, int],
    new_viol_lines: dict[str, list[int]],
) -> list[EmergingHotspot]:
    before = {m.file_path: m for m in b.findings}
    cyc_lines: dict[str, set[int]] = {}
    for c in a.cycles:
        for e in c.edges:
            cyc_lines.setdefault(e.source, set()).add(e.line)
    out: list[EmergingHotspot] = []
    for m in a.findings:  # (-risk, path) order
        if m.is_noise:
            continue
        prev_path = m.file_path if m.file_path in before else renames.get(m.file_path)
        prev: NodeMetrics | None = before.get(prev_path) if prev_path else None
        status = "new" if prev is None else ("renamed" if prev_path != m.file_path else "grew")
        rb = prev.risk_score if prev else 0.0
        delta = round(m.risk_score - rb, 2)
        fi_d = m.fan_in - (prev.fan_in if prev else 0)
        nv = new_viol_count.get(m.file_path, 0)
        # Risk jump dominates; fan-in growth and new rule violations add bounded bonuses.
        score = round(delta + min(10.0, 2.0 * (fi_d ** 0.5 if fi_d > 0 else 0.0)) + min(5.0, 1.0 * nv), 2)
        if score <= 0:
            continue
        reasons: list[str] = []
        if prev is None:
            reasons.append("created after baseline")
        elif status == "renamed":
            reasons.append(f"moved from {prev_path}")
        if delta > 0 and prev is not None:
            reasons.append(f"risk {rb:.1f} → {m.risk_score:.1f}")
        if fi_d > 0 and prev is not None:
            reasons.append(f"fan-in +{fi_d}")
        if prev is not None and m.loc - prev.loc > 0:
            reasons.append(f"LOC +{m.loc - prev.loc}")
        if nv:
            reasons.append(f"{nv} new rule violation(s)")
        if m.cycles:
            reasons.append(f"in {m.cycles} cycle(s)")
        # Evidence: new rule-violating imports first, then cycle imports, then the declaration.
        start, end = _evidence_span(
            sorted(new_viol_lines.get(m.file_path) or cyc_lines.get(m.file_path, set())), m)
        out.append(EmergingHotspot(
            file_path=m.file_path, previous_path=prev_path if status == "renamed" else None,
            status=status, module=m.module, risk_before=rb, risk_after=m.risk_score,
            risk_delta=delta, fan_in_before=prev.fan_in if prev else 0, fan_in_after=m.fan_in,
            fan_out_after=m.fan_out, loc_before=prev.loc if prev else 0, loc_after=m.loc,
            churn_after=m.churn, cycles_after=m.cycles, new_violations=nv,
            line_start=start, line_end=end,
            emerging_score=score, reasons=reasons,
        ))
    # New files' whole risk counts as "delta", so they would crowd out existing files that got
    # worse. Rank the two groups separately, reserve slots for each, then order by impact.
    def impact(h: EmergingHotspot) -> tuple[float, str]:
        return (-(h.emerging_score * (0.5 + h.risk_after / 200.0)), h.file_path)

    new = sorted((h for h in out if h.status == "new"), key=impact)
    grown = sorted((h for h in out if h.status != "new"), key=impact)
    half = EMERGING_LIMIT // 2
    take_new = min(len(new), max(half, EMERGING_LIMIT - len(grown)))
    picked = new[:take_new] + grown[:EMERGING_LIMIT - take_new]
    picked.sort(key=lambda h: (-h.risk_after, h.file_path))
    return picked


def _module_drift(
    b: AnalysisResult, a: AnalysisResult,
) -> tuple[list[ModuleDrift], list[ModuleDrift], list[ModuleDrift]]:
    """(improved, degraded, restructured) modules present in both snapshots."""
    mb = {m.name: m for m in b.modules}
    ma = {m.name: m for m in a.modules}
    empty = ModuleMetrics(name="", files=0, loc=0, avg_risk=0.0, max_risk=0.0, internal_edges=0,
                          fan_in=0, fan_out=0, in_cycle=False, violations=0, top_files=[])
    improved: list[ModuleDrift] = []
    degraded: list[ModuleDrift] = []
    restructured: list[ModuleDrift] = []

    def mean_risk(r: AnalysisResult) -> float:
        vals = [m.risk_score for m in r.findings if not m.is_noise]
        return sum(vals) / len(vals) if vals else 0.0

    # Risk is normalized per snapshot: remove the repo-wide shift so a module only counts as
    # improved / degraded relative to the rest of the codebase.
    shift = mean_risk(a) - mean_risk(b)
    for name in sorted(set(mb) | set(ma)):
        x, y = mb.get(name, empty), ma.get(name, empty)
        if name not in mb or name not in ma:
            continue  # New / removed modules are not comparable; counted in KPIs.
        risk_d = (y.avg_risk - x.avg_risk) - shift
        viol_d = y.violations - x.violations
        cyc_d = int(y.in_cycle) - int(x.in_cycle)
        # Violation density per 10 files keeps big modules from dominating.
        dens_d = 10.0 * (y.violations / max(y.files, 1) - x.violations / max(x.files, 1))
        score = round(risk_d + 2.0 * dens_d + 5.0 * cyc_d, 2)
        reasons: list[str] = []
        if abs(risk_d) >= 0.5:
            reasons.append(f"avg risk {x.avg_risk:.1f} → {y.avg_risk:.1f} "
                           f"({risk_d:+.1f} vs repo trend)")
        if viol_d:
            reasons.append(f"violations {x.violations} → {y.violations}")
        if cyc_d:
            reasons.append("joined a module cycle" if cyc_d > 0 else "left all module cycles")
        if y.files != x.files:
            reasons.append(f"files {x.files} → {y.files}")
        ratio = y.files / max(x.files, 1)
        if ratio >= RESTRUCTURE_FACTOR or ratio <= 1.0 / RESTRUCTURE_FACTOR:
            status = "restructured"
        else:
            status = ("degraded" if score >= MODULE_DRIFT_MIN
                      else "improved" if score <= -MODULE_DRIFT_MIN else "stable")
        md = ModuleDrift(
            name=name, status=status, files_before=x.files, files_after=y.files,
            loc_before=x.loc, loc_after=y.loc, avg_risk_before=x.avg_risk, avg_risk_after=y.avg_risk,
            violations_before=x.violations, violations_after=y.violations,
            in_cycle_before=x.in_cycle, in_cycle_after=y.in_cycle,
            fan_out_before=x.fan_out, fan_out_after=y.fan_out, drift_score=score, reasons=reasons,
        )
        if status == "improved":
            improved.append(md)
        elif status == "degraded":
            degraded.append(md)
        elif status == "restructured":
            restructured.append(md)
    improved.sort(key=lambda m: (m.drift_score, m.name))
    degraded.sort(key=lambda m: (-m.drift_score, m.name))
    restructured.sort(key=lambda m: (-abs(m.files_after - m.files_before), m.name))
    return improved[:MODULE_DRIFT_LIMIT], degraded[:MODULE_DRIFT_LIMIT], restructured[:MODULE_DRIFT_LIMIT]


def compute_drift(
    before: AnalysisResult,
    after: AnalysisResult,
    renames: dict[str, str],
) -> dict[str, Any]:
    """Pure deterministic drift facts between two analyzed snapshots."""
    inv = {old: new for new, old in renames.items()}

    def canon(path: str) -> str:  # Map baseline paths onto their HEAD names.
        return inv.get(path, path)

    old_viol = {(canon(v.source), canon(v.target), v.rule) for v in before.violations}
    new_viol = [v for v in after.violations if (v.source, v.target, v.rule) not in old_viol]
    head_viol = {(v.source, v.target, v.rule) for v in after.violations}
    resolved = sum(1 for k in old_viol if k not in head_viol)
    per_file: dict[str, int] = {}
    viol_lines: dict[str, list[int]] = {}
    for v in new_viol:
        per_file[v.source] = per_file.get(v.source, 0) + 1
        viol_lines.setdefault(v.source, []).append(v.line)

    old_cyc = {(canon(e.source), canon(e.target)) for c in before.cycles for e in c.edges}
    new_cyc: dict[tuple[str, str], dict[str, Any]] = {}
    for c in after.cycles:
        for e in c.edges:
            if (e.source, e.target) not in old_cyc and (e.source, e.target) not in new_cyc:
                new_cyc[(e.source, e.target)] = {"source": e.source, "target": e.target,
                                                 "line": e.line, "raw_import": e.raw_import}

    b_files = {canon(m.file_path) for m in before.findings}
    a_files = {m.file_path for m in after.findings}
    improved, degraded, restructured = _module_drift(before, after)
    return {
        "kpis": _kpis(before, after),
        "health_components": _health_components(before, after),
        "files_added": len(a_files - b_files),
        "files_removed": len(b_files - a_files),
        "files_renamed": sum(1 for new in renames if new in a_files),
        "emerging_hotspots": _emerging(before, after, renames, per_file,
                                       {k: sorted(set(v)) for k, v in viol_lines.items()}),
        "improved_modules": improved,
        "degraded_modules": degraded,
        "restructured_modules": restructured,
        "new_violations": [
            {"source": v.source, "target": v.target, "line": v.line, "rule": v.rule,
             "raw_import": v.raw_import}
            for v in new_viol[:25]
        ],
        "new_violations_total": len(new_viol),
        "resolved_violations": resolved,
        "new_cycle_edges": [new_cyc[k] for k in sorted(new_cyc)][:25],
    }


def run_compare(
    repo_path: Path,
    before_date: str,
    analyze_fn: Callable[[Path], AnalysisResult],
    progress: Callable[[str], None] | None = None,
) -> tuple[DriftReport, AnalysisResult, AnalysisResult]:
    """Resolve the baseline, analyze both snapshots with `analyze_fn`, compute drift.

    `analyze_fn(path)` must run the same deterministic Stage 1-5 pipeline used by
    `codejudge analyze`. HEAD is analyzed in place (the working tree); the baseline in a
    temporary worktree that is removed before this function returns.
    """
    import time

    say = progress or (lambda _msg: None)
    target = repo_path.resolve()
    root = git_root(target)
    prefix = "" if target == root else target.relative_to(root).as_posix()
    head = _snapshot(root, "HEAD")
    base = resolve_baseline(root, before_date)
    if base.sha == head.sha:
        raise CompareError(f"HEAD ({head.short_sha}) is itself the last commit before {before_date}; "
                           "nothing to compare.")
    notes: list[str] = []
    dirty = working_tree_dirty(root)
    if dirty:
        notes.append("HEAD working tree has uncommitted changes; they are included in the 'after' snapshot.")
    shallow = _git(root, "rev-parse", "--is-shallow-repository").strip() == "true"

    # Git history queries (rename detection, commit log) are slow on big repos but only
    # read the object DB: run them in background threads while both snapshots are analyzed.
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=2)
    renames_f = pool.submit(rename_map, root, base.sha, head.sha, prefix)
    signals_f = pool.submit(commit_signals, root, base, head, prefix)

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    say(f"Analyzing HEAD {head.short_sha}…")
    after = analyze_fn(target)
    timings["head"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    say(f"Checking out baseline {base.short_sha} into a temporary worktree…")
    with baseline_worktree(root, base.sha) as wt:
        say(f"Analyzing baseline {base.short_sha}…")
        before = analyze_fn(wt / prefix if prefix else wt)
    timings["baseline"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    say("Computing drift (renames, commit signals)…")
    try:
        git_renames = renames_f.result()
    except CompareError as exc:
        git_renames = {}
        notes.append(f"rename detection unavailable: {exc}")
    renames = match_moves({m.file_path for m in before.findings},
                          {m.file_path for m in after.findings}, git_renames)
    facts = compute_drift(before, after, renames)
    try:
        signals: CommitSignals | None = signals_f.result()
    except CompareError as exc:
        signals = None
        notes.append(f"commit signals unavailable: {exc}")
    pool.shutdown(wait=True)
    timings["drift"] = round(time.perf_counter() - t0, 2)
    if shallow:
        notes.append("Shallow clone: baseline churn only counts commits inside the fetched history.")
    notes.append("Risk scores are normalized per snapshot (log-scaled against each repo's max), "
                 "so risk deltas show relative position, not absolute change.")

    report = DriftReport(
        repo_path=str(target), before_date=before_date, baseline=base, head=head, head_dirty=dirty,
        kpis=facts["kpis"], health_components=facts["health_components"],
        files_added=facts["files_added"], files_removed=facts["files_removed"],
        files_renamed=facts["files_renamed"], emerging_hotspots=facts["emerging_hotspots"],
        improved_modules=facts["improved_modules"], degraded_modules=facts["degraded_modules"],
        restructured_modules=facts["restructured_modules"],
        new_violations=facts["new_violations"], resolved_violations=facts["resolved_violations"],
        new_cycle_edges=facts["new_cycle_edges"], signals=signals, timings=timings, notes=notes,
        new_violations_total=facts["new_violations_total"],
    )
    report.notes.insert(0, f"{facts['new_violations_total']} rule violation(s) are new since the baseline "
                           f"and {facts['resolved_violations']} were resolved.")
    return report, before, after
