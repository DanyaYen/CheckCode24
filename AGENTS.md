# AGENTS.md — Engineering Rules for CheckCode24

This repository implements a codebase visualization and architectural judging tool (CHECK24 x hackaTUM challenge). All contributors and coding agents MUST strictly follow these rules. `CLAUDE.md` is a symlink to this file.

## 1. 7-Stage Architecture

| Stage | Name | Module | Kind |
|---|---|---|---|
| 1 | Repository — git history, commit SHA, churn | `src/analyzer/repo.py` | deterministic |
| 2 | Parse — multi-language dependencies (Java, TS/JS, Python) | `src/analyzer/parser.py` | deterministic |
| 3 | Model — dependency graph | `src/analyzer/graph.py` | deterministic |
| 4 | Visualize — self-contained HTML report (Cytoscape.js) | `src/visualizer/html_report.py` | deterministic |
| 5 | Analyze — coupling, cycles, rules, Risk Score ranking | `src/analyzer/graph.py` | deterministic |
| 6a | Triage — Tier-1 cheap hotspot triage | `src/judge/triage.py` | LLM |
| 6b | Judge — Tier-2 evidence-grounded judgment | `src/judge/llm_judge.py` | LLM |
| 7 | Explain — verified, traceable explanations + cost accounting | `src/judge/llm_judge.py` | LLM |
| Bonus | Drift — baseline worktree + before/after deltas (Stages 1–5 on both snapshots) | `src/analyzer/compare.py` | deterministic |
| Bonus | Drift verdict — Tier-1 triage of emerging hotspots + ONE grounded Tier-2 synthesis | `src/judge/drift_judge.py` | LLM |

CLI entry point: `src/cli.py` (`codejudge analyze`, `codejudge compare`, shorthand `codejudge <path|url>`, and an interactive menu when run with no arguments); target resolution and GitHub auto-clone live in `src/targets.py`, Rich panels in `src/ui.py`, and `./codejudge` is the zero-activation launcher. Both commands MUST use the shared `run_pipeline()` for Stages 1–5 so that snapshots are analyzed identically. Explicit subcommands must stay script-friendly (no prompts, `--no-open` by default).

- **Stages 1–5 MUST be 100% deterministic static/git engineering.** No LLM calls, no randomness, no dependence on filesystem, dict or set iteration order.
- **Stages 6–7 sit strictly ON TOP of verified deterministic facts.** They receive only ranked metrics and bounded code excerpts.
- **NEVER dump whole repositories, whole directories, or unranked files into an LLM.**

## 2. Two-Tier AI Efficiency (CHECK24 Proxy)

- **Authentication:** always read `LLM_API_KEY` from `.env` (via `python-dotenv`). Never hardcode, log, or commit keys. `.env` is git-ignored; only `.env.example` is tracked.
- **Tier 1 — Triage:** use the TypeSafe Decisions endpoint (`TYPESAFE_DECISIONS_URL`, `TRIAGE_MODEL` = `jev-1.14`, $0.05 / 1M input tokens, output free) to triage deterministic hotspot candidates (pool = top `max(4 × top, 20)` by Risk Score, one typed request per candidate). On failure, fall back automatically to `TRIAGE_FALLBACK_MODEL` (`claude-haiku-5-5`) via `ANTHROPIC_BASE_URL`. **Status:** the Haiku fallback is not implemented yet; today a failed Tier 1 falls back to the deterministic ranking.
- **Tier 2 — Judge:** escalate only the triaged Top-N findings to `JUDGE_MODEL` (`deepseek-v4-pro`, $1.75 / $3.50 per 1M input / output tokens) via the OpenAI-compatible `OPENAI_BASE_URL`. Drift comparison makes exactly one Tier-2 synthesis call over deterministic deltas (no source code).
- **Degradation:** without a key, with `--no-llm`, or when an endpoint is down, every command still produces a full report from deterministic facts.
- **Accounting:** on every run, log exact prompt tokens, completion tokens, cache hits, and estimated USD cost, per tier and in total.
- All endpoints and model names come from environment variables. Never hardcode them in code.

## 3. Five Non-Negotiable Judging Criteria

1. **Actionability:** surface only the highest-impact, prioritized findings first. Never a wall of warnings.
2. **Traceability:** every finding links directly to a graph node, concrete metrics, and a verified `file_path` + `line_start..line_end` in actual source code.
3. **Understandability:** render the architectural core (top hotspots + neighbors + cycle participants), never an unreadable 5,000-node hairball.
4. **Robustness:** deterministic sort tie-breakers (primary score descending, then canonical node/path ascending), `temperature=0` on every LLM call, and a local JSON cache keyed by `sha256(commit_sha + file_path + facts)` so repeated runs yield identical top findings (`.judge_cache/cache.json`, `triage_cache.json`, and `drift_cache.json`, the last keyed by `baseline_sha + head_sha + facts`). Bump `PROMPT_VERSION` / `QUESTIONS_VERSION` whenever a prompt changes. The HTML report has no timestamps and is byte-identical for identical inputs.
5. **Efficiency:** minimal token usage. AI is used only where deterministic analysis cannot judge semantics.

## 4. Anti-Hallucination Guardrail

Before any report or CLI output is produced, programmatically validate every file path, symbol, and line range the LLM cites against the actual file on disk at the analyzed commit. Unverifiable references MUST be rejected or stripped, never rendered.

- Judge citations must be one focused span (the prompt asks for 5–45 lines). Spans wider than `MAX_CITATION_SPAN` (60), ranges past the excerpt, and non-integer lines are rejected; the deterministic range (cycle / violation import lines, or the primary declaration) is used instead.
- Drift-verdict citations must match an `evidence` entry and resolve to real HEAD lines. File references in prose that cannot be resolved are replaced with `[unverified reference removed]`.
- Commit-history / AI-trailer statistics are signals with explicit uncertainty, never proof of authorship or quality.

## 5. Target Repos & Bonus Readiness

- Must scale to **300k+ LOC** repositories without OOM or quadratic slowdowns. Primary benchmark: `ls1intum/Artemis` (Java backend + TypeScript frontend), plus 2 other repositories that are 2+ years old.
  - Reference numbers (Artemis `dc9713ef`, 1.1M LOC, 8,926 files): Stages 1–5 take about 8.6 s; a full `analyze --top 5` costs $0.041 (89k tokens); a full `compare --before 2025-03-01` costs $0.059 and takes about 14 s of deterministic work for both snapshots; the report is about 1.7 MB. Regressions against these numbers need a justification.
- Keep the pipeline **snapshot-friendly**: accept a local path, a git commit SHA, or a git worktree, so pre- vs. post-March 2025 snapshots can be compared for architectural drift. `codejudge compare` implements this. Temporary worktrees MUST be removed in a `finally` block, and shallow clones MUST produce an actionable `git fetch --shallow-since=...` message.
- Report size: embedded source is capped (1,200 lines around the cited span for findings, 450 for other files), and the payload is gzip + base64. Keep the Artemis report under about 3 MB.

## 6. Code Style

- Small, testable modules. Strict typing: `from __future__ import annotations` and full type annotations.
- No unnecessary frameworks or databases. Dependencies are limited to `networkx`, `openai`, `anthropic`, `httpx`, `pyyaml`, `click`, `rich`, `python-dotenv`, plus the Python 3.11+ stdlib.
