# AGENTS.md — Engineering Rules for CheckCode24

This repository implements a codebase visualization and architectural judging tool (CHECK24 x hackaTUM challenge). All contributors and coding agents MUST strictly follow these engineering rules.

## Core Principle: 7-Stage Pipeline

Follow the 7-stage pipeline strictly:

1. **Repository** (`src/analyzer/repo.py`) — Git history, commit SHA, churn.
2. **Parse** (`src/analyzer/parser.py`) — Fast multi-language parsing (Java, TS/JS, Python).
3. **Model** (`src/analyzer/graph.py`) — Dependency graph construction.
4. **Visualize** (`src/visualizer/html_report.py`) — Self-contained interactive HTML report.
5. **Analyze** (`src/analyzer/graph.py`) — Coupling, cycles, rule evaluation, deterministic ranking.
6. **LLM Judge** (`src/judge/llm_judge.py`) — Evidence-grounded judgment over top hotspots.
7. **Explain** (`src/judge/llm_judge.py`) — Actionable, verified explanations and token accounting.

- **Stages 1–5 MUST be 100% deterministic static/git engineering.** No LLM calls, no randomness, no non-deterministic iteration order.
- **Stages 6–7 MUST sit strictly ON TOP of verified deterministic facts.**
- **NEVER dump whole repositories or unranked files into an LLM.**

## Judging Criteria (Non-Negotiable)

1. **Actionability**: Rank and surface only the Top-N highest-risk findings first, never a wall of 500 warnings.
2. **Traceability**: Every finding MUST link directly to a graph node, concrete deterministic metrics, and a verified file path + exact line range in source code.
3. **Understandability**: Graph visualization must display the architectural core (aggregated/filtered hotspots + neighbors), not an unreadable hairball of 5,000 nodes.
4. **Robustness**: Use deterministic tie-breaking in all sorting (e.g., primary score descending, then canonical node/path ascending), `temperature=0` for LLM calls, and SHA-keyed local JSON caching (`commit_sha + file + facts_hash`) so repeated runs produce identical top findings.
5. **Efficiency**: Track and log prompt/completion tokens on every run. Minimize token spend by sending only deterministic facts and bounded code excerpts for top hotspots.

## Verification Guardrail

Every file path, symbol, and line range emitted by the LLM MUST be programmatically verified against the actual file on disk before rendering into any report or CLI output. Unverified or hallucinated references must be rejected or stripped.

## Target Codebases

- Must handle large real-world repositories (**300k+ LOC**) efficiently without OOM or quadratic slowdowns.
- Primary benchmark target: `ls1intum/Artemis` (Java backend + TypeScript frontend).

## Future-Readiness (Bonus Challenge)

- Keep the pipeline **snapshot-friendly**: accept a local path, git commit SHA, or git worktree cleanly so we can compare architectural drift across snapshots (e.g., before vs. after March 2025).

## Code Style

- Keep modules small, strictly typed (`from __future__ import annotations`, full type annotations), testable, and free of unnecessary frameworks or database dependencies.
- Keep dependencies minimal (`networkx`, `openai`, `pyyaml`, `click`, `rich`, plus Python 3.11+ stdlib).
