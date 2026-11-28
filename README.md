# CheckCode24

Codebase visualization and architectural judging tool (**CHECK24 x hackaTUM** challenge).

## Overview

CheckCode24 runs a strict **7-stage pipeline** to analyze large multi-language repositories (300k+ LOC, Java / TypeScript / JavaScript / Python), surface the architectural core, and produce evidence-grounded findings:

1. **Repository (Stage 1)** — Snapshot resolution, commit SHA, and git churn metrics (`src/analyzer/repo.py`).
2. **Parse (Stage 2)** — Fast deterministic multi-language static parsing (`src/analyzer/parser.py`).
3. **Model (Stage 3)** — Dependency graph construction (`src/analyzer/graph.py`).
4. **Visualize (Stage 4)** — Self-contained interactive HTML report of the architectural core (`src/visualizer/html_report.py`).
5. **Analyze (Stage 5)** — Coupling, cycles, rule checks, and deterministic Top-N hotspot ranking (`src/analyzer/graph.py`).
6. **LLM Judge (Stage 6)** — Evidence-grounded judgment over verified deterministic facts & bounded excerpts (`src/judge/llm_judge.py`).
7. **Explain (Stage 7)** — Verified, traceable findings with token usage tracking (`src/judge/llm_judge.py`).

## Setup

Requires Python **3.11+**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Configure `.env` with your `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`, and `LLM_MODEL`.

## Usage

```bash
codejudge --help
```

## License

MIT — see [LICENSE](LICENSE).
