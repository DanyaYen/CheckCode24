# CheckCode24

Codebase visualization and architectural judging tool (**CHECK24 x hackaTUM** challenge).

CheckCode24 turns a large multi-language repository (Java, TypeScript/JavaScript, Python, C/C++)
into a short, prioritized list of architectural findings. Each finding links to a graph node,
concrete metrics and verified source lines. It also renders a self-contained interactive HTML
report. The `compare` command measures architectural drift between two snapshots. It answers
the CHECK24 bonus question *"Better or worse after AI?"* by comparing the code before and
after March 2025.

## Architecture: 7 deterministic + AI stages

| Stage | What | Module | Kind |
|---|---|---|---|
| 1 Repository | commit SHA, git churn (last 300 commits) | `src/analyzer/repo.py` | deterministic |
| 2 Parse | Java / TS / JS / Python import and C/C++ include resolution | `src/analyzer/parser.py` | deterministic |
| 3 Model | file dependency graph, module graph | `src/analyzer/graph.py` | deterministic |
| 4 Visualize | single-file HTML report (Cytoscape.js + highlight.js) | `src/visualizer/html_report.py` | deterministic |
| 5 Analyze | bounded cycle search, Risk Score, layer/boundary rules, 0–100 health grade | `src/analyzer/graph.py` | deterministic |
| 6a Triage | Tier 1: TypeSafe Decisions API, `jev-1.14`, one typed request per candidate | `src/judge/triage.py` | LLM |
| 6b Judge | Tier 2: `deepseek-v4-pro` on the triaged Top-N only | `src/judge/llm_judge.py` | LLM |
| 7 Explain | validated file:line citations + per-tier token / USD accounting | `src/judge/llm_judge.py` | LLM |
| Drift | baseline worktree, before/after deltas, one grounded synthesis call | `src/analyzer/compare.py`, `src/judge/drift_judge.py` | det. + LLM |

**Stages 1–5 are fully deterministic.** Insertion is sorted, every ranking has a
tie-breaker, the cycle search is bounded by count rather than time, and the HTML output is
byte-identical for identical inputs. The LLM tiers only see ranked facts and bounded code
excerpts, never whole files or directories:

- **Tier 1 (Jev):** the top 20 deterministic hotspots (`max(4 × top, 20)`) each get 4 typed
  questions: is this a real risk, severity 0–3, primary smell, and does it need a deep review.
  Jev's answers are blended with the Risk Score to re-rank the pool.
- **Tier 2 (DeepSeek):** only the Top-N winners are judged, with `temperature=0` and strict
  JSON output. The judge must cite one focused 5–45 line span. Spans wider than 60 lines,
  ranges outside the file, and file references in prose that don't exist at the analyzed
  commit are rejected or stripped before anything is rendered.
- **Caching:** results are stored in `.judge_cache/`, keyed by
  `sha256(commit_sha + file_path + facts)`. Re-runs on the same commit cost $0 and produce
  identical findings. The report shows both the original analysis cost and the cost of the
  current run.

If an LLM is unavailable, or with `--no-llm`, the pipeline falls back to deterministic
ranking and fact-only summaries, so a report is always produced.

## Setup

Requires Python **3.11+** and `git`.

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
cp .env.example .env      # then set LLM_API_KEY to your team key
```

No activation is needed afterwards. The repo-root launcher `./codejudge` calls
`.venv/bin/python` directly and works from any directory. To get a global `codejudge`
command:

```bash
mkdir -p ~/.local/bin
ln -sf "$(pwd)/.venv/bin/codejudge" ~/.local/bin/codejudge   # or: ln -sf "$(pwd)/codejudge" ~/.local/bin/
```

Reports go to `reports/` and the LLM cache to `.judge_cache/` inside this project, whatever
directory you run from. `.env` is read from the project root as well.

`.env` (git-ignored) configures the CHECK24 proxy. Endpoints and model names are never
hardcoded:

| Variable | Purpose |
|---|---|
| `LLM_API_KEY` | team key (alias `OPENAI_API_KEY`) |
| `TYPESAFE_DECISIONS_URL`, `TRIAGE_MODEL` | Tier 1 (`jev-1.14`) |
| `OPENAI_BASE_URL`, `JUDGE_MODEL` | Tier 2 (`deepseek-v4-pro`, alias `LLM_MODEL`) |
| `TRIAGE_PRICE_INPUT_PER_M`, `JUDGE_PRICE_INPUT_PER_M`, `JUDGE_PRICE_OUTPUT_PER_M` | USD cost estimates |
| `ANTHROPIC_BASE_URL`, `TRIAGE_FALLBACK_MODEL` | reserved for the Tier-1 Haiku fallback (not wired yet, see AGENTS.md) |

## Usage

There are three ways to run it:

```bash
./codejudge                                        # 1. interactive menu
./codejudge ../repos/Artemis                       # 2. shorthand: full AI audit, opens the report
./codejudge https://github.com/ls1intum/Artemis    #    GitHub URL: clone into ../repos, then audit
./codejudge . --no-llm --no-open                   #    deterministic, no browser
./codejudge analyze ../repos/Artemis --top 5       # 3. explicit subcommands for scripting
./codejudge compare ../repos/Artemis --before 2025-03-01
```

- **Interactive menu** (`codejudge` with no arguments):
  - lists the git repositories found in `../repos`, `./repos` and the current directory;
  - pick one by number, or paste a GitHub URL or local path;
  - choose a mode: `1` Full AI Audit (Jev + DeepSeek), `2` AI Drift Compare (Pre/Post Mar
    2025), or `3` Fast Deterministic Only;
  - the report opens in your browser when it's done. If a clone is too shallow for mode 2,
    the menu offers to run the needed `git fetch`.
- **Shorthand** (`codejudge <path|url>`): the same as
  `codejudge analyze <target> --top 5 --open`.
- **GitHub URLs** (`https://`, `http://`, `git@`) are cloned once into `../repos/<name>` with
  `--shallow-since=2025-02-01`. If that history contains no commit before 2025-03-01 (quiet
  repos), the clone is retried with more history, so `compare` always has a baseline.
- **Reports** default to `reports/<repo>.html` and `reports/<repo>_drift.html`.
- **Browser:** `--open/--no-open` controls it. It defaults to on for the menu and the
  shorthand, and off for the explicit `analyze` / `compare` subcommands.
- **Terminal output:** each stage shows a spinner and ends with a `✓` line. A header panel
  shows the A–F health grade and key metrics, and the run ends with a summary box: top
  findings, AI cost, and a clickable link to the report.

### `analyze`: rank the architectural hotspots of one snapshot

```bash
# Full run: deterministic analysis, then Jev triage, then DeepSeek judgment of the Top 5
codejudge analyze /path/to/repo --top 5

# Deterministic dry run (0 tokens), plus the full analysis as JSON
codejudge analyze /path/to/repo --no-llm --json reports/analysis.json
```

Options: `--out`, `--json`, `--rules <yaml>` (default `rules/default_rules.yaml`),
`--no-llm`, `--open/--no-open`, `--cache-dir`.

### `compare`: architectural drift before vs. after a date

```bash
codejudge compare /path/to/repo --before 2025-03-01 --top 5      # -> reports/<repo>_drift.html
```

1. **Baseline:** the last commit before `--before` (`git rev-list -n 1 --before=<date> HEAD`).
   It is checked out into a temporary detached `git worktree`, which is always removed. The
   same Stages 1–5 run on both the baseline and HEAD. On a clone too shallow to reach the
   date, the command prints the exact `git fetch --shallow-since=...` command to run.
2. **Deterministic drift:**
   - Deltas for health score, files/LOC, cycles, cyclic components, files in cycles,
     cross-module coupling, and rule violations (new vs. resolved).
   - **Emerging hotspots:** files that are new, moved, or grew. Moves are matched by git
     rename detection plus files whose name is unique on both sides.
   - **Module drift:** improved, degraded, or restructured modules, measured relative to the
     repo-wide trend.
   - Commit signals: commits per week, median lines per commit, and co-author/AI trailers.
     These are reported with explicit uncertainty, never as proof.
3. **AI verdict:**
   - Jev triages the emerging hotspots.
   - One DeepSeek call produces `Improved` / `Mixed / Trade-off` / `Degraded`, with a
     confidence level, uncertainty notes, and file:line citations checked against HEAD.
   - The verdict is cached by `(baseline_sha, head_sha, facts)`.
   - A rule-based verdict is always shown next to it for comparison.
4. **Report:** the normal report plus an **AI Drift** tab with KPI delta cards, the verdict,
   an emerging-hotspot table (click a row to jump to the File Core graph and the source
   lines), the module drift list, and the commit signals.

### The report

The report is one HTML file of about 1.7 MB for Artemis. The analysis data is embedded as
gzip + base64, and only Cytoscape.js and highlight.js load from a CDN. It contains:
- a **Module Map** and a **File Core** view: top hotspots, their neighbors, and cycle
  participants, never the full 9k-node graph;
- finding cards, plus Cycles and Rules tabs;
- a syntax-highlighted code viewer that jumps to the cited lines.

Labels are shown by default on findings and high-risk nodes, and on hover or focus for all
other nodes.

## Rules

[`rules/default_rules.yaml`](rules/default_rules.yaml) holds thresholds, limits, and
architecture rules. The default layers work across Java/Spring, TS, and Python layouts:
`web | rest | controller | resource` → `service` → `repository` → `domain | entity`.
Importing from a higher layer is a violation, and so is web code accessing repositories
directly (`web-bypasses-service`). Each violation links to its exact import line. Module
boundary rules (`forbidden_module_dependencies`) match module names or path globs.

## Benchmark: `ls1intum/Artemis`

Commit `dc9713ef` (2026-11-28): 8,926 files · **1.1M LOC** · 44,263 import edges · 79 modules.

| Run | Result | Tokens | Cost (USD) |
|---|---|---|---|
| deterministic Stages 1–5 | 8.6 s · health **49.7 (D)** · 548+ cycles · 667 violations | 0 | 0 |
| `analyze --top 5`, Tier 1 (`jev-1.14`, 20 calls) | re-ranked the 20 candidates | 66,462 in · 2,400 out (free) | 0.0033 (proxy-billed 0.0028) |
| `analyze --top 5`, Tier 2 (`deepseek-v4-pro`, 5 calls) | 5 judged findings, 4/5 cited spans verified | ≈ 19.4k in · 1.0k out | 0.0375 |
| **`analyze` total** | | **89,304** | **0.0408** |
| `compare --before 2025-03-01`: drift Tier 1 (15 emerging hotspots) + 1 Tier-2 synthesis call | verdict **Improved** (medium confidence) | 59,689 (6 Jev answers reused from cache) | 0.0178 |
| **`compare` total** (includes the HEAD `analyze` tiers) | about 14 s deterministic for both snapshots | | **0.0586** |
| any re-run on the same commits | identical findings and verdict, served from cache | 0 | **0.00** |

Drift from 2025-02-28 (`93eba08f`) to HEAD:
- Health went from 34.3 to 49.7.
- Files in cyclic components fell from 17.8% to 9.4%, and cross-module coupling from 59.3%
  to 54.5%.
- The codebase grew from 3.6k to 8.9k files.
- Violations rose from 491 to 667 (302 new, 126 resolved).
- The top emerging hotspots are `ProgrammingExercise.java` (fan-in +96, a new
  domain → service import at L55) and `account.service.ts` (fan-in +330).
- 3% of commits after the cut-off carry AI co-author trailers, against 0 before. This is a
  signal only.

## Contributing

See [AGENTS.md](AGENTS.md) (also `CLAUDE.md`) for the engineering rules all contributors
and coding agents must follow.

## License

MIT — see [LICENSE](LICENSE).
