"""Stage 1: Git history, commit SHA, and churn extraction."""

from __future__ import annotations

import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RepoInfo:
    """Deterministic repository metadata from Git."""

    root_path: Path
    commit_sha: str
    churn_by_file: dict[str, int]


def get_commit_sha(repo_path: Path) -> str:
    """Extract current short commit_sha via `git rev-parse --short HEAD` (fallback 'no-git')."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        sha = result.stdout.strip()
        return sha if sha else "no-git"
    except (subprocess.SubprocessError, OSError):
        return "no-git"


def get_git_root(repo_path: Path) -> Path | None:
    """Resolve the git top-level directory if inside a git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        top = result.stdout.strip()
        return Path(top).resolve() if top else None
    except (subprocess.SubprocessError, OSError):
        return None


def compute_file_churn(repo_path: Path, max_commits: int = 300) -> dict[str, int]:
    """Compute file churn from recent git history (`git log -n 300 --name-only`).

    Returns a dictionary mapping relative POSIX paths (relative to `repo_path`)
    to the number of commits touching each file within the last `max_commits` commits.
    """
    resolved_target = repo_path.resolve()
    git_root = get_git_root(resolved_target)
    if git_root is None:
        return {}

    try:
        result = subprocess.run(
            [
                "git",
                "-c",
                "core.quotePath=false",
                "log",
                f"-n{max_commits}",
                "--name-only",
                "--pretty=format:",
                "--",
                str(resolved_target),
            ],
            cwd=str(git_root),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, OSError):
        return {}

    counts: Counter[str] = Counter()
    try:
        rel_prefix = resolved_target.relative_to(git_root)
    except ValueError:
        rel_prefix = Path(".")

    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        file_in_git = Path(line)
        if rel_prefix != Path("."):
            try:
                rel_path = file_in_git.relative_to(rel_prefix).as_posix()
            except ValueError:
                continue
        else:
            rel_path = file_in_git.as_posix()
        counts[rel_path] += 1

    # Return sorted dict for 100% deterministic iteration order
    return {k: counts[k] for k in sorted(counts)}


def analyze_repository(repo_path: str | Path, max_commits: int = 300) -> RepoInfo:
    """Run Stage 1 deterministic repository metadata & churn extraction."""
    target = Path(repo_path).resolve()
    commit_sha = get_commit_sha(target)
    churn_by_file = compute_file_churn(target, max_commits=max_commits)
    return RepoInfo(
        root_path=target,
        commit_sha=commit_sha,
        churn_by_file=churn_by_file,
    )
