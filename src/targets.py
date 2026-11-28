"""Resolve CLI targets: local paths, GitHub URLs (auto-clone), and repo auto-discovery."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# History reaching back before the March 2025 cut-off, so `compare` works on fresh clones.
CLONE_SHALLOW_SINCE = "2025-02-01"
DRIFT_CUTOFF = "2025-03-01"  # Default `compare --before`; fresh clones must reach past it.
_URL_RE = re.compile(r"^(https?://|git@)", re.IGNORECASE)
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class TargetError(Exception):
    """User-facing problem with a target (missing path, bad URL, clone failure)."""


def is_remote(target: str) -> bool:
    return bool(_URL_RE.match(target.strip()))


def repo_name_from_url(url: str) -> str:
    """`https://github.com/ls1intum/Artemis(.git)` / `git@github.com:o/r.git` -> `Artemis`."""
    tail = re.split(r"[/:]", url.strip().rstrip("/"))[-1]
    name = tail[:-4] if tail.lower().endswith(".git") else tail
    if not name or name in (".", "..") or not _NAME_RE.match(name):
        raise TargetError(f"Cannot derive a repository name from {url!r}")
    return name


def repos_dir() -> Path:
    """Where URL targets are cloned: `../repos` next to this project."""
    return PROJECT_ROOT.parent / "repos"


def _has_baseline(path: Path, cutoff: str) -> bool:
    return bool(_git_out(path, "rev-list", "-n", "1", f"--before={cutoff}", "HEAD"))


def clone(url: str, dest_parent: Path | None = None, since: str = CLONE_SHALLOW_SINCE,
          cutoff: str = DRIFT_CUTOFF) -> tuple[Path, bool]:
    """Clone `url` unless already present, with enough history for `compare --before cutoff`.

    Tries `--shallow-since=since` first. Quiet repositories may have no commit between
    `since` and `cutoff`, and deepening such a shallow clone can fail inside git, so the
    clone is retried (in the directory this call just created) with 180 more days of
    history, then as a full-history partial clone (`--filter=blob:none`).
    Returns (path, cloned_now).
    """
    dest = (dest_parent or repos_dir()) / repo_name_from_url(url)
    if dest.exists():
        if (dest / ".git").exists():
            return dest, False
        raise TargetError(f"{dest} exists but is not a git repository")
    dest.parent.mkdir(parents=True, exist_ok=True)

    from datetime import date, timedelta

    earlier = (date.fromisoformat(cutoff) - timedelta(days=180)).isoformat()
    attempts = [[f"--shallow-since={since}"], [f"--shallow-since={earlier}"], ["--filter=blob:none"]]
    for i, opts in enumerate(attempts):
        if i:
            shutil.rmtree(dest, ignore_errors=True)  # Only ever the clone created just above.
            print(f"No commit before {cutoff} in that history; re-cloning with {opts[0]} …")
        # Git prints its own progress to the terminal (stdout/stderr are inherited).
        res = subprocess.run(["git", "clone", *opts, "--", url.strip(), str(dest)], check=False)
        if res.returncode != 0 and i == 0:
            shutil.rmtree(dest, ignore_errors=True)
            raise TargetError(f"git clone failed for {url} (exit code {res.returncode})")
        if res.returncode == 0 and _has_baseline(dest, cutoff):
            break
    if not dest.exists():
        raise TargetError(f"git clone failed for {url}")
    return dest, True


def resolve(target: str) -> Path:
    """Local path (must exist) or remote URL (cloned into ../repos on first use)."""
    if is_remote(target):
        path, _ = clone(target)
        return path.resolve()
    path = Path(target).expanduser()
    if not path.exists():
        raise TargetError(f"Path {target!r} does not exist (or paste a https://github.com/... URL)")
    return path.resolve()


@dataclass(frozen=True)
class RepoCandidate:
    name: str
    path: Path
    shallow: bool


def _git_out(path: Path, *args: str) -> str:
    try:
        res = subprocess.run(["git", *args], cwd=str(path), capture_output=True, text=True,
                             timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return res.stdout.strip() if res.returncode == 0 else ""


def discover(cwd: Path | None = None) -> list[RepoCandidate]:
    """Git repos in ../repos, ./repos and the current directory (deduplicated, sorted)."""
    here = (cwd or Path.cwd()).resolve()
    roots = [repos_dir(), PROJECT_ROOT / "repos", here / "repos"]
    found: dict[Path, RepoCandidate] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir() and (child / ".git").exists():
                p = child.resolve()
                found.setdefault(p, RepoCandidate(
                    child.name, p, _git_out(p, "rev-parse", "--is-shallow-repository") == "true"))
    top = _git_out(here, "rev-parse", "--show-toplevel")
    if top:
        p = Path(top).resolve()
        found.setdefault(p, RepoCandidate(f"{p.name} (current directory)", p,
                                          _git_out(p, "rev-parse", "--is-shallow-repository") == "true"))
    return list(found.values())
