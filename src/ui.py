"""Rich terminal UI pieces: branded header, health badge, summary box, report opening."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Any

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

BRAND = "CheckCode24 · Evidence-Based Codebase Judge"
GRADE_STYLE: dict[str, str] = {
    "A": "bold white on green4", "B": "bold white on chartreuse4", "C": "bold black on dark_orange",
    "D": "bold white on orange_red1", "F": "bold white on red3",
}
VERDICT_STYLE: dict[str, str] = {"Improved": "bold green", "Degraded": "bold red"}


def brand_header(console: Console, subtitle: str | None = None) -> None:
    title = Text(BRAND, style="bold white")
    body = Text(subtitle or "Deterministic graph analysis · Jev triage · DeepSeek judge", style="grey70")
    console.print(Panel(Group(title, body), border_style="blue", padding=(0, 2), expand=False))


def grade_badge(grade: str | None) -> Text:
    g = grade or "?"
    return Text(f" {g} ", style=GRADE_STYLE.get(g, "bold white on grey35"))


def file_link(path: Path) -> str:
    """Clickable terminal hyperlink (OSC 8) showing the path relative to the cwd when possible."""
    absolute = path.resolve()
    try:
        shown = absolute.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        shown = str(absolute)
    return f"[link={absolute.as_uri()}]{shown}[/link]"


def compact(n: float) -> str:
    n = float(n)
    if abs(n) >= 1e6:
        return f"{n / 1e6:.1f}M"
    if abs(n) >= 1e4:
        return f"{n / 1e3:.0f}k"
    return f"{n:,.0f}"


def repo_panel(console: Console, analysis: Any, title: str = "Repository") -> None:
    """Health badge + key metrics for one analyzed snapshot."""
    h = analysis.health
    loc = sum(f.loc for f in analysis.findings)
    head = Text.assemble(grade_badge(h.grade if h else None), "  ",
                         (f"{h.score:.1f}/100" if h else "n/a", "bold"), ("  codebase health", "grey70"))
    t = Table.grid(padding=(0, 3))
    for _ in range(5):
        t.add_column(justify="center")
    t.add_row(*(Text(v, style="bold") for v in (
        f"{analysis.total_files:,}", compact(loc), f"{len(analysis.modules)}",
        f"{len(analysis.cycles)}{'+' if analysis.cycle_search_truncated else ''}",
        f"{len(analysis.violations):,}")))
    t.add_row(*(Text(v, style="grey62") for v in ("files", "LOC", "modules", "cycles", "violations")))
    name = Path(analysis.root_path).name
    console.print(Panel(Group(head, Text(), t), border_style="blue", padding=(0, 2), expand=False,
                        title=f"[bold]{title}[/bold] · {name} @ {analysis.commit_sha}", title_align="left"))


def summary_box(console: Console, rows: list[tuple[str, str]], report: Path, opened: bool | None,
                title: str = "Done", border: str = "green") -> None:
    t = Table.grid(padding=(0, 2))
    t.add_column(style="grey70", justify="right", no_wrap=True)
    t.add_column()
    for k, v in rows:
        t.add_row(k, v)
    t.add_row("Report", file_link(report))
    if opened is True:
        t.add_row("", "[green]opened in your browser[/green]")
    elif opened is False:
        t.add_row("", "[yellow]could not open a browser — click the link above[/yellow]")
    console.print(Panel(t, title=f"[bold]{title}[/bold]", title_align="left", border_style=border,
                        padding=(0, 2), expand=False))


def open_report(path: Path) -> bool:
    try:
        return bool(webbrowser.open(path.resolve().as_uri()))
    except webbrowser.Error:
        return False
