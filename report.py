"""
report.py — assembly layer.

This module orchestrates calls to analyst.py (pandas/numpy) and llm.py
(ollama) and emits two outputs:

  1. A plain-text report saved to disk (default: report.txt). The file
     contains BOTH the LLM narrative and the underlying precomputed
     stats, so it is useful even if read offline.

  2. A rich console summary printed to the terminal.

This is the only module that imports from both analyst and llm. The
analyst module never imports llm, and llm never imports analyst — the
one-way rule is preserved.
"""

from __future__ import annotations

import os
import sys
from typing import Any

# On Windows, force UTF-8 on stdout/stderr so rich's Unicode box-drawing
# characters don't crash the legacy cp1252 console. Other platforms are
# already UTF-8 by default, so this is a no-op there.
if sys.platform.startswith("win"):
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

import analyst
import llm

load_dotenv()

# A single Console instance keeps the output uniform across the module.
console = Console()


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class ReportError(Exception):
    """Raised when the report layer cannot complete assembly."""


# ---------------------------------------------------------------------------
# Console renderers (the live terminal view)
# ---------------------------------------------------------------------------

def render_profile(profile_data: dict[str, Any]) -> None:
    """Print a rich table summarizing the dataset profile.

    Args:
        profile_data: Output of analyst.profile().
    """
    rows, cols = profile_data["shape"]
    console.print(Panel(
        f"[bold]{rows}[/bold] rows × [bold]{cols}[/bold] columns",
        title="Dataset Shape", border_style="cyan",
    ))

    type_table = Table(title="Column Types", show_lines=False)
    type_table.add_column("Bucket", style="bold")
    type_table.add_column("Columns")
    for kind, names in profile_data["column_types"].items():
        type_table.add_row(kind, ", ".join(names) if names else "—")
    console.print(type_table)

    if profile_data["numeric_stats"]:
        num_table = Table(title="Numeric Columns", show_lines=False)
        num_table.add_column("Column", style="bold")
        num_table.add_column("Mean",   justify="right")
        num_table.add_column("Std",    justify="right")
        num_table.add_column("Min",    justify="right")
        num_table.add_column("Max",    justify="right")
        num_table.add_column("Sum",    justify="right")
        for col, s in profile_data["numeric_stats"].items():
            num_table.add_row(
                col,
                f"{s['mean']:.2f}", f"{s['std']:.2f}",
                f"{s['min']:.2f}",  f"{s['max']:.2f}", f"{s['sum']:.2f}",
            )
        console.print(num_table)

    if profile_data["categorical_stats"]:
        cat_table = Table(title="Categorical Columns", show_lines=False)
        cat_table.add_column("Column",   style="bold")
        cat_table.add_column("Unique",   justify="right")
        cat_table.add_column("Top",      style="cyan")
        cat_table.add_column("Top Freq", justify="right")
        for col, s in profile_data["categorical_stats"].items():
            cat_table.add_row(
                col, str(s["unique"]), str(s["top"]), str(s["top_freq"]),
            )
        console.print(cat_table)

    missing = profile_data["missing"]
    total_missing = sum(missing.values())
    if total_missing:
        miss_table = Table(title="Missing Values", show_lines=False)
        miss_table.add_column("Column", style="bold")
        miss_table.add_column("Missing", justify="right", style="red")
        for col, n in missing.items():
            if n:
                miss_table.add_row(col, str(n))
        console.print(miss_table)


def render_trends(trends_data: dict[str, Any]) -> None:
    """Print a rich table summarizing detected trends.

    Args:
        trends_data: Output of analyst.detect_trends().
    """
    console.print(Panel(
        f"Trends over [bold]{trends_data['date_col']}[/bold]",
        border_style="green",
    ))
    table = Table(show_lines=False)
    table.add_column("Column",  style="bold")
    table.add_column("Direction")
    table.add_column("Slope/day", justify="right")
    table.add_column("First",     justify="right")
    table.add_column("Last",      justify="right")
    table.add_column("% Change",  justify="right")

    dir_style = {"up": "green", "down": "red", "flat": "yellow"}
    dir_arrow = {"up": "+", "down": "-", "flat": "="}
    for col, t in trends_data["trends"].items():
        arrow = dir_arrow[t["direction"]]
        table.add_row(
            col,
            f"[{dir_style[t['direction']]}]{arrow} {t['direction'].upper()}[/]",
            f"{t['slope_per_day']:.2f}",
            f"{t['first']:.2f}",
            f"{t['last']:.2f}",
            f"{t['pct_change']:.2f}%",
        )
    console.print(table)


def render_anomalies(anomalies_data: dict[str, Any]) -> None:
    """Print a rich table summarizing flagged anomalies.

    Args:
        anomalies_data: Output of analyst.detect_anomalies().
    """
    console.print(Panel(
        f"Outliers via IQR (k={anomalies_data['k']})",
        border_style="red",
    ))
    summary = anomalies_data["summary"]
    total = sum(summary.values())
    console.print(f"[bold]Total outliers flagged:[/bold] {total}")

    table = Table(show_lines=False)
    table.add_column("Column", style="bold")
    table.add_column("Outliers", justify="right")

    for col, count in summary.items():
        style = "red" if count else "dim"
        table.add_row(col, f"[{style}]{count}[/]")
    console.print(table)

    # Show up to 5 rows per column, only for columns that have outliers.
    for col, records in anomalies_data["anomalies"].items():
        if not records:
            continue
        console.print(f"\n[bold red]Outliers in '{col}':[/bold red]")
        for rec in records[:5]:
            console.print("  " + ", ".join(f"{k}={v}" for k, v in rec.items()))
        if len(records) > 5:
            console.print(f"  [dim]... and {len(records) - 5} more[/dim]")


def render_interpretation(title: str, text: str) -> None:
    """Print an LLM interpretation inside a panel.

    Args:
        title: Panel title (e.g. "LLM Interpretation: Profile").
        text:  LLM response text.
    """
    console.print(Panel(text, title=title, border_style="magenta", expand=False))


# ---------------------------------------------------------------------------
# File writer
# ---------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    """Create the parent directory for `path` if it does not exist."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)


def write_text_report(
    output_path: str,
    csv_path: str,
    sections: list[tuple[str, str]],
) -> str:
    """Write the assembled report to a text file.

    Args:
        output_path: File path to write (e.g. 'report.txt').
        csv_path:    Source CSV path — recorded in the header for context.
        sections:    Ordered list of (section_title, section_body) tuples.

    Returns:
        The absolute path that was written.

    Raises:
        ReportError: If the file cannot be written.
    """
    _ensure_dir(output_path)

    header = (
        "=" * 72 + "\n"
        "BUSINESS ANALYST ASSISTANT — REPORT\n"
        f"Source CSV: {csv_path}\n"
        f"Generated:  {__import__('datetime').datetime.now().isoformat(timespec='seconds')}\n"
        "=" * 72 + "\n\n"
    )

    body_parts: list[str] = [header]
    for title, body in sections:
        body_parts.append("-" * 72 + "\n")
        body_parts.append(f"{title}\n")
        body_parts.append("-" * 72 + "\n")
        body_parts.append(body.strip() + "\n\n")

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("".join(body_parts))
    except OSError as exc:
        raise ReportError(f"Could not write report to '{output_path}': {exc}") from exc

    return os.path.abspath(output_path)


# ---------------------------------------------------------------------------
# LLM-with-progress helper
# ---------------------------------------------------------------------------

def _with_progress(label: str, fn, *args, **kwargs):
    """Run an LLM call while showing a rich spinner.

    Args:
        label: Human-readable label for the spinner (e.g. "interpreting profile").
        fn:    The llm.* function to call.
        *args, **kwargs: forwarded to fn.

    Returns:
        Whatever fn returns.
    """
    with Progress(
        SpinnerColumn(),
        TextColumn(f"[bold cyan]{label}...[/]"),
        transient=True,
    ) as progress:
        progress.add_task(label, total=None)
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# High-level pipeline (one entry per CLI flag)
# ---------------------------------------------------------------------------

def run_profile(csv_path: str) -> None:
    """Run the --profile pipeline: load, profile, print, optionally LLM-interpret.

    Args:
        csv_path: Path to the input CSV.
    """
    df = analyst.load_csv(csv_path)
    profile_data = analyst.profile(df)

    console.print(Rule("[bold cyan]--profile[/]"))
    render_profile(profile_data)

    summary = analyst.summarize_for_llm(profile_data)
    interpretation = _with_progress("Asking LLM to interpret the profile", llm.interpret_profile, summary)
    render_interpretation("LLM Interpretation: Profile", interpretation)


def run_trends(csv_path: str) -> None:
    """Run the --trends pipeline.

    Args:
        csv_path: Path to the input CSV.
    """
    df = analyst.load_csv(csv_path)
    profile_data = analyst.profile(df)
    trends_data = analyst.detect_trends(df)

    console.print(Rule("[bold cyan]--trends[/]"))
    render_trends(trends_data)

    summary = analyst.summarize_for_llm(profile_data, trends_data)
    interpretation = _with_progress("Asking LLM to interpret the trends", llm.interpret_trends, summary)
    render_interpretation("LLM Interpretation: Trends", interpretation)


def run_anomalies(csv_path: str) -> None:
    """Run the --anomalies pipeline.

    Args:
        csv_path: Path to the input CSV.
    """
    df = analyst.load_csv(csv_path)
    profile_data = analyst.profile(df)
    anomalies_data = analyst.detect_anomalies(df)

    console.print(Rule("[bold cyan]--anomalies[/]"))
    render_anomalies(anomalies_data)

    summary = analyst.summarize_for_llm(profile_data, None, anomalies_data)
    interpretation = _with_progress("Asking LLM to interpret the anomalies", llm.interpret_anomalies, summary)
    render_interpretation("LLM Interpretation: Anomalies", interpretation)


def run_ask(csv_path: str, question: str) -> None:
    """Run the --ask pipeline: profile + trends + anomalies → answer.

    Args:
        csv_path: Path to the input CSV.
        question: The user's plain-English question.
    """
    df = analyst.load_csv(csv_path)
    profile_data = analyst.profile(df)
    trends_data = analyst.detect_trends(df)
    anomalies_data = analyst.detect_anomalies(df)

    console.print(Rule(f"[bold cyan]--ask  ({question})[/]"))
    console.print(Panel(Text(question, style="italic"), title="Your question", border_style="blue"))

    summary = analyst.summarize_for_llm(profile_data, trends_data, anomalies_data)
    answer = _with_progress("Asking LLM", llm.answer_question, question, summary)
    render_interpretation("LLM Answer", answer)


def run_report(csv_path: str) -> str:
    """Run the --report pipeline and save a text file.

    Args:
        csv_path: Path to the input CSV.

    Returns:
        The absolute path of the saved report.
    """
    output_path = os.getenv("REPORT_FILENAME", "report.txt")

    df = analyst.load_csv(csv_path)
    profile_data = analyst.profile(df)
    trends_data = analyst.detect_trends(df)
    anomalies_data = analyst.detect_anomalies(df)

    console.print(Rule("[bold cyan]--report[/]"))

    # Live terminal view: show the stats tables as the report is being built.
    render_profile(profile_data)
    render_trends(trends_data)
    render_anomalies(anomalies_data)

    # Build per-block summaries.
    profile_summary = analyst.summarize_for_llm(profile_data)
    trends_summary = analyst.summarize_for_llm(profile_data, trends_data)
    anomalies_summary = analyst.summarize_for_llm(profile_data, None, anomalies_data)

    # Ask the LLM for the narrative report.
    narrative = _with_progress(
        "Asking LLM to write the executive narrative",
        llm.generate_report, profile_summary, trends_summary, anomalies_summary,
    )
    render_interpretation("LLM Report (narrative)", narrative)

    # Assemble the text file: narrative on top, raw stats appended below.
    sections: list[tuple[str, str]] = [
        ("LLM Narrative Report", narrative),
        ("Precomputed Profile Summary", profile_summary),
        ("Precomputed Trends Summary", trends_summary),
        ("Precomputed Anomalies Summary", anomalies_summary),
    ]
    written = write_text_report(output_path, csv_path, sections)
    console.print(f"\n[bold green]✔ Report saved to:[/] {written}")
    return written
