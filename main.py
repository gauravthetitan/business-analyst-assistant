"""
main.py — CLI entry point for the Business Analyst Assistant.

This is the only module the user invokes directly. It parses command-line
arguments, validates inputs, checks that Ollama is available, and dispatches
to the appropriate pipeline in report.py.

Usage examples:
  python main.py --profile
  python main.py --trends
  python main.py --anomalies
  python main.py --ask "What is the average profit per region?"
  python main.py --report
  python main.py --file data.csv --profile

All flags default to using the CSV path from .env (DEFAULT_CSV_PATH).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

import analyst
import llm
import report

# Load environment variables at startup.
load_dotenv()

console = Console()


# ---------------------------------------------------------------------------
# Validation & health checks
# ---------------------------------------------------------------------------

def validate_csv_path(path: str) -> Path:
    """Check that the CSV file exists and is readable.

    Args:
        path: User-provided or .env-provided CSV path.

    Returns:
        Resolved Path object.

    Raises:
        SystemExit: If the file does not exist or is not a file.
    """
    p = Path(path)
    if not p.exists():
        console.print(f"[bold red]Error:[/] CSV file not found: {path}", style="red")
        console.print(f"[dim]Looked at: {p.resolve()}[/]")
        sys.exit(1)
    if not p.is_file():
        console.print(f"[bold red]Error:[/] Path is not a file: {path}", style="red")
        sys.exit(1)
    return p


def check_ollama() -> None:
    """Verify that Ollama is running and the configured model is available.

    Raises:
        SystemExit: If Ollama is unreachable or the model is missing.
    """
    if not llm.is_available():
        cfg = llm.get_config()
        console.print(
            Panel(
                f"[bold red]Ollama is not available.[/]\n\n"
                f"Expected model: [cyan]{cfg['model']}[/]\n"
                f"Expected host:  [cyan]{cfg['host']}[/]\n\n"
                f"Please ensure:\n"
                f"  1. Ollama is installed and running.\n"
                f"  2. The model is pulled: [bold]ollama pull {cfg['model']}[/]\n"
                f"  3. The OLLAMA_HOST in .env is correct.\n",
                title="LLM Unavailable",
                border_style="red",
            )
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser with all CLI flags.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="business-analyst",
        description=(
            "Business Analyst Assistant — automated data profiling, trend detection, "
            "anomaly flagging, and natural language Q&A powered by a local LLM."
        ),
        epilog=(
            "Examples:\n"
            "  python main.py --profile\n"
            "  python main.py --trends\n"
            "  python main.py --anomalies\n"
            '  python main.py --ask "What is the total profit?"\n'
            "  python main.py --report\n"
            "  python main.py --file data.csv --profile\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--file",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to the CSV file to analyze. "
            "Defaults to DEFAULT_CSV_PATH from .env if not provided."
        ),
    )

    # Analysis mode flags (mutually exclusive group for clarity).
    mode_group = parser.add_argument_group("analysis modes (choose one)")
    mode_group.add_argument(
        "--profile",
        action="store_true",
        help="Show dataset shape, column types, and summary statistics.",
    )
    mode_group.add_argument(
        "--trends",
        action="store_true",
        help="Detect time-series trends (up/down/flat) in numeric columns.",
    )
    mode_group.add_argument(
        "--anomalies",
        action="store_true",
        help="Flag statistical outliers using the IQR method.",
    )
    mode_group.add_argument(
        "--ask",
        type=str,
        metavar="QUESTION",
        help='Ask a natural-language question about the data (e.g., "What is the average profit?").',
    )
    mode_group.add_argument(
        "--report",
        action="store_true",
        help="Generate a full executive report and save it to disk (default: report.txt).",
    )

    return parser


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments, validate inputs, and dispatch to the appropriate pipeline."""
    parser = build_parser()
    args = parser.parse_args()

    # Determine CSV path: CLI arg takes precedence over .env.
    csv_path_str = args.file or os.getenv("DEFAULT_CSV_PATH", "sample_data.csv")
    csv_path = validate_csv_path(csv_path_str)

    # Count how many analysis modes were requested.
    mode_count = sum([
        args.profile,
        args.trends,
        args.anomalies,
        bool(args.ask),
        args.report,
    ])

    if mode_count == 0:
        console.print(
            "[bold yellow]No analysis mode specified.[/]\n"
            "Use one of: --profile, --trends, --anomalies, --ask, --report\n"
            "Run [bold]python main.py --help[/] for usage examples.",
            style="yellow",
        )
        sys.exit(0)

    if mode_count > 1:
        console.print(
            "[bold red]Error:[/] Multiple analysis modes specified. "
            "Please choose only one flag at a time.",
            style="red",
        )
        sys.exit(1)

    # Health check: ensure Ollama is reachable before doing any heavy work.
    check_ollama()

    # Dispatch to the appropriate pipeline. Each pipeline handles its own
    # exceptions (AnalystError, LLMError, ReportError) and prints friendly
    # messages via rich, so we only catch unexpected exceptions here.
    try:
        if args.profile:
            report.run_profile(str(csv_path))
        elif args.trends:
            report.run_trends(str(csv_path))
        elif args.anomalies:
            report.run_anomalies(str(csv_path))
        elif args.ask:
            report.run_ask(str(csv_path), args.ask)
        elif args.report:
            report.run_report(str(csv_path))

    except analyst.AnalystError as exc:
        console.print(
            Panel(
                f"[bold red]Data Analysis Error[/]\n\n{exc}",
                title="Analyst Error",
                border_style="red",
            )
        )
        sys.exit(1)

    except llm.LLMError as exc:
        console.print(
            Panel(
                f"[bold red]LLM Error[/]\n\n{exc}",
                title="LLM Error",
                border_style="red",
            )
        )
        sys.exit(1)

    except report.ReportError as exc:
        console.print(
            Panel(
                f"[bold red]Report Generation Error[/]\n\n{exc}",
                title="Report Error",
                border_style="red",
            )
        )
        sys.exit(1)

    except KeyboardInterrupt:
        console.print("\n[bold yellow]Interrupted by user.[/]")
        sys.exit(130)

    except Exception as exc:
        # Catch-all for unexpected errors (should be rare if the above layers
        # are well-designed, but useful for debugging).
        console.print(
            Panel(
                f"[bold red]Unexpected Error[/]\n\n"
                f"{type(exc).__name__}: {exc}\n\n"
                f"This is likely a bug. Please report it with the full traceback.",
                title="Unexpected Error",
                border_style="red",
            )
        )
        import traceback
        console.print("[dim]" + traceback.format_exc() + "[/dim]")
        sys.exit(1)


if __name__ == "__main__":
    main()
