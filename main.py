"""Command-line entry point for the project.

Role in the agent architecture: **launcher**. It wires the modules
together behind one command so a marker can run every part of the project
from the project folder:

    python main.py generate-tables   write tables/*.json
    python main.py demo              text run of one 48-tick episode
    python main.py experiments       write results/*.csv and figures/*.png
    python main.py gui               Tkinter dashboard
    python main.py build-report      REPORT.md -> report.pdf

Subcommands not built yet print which build phase adds them.
"""

from __future__ import annotations

import argparse
import sys

from table_generator import TABLES_DIR, generate_all_tables


def cmd_generate_tables(_args: argparse.Namespace) -> int:
    """Generate the three lookup tables into tables/ and print a summary.

    Returns:
        Process exit code (0 = success).
    """
    print(f"Generating lookup tables into {TABLES_DIR}/ ...")
    for summary in generate_all_tables(TABLES_DIR):
        print(f"  {summary['name']:<15} {summary['rows']:>4} rows  "
              f"{summary['seconds']:8.3f} s  -> {summary['path']}")
    return 0


def not_built_yet(phase: int) -> callable:
    """Return a placeholder command for a subcommand added in a later phase."""
    def command(_args: argparse.Namespace) -> int:
        print(f"Not implemented yet: this command is added in Phase {phase}.")
        return 1
    return command


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with one subcommand per project task."""
    parser = argparse.ArgumentParser(description="Smart greenhouse table-driven agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("generate-tables", help="write tables/*.json").set_defaults(
        func=cmd_generate_tables)
    subparsers.add_parser("demo", help="text run of one episode").set_defaults(
        func=not_built_yet(3))
    subparsers.add_parser("experiments", help="run all experiments").set_defaults(
        func=not_built_yet(4))
    subparsers.add_parser("gui", help="Tkinter dashboard").set_defaults(
        func=not_built_yet(5))
    subparsers.add_parser("build-report", help="REPORT.md -> report.pdf").set_defaults(
        func=not_built_yet(6))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
