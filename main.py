"""Command-line entry point for the project.

Role in the agent architecture: **launcher**. It wires the modules
together behind one command so a marker can run every part of the project
from the project folder:

    python main.py generate-tables   write tables/*.json
    python main.py demo              text run of one 48-tick episode
    python main.py experiments       write results/*.csv and figures/*.png
    python main.py gui               Tkinter dashboard
    python main.py build-report      REPORT.md -> report.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent import TableDrivenAgent
from greenhouse_env import DEFAULT_START_STATE, GreenhouseEnvironment
from simulation import run_episode
from table_generator import TABLES_DIR, generate_all_tables, load_table

# Full-size tables the demo can run (the manual table only covers a
# reduced 2-sensor greenhouse, so it cannot drive the full environment).
DEMO_TABLES = ("rule_based", "offline_search")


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


def cmd_demo(args: argparse.Namespace) -> int:
    """Run one episode with a table-driven agent and print a tick-by-tick trace.

    Returns:
        Process exit code (0 = success, 1 = table file or start state invalid).
    """
    table_path = TABLES_DIR / f"{args.table}.json"
    if not Path(table_path).exists():
        print(f"{table_path} not found. Run: python main.py generate-tables")
        return 1
    start_state = tuple(args.start.split(","))
    try:
        env = GreenhouseEnvironment(start_state=start_state, seed=args.seed)
    except ValueError as error:
        print(f"Invalid --start: {error}")
        return 1
    agent = TableDrivenAgent(load_table(table_path))

    print(f"Demo: table={args.table}  seed={args.seed}  start={','.join(start_state)}")
    print(f"start  -> {env.render_text()}")
    result = run_episode(env, agent, verbose=True)

    print("\nPerformance summary")
    print(f"  survived       {result['survived']}")
    print(f"  steps          {result['steps']}")
    print(f"  healthy ticks  {result['healthy_ticks']} ({result['health_percent']:.1f}%)")
    print(f"  critical ticks {result['critical_ticks']}")
    print(f"  water used     {result['water_used']}")
    print(f"  energy used    {result['energy_used']}")
    print(f"  score          {result['score']}")
    print(f"  table misses   {result['table_misses']} of {agent.lookups} lookups")
    counts = ", ".join(f"{action}={n}" for action, n in result["action_counts"].items())
    print(f"  actions        {counts}")
    return 0


def cmd_experiments(_args: argparse.Namespace) -> int:
    """Run E1-E7, writing results/ and figures/, and print the headline numbers.

    Returns:
        Process exit code (0 = success).
    """
    # Imported here so the other commands work without matplotlib installed.
    from experiments import print_summary, run_all

    print_summary(run_all())
    return 0


def cmd_gui(_args: argparse.Namespace) -> int:
    """Open the Tkinter dashboard.

    Returns:
        Process exit code (0 = success, 1 = Tkinter, display or tables missing).
    """
    from gui import run_gui

    return run_gui()


def cmd_build_report(_args: argparse.Namespace) -> int:
    """Fill the report template from results/ and export REPORT.md and report.pdf.

    Returns:
        Process exit code (0 = success, 1 = results or a needed tool missing).
    """
    from report_builder import build_report

    try:
        for path in build_report():
            print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    except FileNotFoundError as error:
        print(f"Missing file: {error.filename}. Run: python main.py experiments")
        return 1
    except (RuntimeError, ImportError) as error:
        print(f"Could not build the report: {error}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with one subcommand per project task."""
    parser = argparse.ArgumentParser(description="Smart greenhouse table-driven agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("generate-tables", help="write tables/*.json").set_defaults(
        func=cmd_generate_tables)
    demo = subparsers.add_parser("demo", help="text run of one episode")
    demo.add_argument("--table", choices=DEMO_TABLES, default="rule_based",
                      help="which lookup table drives the agent (default: rule_based)")
    demo.add_argument("--seed", type=int, default=0,
                      help="environment seed (only matters if randomness is on)")
    demo.add_argument("--start", default=",".join(DEFAULT_START_STATE),
                      help="start state as 5 comma-separated names "
                           "(default: %(default)s)")
    demo.set_defaults(func=cmd_demo)
    subparsers.add_parser("experiments", help="run all experiments").set_defaults(
        func=cmd_experiments)
    subparsers.add_parser("gui", help="Tkinter dashboard").set_defaults(
        func=cmd_gui)
    subparsers.add_parser("build-report", help="REPORT.md -> report.pdf").set_defaults(
        func=cmd_build_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
