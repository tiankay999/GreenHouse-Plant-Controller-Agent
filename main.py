"""Command-line entry point for the project.

Role in the agent architecture: **launcher**. Subcommands (filled in over
the build phases):

    python main.py generate-tables   write tables/*.json
    python main.py demo              text run of one 48-tick episode
    python main.py experiments       write results/*.csv and figures/*.png
    python main.py gui               Tkinter dashboard
    python main.py build-report      REPORT.md -> report.pdf
"""
