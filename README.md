# Smart Greenhouse Table-Driven Agent

A table-driven agent that keeps a plant alive in a simulated greenhouse.
Each tick the agent reads five sensors (soil moisture, temperature,
humidity, time of day, water tank), looks that state up in a table and
performs the action stored there: `WATER`, `VENT`, `HEAT`, `MIST`,
`REFILL` or `IDLE`. The project also runs experiments that show where
table-driven agents break down.

## Requirements
- Python 3.10 or newer
- `matplotlib` and `markdown` (installed from `requirements.txt`)
- Tkinter for the GUI. On Linux: `sudo apt install python3-tk`
- LibreOffice (`soffice`) to build the PDF report

## Setup
Run all commands from the project folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running
```bash
python -m unittest discover tests   # run the test suite
python main.py generate-tables      # write tables/*.json
python main.py demo                 # text run of one 48-tick episode
python main.py experiments          # write results/*.csv and figures/*.png
python main.py gui                  # Tkinter dashboard
python main.py build-report         # REPORT.md -> report.pdf
```

## Project layout
| Path | Contents |
|---|---|
| `greenhouse_env.py` | Environment: world state, percepts, actions, performance |
| `table_generator.py` | Builds the lookup tables (manual, rule-based, offline search) |
| `agent.py` | `TableDrivenAgent` plus random and idle baseline agents |
| `simulation.py` | Main loop that connects the agent and the environment |
| `experiments.py` | Evaluation and limitation experiments |
| `gui.py` | Tkinter dashboard |
| `main.py` | Command-line entry point |
| `tests/` | Unit tests |
| `tables/`, `results/`, `figures/` | Generated tables, CSV results and graphs |
