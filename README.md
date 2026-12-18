# Smart Greenhouse Table-Driven Agent

A table-driven agent that keeps a plant alive in a simulated greenhouse, and a
set of experiments that show where this kind of agent breaks down.

Each tick (one hour) the agent reads five sensors, looks that exact state up in
a table, and performs the action stored there. It does no reasoning at run
time: everything it "knows" was worked out beforehand and written into the table.

```
percept  ->  perceive()  ->  decide_action()  ->  execute_action()  ->  greenhouse changes
             (sensors)       (table lookup)       (actuators)
```

## Setup

You need Python 3.10 or newer. Run every command from the project folder.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dashboard also needs Tkinter. It normally comes with Python on Windows and
macOS; on Ubuntu or Debian, run `sudo apt install python3-tk`.

## Running

| Command | What it does |
|---|---|
| `python main.py demo` | Prints one 48-tick episode, tick by tick |
| `python main.py gui` | Opens the animated dashboard |
| `python main.py experiments` | Rebuilds the tables, runs E1-E7, and rewrites `results/` and `figures/` |
| `python main.py generate-tables` | Rebuilds the three lookup tables in `tables/` |
| `python -m unittest discover tests` | Runs the tests |
| `python main.py build-report` | Fills `report_template.md` from `results/` and writes `REPORT.md` and `report.pdf` (needs LibreOffice) |

The generated tables, results and figures are already in the repository, so
`demo` and `gui` work straight after setup.

The demo can use either full table and any start state:

```bash
python main.py demo --table offline_search --start VERY_DRY,HOT,LOW,DAY,EMPTY
```

### The dashboard

The dashboard draws the greenhouse and shows the sensor readings, the state that
was looked up, the action found, and the score. You can start, pause, step and
reset, and change the speed, table and start state. Three "break it" switches can
be flipped in the middle of a run: delete half of the table, break the humidity
sensor, or add random heatwaves.

## The environment

The world is fully observable and deterministic by default.

| Sensor | Possible readings |
|---|---|
| Soil moisture | `VERY_DRY`, `DRY`, `GOOD`, `WET` |
| Temperature | `COLD`, `GOOD`, `WARM`, `HOT` |
| Humidity | `LOW`, `GOOD`, `HIGH` |
| Time of day | `DAY`, `NIGHT` |
| Water tank | `EMPTY`, `LOW`, `FULL` |

That makes 4 x 4 x 3 x 2 x 3 = **288 states**.

| Action | Effect | Cost |
|---|---|---|
| `WATER` | Moisture +2, tank -1 | 1 water |
| `VENT` | Temperature -1, humidity -1 | 1 energy |
| `HEAT` | Temperature +1 | 2 energy |
| `MIST` | Humidity +1, tank -1 | 1 water, 1 energy |
| `REFILL` | Tank becomes `FULL` | 3 water |
| `IDLE` | Nothing | Free |

Meanwhile the climate drifts on a fixed schedule: days get hotter and drier, and
nights get colder. Day and night swap every 6 ticks.

**How performance is measured**

- A tick is **healthy** when moisture, temperature and humidity are all `GOOD`.
- A tick is **critical** when the soil is `VERY_DRY` or the air is `COLD` or `HOT`.
  Three critical ticks in a row kill the plant.
- `score = 10 x healthy ticks - water used - energy used`

All of these numbers are set in `GreenhouseConfig` in `greenhouse_env.py`.

## The lookup tables

| Table | Rows | How it is filled |
|---|---|---|
| `manual` | 12 | Written by hand, for a smaller greenhouse with only moisture and tank sensors |
| `rule_based` | 288 | A script applies priority rules to every state, most dangerous problem first |
| `offline_search` | 288 | For every state, a search tries all 216 three-action sequences in a simulated greenhouse and stores the best first action |

If a state is missing from the table, the agent does `IDLE` and counts a table miss.

## Results

Every agent was run from all 288 start states. Health is the share of the full
48-tick episode that was healthy.

| Agent | Survival | Mean health | Mean score |
|---|---|---|---|
| Offline-search table | 98.26% | 27.92% | 90.46 |
| Rule-based table | 97.92% | 15.95% | 21.89 |
| Random actions | 0% | 0.36% | -7.13 |
| Always idle | 0% | 0.24% | 1.15 |
| *Best possible play* | *98.96%* | *50.85%* | - |

Best possible play is a calculated upper limit, not an agent: it knows the clock
and plans the whole episode ahead. Both tables come close to it on survival but
fall well short on health.

### Where the table-driven agent fails

| Limitation | What happens |
|---|---|
| Missing rows (E3) | With 20% of rows deleted, survival falls to 34.17% (rule-based) and 72.50% (offline search). With 50% deleted, it is 3.75% and 0%. |
| Unseen reading (E4) | If the temperature sensor only reports `FREEZING`, a value not in the table, every lookup misses and the plant always dies. |
| Broken sensor (E5) | With humidity stuck on `GOOD`, health falls to 0.80% and 1.19%. There are no table misses, so nothing signals the fault. |
| Randomness (E6) | With a 20% chance of a heatwave each tick, survival falls to 16% and 48%. |
| Table size (E7) | Four greenhouse zones would need about 10^9.8 rows. Looking up the whole 48-tick history would need about 10^118. |

![Survival and health fall quickly as table rows are removed](figures/e3_missing_entries.png)

E2 tests hand-picked edge cases. The full numbers are in `results/`, with one
figure per experiment in `figures/`.

Random events use fixed seeds, so every rerun gives the same results. The
exception is the E7 generation times, which depend on the computer.

## Project layout

| Path | Contents |
|---|---|
| `greenhouse_env.py` | The environment: state, percepts, actions, drift, performance |
| `table_generator.py` | Builds, saves and loads the lookup tables |
| `agent.py` | `TableDrivenAgent`, plus the random and idle baselines |
| `simulation.py` | The main loop connecting agent and environment |
| `experiments.py` | Experiments E1-E7 |
| `gui.py` | The Tkinter dashboard |
| `report_builder.py` | Builds the report from its template and the results |
| `main.py` | Command-line entry point |
| `tests/` | Unit tests |
| `report_template.md` | The report's text; edit this, not `REPORT.md` |
| `REPORT.md`, `report.pdf` | The generated project report |
| `tables/`, `results/`, `figures/` | Generated tables, CSV/JSON results and graphs |
