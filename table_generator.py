"""Builds the agent's lookup table: the agent program in data form.

Role in the agent architecture: **agent program (design time)**. A
table-driven agent does no reasoning at run time, so all the "thinking"
happens here, before the agent ever runs. The output is a plain Python
dict mapping each state (a 5-tuple of sensor names) to an action name.

Three population strategies are implemented and compared:

    1. manual_table()          A person writes every row by hand. Done for a
                               12-row "mini greenhouse" (moisture x tank)
                               to show why this does not scale to 288 rows.
    2. rule_based_table()      A script loops over all 288 states and applies
                               hand-written priority rules to each one.
    3. offline_search_table()  For each of the 288 states, a search tries every
                               action sequence on a simulated copy of the
                               environment and keeps the best first action
                               ("offline exploration / training").

Tables are saved to and loaded from JSON in tables/. JSON keys must be
strings, so a tuple key is stored as "DRY|HOT|LOW|DAY|FULL".
"""

from __future__ import annotations

import itertools
import json
import random
import time
from pathlib import Path
from typing import Callable

from greenhouse_env import (
    ACTIONS,
    SENSORS,
    GreenhouseConfig,
    GreenhouseEnvironment,
    State,
)

# A lookup table: state tuple -> action name. The manual table uses shorter
# (moisture, tank) keys, so the key type is a tuple of any length.
LookupTable = dict[tuple[str, ...], str]

KEY_SEPARATOR = "|"   # joins tuple parts into one JSON string key
TABLES_DIR = Path("tables")


# ---------------------------------------------------------------------------
# The state space
# ---------------------------------------------------------------------------


def all_states() -> list[State]:
    """Return every possible state of the greenhouse, in a fixed order.

    itertools.product over the five sensors gives 4 x 4 x 3 x 2 x 3 = 288
    tuples. The order is deterministic, so generated tables (and their JSON
    files) are identical on every run.

    Returns:
        A list of 288 state tuples such as ("DRY", "HOT", "LOW", "DAY", "FULL").
    """
    names_per_sensor = [[level.name for level in sensor] for sensor in SENSORS]
    return [tuple(combo) for combo in itertools.product(*names_per_sensor)]  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Strategy 1: pre-computation by hand (manual table)
# ---------------------------------------------------------------------------


def manual_table() -> LookupTable:
    """Return a hand-written table for a reduced "mini greenhouse".

    The mini greenhouse only senses soil moisture and the water tank
    (4 x 3 = 12 states), so its keys are 2-tuples (moisture, tank). Each row
    was decided by a person, which is exactly how a designer would fill a
    table by hand. Writing 12 rows is easy; writing all 288 rows of the
    full greenhouse this way would be slow and error-prone, and adding one
    more sensor would multiply the work again. That is the point this
    strategy demonstrates.

    Returns:
        A dict with 12 entries mapping (moisture, tank) to an action.
    """
    return {
        # Very dry soil is critical: water now if there is any water at all.
        ("VERY_DRY", "EMPTY"): "REFILL",  # no water to give: refill first
        ("VERY_DRY", "LOW"):   "WATER",   # +2 brings VERY_DRY back to GOOD
        ("VERY_DRY", "FULL"):  "WATER",
        # Dry soil is not critical yet but will be soon.
        ("DRY", "EMPTY"):      "REFILL",  # get water ready before it gets critical
        ("DRY", "LOW"):        "WATER",
        ("DRY", "FULL"):       "WATER",
        # Good soil: nothing to do, except prepare an empty tank in advance.
        ("GOOD", "EMPTY"):     "REFILL",  # soil will dry in a few ticks
        ("GOOD", "LOW"):       "IDLE",
        ("GOOD", "FULL"):      "IDLE",
        # Wet soil: watering would waste water; just wait for it to dry.
        ("WET", "EMPTY"):      "IDLE",    # several ticks before water is needed
        ("WET", "LOW"):        "IDLE",
        ("WET", "FULL"):       "IDLE",
    }


# ---------------------------------------------------------------------------
# Strategy 2: rule-based generation script
# ---------------------------------------------------------------------------


def choose_action_by_rules(state: State) -> str:
    """Pick an action for one state using fixed priority rules.

    The rules are checked from top to bottom and the first one that matches
    wins, so the most dangerous problems are handled first. These rules
    run only while the table is being *generated*; at run time the agent
    just reads the stored answer.

    Args:
        state: (moisture, temperature, humidity, time_of_day, tank) names.

    Returns:
        The action name for this state.
    """
    moisture, temperature, humidity, _time_of_day, tank = state
    tank_has_water = tank != "EMPTY"

    # --- Critical problems first (they can kill the plant) ---------------
    if moisture == "VERY_DRY" and tank_has_water:
        return "WATER"                  # soil about to kill the plant
    if moisture in ("VERY_DRY", "DRY") and not tank_has_water:
        return "REFILL"                 # need water and have none
    if temperature == "HOT":
        return "VENT"                   # heat stress
    if temperature == "COLD":
        return "HEAT"                   # cold stress

    # --- Non-critical problems -------------------------------------------
    if moisture == "DRY":
        return "WATER"                  # fix before it becomes VERY_DRY
    if humidity == "LOW":
        # Misting needs water; with an empty tank, refilling comes first.
        return "MIST" if tank_has_water else "REFILL"
    if humidity == "HIGH":
        return "VENT"                   # swap humid air for outside air
    # WET soil: no action in this greenhouse dries soil, so waiting is best.

    return "IDLE"                       # everything acceptable: save resources


def rule_based_table() -> LookupTable:
    """Return a full 288-row table built by applying the priority rules to every state.

    Returns:
        A dict mapping each of the 288 states to choose_action_by_rules(state).
    """
    return {state: choose_action_by_rules(state) for state in all_states()}


# ---------------------------------------------------------------------------
# Strategy 3: offline exploration (search on a simulated environment)
# ---------------------------------------------------------------------------
#
# Why this counts as "exploration / offline training":
#   Before the agent is ever deployed, we let it *try out* every possible
#   sequence of actions from every possible state, on a simulated copy of
#   the greenhouse, and record which first action led to the best outcome.
#   The table is the distilled result of that trial-and-error. At run time
#   the agent still does no reasoning at all: the search happened offline,
#   and only its conclusions are stored.
#
# Why we average over drift phases:
#   The natural drift depends on the clock (e.g. moisture drops at hours
#   3, 6, 9, ...) but the percept does not include the clock. The same
#   state can therefore be met at any point of the 12-tick drift cycle, and
#   the best action may differ between those points. Because the agent
#   cannot tell them apart, the search scores each action sequence at all
#   12 phases and picks the sequence with the best *average* score: the
#   choice that is best given what the agent can actually perceive.


def _score_imagined_future(env: GreenhouseEnvironment, config: GreenhouseConfig) -> float:
    """Score where an imagined action sequence has left the environment.

    Uses the real performance score, plus penalties for critical ticks and
    death so that the short search horizon still steers away from danger.
    """
    penalty = config.search_critical_penalty * env.critical_ticks
    if env.is_plant_dead():
        penalty += config.search_death_penalty
    return env.score() - penalty


def _sequence_scores(env: GreenhouseEnvironment, depth: int,
                     config: GreenhouseConfig) -> list[float]:
    """Score every action sequence of length ``depth`` from this environment.

    Walks the tree of actions depth-first, cloning the environment at each
    branch, so shared prefixes are only simulated once (258 simulated ticks
    for depth 3 instead of 3 x 216 = 648).

    Args:
        env: the environment to start from (not modified).
        depth: number of actions still to choose.
        config: provides the scoring penalties.

    Returns:
        A list of 6**depth scores, in itertools.product(ACTIONS, repeat=depth)
        order. If the episode ends early (plant dies), every sequence that
        shares that prefix gets the same final score.
    """
    if depth == 0 or env.is_done():
        return [_score_imagined_future(env, config)] * (len(ACTIONS) ** depth)
    scores: list[float] = []
    for action in ACTIONS:
        child = env.clone()
        child.execute(action)
        scores.extend(_sequence_scores(child, depth - 1, config))
    return scores


def search_action_for_state(state: State, depth: int | None = None,
                            config: GreenhouseConfig | None = None) -> str:
    """Find the best first action for one state by offline search.

    Args:
        state: the state to decide for.
        depth: length of action sequences to try; defaults to config.search_depth.
        config: the world model to simulate; defaults to GreenhouseConfig().

    Returns:
        The first action of the sequence with the best average score over all
        drift phases. Ties go to the earliest action in ACTIONS order, which
        keeps the result deterministic.
    """
    config = config if config is not None else GreenhouseConfig()
    depth = depth if depth is not None else config.search_depth

    total_scores = [0.0] * (len(ACTIONS) ** depth)
    for phase in range(config.drift_cycle_ticks):
        # A fresh deterministic model: no random options, whatever the real
        # environment will use. The search plans for the expected world.
        model = GreenhouseEnvironment(config, state, start_tick=phase)
        for index, score in enumerate(_sequence_scores(model, depth, config)):
            total_scores[index] += score

    # Sequences are in product order, so sequence index // 6**(depth-1) is the
    # index of its first action. max() keeps the first best index on ties.
    best_index = max(range(len(total_scores)), key=lambda i: total_scores[i])
    return ACTIONS[best_index // (len(ACTIONS) ** (depth - 1))]


def offline_search_table(depth: int | None = None,
                         config: GreenhouseConfig | None = None) -> LookupTable:
    """Return a full 288-row table built by offline search from every state.

    Cost: 288 states x 12 drift phases x 258 simulated ticks (depth 3),
    about 890,000 simulated ticks, all done once before the agent runs.

    Args:
        depth: length of action sequences to try; defaults to config.search_depth.
        config: the world model to simulate; defaults to GreenhouseConfig().

    Returns:
        A dict mapping each of the 288 states to its best first action.
    """
    return {state: search_action_for_state(state, depth, config) for state in all_states()}


# ---------------------------------------------------------------------------
# Damaging a table (limitation experiment E3 and the GUI)
# ---------------------------------------------------------------------------


def remove_rows(table: LookupTable, percent: float, seed: int) -> LookupTable:
    """Return a copy of a table with a random ``percent`` of its rows deleted.

    For one seed the deletions are nested (the 20% set contains the 10% set),
    so a curve over ``percent`` shows one table getting steadily worse.
    """
    states = sorted(table)
    random.Random(seed).shuffle(states)
    removed = set(states[:round(len(states) * percent / 100)])
    return {state: action for state, action in table.items() if state not in removed}


# ---------------------------------------------------------------------------
# Saving, loading and timing
# ---------------------------------------------------------------------------


def state_to_key(state: tuple[str, ...]) -> str:
    """Turn a state tuple into a JSON-safe string key: ("DRY","HOT") -> "DRY|HOT"."""
    return KEY_SEPARATOR.join(state)


def key_to_state(key: str) -> tuple[str, ...]:
    """Turn a JSON string key back into a state tuple: "DRY|HOT" -> ("DRY","HOT")."""
    return tuple(key.split(KEY_SEPARATOR))


def save_table(table: LookupTable, path: str | Path) -> None:
    """Write a lookup table to a JSON file.

    Keys are sorted so the file is identical every time the same table is
    saved, which keeps git diffs and file sizes meaningful.

    Args:
        table: the lookup table to save.
        path: destination file; parent folders are created if needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialisable = {state_to_key(state): action for state, action in table.items()}
    path.write_text(json.dumps(serialisable, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_table(path: str | Path) -> LookupTable:
    """Read a lookup table written by save_table().

    Args:
        path: the JSON file to read.

    Returns:
        The lookup table with tuple keys restored.

    Raises:
        ValueError: if a value in the file is not a valid action.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    table: LookupTable = {}
    for key, action in raw.items():
        if action not in ACTIONS:
            raise ValueError(f"invalid action {action!r} for key {key!r} in {path}")
        table[key_to_state(key)] = action
    return table


def timed_generation(generator: Callable[[], LookupTable]) -> tuple[LookupTable, float]:
    """Run a table generator and measure how long it takes.

    Args:
        generator: a zero-argument function that returns a lookup table.

    Returns:
        (table, seconds taken).
    """
    start = time.perf_counter()
    table = generator()
    return table, time.perf_counter() - start


def generate_all_tables(out_dir: str | Path = TABLES_DIR) -> list[dict[str, object]]:
    """Generate the three tables, save them as JSON and report on each.

    Args:
        out_dir: folder to write manual.json, rule_based.json and
            offline_search.json into.

    Returns:
        One summary dict per table: name, rows, seconds, path.
    """
    generators: dict[str, Callable[[], LookupTable]] = {
        "manual": manual_table,
        "rule_based": rule_based_table,
        "offline_search": offline_search_table,
    }
    summaries = []
    for name, generator in generators.items():
        table, seconds = timed_generation(generator)
        path = Path(out_dir) / f"{name}.json"
        save_table(table, path)
        summaries.append({"name": name, "rows": len(table), "seconds": seconds, "path": str(path)})
    return summaries
