"""Testing and evaluation experiments (E1-E7).

Role in the agent architecture: **evaluation**. Nothing here is part of the
agent. The module runs the agents many times under controlled conditions to
measure performance and to demonstrate the limits of table-driven agents:

    E1 exhaustive          every one of the 288 start states
    E2 edge cases          hand-picked difficult (and easy) starts
    E3 missing entries     part of the table deleted
    E4 unseen value        a sensor reports a reading the table never saw
    E5 partial observability  the humidity sensor is broken
    E6 non-determinism     random heatwaves and pump failures
    E7 state explosion     how table size grows with a bigger problem

Every experiment writes one CSV to results/ and one PNG to figures/, and
run_all() writes the headline numbers to results/summary.json. The report
takes its numbers only from those files. All randomness is seeded.

Health here is always "healthy ticks as a % of the FULL episode". Ticks after
the plant has died count as unhealthy; dividing by the ticks actually lived
would flatter an agent whose plant dies after one good hour.
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")  # draw straight to files; no display needed
import matplotlib.pyplot as plt  # noqa: E402  (backend must be chosen first)

from agent import BaseAgent, IdleAgent, RandomAgent, TableDrivenAgent  # noqa: E402
from greenhouse_env import (  # noqa: E402
    ACTIONS,
    DEFAULT_START_STATE,
    GreenhouseConfig,
    GreenhouseEnvironment,
    State,
)
from simulation import EDGE_CASES, run_episode  # noqa: E402
from table_generator import (  # noqa: E402
    LookupTable,
    all_states,
    generate_all_tables,
    load_table,
    remove_rows,
    rule_based_table,
    save_table,
    timed_generation,
)

Row = dict[str, Any]
Tables = dict[str, LookupTable]
EnvFactory = Callable[[State, int], GreenhouseEnvironment]

TABLE_AGENTS = ("rule_based", "offline_search")
ALL_AGENTS = TABLE_AGENTS + ("random", "idle")
BEST_POSSIBLE = "best_possible"   # E1's upper bound: a yardstick, not an agent


@dataclass(frozen=True)
class ExperimentSettings:
    """Size and seeds of the experiments (the world itself is GreenhouseConfig).

    Tests pass smaller values so the whole suite can be smoke-tested quickly.
    """

    start_states: tuple[State, ...] = tuple(all_states())
    base_seed: int = 0
    edge_case_seeds: int = 100                 # E2: repeats for the random agent
    removal_percents: tuple[int, ...] = tuple(range(0, 100, 10))   # E3
    removal_seeds: int = 5                     # E3: different random deletions
    noise_probs: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5)     # E6
    noise_seeds: int = 100                     # E6: episodes per setting
    max_zones: int = 4                         # E7
    measured_zones: int = 2                    # E7: larger tables are extrapolated
    resolution_levels: tuple[int, ...] = tuple(range(3, 11))       # E7
    sequence_lengths: tuple[int, ...] = (1, 2, 3, 6, 12, 24, 48)   # E7


@dataclass(frozen=True)
class OutputDirs:
    """Where CSV/JSON results and PNG figures are written."""

    results: Path = Path("results")
    figures: Path = Path("figures")


# ---------------------------------------------------------------------------
# Shared helpers: running agents
# ---------------------------------------------------------------------------


def make_agent(name: str, tables: Tables, seed: int = 0) -> BaseAgent:
    """Create a fresh agent by name.

    Args:
        name: a key of ``tables``, or "random" / "idle" for the baselines.
        tables: lookup tables by name.
        seed: only used by the random agent.
    """
    if name == "random":
        return RandomAgent(seed)
    if name == "idle":
        return IdleAgent()
    return TableDrivenAgent(tables[name])


def default_env(start_state: State, _seed: int) -> GreenhouseEnvironment:
    """Create the normal world: fully observable and deterministic."""
    return GreenhouseEnvironment(start_state=start_state)


def evaluate(agent_name: str, tables: Tables, episodes: Iterable[tuple[State, int]],
             env_factory: EnvFactory = default_env) -> Row:
    """Run an agent over many episodes and average the performance measure.

    Args:
        agent_name: see make_agent().
        tables: lookup tables by name.
        episodes: (start state, seed) pairs, one episode each.
        env_factory: builds the environment for each episode.

    Returns:
        Episode count, survival %, mean health % (of the full episode), mean
        score, mean steps, and table misses as a % of all decisions.
    """
    results, healths = [], []
    for start_state, seed in episodes:
        env = env_factory(start_state, seed)
        result = run_episode(env, make_agent(agent_name, tables, seed))
        results.append(result)
        healths.append(100.0 * result["healthy_ticks"] / env.config.episode_length)
    total_steps = sum(r["steps"] for r in results)
    return {
        "episodes": len(results),
        "survival_percent": round(100.0 * mean(r["survived"] for r in results), 2),
        "mean_health_percent": round(mean(healths), 2),
        "mean_score": round(mean(r["score"] for r in results), 2),
        "mean_steps": round(mean(r["steps"] for r in results), 2),
        "miss_percent": round(100.0 * sum(r["table_misses"] for r in results) / total_steps, 2),
    }


def episodes_from_all_starts(settings: ExperimentSettings) -> list[tuple[State, int]]:
    """Pair every start state with its own fixed seed."""
    return [(state, settings.base_seed + i) for i, state in enumerate(settings.start_states)]


# ---------------------------------------------------------------------------
# Shared helpers: files and charts
# ---------------------------------------------------------------------------

# One fixed colour per entity, so an agent looks the same in every figure.
# The order is a colour-blind-checked palette; markers are a second cue.
AGENT_STYLE = {
    "rule_based": ("Rule-based table", "#257de0", "o"),
    "offline_search": ("Offline-search table", "#f47230", "s"),
    "random": ("Random agent", "#00b894", "^"),
    "idle": ("Idle agent", "#f2a600", "D"),
}
NOISE_STYLE = {
    "heatwave": ("Heatwaves", "#ee7fac", "o"),
    "pump_failure": ("Pump failures", "#008a17", "s"),
    "both": ("Both", "#6a4ce2", "^"),
}
INK, MUTED_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED_INK,
    "axes.edgecolor": AXIS, "xtick.color": MUTED_INK, "ytick.color": MUTED_INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlesize": 10, "figure.titlesize": 12, "lines.linewidth": 2,
    "lines.markersize": 7, "legend.frameon": False,
})


def write_csv(rows: Sequence[Row], path: Path) -> None:
    """Write rows (dicts sharing the same keys) to a CSV file with a header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig: plt.Figure, title: str, path: Path) -> None:
    """Add the figure title, save as PNG at print resolution, and free memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, color=INK)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grouped_bars(ax: plt.Axes, groups: Sequence[str],
                 series: dict[str, Sequence[float]], ylabel: str) -> None:
    """Draw labelled bars, one group per category and one colour per agent.

    Args:
        ax: axes to draw on.
        groups: category names along the x axis.
        series: agent name -> one value per group.
        ylabel: y axis label, including the unit.
    """
    width = 0.8 / len(series)
    for i, (agent, values) in enumerate(series.items()):
        label, color, _marker = AGENT_STYLE[agent]
        centers = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        bars = ax.bar(centers, values, width * 0.9, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8, color=INK)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.margins(y=0.12)  # headroom so the value labels stay inside the axes


def shared_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    """Put one legend below all panels, since they share the same colours."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncols=len(labels))


# ---------------------------------------------------------------------------
# E1 - exhaustive test
# ---------------------------------------------------------------------------


def best_possible_play() -> tuple[dict[State, int], set[State]]:
    """Work out the limit of what ANY agent could achieve from each start.

    Solves the deterministic world exactly, backwards from the last tick
    (dynamic programming). The future depends only on the tick, the state and
    the current critical streak, so each such situation is solved once. This
    is not an agent: it knows the clock and plans a whole episode ahead,
    which a state -> action table cannot do. It is a yardstick that separates
    what the table gets wrong from what the world makes impossible.

    Returns:
        (most healthy ticks reachable from each start state,
         the start states from which the plant can be kept alive).
    """
    config = GreenhouseConfig()
    states = all_states()
    streaks = range(config.critical_ticks_to_death)
    # Value of a situation = (most healthy ticks still to come, can it survive?).
    # After the last tick nothing more is gained and the plant has made it.
    later = {(state, streak): (0, True) for state in states for streak in streaks}
    for tick in reversed(range(config.episode_length)):
        now = {}
        for state in states:
            env = GreenhouseEnvironment(config, state, start_tick=tick)
            # The critical streak changes what happens next, not which state
            # follows, so each action is simulated once for all streaks.
            outcomes = []
            for action in ACTIONS:
                child = env.clone()
                child.execute(action)
                outcomes.append((child.true_state(), child.is_healthy(), child.is_critical()))
            for streak in streaks:
                options = []
                for next_state, healthy, critical in outcomes:
                    next_streak = streak + 1 if critical else 0
                    if next_streak >= config.critical_ticks_to_death:
                        options.append((0, False))  # the plant dies here
                    else:
                        ticks, alive = later[(next_state, next_streak)]
                        options.append((ticks + healthy, alive))
                # Two separate questions, so each gets its own best action.
                now[(state, streak)] = (max(ticks for ticks, _ in options),
                                        any(alive for _, alive in options))
        later = now
    return ({state: later[(state, 0)][0] for state in states},
            {state for state in states if later[(state, 0)][1]})


def find_lost_starts(tables: Tables, settings: ExperimentSettings,
                     survivable: set[State]) -> list[Row]:
    """List every start where a table agent loses the plant, and if it was avoidable."""
    rows = []
    for name in TABLE_AGENTS:
        for state in settings.start_states:
            env = GreenhouseEnvironment(start_state=state)
            if not run_episode(env, make_agent(name, tables))["survived"]:
                rows.append({"agent": name, "start_state": "|".join(state),
                             "survivable_by_some_agent": state in survivable})
    return rows


def experiment_e1(tables: Tables, settings: ExperimentSettings, out: OutputDirs) -> list[Row]:
    """Run every agent from every start state: the baseline result.

    Because the world is small and deterministic, this is a complete test of
    the two table agents, not a sample. The manual table is left out: it
    senses only moisture and tank, so it has no row for any full state.
    """
    episodes = episodes_from_all_starts(settings)
    rows = [{"agent": name, **evaluate(name, tables, episodes)} for name in ALL_AGENTS]
    best_ticks, survivable = best_possible_play()
    lost = find_lost_starts(tables, settings, survivable)
    for row in rows:
        mine = [r for r in lost if r["agent"] == row["agent"]]
        is_table = row["agent"] in TABLE_AGENTS
        # Left blank for the baselines, which lose nearly everywhere.
        row["lost_starts"] = len(mine) if is_table else ""
        row["avoidable_losses"] = (sum(r["survivable_by_some_agent"] for r in mine)
                                   if is_table else "")
    # Upper bound row: only survival and health have a meaningful limit here.
    length = GreenhouseConfig().episode_length
    starts = settings.start_states
    best = {"agent": BEST_POSSIBLE, "episodes": len(starts),
            "survival_percent": round(100.0 * mean(s in survivable for s in starts), 2),
            "mean_health_percent": round(mean(100.0 * best_ticks[s] / length for s in starts), 2)}
    all_rows = rows + [{column: best.get(column, "") for column in rows[0]}]
    write_csv(all_rows, out.results / "e1_exhaustive.csv")
    if lost:
        write_csv(lost, out.results / "e1_lost_starts.csv")

    panels = (("survival_percent", "Survival (% of episodes)"),
              ("mean_health_percent", "Mean health (% of episode)"),
              ("mean_score", "Mean score (points)"))
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), layout="constrained")
    for ax, (column, label) in zip(axes, panels):
        for i, row in enumerate(rows):
            name, color, _marker = AGENT_STYLE[row["agent"]]
            bars = ax.bar(i, row[column], 0.6, color=color, label=name)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9, color=INK)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        if column in best:
            ax.axhline(best[column], color=MUTED_INK, linewidth=1.5, linestyle=(0, (6, 4)))
            ax.annotate(f"best possible {best[column]:.1f}", (len(rows) - 0.6, best[column]),
                        xytext=(0, -5), textcoords="offset points", ha="right", va="top",
                        fontsize=9, color=MUTED_INK)
        ax.set_xticks(range(len(rows)), ["Rule", "Search", "Random", "Idle"])
        ax.set_xlabel("Agent")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.margins(y=0.12)
    save_figure(fig, f"E1: performance over all {len(episodes)} start states",
                out.figures / "e1_exhaustive.png")
    return all_rows


# ---------------------------------------------------------------------------
# E2 - edge cases
# ---------------------------------------------------------------------------

def experiment_e2(tables: Tables, settings: ExperimentSettings, out: OutputDirs) -> list[Row]:
    """Run every agent from named extreme starts.

    The random agent is averaged over many seeds, since one lucky or unlucky
    run would say nothing; the other agents are deterministic, so one is enough.
    """
    rows = []
    for scenario, state in EDGE_CASES.items():
        for name in ALL_AGENTS:
            repeats = settings.edge_case_seeds if name == "random" else 1
            episodes = [(state, settings.base_seed + i) for i in range(repeats)]
            rows.append({"scenario": scenario, "start_state": "|".join(state),
                         "agent": name, **evaluate(name, tables, episodes)})
    write_csv(rows, out.results / "e2_edge_cases.csv")

    groups = [name.replace(", ", ",\n").replace(" at", "\nat") for name in EDGE_CASES]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    for ax, column, label in ((axes[0], "mean_steps", "Ticks survived (max 48)"),
                              (axes[1], "mean_health_percent", "Health (% of episode)")):
        series = {name: [r[column] for r in rows if r["agent"] == name] for name in ALL_AGENTS}
        grouped_bars(ax, groups, series, label)
    axes[1].set_xlabel("Start state")
    shared_legend(fig, axes[0])
    save_figure(fig, "E2: edge-case start states", out.figures / "e2_edge_cases.png")
    return rows


# ---------------------------------------------------------------------------
# E3 - missing table entries
# ---------------------------------------------------------------------------


def experiment_e3(tables: Tables, settings: ExperimentSettings, out: OutputDirs) -> list[Row]:
    """Delete 0-90% of the rows and measure the damage (one CSV row per seed)."""
    episodes = episodes_from_all_starts(settings)
    rows = []
    for name in TABLE_AGENTS:
        for percent in settings.removal_percents:
            for seed in range(settings.base_seed, settings.base_seed + settings.removal_seeds):
                damaged = {name: remove_rows(tables[name], percent, seed)}
                rows.append({"agent": name, "removed_percent": percent, "seed": seed,
                             "rows_left": len(damaged[name]),
                             **evaluate(name, damaged, episodes)})
    write_csv(rows, out.results / "e3_missing_entries.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, column, label in ((axes[0], "survival_percent", "Survival (% of episodes)"),
                              (axes[1], "mean_health_percent", "Mean health (% of episode)")):
        for name in TABLE_AGENTS:
            legend, color, marker = AGENT_STYLE[name]
            by_percent = [[r[column] for r in rows
                           if r["agent"] == name and r["removed_percent"] == p]
                          for p in settings.removal_percents]
            ax.plot(settings.removal_percents, [mean(v) for v in by_percent],
                    color=color, marker=marker, label=legend, clip_on=False)
            # Shade best-to-worst seed: which rows are lost matters too.
            ax.fill_between(settings.removal_percents, [min(v) for v in by_percent],
                            [max(v) for v in by_percent], color=color, alpha=0.12, linewidth=0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Table rows removed (%)")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    shared_legend(fig, axes[0])
    save_figure(fig, f"E3: missing table entries (mean of {settings.removal_seeds} seeds, "
                     "shading = min to max)", out.figures / "e3_missing_entries.png")
    return rows


# ---------------------------------------------------------------------------
# E4 - unseen sensor value
# ---------------------------------------------------------------------------


class UnseenValueEnvironment(GreenhouseEnvironment):
    """Greenhouse whose temperature sensor can report "FREEZING".

    The table was built before this reading existed, so no row contains it.
    The world itself is unchanged; only the percept differs.
    """

    NEW_READING = "FREEZING"

    def __init__(self, start_state: State, replaced: tuple[str, ...]) -> None:
        """Args: start_state; replaced = true readings reported as FREEZING."""
        self.replaced = replaced
        super().__init__(start_state=start_state)

    def percept(self) -> State:
        """Return the percept with the chosen temperature readings replaced."""
        moisture, temperature, humidity, time_of_day, tank = super().percept()
        if temperature in self.replaced:
            temperature = self.NEW_READING
        return (moisture, temperature, humidity, time_of_day, tank)


# Scenario name -> which true temperature readings come out as FREEZING.
UNSEEN_SCENARIOS: dict[str, tuple[str, ...]] = {
    "Normal sensor": (),
    "COLD reads FREEZING": ("COLD",),
    "Always FREEZING": ("COLD", "GOOD", "WARM", "HOT"),
}


def experiment_e4(tables: Tables, settings: ExperimentSettings, out: OutputDirs) -> list[Row]:
    """Show that a table cannot generalise to a reading it has never seen.

    A person would treat FREEZING like a worse COLD; the table only has exact
    matches, so the agent falls back to IDLE.
    """
    episodes = episodes_from_all_starts(settings)
    rows = []
    for scenario, replaced in UNSEEN_SCENARIOS.items():
        def factory(state: State, _seed: int, replaced: tuple[str, ...] = replaced
                    ) -> GreenhouseEnvironment:
            return UnseenValueEnvironment(state, replaced)
        for name in TABLE_AGENTS:
            rows.append({"scenario": scenario, "agent": name,
                         **evaluate(name, tables, episodes, factory)})
    write_csv(rows, out.results / "e4_unseen_value.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    groups = [name.replace(" ", "\n", 1) for name in UNSEEN_SCENARIOS]
    for ax, column, label in ((axes[0], "miss_percent", "Table misses (% of decisions)"),
                              (axes[1], "survival_percent", "Survival (% of episodes)")):
        series = {name: [r[column] for r in rows if r["agent"] == name] for name in TABLE_AGENTS}
        grouped_bars(ax, groups, series, label)
        ax.set_xlabel("Temperature sensor")
    shared_legend(fig, axes[0])
    save_figure(fig, "E4: a sensor value the table has never seen",
                out.figures / "e4_unseen_value.png")
    return rows


# ---------------------------------------------------------------------------
# E5 - partial observability
# ---------------------------------------------------------------------------


def experiment_e5(tables: Tables, settings: ExperimentSettings, out: OutputDirs) -> list[Row]:
    """Compare full observability with a humidity sensor stuck on GOOD.

    There are no table misses here: every percept is a valid row, just the
    wrong one, so the agent fails without any sign that something is wrong.
    """
    episodes = episodes_from_all_starts(settings)
    rows = []
    for mode in ("full", "broken_humidity_sensor"):
        def factory(state: State, _seed: int, mode: str = mode) -> GreenhouseEnvironment:
            return GreenhouseEnvironment(start_state=state, observability=mode)
        for name in TABLE_AGENTS:
            rows.append({"observability": mode, "agent": name,
                         **evaluate(name, tables, episodes, factory)})
    write_csv(rows, out.results / "e5_partial_observability.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, column, label in ((axes[0], "survival_percent", "Survival (% of episodes)"),
                              (axes[1], "mean_health_percent", "Mean health (% of episode)")):
        series = {name: [r[column] for r in rows if r["agent"] == name] for name in TABLE_AGENTS}
        grouped_bars(ax, ["Working", "Stuck on GOOD"], series, label)
        ax.set_xlabel("Humidity sensor")
    shared_legend(fig, axes[0])
    save_figure(fig, "E5: partial observability (broken humidity sensor)",
                out.figures / "e5_partial_observability.png")
    return rows


# ---------------------------------------------------------------------------
# E6 - non-determinism
# ---------------------------------------------------------------------------


def experiment_e6(tables: Tables, settings: ExperimentSettings, out: OutputDirs) -> list[Row]:
    """Add random heatwaves and/or pump failures with growing probability.

    Every episode starts from the all-GOOD state, so the seed (the luck) is
    the only thing that varies between episodes of one setting.
    """
    episodes = [(DEFAULT_START_STATE, settings.base_seed + i)
                for i in range(settings.noise_seeds)]
    rows = []
    for noise, prob, name in product(NOISE_STYLE, settings.noise_probs, TABLE_AGENTS):
        def factory(state: State, seed: int, noise: str = noise, prob: float = prob
                    ) -> GreenhouseEnvironment:
            return GreenhouseEnvironment(
                start_state=state, seed=seed,
                weather_event_prob=prob if noise in ("heatwave", "both") else 0.0,
                pump_failure_prob=prob if noise in ("pump_failure", "both") else 0.0)
        rows.append({"noise": noise, "probability": prob, "agent": name,
                     **evaluate(name, tables, episodes, factory)})
    write_csv(rows, out.results / "e6_non_determinism.csv")

    metrics = (("survival_percent", "Survival (% of episodes)"),
               ("mean_health_percent", "Mean health (% of episode)"))
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained",
                             sharex=True, sharey="row")
    for (r, (column, label)), (c, name) in product(enumerate(metrics), enumerate(TABLE_AGENTS)):
        ax = axes[r][c]
        for noise, (legend, color, marker) in NOISE_STYLE.items():
            ax.plot(settings.noise_probs,
                    [row[column] for row in rows if row["noise"] == noise and row["agent"] == name],
                    color=color, marker=marker, label=legend, clip_on=False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        if r == 0:
            ax.set_title(AGENT_STYLE[name][0], color=INK)
        else:
            ax.set_xlabel("Probability per tick")
        if c == 0:
            ax.set_ylabel(label)
    # Only after every panel is drawn: the panels of a row share one y axis, and
    # fixing it earlier would cut off the panel with the larger values.
    for ax in axes[:, 0]:
        ax.set_ylim(bottom=0)
    shared_legend(fig, axes[0][0])
    save_figure(fig, f"E6: non-determinism ({settings.noise_seeds} seeded episodes per point)",
                out.figures / "e6_non_determinism.png")
    return rows


# ---------------------------------------------------------------------------
# E7 - state-space explosion
# ---------------------------------------------------------------------------


def multi_zone_table(zones: int) -> LookupTable:
    """Build a real joint rule-based table for several greenhouse zones.

    The joint state is every zone's state side by side and the joint action
    is one action per zone, so the table has 288 ** zones rows.
    """
    single = list(rule_based_table().items())
    return {sum((state for state, _ in combo), ()): "+".join(action for _, action in combo)
            for combo in product(single, repeat=zones)}


def measure_multi_zone(zones: int) -> tuple[int, float, int]:
    """Generate and save a multi-zone table; return (rows, seconds, JSON bytes)."""
    table, seconds = timed_generation(lambda: multi_zone_table(zones))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "zones.json"
        save_table(table, path)
        return len(table), seconds, path.stat().st_size


def experiment_e7(settings: ExperimentSettings, out: OutputDirs) -> list[Row]:
    """Work out how the table grows along three directions.

        zones       288 ** z rows; small z measured, the rest extrapolated from
                    the time and bytes per row of the largest measured table
        resolution  n ** 5 rows if each of the five sensors had n levels
        sequence    sum of 288 ** t for t = 1..T: the table needed if the agent
                    looked up its whole percept history (the textbook version)

    Times depend on the computer; row counts are exact.
    """
    states = len(all_states())
    rows: list[Row] = []

    def add(dimension: str, size: int, count: int, basis: str,
            seconds: float | str = "", json_bytes: float | str = "") -> None:
        rows.append({"dimension": dimension, "size": size, "table_rows": count,
                     "log10_rows": round(math.log10(count), 2), "basis": basis,
                     "generation_seconds": seconds, "json_bytes": json_bytes})

    for zones in range(1, settings.max_zones + 1):
        if zones <= settings.measured_zones:
            count, seconds, size = measure_multi_zone(zones)
            per_row = (seconds / count, size / count)
            add("zones", zones, count, "measured", round(seconds, 6), size)
        else:
            count = states ** zones
            add("zones", zones, count, "extrapolated",
                round(count * per_row[0], 1), round(count * per_row[1]))
    for levels in settings.resolution_levels:
        add("resolution", levels, levels ** 5, "calculated")
    for length in settings.sequence_lengths:
        add("sequence", length, sum(states ** t for t in range(1, length + 1)), "calculated")
    write_csv(rows, out.results / "e7_state_explosion.csv")

    panels = (("zones", "Greenhouse zones", "More zones"),
              ("resolution", "Levels per sensor", "Finer sensors"),
              ("sequence", "Percept sequence length (ticks)", "Remembering history"))
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6), layout="constrained")
    for ax, (dimension, xlabel, title) in zip(axes, panels):
        points = [(r["size"], r["table_rows"]) for r in rows if r["dimension"] == dimension]
        xs, ys = [p[0] for p in points], [float(p[1]) for p in points]
        ax.plot(xs, ys, color=AGENT_STYLE["rule_based"][1], marker="o")
        ax.set_yscale("log")
        ax.annotate(f"$10^{{{math.log10(ys[-1]):.1f}}}$", (xs[-1], ys[-1]), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", color=INK)
        ax.set_title(title, color=INK)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    axes[0].set_xticks(range(1, settings.max_zones + 1))
    axes[0].set_ylabel("Table rows (log scale)")
    save_figure(fig, "E7: state-space explosion (y scales differ between panels)",
                out.figures / "e7_state_explosion.png")
    return rows


# ---------------------------------------------------------------------------
# Running everything
# ---------------------------------------------------------------------------


def pick(rows: Sequence[Row], **conditions: Any) -> list[Row]:
    """Return the rows whose columns equal all the given values."""
    return [r for r in rows if all(r[key] == value for key, value in conditions.items())]


def build_summary(e1: list[Row], e3: list[Row], e4: list[Row], e5: list[Row],
                  e6: list[Row], e7: list[Row], settings: ExperimentSettings) -> Row:
    """Collect the headline number(s) of each experiment for the report."""
    metrics = ("survival_percent", "mean_health_percent")

    def brief(rows: list[Row], extra: tuple[str, ...] = ()) -> Row:
        return {m: round(mean(r[m] for r in rows), 2) for m in metrics + extra}

    worst_removal = max(settings.removal_percents)
    worst_prob = max(settings.noise_probs)
    return {
        "episode_length": GreenhouseConfig().episode_length,
        "start_states": len(settings.start_states),
        "e1": {r["agent"]: {k: v for k, v in r.items() if k != "agent"} for r in e1},
        "e3": {name: {f"{p}%_removed": brief(pick(e3, agent=name, removed_percent=p))
                      for p in (0, 50, worst_removal) if p in settings.removal_percents}
               for name in TABLE_AGENTS},
        "e4": {s: {name: brief(pick(e4, scenario=s, agent=name), ("miss_percent",))
                   for name in TABLE_AGENTS} for s in UNSEEN_SCENARIOS},
        "e5": {mode: {name: brief(pick(e5, observability=mode, agent=name))
                      for name in TABLE_AGENTS} for mode in ("full", "broken_humidity_sensor")},
        "e6": {noise: {name: {f"p={p}": brief(pick(e6, noise=noise, agent=name, probability=p))
                              for p in (0.0, worst_prob)} for name in TABLE_AGENTS}
               for noise in NOISE_STYLE},
        "e7": {dim: {str(r["size"]): {"log10_rows": r["log10_rows"],
                                      "generation_seconds": r["generation_seconds"],
                                      "json_bytes": r["json_bytes"]}
                     for r in pick(e7, dimension=dim)}
               for dim in ("zones", "resolution", "sequence")},
    }


def run_all(tables: Tables | None = None, settings: ExperimentSettings | None = None,
            out: OutputDirs | None = None) -> Row:
    """Run E1-E7, write every CSV and figure plus summary.json.

    Args:
        tables: lookup tables by name; None regenerates them into tables/ first,
            so results can never come from tables older than the code.
        settings: experiment sizes and seeds; defaults to the full versions.
        out: output folders; defaults to results/ and figures/.

    Returns:
        The summary that was written to summary.json.
    """
    settings = settings or ExperimentSettings()
    out = out or OutputDirs()
    if tables is None:
        print("Regenerating lookup tables ...", flush=True)
        paths = {s["name"]: s["path"] for s in generate_all_tables()}
        tables = {name: load_table(paths[name]) for name in TABLE_AGENTS}

    results = {}
    for name, experiment in (("e1", experiment_e1), ("e2", experiment_e2),
                             ("e3", experiment_e3), ("e4", experiment_e4),
                             ("e5", experiment_e5), ("e6", experiment_e6)):
        start = time.perf_counter()
        results[name] = experiment(tables, settings, out)
        print(f"{name.upper()} done in {time.perf_counter() - start:.1f} s", flush=True)
    results["e7"] = experiment_e7(settings, out)
    print("E7 done", flush=True)

    summary = build_summary(results["e1"], results["e3"], results["e4"], results["e5"],
                            results["e6"], results["e7"], settings)
    (out.results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                              encoding="utf-8")
    return summary


def print_summary(summary: Row) -> None:
    """Print the headline numbers as short text tables."""
    def line(label: str, row: Row) -> None:
        print(f"  {label:<48} survival {row['survival_percent']:6.1f}%   "
              f"health {row['mean_health_percent']:5.1f}%")

    print(f"\nE1 all {summary['start_states']} start states")
    for agent, row in summary["e1"].items():
        line(agent, row)
    for key, title in (("e3", "E3 missing rows"), ("e4", "E4 unseen value"),
                       ("e5", "E5 humidity sensor")):
        print(title)
        for outer, inner in summary[key].items():
            for name, row in inner.items():
                line(f"{outer} / {name}", row)
    print("E6 non-determinism")
    for noise, agents in summary["e6"].items():
        for agent, probs in agents.items():
            for prob, row in probs.items():
                line(f"{noise} / {agent} / {prob}", row)
    print("E7 table rows (powers of ten)")
    for dimension, sizes in summary["e7"].items():
        print(f"  {dimension:<11} " + ", ".join(f"{size}: 10^{row['log10_rows']}"
                                                for size, row in sizes.items()))
