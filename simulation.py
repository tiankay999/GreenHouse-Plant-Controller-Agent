"""The main simulation loop that connects the agent to the environment.

Role in the agent architecture: **agent-environment loop**. Each tick:

    percept = environment.percept()      the environment shows its state
    agent.perceive(percept)              the agent's sensors read it
    action  = agent.decide_action()      the agent program looks it up
    agent.execute_action(action)         the actuators change the world

The loop stops at the end of the episode, when the plant dies, or after an
optional step limit, and returns the performance measure plus a full trace.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from agent import BaseAgent
from greenhouse_env import ACTIONS, DEFAULT_START_STATE, GreenhouseEnvironment, State

# Named start states, shared by experiment E2 and the GUI's preset list.
EDGE_CASES: dict[str, State] = {
    "All GOOD": DEFAULT_START_STATE,
    "Empty tank at night": ("GOOD", "GOOD", "GOOD", "NIGHT", "EMPTY"),
    "Fully critical, hot": ("VERY_DRY", "HOT", "LOW", "DAY", "EMPTY"),
    "Fully critical, cold": ("VERY_DRY", "COLD", "LOW", "NIGHT", "EMPTY"),
}


def run_episode(env: GreenhouseEnvironment, agent: BaseAgent,
                max_steps: int | None = None, verbose: bool = False) -> dict[str, Any]:
    """Run one episode of the agent in the environment.

    The environment is used as it is (call env.reset() first to start
    over), so callers control the start state and options.

    Args:
        env: the greenhouse to act in.
        agent: any agent with perceive / decide_action / execute_action.
        max_steps: optional limit on ticks; None runs to the episode end.
        verbose: if True, print one line per tick as it happens.

    Returns:
        A dict with:
            survived, health_percent, score, water_used, energy_used,
            healthy_ticks, critical_ticks   from env.performance()
            steps          ticks simulated in this call
            table_misses   lookups that missed the table (0 for baselines)
            action_counts  {action: times chosen} for every action
            trace          one dict per tick: tick, percept, action, miss,
                           state (true state after the tick), events, line
    """
    agent.connect(env)
    action_counts = Counter({action: 0 for action in ACTIONS})
    trace: list[dict[str, Any]] = []
    steps = 0

    while not env.is_done() and (max_steps is None or steps < max_steps):
        tick = env.tick
        misses_before = agent.table_misses

        # The four steps of the agent-environment cycle.
        percept = env.percept()
        agent.perceive(percept)
        action = agent.decide_action()
        agent.execute_action(action)

        steps += 1
        action_counts[action] += 1
        missed = agent.table_misses > misses_before
        line = env.render_text()
        trace.append({
            "tick": tick,
            "percept": percept,
            "action": action,
            "miss": missed,
            "state": env.true_state(),
            "events": list(env.last_events),
            "line": line,
        })
        if verbose:
            print(f"{action:<6} -> {line}{'  [TABLE MISS]' if missed else ''}")

    performance = env.performance()
    return {
        "survived": performance["survived"],
        "health_percent": performance["health_percent"],
        "score": performance["score"],
        "water_used": performance["water_used"],
        "energy_used": performance["energy_used"],
        "healthy_ticks": performance["healthy_ticks"],
        "critical_ticks": performance["critical_ticks"],
        "steps": steps,
        "table_misses": agent.table_misses,
        "action_counts": dict(action_counts),
        "trace": trace,
    }
