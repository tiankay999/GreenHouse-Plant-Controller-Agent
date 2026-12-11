"""The table-driven agent and the baseline agents it is compared against.

Role in the agent architecture: **agent**, made of

    sensors        perceive(percept)      store what the environment shows
    agent program  decide_action()        look the state up in the table
    actuators      execute_action(action) send the action to the environment

TableDrivenAgent does **no reasoning at run time**: its whole "intelligence"
is the lookup table built in advance by table_generator.py. A state that is
missing from the table falls back to the default action IDLE and is counted
as a table miss. The agent never crashes on an unknown state, which lets the
limitation experiments measure what happens when the table is incomplete.

RandomAgent and IdleAgent share the same interface. They are the baselines
that show how much the table is actually worth.
"""

from __future__ import annotations

import random
from typing import Protocol

from greenhouse_env import ACTIONS

DEFAULT_ACTION = "IDLE"   # what the agent does when its table has no answer


class Environment(Protocol):
    """The part of GreenhouseEnvironment the agent's actuators need."""

    def execute(self, action: str) -> None:
        """Apply an action to the world."""


class BaseAgent:
    """Shared sensor and actuator code for every agent in this project.

    Subclasses only differ in their agent program, decide_action().
    """

    def __init__(self) -> None:
        """Start with no percepts and no environment connected."""
        self.percept_history: list[tuple[str, ...]] = []
        self.current_state: tuple[str, ...] | None = None
        self.environment: Environment | None = None
        self.last_action: str | None = None
        self.table_misses = 0   # stays 0 for agents without a table

    def connect(self, environment: Environment) -> None:
        """Attach the agent's actuators to an environment.

        Args:
            environment: the world that execute_action() will act on.
        """
        self.environment = environment

    def perceive(self, percept: tuple[str, ...]) -> None:
        """Sensors: record the latest percept and make it the current state.

        The greenhouse is fully observable, so the percept *is* the state
        and no memory of earlier percepts is needed to decide. The history
        is kept only so runs can be inspected afterwards.

        Args:
            percept: the 5-tuple of sensor names from environment.percept().
        """
        self.current_state = tuple(percept)
        self.percept_history.append(self.current_state)

    def decide_action(self) -> str:
        """Agent program: choose an action for the current state."""
        raise NotImplementedError

    def execute_action(self, action: str) -> None:
        """Actuators: carry out the action in the connected environment.

        Args:
            action: one of ACTIONS.

        Raises:
            RuntimeError: if connect() has not been called.
        """
        if self.environment is None:
            raise RuntimeError("agent is not connected to an environment; call connect(env)")
        self.last_action = action
        self.environment.execute(action)


class TableDrivenAgent(BaseAgent):
    """An agent whose behaviour is entirely a lookup table: state -> action.

    Attributes:
        lookup_table: dict mapping a state tuple to an action name.
        percept_history: every percept received, in order.
        current_state: the latest percept (the state used for lookup).
        lookups: number of times decide_action() consulted the table.
        table_misses: lookups whose state was not in the table.
    """

    def __init__(self, lookup_table: dict[tuple[str, ...], str]) -> None:
        """Create the agent around a ready-made lookup table.

        Args:
            lookup_table: dict mapping state tuples to action names, e.g. from
                table_generator.load_table("tables/rule_based.json").
        """
        super().__init__()
        self.lookup_table = lookup_table
        self.lookups = 0

    def perceive(self, percept: tuple[str, ...]) -> None:
        """Sensors: store the percept as the current state (see BaseAgent.perceive)."""
        super().perceive(percept)

    def decide_action(self) -> str:
        """Agent program: look the current state up in the table.

        This is the whole decision process: one dictionary lookup, with no
        reasoning, search or learning at run time.

        Returns:
            The action stored for the current state, or DEFAULT_ACTION
            ("IDLE") if the state is missing from the table (including when
            nothing has been perceived yet). Each miss adds 1 to table_misses.
        """
        self.lookups += 1
        action = self.lookup_table.get(self.current_state) if self.current_state else None
        if action is None:
            # Unknown state: a table-driven agent has no way to work out an
            # answer, so it falls back to a safe default instead of crashing.
            self.table_misses += 1
            return DEFAULT_ACTION
        return action

    def execute_action(self, action: str) -> None:
        """Actuators: send the chosen action to the environment (see BaseAgent)."""
        super().execute_action(action)


class RandomAgent(BaseAgent):
    """Baseline that ignores its percepts and picks a random action each tick."""

    def __init__(self, seed: int | None = None) -> None:
        """Create the agent with its own seeded random generator.

        Args:
            seed: seed for reproducible choices (a private random.Random,
                never the global random module).
        """
        super().__init__()
        self.rng = random.Random(seed)

    def decide_action(self) -> str:
        """Return a uniformly random action from ACTIONS."""
        return self.rng.choice(ACTIONS)


class IdleAgent(BaseAgent):
    """Baseline that never acts: shows what the drift alone does to the plant."""

    def decide_action(self) -> str:
        """Return "IDLE" every tick."""
        return DEFAULT_ACTION
