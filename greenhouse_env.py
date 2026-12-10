"""Greenhouse environment simulator: the world the agent lives in.

Role in the agent architecture: **environment**. It holds the true world
state (soil moisture, temperature, humidity, time of day, water tank),
produces percepts for the agent's sensors, applies the agent's actions
(its actuators), runs the natural drift of the climate, and reports the
performance measure.

The environment is small, fully observable and deterministic by default:
    - 5 discrete sensors -> 4 x 4 x 3 x 2 x 3 = 288 possible states
    - 6 actions: WATER, VENT, HEAT, MIST, REFILL, IDLE
    - natural drift follows a fixed schedule driven by a tick counter
      (1 tick = 1 hour, one episode = 48 ticks = 2 days)

Randomness exists only as switchable options used by the limitation
experiments (random heatwaves and pump failures). It always comes from a
seeded ``random.Random(seed)`` owned by the environment, never from the
global ``random`` module, so every run can be reproduced exactly.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from enum import IntEnum
from typing import Type

# ---------------------------------------------------------------------------
# Sensor levels
# ---------------------------------------------------------------------------
# IntEnum gives every reading a name (used in the lookup-table keys) and an
# ordered integer value, so "moisture + 2" or "temperature - 1" is plain
# arithmetic followed by clamping to the valid range.


class Moisture(IntEnum):
    """Soil moisture reading, from driest to wettest."""

    VERY_DRY = 0
    DRY = 1
    GOOD = 2
    WET = 3


class Temperature(IntEnum):
    """Air temperature reading, from coldest to hottest."""

    COLD = 0
    GOOD = 1
    WARM = 2
    HOT = 3


class Humidity(IntEnum):
    """Air humidity reading."""

    LOW = 0
    GOOD = 1
    HIGH = 2


class TimeOfDay(IntEnum):
    """Day/night phase. Drift behaves differently in each phase."""

    DAY = 0
    NIGHT = 1


class Tank(IntEnum):
    """Water tank level. WATER and MIST each use one level."""

    EMPTY = 0
    LOW = 1
    FULL = 2


# The order of the sensors inside a state tuple. Every percept, lookup-table
# key and start state uses this order.
SENSORS: tuple[Type[IntEnum], ...] = (Moisture, Temperature, Humidity, TimeOfDay, Tank)

# The six actuator commands the agent can issue. This fixed order is also
# used as the tie-break order by the offline search in table_generator.py.
ACTIONS: tuple[str, ...] = ("WATER", "VENT", "HEAT", "MIST", "REFILL", "IDLE")

# Valid values for the observability option.
OBSERVABILITY_MODES: tuple[str, ...] = ("full", "broken_humidity_sensor")

# A state is a 5-tuple of sensor names, e.g. ("DRY", "HOT", "LOW", "DAY", "FULL").
State = tuple[str, str, str, str, str]

DEFAULT_START_STATE: State = ("GOOD", "GOOD", "GOOD", "DAY", "FULL")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GreenhouseConfig:
    """Every tunable number of the simulation, kept in one place.

    Keeping all constants here (instead of scattered through the code)
    means experiments can change one value without editing logic, and a
    marker can see the whole world model at a glance. The class is frozen
    so a config cannot change halfway through an episode.

    Drift intervals are measured in ticks. An interval of 0 switches that
    drift off, which unit tests use to check action effects in isolation.
    """

    # --- Episode and clock ---------------------------------------------
    episode_length: int = 48          # ticks per episode (48 hours = 2 days)
    day_length_ticks: int = 6         # DAY/NIGHT flips after this many ticks

    # --- Natural drift (deterministic schedule) -------------------------
    moisture_drop_interval_day: int = 3     # soil dries one step every N ticks by day
    moisture_drop_interval_night: int = 6   # ...and more slowly at night
    temp_rise_interval_day: int = 2         # sun heats the air 1 level every N ticks
    temp_fall_interval_night: int = 3       # air cools 1 level every N ticks at night
    humidity_drop_interval_day: int = 4     # air dries 1 level every N ticks by day
    drift_step: int = 1                     # levels changed by one drift event

    # --- Action effects (in sensor levels) ------------------------------
    water_moisture_gain: int = 2
    vent_temp_drop: int = 1
    vent_humidity_drop: int = 1
    heat_temp_gain: int = 1
    mist_humidity_gain: int = 1
    tank_levels_per_use: int = 1      # tank levels used by one WATER or MIST

    # --- Resource costs (feed the performance measure) ------------------
    water_cost_water: int = 1         # water units per successful WATER
    water_cost_mist: int = 1          # water units per successful MIST
    water_cost_refill: int = 3        # water units per REFILL
    energy_cost_heat: int = 2
    energy_cost_vent: int = 1
    energy_cost_mist: int = 1         # charged even if the tank is empty: the pump ran

    # --- Performance measure --------------------------------------------
    healthy_tick_reward: int = 10     # score points per healthy tick
    critical_ticks_to_death: int = 3  # consecutive critical ticks that kill the plant

    # --- Non-determinism options (only used when their probability > 0) --
    heatwave_temp_gain: int = 1       # extra temperature rise during a heatwave tick

    # --- Offline search (used by table_generator.offline_search_table) ---
    # These shape how the search *scores* imagined futures; they are not part
    # of the world itself, but live here so every tunable number is in one place.
    search_depth: int = 3                 # length of the action sequences tried
    search_critical_penalty: int = 5      # score lost per critical tick in a sequence
    search_death_penalty: int = 1000      # score lost if a sequence kills the plant
    drift_cycle_ticks: int = 12           # ticks after which the drift schedule repeats

    def __post_init__(self) -> None:
        """Reject values that would make the simulation meaningless."""
        if self.episode_length <= 0:
            raise ValueError("episode_length must be positive")
        if self.day_length_ticks <= 0:
            raise ValueError("day_length_ticks must be positive")
        if self.critical_ticks_to_death <= 0:
            raise ValueError("critical_ticks_to_death must be positive")
        if self.search_depth <= 0 or self.drift_cycle_ticks <= 0:
            raise ValueError("search_depth and drift_cycle_ticks must be positive")
        intervals = (
            self.moisture_drop_interval_day,
            self.moisture_drop_interval_night,
            self.temp_rise_interval_day,
            self.temp_fall_interval_night,
            self.humidity_drop_interval_day,
        )
        if any(interval < 0 for interval in intervals):
            raise ValueError("drift intervals must be 0 (off) or positive")


# ---------------------------------------------------------------------------
# Helper functions (pure)
# ---------------------------------------------------------------------------


def clamp_level(enum_cls: Type[IntEnum], value: int) -> IntEnum:
    """Clamp an integer to the valid range of a sensor enum.

    Args:
        enum_cls: the sensor enum, e.g. Moisture.
        value: a possibly out-of-range level, e.g. GOOD + 2.

    Returns:
        The enum member closest to ``value`` within the enum's range.
        Real sensors saturate: soil cannot get wetter than WET.
    """
    lowest = min(enum_cls)
    highest = max(enum_cls)
    return enum_cls(max(int(lowest), min(int(highest), value)))


def parse_state(state: tuple[str, ...]) -> tuple[IntEnum, ...]:
    """Convert a 5-tuple of sensor names into enum members.

    Args:
        state: e.g. ("DRY", "HOT", "LOW", "DAY", "FULL").

    Returns:
        The matching tuple of enum members, in SENSORS order.

    Raises:
        ValueError: if the tuple has the wrong length or an unknown name.
    """
    if len(state) != len(SENSORS):
        raise ValueError(f"state must have {len(SENSORS)} readings, got {state!r}")
    members = []
    for enum_cls, name in zip(SENSORS, state):
        try:
            members.append(enum_cls[name])
        except KeyError:
            raise ValueError(f"unknown {enum_cls.__name__} reading {name!r}") from None
    return tuple(members)


# ---------------------------------------------------------------------------
# The environment
# ---------------------------------------------------------------------------


class GreenhouseEnvironment:
    """Simulated greenhouse that the table-driven agent controls.

    Responsibilities required by the spec:
        - initialise the world:        __init__ / reset()
        - provide percepts:            percept()
        - update the world on actions: execute(action)
        - report performance:          performance()

    One call to execute() is one tick (one hour) and runs, in order:
        1. apply the action's effect
        2. apply natural drift (and a heatwave, if that option is on)
        3. advance the clock (DAY/NIGHT flips every day_length_ticks)
        4. score the resulting state: healthy / critical, resource costs
    """

    def __init__(
        self,
        config: GreenhouseConfig | None = None,
        start_state: tuple[str, ...] | None = None,
        observability: str = "full",
        weather_event_prob: float = 0.0,
        pump_failure_prob: float = 0.0,
        seed: int | None = None,
        start_tick: int = 0,
    ) -> None:
        """Create the environment and put it in its start state.

        Args:
            config: simulation constants; defaults to GreenhouseConfig().
            start_state: 5-tuple of sensor names; defaults to all GOOD, DAY, FULL.
            observability: "full" (true readings) or "broken_humidity_sensor"
                (the humidity sensor is stuck reading GOOD).
            weather_event_prob: chance per tick of a heatwave (0 = never).
            pump_failure_prob: chance per tick that WATER/MIST fail (0 = never).
            seed: seed for this environment's private random generator.
            start_tick: clock value to start from (default 0). The offline
                search uses it to imagine a state at different hours of the
                drift schedule; normal episodes always start at 0.

        Raises:
            ValueError: on an unknown observability mode, a probability
                outside [0, 1], or an invalid start state.
        """
        if observability not in OBSERVABILITY_MODES:
            raise ValueError(f"observability must be one of {OBSERVABILITY_MODES}")
        for name, prob in (("weather_event_prob", weather_event_prob),
                           ("pump_failure_prob", pump_failure_prob)):
            if not 0.0 <= prob <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

        self.config = config if config is not None else GreenhouseConfig()
        self.start_state: State = tuple(start_state or DEFAULT_START_STATE)  # type: ignore[assignment]
        parse_state(self.start_state)  # validate early so a bad start fails here
        self.observability = observability
        self.weather_event_prob = weather_event_prob
        self.pump_failure_prob = pump_failure_prob
        self.seed = seed
        self.start_tick = start_tick
        self.reset()

    # ------------------------------------------------------------------
    # Initialise the world
    # ------------------------------------------------------------------

    def reset(self, start_state: tuple[str, ...] | None = None) -> None:
        """Return the world to a start state and clear all counters.

        The random generator is re-created from the same seed, so resetting
        and replaying the same actions reproduces the same episode exactly.

        Args:
            start_state: optional new start state; defaults to the one given
                to the constructor.

        Raises:
            ValueError: if start_tick is negative or not before the episode end.
        """
        if not 0 <= self.start_tick < self.config.episode_length:
            raise ValueError("start_tick must be in [0, episode_length)")
        if start_state is not None:
            parse_state(start_state)
            self.start_state = tuple(start_state)  # type: ignore[assignment]

        (self.moisture, self.temperature, self.humidity,
         self.time_of_day, self.tank) = parse_state(self.start_state)

        self.rng = random.Random(self.seed)
        self.tick = self.start_tick
        self.healthy_ticks = 0
        self.critical_ticks = 0         # total critical ticks in the episode
        self.critical_streak = 0        # consecutive critical ticks right now
        self.dead = False
        self.water_used = 0
        self.energy_used = 0
        self.last_action: str | None = None
        self.last_events: list[str] = []  # random events of the last tick, for traces

    def clone(self) -> "GreenhouseEnvironment":
        """Return an independent copy of the environment in its current state.

        The offline search imagines hundreds of thousands of futures, so
        this is a cheap shallow copy: every sensor reading and counter is an
        immutable value, so sharing them is safe. Only the mutable parts are
        copied: the event list, and the random generator when a
        non-determinism option is on (so the copy and the original do not
        consume each other's random numbers).

        Returns:
            A new GreenhouseEnvironment that evolves independently.
        """
        twin = copy.copy(self)
        twin.last_events = list(self.last_events)
        if self.weather_event_prob > 0 or self.pump_failure_prob > 0:
            twin.rng = random.Random()
            twin.rng.setstate(self.rng.getstate())
        return twin

    # ------------------------------------------------------------------
    # Provide percepts (the agent's sensors)
    # ------------------------------------------------------------------

    def true_state(self) -> State:
        """Return the real world state as a 5-tuple of names (ignores sensor faults)."""
        return (self.moisture.name, self.temperature.name, self.humidity.name,
                self.time_of_day.name, self.tank.name)

    def percept(self) -> State:
        """Return what the agent's sensors read this tick.

        With full observability this is the true state. With the broken
        humidity sensor, humidity always reads "GOOD" whatever the real
        air is like: the agent then cannot tell when it should MIST.

        Returns:
            A 5-tuple of sensor names, used directly as a lookup-table key.
        """
        moisture, temperature, humidity, time_of_day, tank = self.true_state()
        if self.observability == "broken_humidity_sensor":
            humidity = Humidity.GOOD.name
        return (moisture, temperature, humidity, time_of_day, tank)

    # ------------------------------------------------------------------
    # Update the world from an action (the agent's actuators)
    # ------------------------------------------------------------------

    def execute(self, action: str) -> None:
        """Run one tick: apply the action, drift, advance the clock, score.

        Args:
            action: one of ACTIONS.

        Raises:
            ValueError: if the action is not one of ACTIONS.
            RuntimeError: if the episode is already over (end reached or
                plant dead); this catches main-loop bugs early.
        """
        if action not in ACTIONS:
            raise ValueError(f"invalid action {action!r}; expected one of {ACTIONS}")
        if self.is_done():
            raise RuntimeError("episode is over; call reset() first")

        self.last_action = action
        self.last_events = []
        self._apply_action(action)
        self._apply_drift()
        self._advance_clock()
        self._update_health()

    def _apply_action(self, action: str) -> None:
        """Change the world according to the action and charge its costs."""
        cfg = self.config
        if action == "WATER":
            if self._pump_delivers():
                self.moisture = clamp_level(Moisture, self.moisture + cfg.water_moisture_gain)
                self._use_tank()
                self.water_used += cfg.water_cost_water
        elif action == "VENT":
            # Opening the vents swaps air with outside: cooler *and* drier.
            # This side effect is what makes the control problem interesting.
            self.temperature = clamp_level(Temperature, self.temperature - cfg.vent_temp_drop)
            self.humidity = clamp_level(Humidity, self.humidity - cfg.vent_humidity_drop)
            self.energy_used += cfg.energy_cost_vent
        elif action == "HEAT":
            self.temperature = clamp_level(Temperature, self.temperature + cfg.heat_temp_gain)
            self.energy_used += cfg.energy_cost_heat
        elif action == "MIST":
            # The mister's pump runs (and uses energy) even if no water comes out.
            self.energy_used += cfg.energy_cost_mist
            if self._pump_delivers():
                self.humidity = clamp_level(Humidity, self.humidity + cfg.mist_humidity_gain)
                self._use_tank()
                self.water_used += cfg.water_cost_mist
        elif action == "REFILL":
            # Flat cost even if the tank was already full, so a wasteful
            # refill is penalised by the performance measure.
            self.tank = Tank.FULL
            self.water_used += cfg.water_cost_refill
        # IDLE: deliberately does nothing and costs nothing.

    def _pump_delivers(self) -> bool:
        """Decide whether WATER/MIST actually moves water this tick.

        Fails if the tank is empty, or, when the pump-failure option is on,
        if a seeded random roll says the pump broke down this tick.
        """
        if self.pump_failure_prob > 0 and self.rng.random() < self.pump_failure_prob:
            self.last_events.append("pump_failure")
            return False
        return self.tank != Tank.EMPTY

    def _use_tank(self) -> None:
        """Lower the tank by one use (never below EMPTY)."""
        self.tank = clamp_level(Tank, self.tank - self.config.tank_levels_per_use)

    def _drift_due(self, interval: int) -> bool:
        """Return True if a drift with this interval happens at the end of this tick.

        Drift fires at the end of every ``interval``-th hour of the episode
        (hours 3, 6, 9, ... for interval 3). Using the tick counter instead
        of randomness keeps the world deterministic.
        """
        hours_elapsed = self.tick + 1
        return interval > 0 and hours_elapsed % interval == 0

    def _apply_drift(self) -> None:
        """Apply the natural, scheduled changes of the climate for this hour."""
        cfg = self.config
        if self.time_of_day == TimeOfDay.DAY:
            # By day the sun heats the air and dries the soil and the air.
            if self._drift_due(cfg.moisture_drop_interval_day):
                self.moisture = clamp_level(Moisture, self.moisture - cfg.drift_step)
            if self._drift_due(cfg.temp_rise_interval_day):
                self.temperature = clamp_level(Temperature, self.temperature + cfg.drift_step)
            if self._drift_due(cfg.humidity_drop_interval_day):
                self.humidity = clamp_level(Humidity, self.humidity - cfg.drift_step)
        else:
            # At night the soil dries slowly and the air cools.
            if self._drift_due(cfg.moisture_drop_interval_night):
                self.moisture = clamp_level(Moisture, self.moisture - cfg.drift_step)
            if self._drift_due(cfg.temp_fall_interval_night):
                self.temperature = clamp_level(Temperature, self.temperature - cfg.drift_step)

        # Optional non-determinism: a random heatwave on top of normal drift.
        if self.weather_event_prob > 0 and self.rng.random() < self.weather_event_prob:
            self.temperature = clamp_level(Temperature, self.temperature + cfg.heatwave_temp_gain)
            self.last_events.append("heatwave")

    def _advance_clock(self) -> None:
        """Move time forward one hour and flip DAY/NIGHT on schedule."""
        self.tick += 1
        if self.tick % self.config.day_length_ticks == 0:
            self.time_of_day = (TimeOfDay.NIGHT if self.time_of_day == TimeOfDay.DAY
                                else TimeOfDay.DAY)

    def _update_health(self) -> None:
        """Score the state reached at the end of this tick."""
        if self.is_healthy():
            self.healthy_ticks += 1
        if self.is_critical():
            self.critical_ticks += 1
            self.critical_streak += 1
        else:
            # Only *consecutive* critical ticks kill the plant; any break resets.
            self.critical_streak = 0
        if self.critical_streak >= self.config.critical_ticks_to_death:
            self.dead = True

    # ------------------------------------------------------------------
    # Report performance
    # ------------------------------------------------------------------

    def is_healthy(self) -> bool:
        """Return True if moisture, temperature and humidity are all GOOD."""
        return (self.moisture == Moisture.GOOD
                and self.temperature == Temperature.GOOD
                and self.humidity == Humidity.GOOD)

    def is_critical(self) -> bool:
        """Return True if the plant is in danger: VERY_DRY soil, COLD or HOT air."""
        return (self.moisture == Moisture.VERY_DRY
                or self.temperature in (Temperature.COLD, Temperature.HOT))

    def is_plant_dead(self) -> bool:
        """Return True once the plant has had too many consecutive critical ticks."""
        return self.dead

    def is_done(self) -> bool:
        """Return True when the episode is over (end reached or plant dead)."""
        return self.dead or self.tick >= self.config.episode_length

    def score(self) -> int:
        """Return the performance score: reward for healthy ticks minus resource use."""
        return (self.config.healthy_tick_reward * self.healthy_ticks
                - self.water_used - self.energy_used)

    def performance(self) -> dict[str, int | float | bool]:
        """Report the performance measure so far.

        Returns:
            A dict with:
                ticks           ticks simulated so far
                healthy_ticks   ticks with moisture, temperature, humidity all GOOD
                health_percent  healthy_ticks as a % of ticks simulated
                critical_ticks  total ticks in a critical state
                survived        False if the plant died
                water_used      water units used (WATER/MIST/REFILL)
                energy_used     energy units used (HEAT/VENT/MIST)
                score           healthy_tick_reward * healthy_ticks - water - energy
        """
        ticks_simulated = self.tick - self.start_tick
        health_percent = (100.0 * self.healthy_ticks / ticks_simulated
                          if ticks_simulated else 0.0)
        return {
            "ticks": ticks_simulated,
            "healthy_ticks": self.healthy_ticks,
            "health_percent": health_percent,
            "critical_ticks": self.critical_ticks,
            "survived": not self.dead,
            "water_used": self.water_used,
            "energy_used": self.energy_used,
            "score": self.score(),
        }

    def render_text(self) -> str:
        """Return a one-line, human-readable view of the world for text traces."""
        moisture, temperature, humidity, time_of_day, tank = self.true_state()
        status = "DEAD" if self.dead else ("healthy" if self.is_healthy() else
                                           ("CRITICAL" if self.is_critical() else "ok"))
        events = f" events={','.join(self.last_events)}" if self.last_events else ""
        return (f"t={self.tick:02d} {time_of_day:<5} | soil={moisture:<8} temp={temperature:<5} "
                f"hum={humidity:<4} tank={tank:<5} | {status:<8} | "
                f"water={self.water_used} energy={self.energy_used} score={self.score()}{events}")
