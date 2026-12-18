"""Tkinter dashboard that animates the agent running the greenhouse.

Role in the agent architecture: **visualisation only**. The module holds no
decision logic and no world rules of its own. It has two parts:

    GreenhouseSession  one running simulation plus the "break it" switches.
                       Uses the real environment, agent and main loop, and has
                       no Tkinter in it, so it can be unit-tested anywhere.
    Dashboard          the window: draws the session and handles the buttons.

Each animation frame calls simulation.run_episode(..., max_steps=1), so the
GUI runs exactly the same percept -> lookup -> action loop as the experiments.
Animation uses root.after() (Tkinter's own timer) instead of threads, because
Tkinter widgets may only be touched from the thread that created them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Type

try:
    import tkinter as tk
    from tkinter import ttk
except ImportError:  # Linux ships Tkinter separately; run_gui() explains the fix
    tk = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]

from agent import TableDrivenAgent
from greenhouse_env import (
    SENSORS,
    GreenhouseEnvironment,
    Humidity,
    Moisture,
    Tank,
    Temperature,
    TimeOfDay,
)
from simulation import EDGE_CASES, run_episode
from table_generator import TABLES_DIR, LookupTable, load_table, remove_rows

TABLE_NAMES = ("rule_based", "offline_search")


@dataclass(frozen=True)
class GuiSettings:
    """Tunable numbers of the dashboard (the world itself is GreenhouseConfig)."""

    rows_deleted_percent: int = 50    # "delete rows" switch
    heatwave_prob: float = 0.3        # "weather events" switch, chance per tick
    seed: int = 0                     # makes every demonstration repeatable
    min_speed: int = 1                # ticks per second
    max_speed: int = 10
    start_speed: int = 2


# ---------------------------------------------------------------------------
# The simulation behind the window (no Tkinter here)
# ---------------------------------------------------------------------------


class GreenhouseSession:
    """One simulation that can be stepped, reset and deliberately broken.

    The three switches take effect immediately, in the middle of an episode,
    so the viewer can watch a healthy run fall apart:
        rows_deleted   half of the table's rows are missing
        sensor_broken  humidity always reads GOOD
        weather_on     random heatwaves
    """

    def __init__(self, tables: dict[str, LookupTable],
                 settings: GuiSettings | None = None) -> None:
        """Create a session that starts from the first preset.

        Args:
            tables: the full lookup tables by name.
            settings: switch strengths and seed; defaults to GuiSettings().
        """
        self.tables = tables
        self.settings = settings or GuiSettings()
        self.table_name = next(iter(tables))
        self.preset = next(iter(EDGE_CASES))
        self.rows_deleted = False
        self.sensor_broken = False
        self.weather_on = False
        self.reset()

    def reset(self) -> None:
        """Start a new episode, keeping the chosen table, preset and switches."""
        self.env = GreenhouseEnvironment(start_state=EDGE_CASES[self.preset],
                                         seed=self.settings.seed)
        self.agent = TableDrivenAgent({})
        self.last_tick: dict[str, Any] | None = None
        self.apply_options()

    def apply_options(self) -> None:
        """Push the chosen table and switches into the running simulation."""
        table = self.tables[self.table_name]
        if self.rows_deleted:
            table = remove_rows(table, self.settings.rows_deleted_percent, self.settings.seed)
        self.agent.lookup_table = table
        self.env.observability = "broken_humidity_sensor" if self.sensor_broken else "full"
        self.env.weather_event_prob = self.settings.heatwave_prob if self.weather_on else 0.0

    def step(self) -> None:
        """Run one tick of the normal agent-environment loop (no-op when over)."""
        if not self.env.is_done():
            self.last_tick = run_episode(self.env, self.agent, max_steps=1)["trace"][0]

    def status_text(self) -> str:
        """Describe the plant in a few words, for the banner over the drawing."""
        if self.env.is_plant_dead():
            return f"The plant died at tick {self.env.tick}"
        if self.env.is_done():
            return "Episode complete: the plant survived"
        if self.env.is_critical():
            limit = self.env.config.critical_ticks_to_death
            if self.env.critical_streak:
                return (f"CRITICAL for {self.env.critical_streak} in a row "
                        f"(dies at {limit})")
            return "CRITICAL"
        return "Healthy" if self.env.is_healthy() else "Alive, but not healthy"


# ---------------------------------------------------------------------------
# Colours and drawing data
# ---------------------------------------------------------------------------

BACKGROUND, PANEL = "#f4f6f3", "#ffffff"
INK, MUTED_INK, TRACK = "#1f2a24", "#5f6b64", "#e2e7e2"
GOOD_COLOR, WARN_COLOR, BAD_COLOR, DEAD_COLOR = "#2f9e44", "#d98e04", "#d6453d", "#7a5c43"
WATER_COLOR, GLASS_COLOR = "#3b8fd4", "#9db8ad"
SKY = {TimeOfDay.DAY: "#cfe8f7", TimeOfDay.NIGHT: "#26324d"}
SOIL = {Moisture.VERY_DRY: "#c9a67c", Moisture.DRY: "#a47b52",
        Moisture.GOOD: "#74502f", Moisture.WET: "#4a3221"}
AIR = {Temperature.COLD: "#dbe9f8", Temperature.GOOD: "#eef7ee",
       Temperature.WARM: "#fdf0d8", Temperature.HOT: "#fbd9cc"}

# How each reading is coloured in the gauges. Only moisture, temperature and
# humidity are part of the health measure; the others are neutral.
DANGER_READINGS = {Moisture.VERY_DRY, Temperature.COLD, Temperature.HOT}
SENSOR_LABELS = ("Soil moisture", "Temperature", "Humidity", "Time of day", "Water tank")

CANVAS_WIDTH, CANVAS_HEIGHT = 540, 440
GROUND_Y = 360


def reading_color(level: IntEnum) -> str:
    """Return the gauge colour of a reading: good, off-target, dangerous or neutral."""
    if isinstance(level, (TimeOfDay, Tank)):
        return BAD_COLOR if level == Tank.EMPTY and isinstance(level, Tank) else WATER_COLOR
    if any(level is danger for danger in DANGER_READINGS):
        return BAD_COLOR
    return GOOD_COLOR if level.name == "GOOD" else WARN_COLOR


def plant_look(env: GreenhouseEnvironment) -> tuple[str, float]:
    """Return (leaf colour, droop from 0 upright to 1 collapsed) for the plant."""
    if env.is_plant_dead():
        return DEAD_COLOR, 1.0
    if env.is_critical():
        return "#c98a2b", 0.6
    if env.is_healthy():
        return GOOD_COLOR, 0.0
    return "#94ad3a", 0.25


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------


class Gauge:
    """One sensor row: name, a segmented bar with one block per level, reading."""

    HEIGHT, BAR_WIDTH = 14, 150

    def __init__(self, parent: "tk.Widget", row: int, label: str,
                 sensor: Type[IntEnum]) -> None:
        """Create the row's widgets inside a grid parent."""
        self.sensor = sensor
        tk.Label(parent, text=label, bg=PANEL, fg=MUTED_INK, anchor="w").grid(
            row=row, column=0, sticky="w", pady=4)
        self.bar = tk.Canvas(parent, width=self.BAR_WIDTH, height=self.HEIGHT, bg=PANEL,
                             highlightthickness=0)
        self.bar.grid(row=row, column=1, padx=10)
        self.value = tk.Label(parent, bg=PANEL, fg=INK, anchor="w", width=24)
        self.value.grid(row=row, column=2, sticky="w")

    def show(self, level: IntEnum, sensed: str) -> None:
        """Display the true level, and the sensor's claim where it differs."""
        self.bar.delete("all")
        count = len(self.sensor)
        width = self.BAR_WIDTH / count
        for i in range(count):
            fill = reading_color(level) if i <= level else TRACK
            self.bar.create_rectangle(i * width, 0, (i + 1) * width - 3, self.HEIGHT,
                                      fill=fill, outline="")
        text = level.name.replace("_", " ")
        if sensed != level.name:
            text += f"  (sensor says {sensed})"
        self.value.config(text=text, fg=BAD_COLOR if sensed != level.name else INK)


class Dashboard:
    """Builds the window, draws the session, and reacts to the controls."""

    def __init__(self, root: "tk.Tk", session: GreenhouseSession) -> None:
        """Build every widget and show the start state.

        Args:
            root: the Tk root window.
            session: the simulation to display and control.
        """
        self.root = root
        self.session = session
        self.timer: str | None = None   # id of the pending after() call while running

        root.title("Smart greenhouse: table-driven agent")
        root.configure(bg=BACKGROUND, padx=14, pady=14)
        root.resizable(False, False)
        self.canvas = tk.Canvas(root, width=CANVAS_WIDTH, height=CANVAS_HEIGHT,
                                highlightthickness=0)
        self.canvas.grid(row=0, column=0, rowspan=2, sticky="n", pady=(0, 10))
        self._build_sensors()
        self._build_decision()
        self._build_options()
        self._build_controls()
        self.refresh()

    # ----- building the widgets -------------------------------------------

    def _panel(self, title: str, row: int, full_width: bool = False) -> "tk.LabelFrame":
        """Create a titled panel, beside the drawing or across the whole window."""
        panel = tk.LabelFrame(self.root, text=title, bg=PANEL, fg=MUTED_INK, bd=1,
                              relief="solid", padx=12, pady=8)
        if full_width:
            panel.grid(row=row, column=0, columnspan=2, sticky="we")
        else:
            panel.grid(row=row, column=1, sticky="nsew", padx=(14, 0), pady=(0, 10))
        return panel

    def _build_sensors(self) -> None:
        """Create the five sensor gauges."""
        panel = self._panel("Sensors", 0)
        self.gauges = [Gauge(panel, row, label, sensor)
                       for row, (label, sensor) in enumerate(zip(SENSOR_LABELS, SENSORS))]

    def _build_decision(self) -> None:
        """Create the panel with the last table lookup and the running totals."""
        panel = self._panel("Table lookup", 1)
        self.decision_labels = {}
        for row, name in enumerate(("Looked up", "Action", "Tick", "Healthy ticks", "Score",
                                    "Table misses")):
            tk.Label(panel, text=name, bg=PANEL, fg=MUTED_INK, anchor="w").grid(
                row=row, column=0, sticky="w", pady=2, padx=(0, 14))
            value = tk.Label(panel, bg=PANEL, fg=INK, anchor="w", width=36)
            value.grid(row=row, column=1, sticky="w")
            self.decision_labels[name] = value
        self.decision_labels["Action"].config(font=("TkDefaultFont", 13, "bold"))

    def _build_options(self) -> None:
        """Create the "break it" switches."""
        panel = self._panel("Break it", 2, full_width=True)
        settings = self.session.settings
        switches = (
            ("rows_deleted", f"Delete {settings.rows_deleted_percent}% of the table rows"),
            ("sensor_broken", "Break the humidity sensor (always reads GOOD)"),
            ("weather_on", f"Random heatwaves ({settings.heatwave_prob:.0%} chance per tick)"),
        )
        self.switches = {}
        for column, (attribute, text) in enumerate(switches):
            variable = tk.BooleanVar(self.root, value=False)
            tk.Checkbutton(panel, text=text, variable=variable, bg=PANEL, fg=INK,
                           activebackground=PANEL, highlightthickness=0, anchor="w",
                           command=self.on_switch).grid(row=0, column=column, sticky="w",
                                                         padx=(0, 24))
            self.switches[attribute] = variable

    def _build_controls(self) -> None:
        """Create the buttons, the speed slider and the two drop-down lists."""
        bar = tk.Frame(self.root, bg=BACKGROUND)
        bar.grid(row=3, column=0, columnspan=2, sticky="we", pady=(8, 0))
        self.buttons = {}
        for name, command in (("Start", self.start), ("Pause", self.pause),
                              ("Step", self.step), ("Reset", self.reset)):
            button = ttk.Button(bar, text=name, command=command, width=7)
            button.pack(side="left", padx=(0, 6))
            self.buttons[name] = button

        settings = self.session.settings
        self.speed = tk.IntVar(self.root, value=settings.start_speed)
        tk.Label(bar, text="Ticks per second", bg=BACKGROUND, fg=MUTED_INK).pack(
            side="left", padx=(10, 4))
        tk.Scale(bar, from_=settings.min_speed, to=settings.max_speed, variable=self.speed,
                 orient="horizontal", length=120, bg=BACKGROUND, fg=INK,
                 highlightthickness=0).pack(side="left", pady=(0, 12))

        self.table_choice = self._dropdown(bar, "Table", list(self.session.tables),
                                           self.session.table_name, self.on_table)
        self.preset_choice = self._dropdown(bar, "Start state", list(EDGE_CASES),
                                            self.session.preset, self.on_preset)

    def _dropdown(self, parent: "tk.Widget", label: str, values: list[str], value: str,
                  command: Any) -> "ttk.Combobox":
        """Create a labelled read-only drop-down list."""
        tk.Label(parent, text=label, bg=BACKGROUND, fg=MUTED_INK).pack(side="left", padx=(16, 4))
        box = ttk.Combobox(parent, values=values, state="readonly",
                           width=max(len(v) for v in values))
        box.set(value)
        box.bind("<<ComboboxSelected>>", command)
        box.pack(side="left")
        return box

    # ----- controls ---------------------------------------------------------

    def start(self) -> None:
        """Start the animation (does nothing if it is already running)."""
        if self.timer is None:
            self._animate()

    def _animate(self) -> None:
        """Run one tick, then ask Tkinter to call this again after a short delay."""
        self.session.step()
        if self.session.env.is_done():
            self.timer = None
        else:
            # Read the slider every time, so speed changes apply at once.
            self.timer = self.root.after(round(1000 / self.speed.get()), self._animate)
        self.refresh()

    def pause(self) -> None:
        """Stop the animation and keep the current state."""
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.refresh()

    def step(self) -> None:
        """Pause and run exactly one tick."""
        self.pause()
        self.session.step()
        self.refresh()

    def reset(self) -> None:
        """Stop and return to the chosen start state; the switches stay as set."""
        self.pause()
        self.session.reset()
        self.refresh()

    def on_switch(self) -> None:
        """Copy the "break it" switches into the running session."""
        for attribute, variable in self.switches.items():
            setattr(self.session, attribute, variable.get())
        self.session.apply_options()
        self.refresh()

    def on_table(self, _event: Any = None) -> None:
        """Swap the agent's lookup table without restarting the episode."""
        self.session.table_name = self.table_choice.get()
        self.session.apply_options()
        self.refresh()

    def on_preset(self, _event: Any = None) -> None:
        """Change the start state, which means starting a new episode."""
        self.session.preset = self.preset_choice.get()
        self.reset()

    # ----- drawing ------------------------------------------------------------

    def refresh(self) -> None:
        """Redraw everything from the session's current state."""
        env, agent, last = self.session.env, self.session.agent, self.session.last_tick
        levels = (env.moisture, env.temperature, env.humidity, env.time_of_day, env.tank)
        for gauge, level, sensed in zip(self.gauges, levels, env.percept()):
            gauge.show(level, sensed)

        performance = env.performance()
        missed = bool(last and last["miss"])
        texts = {
            "Looked up": " | ".join(last["percept"]) if last else "press Start or Step",
            "Action": "-" if not last else last["action"] + (
                "  (not in table: default)" if missed else ""),
            "Tick": f"{env.tick} of {env.config.episode_length}",
            "Healthy ticks": f"{performance['healthy_ticks']} "
                             f"({performance['health_percent']:.0f}% so far)",
            "Score": str(performance["score"]),
            "Table misses": f"{agent.table_misses} of {agent.lookups} lookups "
                            f"({len(agent.lookup_table)} rows in table)",
        }
        for name, text in texts.items():
            self.decision_labels[name].config(text=text)
        self.decision_labels["Action"].config(fg=BAD_COLOR if missed else INK)

        # Grey out the buttons that would do nothing right now.
        running, done = self.timer is not None, env.is_done()
        self.buttons["Start"].config(state="disabled" if running or done else "normal")
        self.buttons["Pause"].config(state="normal" if running else "disabled")
        self.buttons["Step"].config(state="disabled" if done else "normal")
        self._draw_scene(env, last)

    def _draw_scene(self, env: GreenhouseEnvironment, last: dict[str, Any] | None) -> None:
        """Draw sky, greenhouse, soil, plant, tank, last action and status banner."""
        c = self.canvas
        c.delete("all")
        night = env.time_of_day == TimeOfDay.NIGHT
        c.configure(bg=SKY[env.time_of_day])
        self._draw_sky(night)

        # Greenhouse: the air tint follows the temperature.
        c.create_polygon(40, GROUND_Y, 40, 190, 210, 100, 380, 190, 380, GROUND_Y,
                         fill=AIR[env.temperature], outline=GLASS_COLOR, width=4)
        for x in (125, 295):
            c.create_line(x, 145, x, GROUND_Y, fill=GLASS_COLOR, width=1)
        c.create_line(40, 190, 380, 190, fill=GLASS_COLOR, width=1)

        c.create_rectangle(0, GROUND_Y + 28, CANVAS_WIDTH, CANVAS_HEIGHT, fill="#8aa67a",
                           outline="")
        c.create_rectangle(38, GROUND_Y, 382, GROUND_Y + 30, fill=SOIL[env.moisture], outline="")
        self._draw_humidity(env.humidity)
        self._draw_plant(*plant_look(env))
        self._draw_tank(env.tank)
        if last:
            self._draw_action(last)

        dead, critical = env.is_plant_dead(), env.is_critical()
        color = (DEAD_COLOR if dead else BAD_COLOR if critical
                 else GOOD_COLOR if env.is_healthy() else INK)
        c.create_rectangle(0, CANVAS_HEIGHT - 34, CANVAS_WIDTH, CANVAS_HEIGHT, fill=color,
                           outline="")
        c.create_text(CANVAS_WIDTH / 2, CANVAS_HEIGHT - 17, text=self.session.status_text(),
                      fill="white", font=("TkDefaultFont", 12, "bold"))

    def _draw_sky(self, night: bool) -> None:
        """Draw a moon and stars at night, a sun by day."""
        c, x, y = self.canvas, 470, 62
        if night:
            c.create_oval(x - 26, y - 26, x + 26, y + 26, fill="#f3efd2", outline="")
            c.create_oval(x - 10, y - 32, x + 38, y + 16, fill=SKY[TimeOfDay.NIGHT], outline="")
            for sx, sy in ((50, 50), (120, 90), (170, 35), (300, 45), (360, 95), (410, 40)):
                c.create_oval(sx, sy, sx + 3, sy + 3, fill="white", outline="")
            return
        for i in range(12):
            angle = i * math.pi / 6
            c.create_line(x + 34 * math.cos(angle), y + 34 * math.sin(angle),
                          x + 44 * math.cos(angle), y + 44 * math.sin(angle),
                          fill="#f0a818", width=3)
        c.create_oval(x - 27, y - 27, x + 27, y + 27, fill="#f9c22e", outline="")

    def _draw_humidity(self, humidity: Humidity) -> None:
        """Draw more vapour dots in the air the more humid it is."""
        spots = ((75, 230), (345, 240), (95, 300), (330, 305), (80, 265), (350, 275),
                 (110, 210), (315, 212), (70, 330), (352, 335))
        for x, y in spots[:5 * int(humidity)]:
            self.canvas.create_oval(x, y, x + 8, y + 8, fill="#8fc1e3", outline="")

    def _draw_plant(self, color: str, droop: float) -> None:
        """Draw a stem and leaves; droop bends the stem and lowers the leaves."""
        c, base_x = self.canvas, 210
        height, bend = 170 - 70 * droop, 70 * droop

        def stem_point(t: float) -> tuple[float, float]:
            """Position along the stem, from t = 0 (soil) to t = 1 (tip)."""
            return base_x + bend * t * t, GROUND_Y - height * t

        points = [coordinate for i in range(11) for coordinate in stem_point(i / 10)]
        c.create_line(*points, fill=color, width=7, smooth=True, capstyle="round")
        for t, length in ((0.3, 68), (0.52, 62), (0.74, 50), (0.95, 36)):
            x, y = stem_point(t)
            for side in (-1, 1):
                # 35 degrees above horizontal when healthy, 60 below when collapsed.
                angle = math.radians(35 - 95 * droop)
                dx, dy = side * math.cos(angle), -math.sin(angle)
                mid_x, mid_y = x + dx * length / 2, y + dy * length / 2
                tip_x, tip_y = x + dx * length, y + dy * length
                half = length * 0.24
                c.create_polygon(x, y, mid_x - dy * half, mid_y + dx * half, tip_x, tip_y,
                                 mid_x + dy * half, mid_y - dx * half,
                                 fill=color, outline="", smooth=True)

    def _draw_tank(self, tank: Tank) -> None:
        """Draw the water tank filled in proportion to its level."""
        c, left, right, top, bottom = self.canvas, 430, 510, 230, GROUND_Y + 28
        c.create_rectangle(left, top, right, bottom, fill="#f2f5f5", outline="#6f7f7a", width=3)
        share = int(tank) / int(max(Tank))
        if share:
            c.create_rectangle(left + 3, bottom - 3 - share * (bottom - top - 8), right - 3,
                               bottom - 3, fill=WATER_COLOR, outline="")
        c.create_text((left + right) / 2, (top + bottom) / 2, text=tank.name, fill=INK,
                      font=("TkDefaultFont", 10, "bold"))

    def _draw_action(self, last: dict[str, Any]) -> None:
        """Show the last action and any random event as a label on the roof."""
        c = self.canvas
        text = last["action"] + ("  +  HEATWAVE" if "heatwave" in last["events"] else "")
        label = c.create_text(210, 66, text=text, fill="white",
                              font=("TkDefaultFont", 13, "bold"))
        x0, y0, x1, y1 = c.bbox(label)
        box = c.create_rectangle(x0 - 12, y0 - 6, x1 + 12, y1 + 6, outline="",
                                 fill=BAD_COLOR if last["miss"] or last["events"] else "#3f6f5a")
        c.tag_lower(box, label)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_gui() -> int:
    """Open the dashboard, or explain what is missing.

    Returns:
        Process exit code (0 = the window was opened and closed normally).
    """
    if tk is None:
        print("The GUI needs Tkinter, which is not installed.\n"
              "On Ubuntu/Debian run:  sudo apt install python3-tk")
        return 1
    missing = [name for name in TABLE_NAMES if not (TABLES_DIR / f"{name}.json").exists()]
    if missing:
        print(f"Missing lookup tables: {', '.join(missing)}. "
              "Run: python main.py generate-tables")
        return 1
    tables = {name: load_table(TABLES_DIR / f"{name}.json") for name in TABLE_NAMES}
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(f"Could not open a window: {error}")
        return 1
    Dashboard(root, GreenhouseSession(tables))
    root.mainloop()
    return 0
