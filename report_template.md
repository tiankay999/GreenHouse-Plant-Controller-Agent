# Smart Greenhouse Table-Driven Agent

**Design, implementation and evaluation of a table-driven agent**

Name: ______________________    Student ID: ______________    Course: ______________

## 1. Introduction and problem statement

A table-driven agent is the simplest kind of intelligent agent. It looks up what it perceives in a table and performs the action written there. All of its intelligence is in the table, which must be complete before the agent starts.

This project designs, implements and evaluates such an agent in a simulated greenhouse. The agent must keep a plant alive for two days by controlling water, temperature and humidity. The greenhouse was chosen because it is small enough for a complete table, yet its actions have side effects, so choosing well is not trivial.

The project asks two questions:

1. How well can a table-driven agent perform when its table is complete and the world behaves as expected?
2. What happens when those conditions no longer hold?

In short, a complete table keeps the plant alive from {{e1.offline_search.survival_percent}}% of all possible start states. The same agent fails when rows are missing, a sensor reports something new, or the world becomes random. The table also grows too large to build as soon as the problem gets bigger.

## 2. Environment

The simulation advances in ticks. One tick is one hour, and an episode lasts {{config.episode_length}} ticks.

### 2.1 Percepts and states

The agent has five sensors, each with a few discrete readings.

| Sensor | Readings |
|---|---|
| Soil moisture | VERY_DRY, DRY, GOOD, WET |
| Temperature | COLD, GOOD, WARM, HOT |
| Humidity | LOW, GOOD, HIGH |
| Time of day | DAY, NIGHT |
| Water tank | EMPTY, LOW, FULL |

A percept is a tuple of the five readings, for example `("DRY", "HOT", "LOW", "DAY", "FULL")`. There are 4 × 4 × 3 × 2 × 3 = {{start_states}} possible states.

### 2.2 Actions

The agent performs one action per tick.

| Action | Effect | Cost |
|---|---|---|
| WATER | Moisture +{{config.water_moisture_gain}}, uses one tank level | {{config.water_cost_water}} water |
| VENT | Temperature -{{config.vent_temp_drop}}, humidity -{{config.vent_humidity_drop}} | {{config.energy_cost_vent}} energy |
| HEAT | Temperature +{{config.heat_temp_gain}} | {{config.energy_cost_heat}} energy |
| MIST | Humidity +{{config.mist_humidity_gain}}, uses one tank level | {{config.water_cost_mist}} water, {{config.energy_cost_mist}} energy |
| REFILL | Tank becomes FULL | {{config.water_cost_refill}} water |
| IDLE | None | Free |

WATER and MIST do nothing when the tank is empty.

### 2.3 How the world changes

After each action the climate drifts on a fixed schedule:

- By day, moisture falls one level every {{config.moisture_drop_interval_day}} ticks, temperature rises one level every {{config.temp_rise_interval_day}} ticks, and humidity falls one level every {{config.humidity_drop_interval_day}} ticks.
- At night, moisture falls one level every {{config.moisture_drop_interval_night}} ticks and temperature falls one level every {{config.temp_fall_interval_night}} ticks.
- Day and night swap every {{config.day_length_ticks}} ticks.

### 2.4 Goal and performance measure

The goal is to keep the plant alive, then healthy, at low cost.

- A tick is **healthy** if moisture, temperature and humidity are all GOOD.
- A tick is **critical** if the soil is VERY_DRY or the air is COLD or HOT. After {{config.critical_ticks_to_death}} critical ticks in a row the plant dies and the episode ends.
- **Score** = {{config.healthy_tick_reward}} × healthy ticks - water used - energy used.

The experiments report **survival** (the share of episodes in which the plant lives) and **health** (healthy ticks as a share of the full {{config.episode_length}} ticks). Ticks after the plant has died count as unhealthy.

### 2.5 Type of environment

By default the environment is deterministic, discrete, sequential and single-agent. It is fully observable in the sense that the sensors report all five variables correctly. One thing is hidden, though: the drift depends on the exact hour, and the agent only sees DAY or NIGHT. Section 6 shows that this matters.

## 3. Agent design

### 3.1 State representation

The percept is used directly as the state. In the textbook definition, a table-driven agent looks up its whole percept *history* (Russell and Norvig, 2021). This agent looks up only the current percept. That is reasonable here because the sensors show all five variables, and it is what makes the table small enough to build. Section 5.8 calculates how large the history version would be.

### 3.2 Table structure

The table is a Python dictionary from state to action, saved as JSON. Some rows of the two full tables:

{{table:sample}}

The two tables agree in the critical states shown, but differ in {{tables.differing_rows}} of the {{start_states}} rows overall.

If a state is not in the table, the agent performs IDLE and counts a **table miss**. It never crashes, so the effect of an incomplete table can be measured.

### 3.3 Three ways to fill the table

**Manual pre-computation.** A person writes every row. This was done for a reduced greenhouse with only the moisture and tank sensors, which needs 12 rows. Even at that size every row needs thought, and {{start_states}} rows would be slow and easy to get wrong.

**Rule-based generation.** A script visits all {{start_states}} states and applies priority rules. The first rule that matches wins:

1. Soil VERY_DRY and water available: WATER
2. Soil VERY_DRY or DRY and tank EMPTY: REFILL
3. Temperature HOT: VENT
4. Temperature COLD: HEAT
5. Soil DRY: WATER
6. Humidity LOW: MIST, or REFILL if the tank is EMPTY
7. Humidity HIGH: VENT
8. Otherwise: IDLE

**Offline exploration.** For each state, a program tries every sequence of {{config.search_depth}} actions (6 × 6 × 6 = 216) on a simulated copy of the greenhouse. It stores the first action of the best sequence. Critical ticks and death are penalised, so the short search still avoids danger. Because the agent cannot see the exact hour, each sequence is scored from all {{config.drift_cycle_ticks}} points of the drift cycle and the average is used.

The search happens once, before the agent runs. At run time all three kinds of table are used in exactly the same way.

## 4. Implementation

The program is written in Python using only the standard library, plus matplotlib for the graphs and markdown for this report.

```
 table_generator.py  (before the run)
        |
        |  lookup table: state -> action
        v
 +------------------ agent.py -------------------+
 | perceive()  ->  decide_action()  ->  execute_ |
 | (sensors)       (dict lookup)        action() |
 +-----^-----------------------------------|-----+
       | percept      simulation.py        | action
       |              (main loop)          v
 +------------- greenhouse_env.py ---------------+
 | apply action -> drift -> clock -> score       |
 +-----------------------------------------------+
```

| Module | Role |
|---|---|
| greenhouse_env.py | `GreenhouseEnvironment`: world state, percepts, actions, performance |
| table_generator.py | The three ways of filling the table, saving and loading |
| agent.py | `TableDrivenAgent`, and the random and idle baselines |
| simulation.py | The main loop: percept, perceive, decide, execute |
| experiments.py | Experiments E1 to E7 |
| gui.py | Animated dashboard with switches that break the agent |

`TableDrivenAgent` has the four required methods: `__init__(lookup_table)`, `perceive(percept)`, `decide_action()` and `execute_action(action)`.

The main design choices were:

- **A dictionary for the table.** A lookup takes about the same time however many rows there are. The cost of a bigger problem therefore shows up in building and storing the table, not in using it.
- **One configuration class.** Every constant of the greenhouse is in `GreenhouseConfig`, so the world can be changed without touching the logic.
- **Seeded randomness.** Random events are off by default. When switched on, they come from a private generator with a fixed seed, so every result can be reproduced.
- **A generated report.** The numbers and result tables in this report are filled in by a script from the experiment output, not typed by hand.

## 5. Testing and results

### 5.1 Method

Unit tests check each action, the drift schedule, plant death, the tables, the agent's methods and the main loop. Seven experiments then measure performance. Two baselines give a point of comparison: an agent that acts randomly and one that always does IDLE.

A **best possible** limit was also calculated by working backwards from the last tick through every situation. It is not an agent. It knows the exact hour and plans the whole episode, so it shows what the world allows.

### 5.2 E1: all start states

Each agent was run from all {{start_states}} start states. For the two table agents this is a complete test, not a sample.

{{table:e1}}

![E1 results](figures/e1_exhaustive.png)

*Figure 1. Survival, health and score over all start states.*

Both tables almost always keep the plant alive, while the baselines never do. The offline-search table is clearly healthier than the rule-based one: {{e1.offline_search.mean_health_percent}}% against {{e1.rule_based.mean_health_percent}}%. Even the best possible play reaches only {{e1.best_possible.mean_health_percent}}% health, because drift keeps disturbing the greenhouse and only one action is allowed per tick.

An "avoidable loss" is a start where the table agent lost the plant but some sequence of actions would have saved it. The remaining losses could not be prevented by any agent.

### 5.3 E2: edge cases

Each cell shows ticks survived (out of {{config.episode_length}}) and health. The random agent is averaged over {{runs.e2_random}} runs.

{{table:e2}}

![E2 results](figures/e2_edge_cases.png)

*Figure 2. Edge-case start states.*

Both tables recover from the hot critical start. The cold one is lost by every agent, and E1 confirms that it cannot be won: the plant needs a refill, water and heat within three ticks, and the night-time cooling undoes the heating.

### 5.4 E3: missing table entries

Between 0% and 90% of the rows were deleted at random, with {{runs.e3_seeds}} different seeds.

![E3 results](figures/e3_missing_entries.png)

*Figure 3. Effect of deleting table rows.*

Performance collapses quickly. With 20% of the rows missing, survival falls to {{e3.rule_based.removed20.survival_percent}}% for the rule-based table and {{e3.offline_search.removed20.survival_percent}}% for the offline-search table. With 50% missing, it is {{e3.rule_based.removed50.survival_percent}}% and {{e3.offline_search.removed50.survival_percent}}%. The wide shaded bands show that it also matters *which* rows are lost. A missing row for a common critical state can be fatal by itself, because the agent repeats IDLE while the danger continues.

### 5.5 E4: a reading the table has never seen

The temperature sensor was changed to report a new value, FREEZING. The greenhouse itself did not change.

{{table:e4}}

![E4 results](figures/e4_unseen_value.png)

*Figure 4. Effect of an unseen sensor value.*

A person would guess that FREEZING should be treated like COLD. The table only has exact matches, so the agent does nothing. When the sensor always reports the new value, every lookup misses and the plant always dies.

### 5.6 E5: partial observability

The humidity sensor is broken and always reads GOOD, whatever the air is really like.

![E5 results](figures/e5_partial_observability.png)

*Figure 5. Effect of a broken humidity sensor.*

Health falls from {{e5.full.rule_based.mean_health_percent}}% to {{e5.broken_humidity_sensor.rule_based.mean_health_percent}}% for the rule-based table and from {{e5.full.offline_search.mean_health_percent}}% to {{e5.broken_humidity_sensor.offline_search.mean_health_percent}}% for the offline-search table. Survival does not fall, because humidity alone never kills the plant in this model. There are no table misses either: every false percept has a valid row, so nothing signals that the agent is acting on wrong information.

### 5.7 E6: randomness

Random heatwaves, pump failures or both happen with a given probability each tick. Each point is the average of {{runs.e6_episodes}} episodes from the all-GOOD start.

![E6 results](figures/e6_non_determinism.png)

*Figure 6. Effect of random events.*

Heatwaves do the most damage, because they push the temperature straight towards a critical level. At a probability of 0.2 per tick, survival is {{e6.heatwave.rule_based.p0_2.survival_percent}}% for the rule-based table and {{e6.heatwave.offline_search.p0_2.survival_percent}}% for the offline-search table. Pump failures are milder, because the agent can simply try again on the next tick: survival is {{e6.pump_failure.rule_based.p0_2.survival_percent}}% and {{e6.pump_failure.offline_search.p0_2.survival_percent}}% at the same probability. Small differences between neighbouring points should not be over-read, since each comes from only {{runs.e6_episodes}} random runs.

### 5.8 E7: state-space explosion

The table grows with every added zone, because the agent must store an action for each *combination* of zone states.

{{table:e7}}

The times were measured on one computer and will differ on others. Extrapolated rows assume the same time and space per row as the largest measured table.

![E7 results](figures/e7_state_explosion.png)

*Figure 7. Table size on a logarithmic scale.*

Finer sensors also enlarge the table: ten levels for each of the five sensors gives 100,000 rows. Looking up the percept history is far worse. For a full episode of {{config.episode_length}} ticks, that table would need about 10<sup>{{e7.sequence.48.log10_rows|0}}</sup> rows, which could never be built or stored.

## 6. Analysis

### 6.1 Strengths

- **Simple and predictable.** Each decision is one lookup, and the same state always gives the same action.
- **Easy to inspect.** Any decision can be explained by pointing at a row.
- **Fully testable in a small world.** All {{start_states}} start states could be checked.
- **Effective when complete.** Survival is close to the best possible: {{e1.offline_search.survival_percent}}% against {{e1.best_possible.survival_percent}}%.

### 6.2 Weaknesses

**The agent is only as good as its table.** Both tables lose plants that could have been saved. The rule-based agent, starting from dry soil, hot air and an empty tank, does this:

{{trace:rule_based:DRY,HOT,GOOD,DAY,EMPTY}}

It refills first, because that rule has priority. It then vents twice, since drift keeps heating the air, and by tick 3 the soil has become VERY_DRY. The plant has been critical for three ticks and dies. The fixed priority order is sensible for each problem alone, but wrong for this combination.

The offline-search agent makes a different mistake, starting from very dry soil, cold and humid air at night, and a full tank:

{{trace:offline_search:VERY_DRY,COLD,HIGH,NIGHT,FULL}}

After watering, it vents to lower the humidity while the air is still COLD, and heats one tick too late. The state cannot show how many critical ticks have already passed, so the table treats the second critical tick like the first.

**Hidden information limits health.** The table cannot see the exact hour, so it cannot prepare for drift that is about to happen. The best-possible limit knows the hour and plans ahead, and reaches {{e1.best_possible.mean_health_percent}}% health against {{e1.offline_search.mean_health_percent}}%. Part of that gap comes from the missing information, and part from the search looking only {{config.search_depth}} ticks ahead. These experiments do not separate the two.

**It does not adapt.** The agent repeats the same mistake every time it meets the same state, and it cannot notice that a sensor is broken or that the weather has changed.

### 6.3 Limits of this evaluation

The greenhouse is a simplified model with invented numbers, not a model of a real plant. The health target in the original plan, about 80%, turned out to be impossible in this world for any agent. The settings were kept and the limit reported instead.

## 7. Limitations of table-driven agents and future work

| Limitation | Evidence | What could address it |
|---|---|---|
| Needs a row for every state | E3 | Rules or a model that can handle any state |
| Cannot generalise to new readings | E4 | Function approximation, such as a neural network, that treats similar inputs alike |
| Trusts its sensors completely | E5 | A model-based agent that tracks what the humidity should be |
| Assumes a predictable world | E6 | Planning with probabilities, or learning from experience |
| Table size grows exponentially | E7 | Goal-based agents that compute an action when needed, or function approximation |

Three extensions would be worth trying:

- **Q-learning.** The agent would learn the value of each action by trial and error, so nobody has to write rules or provide a model. Basic Q-learning still stores a table, so it solves the problem of filling the table but not its size (Sutton and Barto, 2018).
- **A model-based agent.** Remembering the hour and the number of critical ticks would give the agent the information it was shown to lack in Section 6.
- **A goal-based agent.** Running the three-step search at run time, from the actual situation, would remove the need to store every answer in advance, at the price of more computing for each decision.

## 8. Conclusion

A table-driven agent works well in a small, predictable world. With a complete table it kept the plant alive from {{e1.offline_search.survival_percent}}% of start states, close to the limit of {{e1.best_possible.survival_percent}}%, and a table built by offline search was healthier than one built from hand-written rules.

Its weaknesses come from the same source as its simplicity. Everything must be known in advance, so missing rows, new readings, faulty sensors and random events all cause failures that the agent can neither notice nor correct. Most importantly, the table grows exponentially with the size of the problem. This is why practical agents compute or learn their actions instead of storing them all.

## 9. How to run

Python 3.10 or newer is needed. Run the commands from the project folder.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover tests    run the tests
python main.py demo                  print one episode
python main.py gui                   open the dashboard
python main.py experiments           regenerate results and figures
python main.py build-report          rebuild this report
```

The dashboard needs Tkinter (on Ubuntu: `sudo apt install python3-tk`). Building the PDF needs LibreOffice.

## 10. References

- Russell, S. and Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson. Chapter 2, Intelligent Agents.
- Sutton, R. S. and Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
