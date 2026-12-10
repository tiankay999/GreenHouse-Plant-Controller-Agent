"""Unit tests for greenhouse_env.py: the environment the agent acts in.

Most action tests use NO_DRIFT, a config with natural drift switched off,
so each test sees the effect of one action and nothing else.
"""

import math
import unittest
from dataclasses import replace

from greenhouse_env import (
    ACTIONS,
    SENSORS,
    GreenhouseConfig,
    GreenhouseEnvironment,
    clamp_level,
    Moisture,
)

# All drift intervals set to 0 (= off) so only actions change the world.
NO_DRIFT = GreenhouseConfig(
    moisture_drop_interval_day=0,
    moisture_drop_interval_night=0,
    temp_rise_interval_day=0,
    temp_fall_interval_night=0,
    humidity_drop_interval_day=0,
)


def make_env(state, config=NO_DRIFT, **kwargs):
    """Build an environment from a state tuple; drift is off unless a config is given."""
    return GreenhouseEnvironment(config, state, **kwargs)


def run_actions(env, actions):
    """Execute a list of actions and return the render_text() line after each."""
    lines = []
    for action in actions:
        env.execute(action)
        lines.append(env.render_text())
    return lines


class TestStateSpace(unittest.TestCase):
    def test_288_states(self):
        self.assertEqual(math.prod(len(sensor) for sensor in SENSORS), 288)

    def test_six_actions(self):
        self.assertEqual(ACTIONS, ("WATER", "VENT", "HEAT", "MIST", "REFILL", "IDLE"))


class TestActions(unittest.TestCase):
    def test_water_adds_two_moisture_and_uses_tank(self):
        env = make_env(("VERY_DRY", "GOOD", "GOOD", "DAY", "FULL"))
        env.execute("WATER")
        self.assertEqual(env.true_state(), ("GOOD", "GOOD", "GOOD", "DAY", "LOW"))
        self.assertEqual(env.water_used, 1)
        self.assertEqual(env.energy_used, 0)

    def test_vent_cools_and_dries_air(self):
        env = make_env(("GOOD", "HOT", "HIGH", "DAY", "FULL"))
        env.execute("VENT")
        self.assertEqual(env.true_state(), ("GOOD", "WARM", "GOOD", "DAY", "FULL"))
        self.assertEqual(env.energy_used, 1)

    def test_heat_warms_air(self):
        env = make_env(("GOOD", "COLD", "GOOD", "NIGHT", "FULL"))
        env.execute("HEAT")
        self.assertEqual(env.true_state()[1], "GOOD")
        self.assertEqual(env.energy_used, 2)

    def test_mist_adds_humidity_and_uses_tank(self):
        env = make_env(("GOOD", "GOOD", "LOW", "DAY", "FULL"))
        env.execute("MIST")
        self.assertEqual(env.true_state(), ("GOOD", "GOOD", "GOOD", "DAY", "LOW"))
        self.assertEqual(env.water_used, 1)
        self.assertEqual(env.energy_used, 1)

    def test_refill_fills_tank_and_costs_three_water(self):
        env = make_env(("GOOD", "GOOD", "GOOD", "DAY", "EMPTY"))
        env.execute("REFILL")
        self.assertEqual(env.true_state()[4], "FULL")
        self.assertEqual(env.water_used, 3)

    def test_refill_when_full_still_costs(self):
        env = make_env(("GOOD", "GOOD", "GOOD", "DAY", "FULL"))
        env.execute("REFILL")
        self.assertEqual(env.water_used, 3)

    def test_idle_changes_nothing(self):
        start = ("DRY", "WARM", "LOW", "DAY", "LOW")
        env = make_env(start)
        env.execute("IDLE")
        self.assertEqual(env.true_state(), start)
        self.assertEqual((env.water_used, env.energy_used), (0, 0))

    def test_invalid_action_raises(self):
        env = make_env(("GOOD", "GOOD", "GOOD", "DAY", "FULL"))
        with self.assertRaises(ValueError):
            env.execute("DANCE")


class TestClamping(unittest.TestCase):
    def test_clamp_helper(self):
        self.assertEqual(clamp_level(Moisture, 7), Moisture.WET)
        self.assertEqual(clamp_level(Moisture, -3), Moisture.VERY_DRY)

    def test_water_caps_at_wet(self):
        env = make_env(("DRY", "GOOD", "GOOD", "DAY", "FULL"))
        env.execute("WATER")  # DRY + 2 would be past WET
        self.assertEqual(env.true_state()[0], "WET")

    def test_vent_floors_at_cold_and_low(self):
        env = make_env(("GOOD", "COLD", "LOW", "DAY", "FULL"))
        env.execute("VENT")
        self.assertEqual(env.true_state()[1:3], ("COLD", "LOW"))

    def test_heat_caps_at_hot(self):
        env = make_env(("GOOD", "HOT", "GOOD", "DAY", "FULL"))
        env.execute("HEAT")
        self.assertEqual(env.true_state()[1], "HOT")

    def test_mist_caps_at_high(self):
        env = make_env(("GOOD", "GOOD", "HIGH", "DAY", "FULL"))
        env.execute("MIST")
        self.assertEqual(env.true_state()[2], "HIGH")


class TestEmptyTank(unittest.TestCase):
    def test_water_with_empty_tank_does_nothing(self):
        env = make_env(("DRY", "GOOD", "GOOD", "DAY", "EMPTY"))
        env.execute("WATER")
        self.assertEqual(env.true_state()[0], "DRY")
        self.assertEqual(env.water_used, 0)

    def test_mist_with_empty_tank_uses_energy_only(self):
        env = make_env(("GOOD", "GOOD", "LOW", "DAY", "EMPTY"))
        env.execute("MIST")
        self.assertEqual(env.true_state()[2], "LOW")
        self.assertEqual(env.water_used, 0)
        self.assertEqual(env.energy_used, 1)

    def test_two_uses_empty_a_full_tank(self):
        env = make_env(("VERY_DRY", "GOOD", "LOW", "DAY", "FULL"))
        env.execute("WATER")
        env.execute("MIST")
        self.assertEqual(env.true_state()[4], "EMPTY")


class TestClock(unittest.TestCase):
    def test_day_night_flips_every_six_ticks(self):
        env = make_env(("GOOD", "GOOD", "GOOD", "DAY", "FULL"))
        run_actions(env, ["IDLE"] * 5)
        self.assertEqual(env.true_state()[3], "DAY")
        env.execute("IDLE")
        self.assertEqual(env.true_state()[3], "NIGHT")
        run_actions(env, ["IDLE"] * 6)
        self.assertEqual(env.true_state()[3], "DAY")

    def test_episode_ends_after_48_ticks(self):
        env = make_env(("GOOD", "GOOD", "GOOD", "DAY", "FULL"))
        run_actions(env, ["IDLE"] * 47)
        self.assertFalse(env.is_done())
        env.execute("IDLE")
        self.assertTrue(env.is_done())
        with self.assertRaises(RuntimeError):
            env.execute("IDLE")


class TestDrift(unittest.TestCase):
    """Each test switches on exactly one drift and checks when it fires."""

    def test_moisture_drops_every_3_ticks_by_day(self):
        env = make_env(("WET", "GOOD", "GOOD", "DAY", "FULL"),
                       replace(NO_DRIFT, moisture_drop_interval_day=3))
        run_actions(env, ["IDLE"] * 2)
        self.assertEqual(env.true_state()[0], "WET")
        env.execute("IDLE")
        self.assertEqual(env.true_state()[0], "GOOD")
        run_actions(env, ["IDLE"] * 3)
        self.assertEqual(env.true_state()[0], "DRY")

    def test_moisture_drops_every_6_ticks_at_night(self):
        config = replace(NO_DRIFT, moisture_drop_interval_night=6, day_length_ticks=100)
        env = make_env(("WET", "GOOD", "GOOD", "NIGHT", "FULL"), config)
        run_actions(env, ["IDLE"] * 5)
        self.assertEqual(env.true_state()[0], "WET")
        env.execute("IDLE")
        self.assertEqual(env.true_state()[0], "GOOD")

    def test_temperature_rises_every_2_ticks_by_day(self):
        env = make_env(("GOOD", "COLD", "GOOD", "DAY", "FULL"),
                       replace(NO_DRIFT, temp_rise_interval_day=2))
        env.execute("IDLE")
        self.assertEqual(env.true_state()[1], "COLD")
        env.execute("IDLE")
        self.assertEqual(env.true_state()[1], "GOOD")
        run_actions(env, ["IDLE"] * 2)
        self.assertEqual(env.true_state()[1], "WARM")

    def test_temperature_falls_every_3_ticks_at_night(self):
        config = replace(NO_DRIFT, temp_fall_interval_night=3, day_length_ticks=100)
        env = make_env(("GOOD", "HOT", "GOOD", "NIGHT", "FULL"), config)
        run_actions(env, ["IDLE"] * 2)
        self.assertEqual(env.true_state()[1], "HOT")
        env.execute("IDLE")
        self.assertEqual(env.true_state()[1], "WARM")

    def test_humidity_drops_every_4_ticks_by_day_only(self):
        config = replace(NO_DRIFT, humidity_drop_interval_day=4, day_length_ticks=100)
        day = make_env(("GOOD", "GOOD", "HIGH", "DAY", "FULL"), config)
        run_actions(day, ["IDLE"] * 3)
        self.assertEqual(day.true_state()[2], "HIGH")
        day.execute("IDLE")
        self.assertEqual(day.true_state()[2], "GOOD")

        night = make_env(("GOOD", "GOOD", "HIGH", "NIGHT", "FULL"), config)
        run_actions(night, ["IDLE"] * 8)
        self.assertEqual(night.true_state()[2], "HIGH")

    def test_action_then_drift_in_same_tick(self):
        # Order inside execute(): action first, then drift. WATER brings
        # VERY_DRY to GOOD, and the day drift at hour 3 takes it to DRY.
        env = make_env(("VERY_DRY", "GOOD", "GOOD", "DAY", "FULL"),
                       replace(NO_DRIFT, moisture_drop_interval_day=3))
        run_actions(env, ["IDLE", "IDLE"])  # plant survives 2 critical ticks
        env.execute("WATER")
        self.assertEqual(env.true_state()[0], "DRY")

    def test_default_drift_schedule(self):
        # With the real config and no action, the sun warms and dries everything.
        env = GreenhouseEnvironment(GreenhouseConfig(), ("GOOD", "GOOD", "GOOD", "DAY", "FULL"))
        expected = [
            ("GOOD", "GOOD", "GOOD"),     # hour 1: no drift due
            ("GOOD", "WARM", "GOOD"),     # hour 2: temperature +1
            ("DRY", "WARM", "GOOD"),      # hour 3: moisture -1
            ("DRY", "HOT", "LOW"),        # hour 4: temperature +1, humidity -1
        ]
        for readings in expected:
            env.execute("IDLE")
            self.assertEqual(env.true_state()[:3], readings)


class TestHealthAndDeath(unittest.TestCase):
    def test_plant_dies_after_3_consecutive_critical_ticks(self):
        env = make_env(("VERY_DRY", "GOOD", "GOOD", "DAY", "EMPTY"))
        run_actions(env, ["IDLE"] * 2)
        self.assertFalse(env.is_plant_dead())
        env.execute("IDLE")
        self.assertTrue(env.is_plant_dead())
        self.assertTrue(env.is_done())
        self.assertFalse(env.performance()["survived"])
        with self.assertRaises(RuntimeError):
            env.execute("IDLE")

    def test_non_critical_tick_resets_the_streak(self):
        env = make_env(("GOOD", "HOT", "GOOD", "DAY", "FULL"))
        run_actions(env, ["IDLE", "IDLE", "VENT", "HEAT", "IDLE"])
        # critical, critical, WARM (safe), HOT, HOT -> streak is 2, still alive
        self.assertEqual(env.critical_streak, 2)
        self.assertFalse(env.is_plant_dead())
        self.assertEqual(env.critical_ticks, 4)

    def test_healthy_ticks_counted(self):
        env = make_env(("GOOD", "GOOD", "GOOD", "DAY", "FULL"))
        run_actions(env, ["IDLE", "IDLE", "HEAT"])  # third tick ends WARM: not healthy
        self.assertEqual(env.healthy_ticks, 2)


class TestPerformance(unittest.TestCase):
    def test_performance_fields_and_values(self):
        env = make_env(("GOOD", "GOOD", "LOW", "DAY", "FULL"))
        run_actions(env, ["MIST", "IDLE", "IDLE", "HEAT"])
        perf = env.performance()
        self.assertEqual(set(perf), {"ticks", "healthy_ticks", "health_percent",
                                     "critical_ticks", "survived", "water_used",
                                     "energy_used", "score"})
        self.assertEqual(perf["ticks"], 4)
        self.assertEqual(perf["healthy_ticks"], 3)
        self.assertAlmostEqual(perf["health_percent"], 75.0)
        self.assertEqual(perf["water_used"], 1)
        self.assertEqual(perf["energy_used"], 3)          # MIST 1 + HEAT 2
        self.assertEqual(perf["score"], 10 * 3 - 1 - 3)
        self.assertTrue(perf["survived"])

    def test_performance_before_any_tick(self):
        env = make_env(("GOOD", "GOOD", "GOOD", "DAY", "FULL"))
        self.assertEqual(env.performance()["health_percent"], 0.0)


class TestObservability(unittest.TestCase):
    def test_full_percept_is_true_state(self):
        env = make_env(("DRY", "HOT", "LOW", "DAY", "FULL"))
        self.assertEqual(env.percept(), ("DRY", "HOT", "LOW", "DAY", "FULL"))

    def test_broken_humidity_sensor_always_reads_good(self):
        env = make_env(("DRY", "HOT", "LOW", "DAY", "FULL"),
                       observability="broken_humidity_sensor")
        self.assertEqual(env.percept(), ("DRY", "HOT", "GOOD", "DAY", "FULL"))
        self.assertEqual(env.true_state()[2], "LOW")  # the real air is still dry


class TestRandomnessAndReproducibility(unittest.TestCase):
    ACTIONS_CYCLE = ["WATER", "MIST", "VENT", "REFILL", "HEAT", "IDLE"] * 8

    def noisy_run(self, seed):
        env = GreenhouseEnvironment(GreenhouseConfig(), ("WET", "GOOD", "HIGH", "DAY", "FULL"),
                                    weather_event_prob=0.3, pump_failure_prob=0.3, seed=seed)
        lines = []
        for action in self.ACTIONS_CYCLE:
            if env.is_done():
                break
            env.execute(action)
            lines.append(env.render_text())
        return lines

    def test_same_seed_gives_identical_runs(self):
        self.assertEqual(self.noisy_run(42), self.noisy_run(42))

    def test_different_seeds_give_different_runs(self):
        self.assertNotEqual(self.noisy_run(1), self.noisy_run(2))

    def test_reset_replays_the_same_episode(self):
        env = GreenhouseEnvironment(GreenhouseConfig(), ("WET", "GOOD", "HIGH", "DAY", "FULL"),
                                    weather_event_prob=0.5, pump_failure_prob=0.5, seed=7)
        first = run_actions(env, ["WATER", "MIST", "IDLE"])
        env.reset()
        self.assertEqual(run_actions(env, ["WATER", "MIST", "IDLE"]), first)

    def test_default_run_uses_no_randomness(self):
        env = GreenhouseEnvironment(seed=None)
        before = env.rng.getstate()
        run_actions(env, ["WATER", "MIST", "VENT", "HEAT", "REFILL"])
        self.assertEqual(env.rng.getstate(), before)  # generator never touched

    def test_pump_failure_blocks_water(self):
        env = make_env(("DRY", "GOOD", "GOOD", "DAY", "FULL"), pump_failure_prob=1.0, seed=0)
        env.execute("WATER")
        self.assertEqual(env.true_state()[0], "DRY")
        self.assertEqual(env.true_state()[4], "FULL")
        self.assertIn("pump_failure", env.last_events)

    def test_heatwave_raises_temperature(self):
        env = make_env(("GOOD", "GOOD", "GOOD", "DAY", "FULL"), weather_event_prob=1.0, seed=0)
        env.execute("IDLE")
        self.assertEqual(env.true_state()[1], "WARM")
        self.assertIn("heatwave", env.last_events)


class TestValidation(unittest.TestCase):
    def test_bad_start_state(self):
        with self.assertRaises(ValueError):
            GreenhouseEnvironment(start_state=("GOOD", "FREEZING", "GOOD", "DAY", "FULL"))
        with self.assertRaises(ValueError):
            GreenhouseEnvironment(start_state=("GOOD", "GOOD"))

    def test_bad_observability(self):
        with self.assertRaises(ValueError):
            GreenhouseEnvironment(observability="x-ray")

    def test_bad_probability(self):
        with self.assertRaises(ValueError):
            GreenhouseEnvironment(weather_event_prob=1.5)

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            GreenhouseConfig(moisture_drop_interval_day=-1)
        with self.assertRaises(ValueError):
            GreenhouseConfig(episode_length=0)



class TestCloneAndStartTick(unittest.TestCase):
    """Support used by the offline search in table_generator.py."""

    def test_clone_evolves_independently(self):
        env = GreenhouseEnvironment()
        twin = env.clone()
        twin.execute("HEAT")
        self.assertEqual(env.tick, 0)
        self.assertEqual(env.true_state()[1], "GOOD")
        self.assertEqual(twin.true_state()[1], "WARM")

    def test_clone_copies_random_generator_when_noisy(self):
        env = GreenhouseEnvironment(weather_event_prob=0.5, seed=3)
        twin = env.clone()
        self.assertIsNot(env.rng, twin.rng)
        self.assertEqual(run_actions(env, ["IDLE"] * 4), run_actions(twin, ["IDLE"] * 4))

    def test_start_tick_shifts_the_drift_schedule(self):
        # From tick 1, the very first execute() is hour 2: temperature drift is due.
        env = GreenhouseEnvironment(start_tick=1)
        env.execute("IDLE")
        self.assertEqual(env.true_state()[1], "WARM")
        self.assertEqual(env.performance()["ticks"], 1)

    def test_bad_start_tick(self):
        with self.assertRaises(ValueError):
            GreenhouseEnvironment(start_tick=48)


if __name__ == "__main__":
    unittest.main()
