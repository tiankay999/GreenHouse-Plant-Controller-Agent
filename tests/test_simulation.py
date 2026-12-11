"""Unit tests for simulation.py: the agent-environment main loop."""

import unittest

from agent import IdleAgent, RandomAgent, TableDrivenAgent
from greenhouse_env import ACTIONS, GreenhouseEnvironment
from simulation import run_episode
from table_generator import rule_based_table

RESULT_FIELDS = {"survived", "health_percent", "score", "water_used", "energy_used",
                 "healthy_ticks", "critical_ticks", "steps", "table_misses",
                 "action_counts", "trace"}
CRITICAL_START = ("VERY_DRY", "HOT", "LOW", "DAY", "EMPTY")


class TestRunEpisode(unittest.TestCase):
    def test_result_fields(self):
        result = run_episode(GreenhouseEnvironment(), TableDrivenAgent(rule_based_table()))
        self.assertEqual(set(result), RESULT_FIELDS)
        self.assertEqual(set(result["action_counts"]), set(ACTIONS))

    def test_full_episode_with_rule_table(self):
        result = run_episode(GreenhouseEnvironment(), TableDrivenAgent(rule_based_table()))
        self.assertEqual(result["steps"], 48)
        self.assertTrue(result["survived"])
        self.assertEqual(result["table_misses"], 0)
        self.assertEqual(sum(result["action_counts"].values()), 48)
        self.assertEqual(len(result["trace"]), 48)

    def test_loop_stops_when_plant_dies(self):
        result = run_episode(GreenhouseEnvironment(start_state=CRITICAL_START), IdleAgent())
        self.assertFalse(result["survived"])
        self.assertEqual(result["steps"], 3)   # 3 consecutive critical ticks

    def test_max_steps(self):
        result = run_episode(GreenhouseEnvironment(), TableDrivenAgent(rule_based_table()),
                             max_steps=5)
        self.assertEqual(result["steps"], 5)

    def test_empty_table_misses_every_tick(self):
        result = run_episode(GreenhouseEnvironment(), TableDrivenAgent({}))
        self.assertEqual(result["table_misses"], result["steps"])
        self.assertEqual(result["action_counts"]["IDLE"], result["steps"])
        self.assertTrue(all(step["miss"] for step in result["trace"]))

    def test_trace_contents(self):
        env = GreenhouseEnvironment()
        first_percept = env.percept()
        result = run_episode(env, TableDrivenAgent(rule_based_table()), max_steps=2)
        first = result["trace"][0]
        self.assertEqual(first["tick"], 0)
        self.assertEqual(first["percept"], first_percept)
        self.assertIn(first["action"], ACTIONS)
        self.assertEqual(result["trace"][1]["tick"], 1)

    def test_agent_sees_percept_not_true_state(self):
        # With the broken sensor the agent's history only ever shows GOOD humidity.
        env = GreenhouseEnvironment(start_state=("GOOD", "GOOD", "LOW", "DAY", "FULL"),
                                    observability="broken_humidity_sensor")
        agent = TableDrivenAgent(rule_based_table())
        run_episode(env, agent, max_steps=6)
        self.assertTrue(all(p[2] == "GOOD" for p in agent.percept_history))

    def test_runs_are_reproducible(self):
        def run():
            env = GreenhouseEnvironment(weather_event_prob=0.3, pump_failure_prob=0.3, seed=11)
            result = run_episode(env, RandomAgent(seed=11))
            return [step["line"] for step in result["trace"]]
        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
