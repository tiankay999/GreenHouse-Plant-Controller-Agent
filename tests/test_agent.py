"""Unit tests for agent.py: TableDrivenAgent and the baseline agents."""

import inspect
import unittest

from agent import DEFAULT_ACTION, IdleAgent, RandomAgent, TableDrivenAgent
from greenhouse_env import ACTIONS, GreenhouseEnvironment

GOOD_STATE = ("GOOD", "GOOD", "GOOD", "DAY", "FULL")
DRY_STATE = ("VERY_DRY", "GOOD", "GOOD", "DAY", "FULL")
SMALL_TABLE = {GOOD_STATE: "IDLE", DRY_STATE: "WATER"}


class TestSpecInterface(unittest.TestCase):
    """The spec requires these exact method names and signatures."""

    def test_method_signatures(self):
        expected = {
            "__init__": ["self", "lookup_table"],
            "perceive": ["self", "percept"],
            "decide_action": ["self"],
            "execute_action": ["self", "action"],
        }
        for name, params in expected.items():
            with self.subTest(method=name):
                method = getattr(TableDrivenAgent, name)
                self.assertEqual(list(inspect.signature(method).parameters), params)

    def test_initial_state(self):
        agent = TableDrivenAgent(SMALL_TABLE)
        self.assertIs(agent.lookup_table, SMALL_TABLE)
        self.assertEqual(agent.percept_history, [])
        self.assertIsNone(agent.current_state)
        self.assertEqual((agent.table_misses, agent.lookups), (0, 0))


class TestTableDrivenAgent(unittest.TestCase):
    def test_lookup_returns_stored_action(self):
        agent = TableDrivenAgent(SMALL_TABLE)
        agent.perceive(DRY_STATE)
        self.assertEqual(agent.decide_action(), "WATER")
        self.assertEqual((agent.lookups, agent.table_misses), (1, 0))

    def test_perceive_records_history(self):
        agent = TableDrivenAgent(SMALL_TABLE)
        agent.perceive(GOOD_STATE)
        agent.perceive(DRY_STATE)
        self.assertEqual(agent.current_state, DRY_STATE)
        self.assertEqual(agent.percept_history, [GOOD_STATE, DRY_STATE])

    def test_missing_state_gives_idle_and_counts_miss(self):
        agent = TableDrivenAgent(SMALL_TABLE)
        agent.perceive(("DRY", "HOT", "LOW", "NIGHT", "EMPTY"))
        self.assertEqual(agent.decide_action(), DEFAULT_ACTION)
        self.assertEqual(DEFAULT_ACTION, "IDLE")
        self.assertEqual(agent.table_misses, 1)

    def test_unseen_sensor_value_does_not_crash(self):
        agent = TableDrivenAgent(SMALL_TABLE)
        agent.perceive(("GOOD", "FREEZING", "GOOD", "DAY", "FULL"))
        self.assertEqual(agent.decide_action(), "IDLE")
        self.assertEqual(agent.table_misses, 1)

    def test_decide_before_perceive_is_a_miss(self):
        agent = TableDrivenAgent(SMALL_TABLE)
        self.assertEqual(agent.decide_action(), "IDLE")
        self.assertEqual(agent.table_misses, 1)

    def test_execute_action_changes_connected_environment(self):
        env = GreenhouseEnvironment(start_state=DRY_STATE)
        agent = TableDrivenAgent(SMALL_TABLE)
        agent.connect(env)
        agent.perceive(env.percept())
        agent.execute_action(agent.decide_action())
        self.assertEqual(env.true_state()[0], "GOOD")
        self.assertEqual(agent.last_action, "WATER")

    def test_execute_without_environment_raises(self):
        agent = TableDrivenAgent(SMALL_TABLE)
        with self.assertRaises(RuntimeError):
            agent.execute_action("IDLE")


class TestBaselines(unittest.TestCase):
    def test_random_agent_is_valid_and_reproducible(self):
        first = RandomAgent(seed=5)
        second = RandomAgent(seed=5)
        choices = [first.decide_action() for _ in range(50)]
        self.assertEqual(choices, [second.decide_action() for _ in range(50)])
        self.assertTrue(set(choices) <= set(ACTIONS))
        self.assertGreater(len(set(choices)), 1)

    def test_idle_agent_always_idles(self):
        agent = IdleAgent()
        agent.perceive(DRY_STATE)
        self.assertEqual(agent.decide_action(), "IDLE")
        self.assertEqual(agent.table_misses, 0)

    def test_baselines_share_the_interface(self):
        for agent in (RandomAgent(seed=0), IdleAgent()):
            for name in ("connect", "perceive", "decide_action", "execute_action"):
                self.assertTrue(callable(getattr(agent, name)))


if __name__ == "__main__":
    unittest.main()
