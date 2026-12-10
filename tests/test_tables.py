"""Unit tests for table_generator.py: the three lookup-table strategies.

The full depth-3 offline search takes about 20 seconds, so these tests
check completeness with a depth-1 search table and check depth-3 choices
on a few individual states with search_action_for_state().
"""

import tempfile
import unittest
from pathlib import Path

from greenhouse_env import ACTIONS, SENSORS
from table_generator import (
    all_states,
    choose_action_by_rules,
    key_to_state,
    load_table,
    manual_table,
    offline_search_table,
    rule_based_table,
    save_table,
    search_action_for_state,
    state_to_key,
    timed_generation,
)

# States where the plant is in danger, with the action any sensible table must pick.
CRITICAL_CASES = {
    ("VERY_DRY", "GOOD", "GOOD", "DAY", "FULL"): "WATER",
    ("VERY_DRY", "GOOD", "GOOD", "NIGHT", "LOW"): "WATER",
    ("VERY_DRY", "GOOD", "GOOD", "DAY", "EMPTY"): "REFILL",
    ("GOOD", "HOT", "GOOD", "DAY", "FULL"): "VENT",
    ("GOOD", "COLD", "GOOD", "NIGHT", "FULL"): "HEAT",
}


class TestStateSpace(unittest.TestCase):
    def test_all_states_has_288_unique_valid_tuples(self):
        states = all_states()
        self.assertEqual(len(states), 288)
        self.assertEqual(len(set(states)), 288)
        for state in states:
            for sensor, name in zip(SENSORS, state):
                self.assertIn(name, sensor.__members__)

    def test_order_is_deterministic(self):
        self.assertEqual(all_states(), all_states())


class TestManualTable(unittest.TestCase):
    def test_twelve_rows_covering_moisture_by_tank(self):
        table = manual_table()
        self.assertEqual(len(table), 12)
        expected_keys = {(m, t) for m in ("VERY_DRY", "DRY", "GOOD", "WET")
                         for t in ("EMPTY", "LOW", "FULL")}
        self.assertEqual(set(table), expected_keys)
        self.assertTrue(all(action in ACTIONS for action in table.values()))

    def test_manual_rows_are_sensible(self):
        table = manual_table()
        self.assertEqual(table[("VERY_DRY", "FULL")], "WATER")
        self.assertEqual(table[("VERY_DRY", "EMPTY")], "REFILL")
        self.assertEqual(table[("WET", "FULL")], "IDLE")


class TestRuleBasedTable(unittest.TestCase):
    def setUp(self):
        self.table = rule_based_table()

    def test_complete_and_valid(self):
        self.assertEqual(len(self.table), 288)
        self.assertEqual(set(self.table), set(all_states()))
        self.assertTrue(all(action in ACTIONS for action in self.table.values()))

    def test_critical_states(self):
        for state, action in CRITICAL_CASES.items():
            with self.subTest(state=state):
                self.assertEqual(self.table[state], action)

    def test_rule_priorities(self):
        # Very dry soil outranks heat: water first.
        self.assertEqual(choose_action_by_rules(("VERY_DRY", "HOT", "GOOD", "DAY", "FULL")), "WATER")
        # Heat outranks merely dry soil.
        self.assertEqual(choose_action_by_rules(("DRY", "HOT", "GOOD", "DAY", "FULL")), "VENT")
        # Low humidity with an empty tank: refill so misting becomes possible.
        self.assertEqual(choose_action_by_rules(("GOOD", "GOOD", "LOW", "DAY", "EMPTY")), "REFILL")
        self.assertEqual(choose_action_by_rules(("GOOD", "GOOD", "HIGH", "DAY", "FULL")), "VENT")
        self.assertEqual(choose_action_by_rules(("GOOD", "GOOD", "GOOD", "DAY", "FULL")), "IDLE")


class TestOfflineSearchTable(unittest.TestCase):
    def test_depth_one_table_is_complete_and_valid(self):
        table = offline_search_table(depth=1)
        self.assertEqual(len(table), 288)
        self.assertEqual(set(table), set(all_states()))
        self.assertTrue(all(action in ACTIONS for action in table.values()))

    def test_depth_three_critical_states(self):
        for state, action in CRITICAL_CASES.items():
            with self.subTest(state=state):
                self.assertEqual(search_action_for_state(state, depth=3), action)

    def test_search_is_deterministic(self):
        state = ("DRY", "WARM", "LOW", "DAY", "LOW")
        self.assertEqual(search_action_for_state(state, depth=2),
                         search_action_for_state(state, depth=2))


class TestSaveLoad(unittest.TestCase):
    def test_key_conversion_round_trip(self):
        state = ("DRY", "HOT", "LOW", "DAY", "FULL")
        self.assertEqual(state_to_key(state), "DRY|HOT|LOW|DAY|FULL")
        self.assertEqual(key_to_state(state_to_key(state)), state)

    def test_round_trip_is_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            for table in (manual_table(), rule_based_table()):
                path = Path(tmp) / "table.json"
                save_table(table, path)
                self.assertEqual(load_table(path), table)

    def test_saved_file_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a.json", Path(tmp) / "b.json"
            save_table(rule_based_table(), first)
            save_table(rule_based_table(), second)
            self.assertEqual(first.read_text(), second.read_text())

    def test_load_rejects_invalid_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"GOOD|FULL": "DANCE"}')
            with self.assertRaises(ValueError):
                load_table(path)


class TestTiming(unittest.TestCase):
    def test_timed_generation_returns_table_and_seconds(self):
        table, seconds = timed_generation(manual_table)
        self.assertEqual(len(table), 12)
        self.assertGreaterEqual(seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
