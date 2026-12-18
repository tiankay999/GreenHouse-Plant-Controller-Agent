"""Tests for experiments.py: helper logic plus a small smoke run of E1-E7."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from experiments import (
    ExperimentSettings,
    OutputDirs,
    UnseenValueEnvironment,
    best_possible_play,
    evaluate,
    multi_zone_table,
    print_summary,
    remove_rows,
    run_all,
)
from agent import TableDrivenAgent
from greenhouse_env import GreenhouseEnvironment
from simulation import run_episode
from table_generator import all_states, rule_based_table

# Same code paths as the real run, but only a few episodes of each.
SMALL = ExperimentSettings(start_states=tuple(all_states()[::48]), edge_case_seeds=2,
                           removal_percents=(0, 50), removal_seeds=2,
                           noise_probs=(0.0, 0.5), noise_seeds=2,
                           max_zones=2, measured_zones=1)


class TestHelpers(unittest.TestCase):
    def test_remove_rows_count_and_reproducibility(self):
        table = rule_based_table()
        half = remove_rows(table, 50, seed=1)
        self.assertEqual(len(half), 144)
        self.assertEqual(half, remove_rows(table, 50, seed=1))
        self.assertNotEqual(half, remove_rows(table, 50, seed=2))
        self.assertEqual(len(table), 288)  # the original is untouched

    def test_removals_are_nested(self):
        table = rule_based_table()
        self.assertLessEqual(set(remove_rows(table, 60, 3)), set(remove_rows(table, 20, 3)))

    def test_health_counts_ticks_after_death_as_unhealthy(self):
        # Idle from all GOOD: one healthy tick, then the plant dies early.
        row = evaluate("idle", {}, [(("GOOD", "GOOD", "GOOD", "DAY", "FULL"), 0)])
        self.assertEqual(row["survival_percent"], 0)
        self.assertAlmostEqual(row["mean_health_percent"], 100 / 48, places=2)

    def test_unseen_value_only_changes_the_percept(self):
        env = UnseenValueEnvironment(("GOOD", "COLD", "GOOD", "DAY", "FULL"), ("COLD",))
        self.assertEqual(env.percept()[1], "FREEZING")
        self.assertEqual(env.true_state()[1], "COLD")

    def test_two_zone_table_is_the_square(self):
        self.assertEqual(len(multi_zone_table(2)), 288 ** 2)


class TestBestPossiblePlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.best_ticks, cls.survivable = best_possible_play()

    def test_unwinnable_and_winnable_starts(self):
        self.assertNotIn(("VERY_DRY", "COLD", "LOW", "NIGHT", "EMPTY"), self.survivable)
        self.assertIn(("DRY", "HOT", "GOOD", "DAY", "EMPTY"), self.survivable)

    def test_no_agent_beats_the_bound(self):
        table = rule_based_table()
        for state in all_states()[::7]:
            env = GreenhouseEnvironment(start_state=state)
            result = run_episode(env, TableDrivenAgent(table))
            self.assertLessEqual(result["healthy_ticks"], self.best_ticks[state])

    def test_matches_independent_forward_search(self):
        # 28 of 48 ticks (58.3%) was found by a separate forward search.
        self.assertEqual(self.best_ticks[("GOOD", "GOOD", "GOOD", "DAY", "FULL")], 28)


class TestSmokeRun(unittest.TestCase):
    def test_run_all_writes_every_file(self):
        tables = {"rule_based": rule_based_table(), "offline_search": rule_based_table()}
        with tempfile.TemporaryDirectory() as tmp:
            out = OutputDirs(Path(tmp) / "results", Path(tmp) / "figures")
            with contextlib.redirect_stdout(io.StringIO()):
                print_summary(run_all(tables, SMALL, out))
            csvs = sorted(out.results.glob("*.csv"))
            experiments = {path.name[:2] for path in csvs}
            self.assertEqual(experiments, {f"e{i}" for i in range(1, 8)})
            self.assertEqual(len(list(out.figures.glob("*.png"))), 7)
            for path in csvs:
                with path.open() as handle:
                    self.assertGreater(len(list(csv.DictReader(handle))), 0)
            summary = json.loads((out.results / "summary.json").read_text())
            self.assertEqual(set(summary) & {"e1", "e3", "e4", "e5", "e6", "e7"},
                             {"e1", "e3", "e4", "e5", "e6", "e7"})


if __name__ == "__main__":
    unittest.main()
