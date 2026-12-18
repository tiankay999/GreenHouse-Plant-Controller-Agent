"""Tests for gui.py.

GreenhouseSession needs no Tkinter and is always tested. The window tests are
skipped on machines without Tkinter or without a display.
"""

import contextlib
import io
import unittest
from unittest import mock

import gui
from agent import TableDrivenAgent
from greenhouse_env import GreenhouseEnvironment
from gui import GreenhouseSession, plant_look
from simulation import run_episode
from table_generator import rule_based_table


def play(session):
    """Step a session to the end of its episode and return its performance."""
    while not session.env.is_done():
        session.step()
    return session.env.performance()


class TestSession(unittest.TestCase):
    def setUp(self):
        self.session = GreenhouseSession({"rule_based": rule_based_table()})

    def test_same_result_as_the_normal_loop(self):
        performance = play(self.session)
        normal = run_episode(GreenhouseEnvironment(), TableDrivenAgent(rule_based_table()))
        self.assertEqual(performance["score"], normal["score"])
        self.assertEqual(performance["healthy_ticks"], normal["healthy_ticks"])

    def test_step_after_the_end_does_nothing(self):
        play(self.session)
        self.session.step()
        self.assertEqual(self.session.env.tick, 48)

    def test_reset_restarts_but_keeps_switches(self):
        self.session.rows_deleted = True
        self.session.apply_options()
        self.session.step()
        self.session.reset()
        self.assertEqual(self.session.env.tick, 0)
        self.assertIsNone(self.session.last_tick)
        self.assertEqual(len(self.session.agent.lookup_table), 144)

    def test_every_switch_makes_the_plant_worse(self):
        baseline = play(self.session)["healthy_ticks"]
        for switch in ("rows_deleted", "sensor_broken", "weather_on"):
            with self.subTest(switch=switch):
                session = GreenhouseSession({"rule_based": rule_based_table()})
                setattr(session, switch, True)
                session.apply_options()
                self.assertLess(play(session)["healthy_ticks"], baseline)

    def test_switch_can_be_undone_mid_episode(self):
        self.session.sensor_broken = self.session.rows_deleted = True
        self.session.apply_options()
        self.session.step()
        self.session.sensor_broken = self.session.rows_deleted = False
        self.session.apply_options()
        self.assertEqual(self.session.env.observability, "full")
        self.assertEqual(len(self.session.agent.lookup_table), 288)

    def test_plant_look_changes_with_health(self):
        starts = (("GOOD", "GOOD", "GOOD", "DAY", "FULL"), ("GOOD", "WARM", "GOOD", "DAY", "FULL"),
                  ("GOOD", "HOT", "GOOD", "DAY", "FULL"))
        looks = [plant_look(GreenhouseEnvironment(start_state=s)) for s in starts]
        self.assertEqual(len({color for color, _ in looks}), 3)
        self.assertEqual([droop for _, droop in looks], sorted(droop for _, droop in looks))


class TestMissingTkinter(unittest.TestCase):
    def test_clear_message(self):
        output = io.StringIO()
        with mock.patch.object(gui, "tk", None), contextlib.redirect_stdout(output):
            self.assertEqual(gui.run_gui(), 1)
        self.assertIn("sudo apt install python3-tk", output.getvalue())


class TestWindow(unittest.TestCase):
    def setUp(self):
        if gui.tk is None:
            self.skipTest("Tkinter is not installed")
        try:
            self.root = gui.tk.Tk()
        except gui.tk.TclError:
            self.skipTest("no display available")
        self.root.withdraw()  # keep the test window off the screen
        self.addCleanup(self.root.destroy)
        self.app = gui.Dashboard(self.root,
                                 GreenhouseSession({"rule_based": rule_based_table()}))

    def test_step_start_pause_reset(self):
        self.app.buttons["Step"].invoke()
        self.assertEqual(self.app.session.env.tick, 1)
        self.app.buttons["Start"].invoke()
        self.assertIsNotNone(self.app.timer)
        self.app.buttons["Pause"].invoke()
        self.assertIsNone(self.app.timer)
        self.app.buttons["Reset"].invoke()
        self.assertEqual(self.app.session.env.tick, 0)

    def test_buttons_disabled_when_episode_is_over(self):
        while not self.app.session.env.is_done():
            self.app.step()
        self.assertEqual(str(self.app.buttons["Start"]["state"]), "disabled")
        self.assertEqual(str(self.app.buttons["Step"]["state"]), "disabled")

    def test_preset_change_starts_a_new_episode(self):
        self.app.step()
        self.app.preset_choice.set("Fully critical, hot")
        self.app.on_preset()
        self.assertEqual(self.app.session.env.true_state()[0], "VERY_DRY")
        self.assertEqual(self.app.session.env.tick, 0)


if __name__ == "__main__":
    unittest.main()
