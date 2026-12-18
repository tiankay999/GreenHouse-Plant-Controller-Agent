"""Tests for report_builder.py: every number comes from results/, none is missing."""

import re
import unittest

from report_builder import (
    GENERATED_NOTE, REPORT_MD, TEMPLATE, build_context, lookup, markdown_to_html, render,
)


class TestRender(unittest.TestCase):
    def test_values_are_filled_and_rounded(self):
        context = {"a": {"b": 12.345, "n": 7}}
        self.assertEqual(render("{{a.b}}% of {{a.n}}", context), "12.3% of 7")
        self.assertEqual(render("{{a.b|0}}", context), "12")

    def test_unknown_or_group_placeholder_stops_the_build(self):
        for path in ("a.typo", "a", "a.b.c"):
            with self.subTest(path=path), self.assertRaises(KeyError):
                lookup({"a": {"b": 1.0}}, path)


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = render(TEMPLATE.read_text(encoding="utf-8"), build_context())

    def test_no_placeholder_left(self):
        self.assertNotIn("{{", self.text)

    def test_report_md_is_up_to_date(self):
        # Fails if results or the template changed without running build-report.
        # E7's timing rows are skipped: they differ a little on every run.
        def stable_lines(text):
            return [line for line in text.splitlines()
                    if not line.endswith(("| measured |", "| extrapolated |"))]
        self.assertEqual(stable_lines(REPORT_MD.read_text(encoding="utf-8")),
                         stable_lines(GENERATED_NOTE + self.text))

    def test_all_sections_and_figures_present(self):
        numbers = [int(n) for n in re.findall(r"^## (\d+)\.", self.text, flags=re.M)]
        self.assertEqual(numbers, list(range(1, 11)))
        self.assertEqual(len(set(re.findall(r"figures/e(\d)_", self.text))), 7)

    def test_html_embeds_every_figure(self):
        self.assertEqual(markdown_to_html(self.text).count("data:image/png;base64,"), 7)


if __name__ == "__main__":
    unittest.main()
