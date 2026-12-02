"""Public Home examples remain reproducible and linked to the results they describe."""

import json
import unittest

from dclab_rnd.scenario_room.worked_cases import OUT, build


class WorkedCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case["key"]: case for case in build()}

    def test_published_cases_match_the_source_run_and_return_every_assignment(self):
        published = json.loads(OUT.read_text())
        self.assertEqual(list(self.cases.values()), published)
        self.assertEqual(
            set(self.cases),
            {"fraud", "churn", "segmentation", "retention", "sizing", "marketing"},
        )
        for case in published:
            with self.subTest(case=case["key"]):
                report = case["team_report"]
                self.assertEqual(report["status"], "complete")
                self.assertTrue(report["simulated"])
                self.assertEqual(
                    set(report["child_reports"]),
                    {step["id"] for step in case["assignments"]},
                )
                self.assertTrue(
                    all(step["parent"] == case["key"] for step in case["assignments"])
                )

    def test_decisions_respect_capacity_randomization_and_market_assumptions(self):
        self.assertEqual(len(self.cases["churn"]["evidence"]["call_queue"]), 12)
        fraud = self.cases["fraud"]["evidence"]
        self.assertTrue(fraud["within_capacity"])
        self.assertEqual(fraud["holdout_uses"], 1)
        self.assertEqual(
            sum(self.cases["segmentation"]["evidence"]["sizes"].values()), 750
        )
        retention = self.cases["retention"]["evidence"]["comparisons"]
        self.assertGreater(retention["email"]["low"], 0)
        self.assertLess(retention["call_minus_email"]["low"], 0)
        self.assertIn("email", self.cases["retention"]["decision"])
        marketing = self.cases["marketing"]["evidence"]["comparisons"]["1"]
        self.assertLess(marketing["low"], 0)
        self.assertGreater(marketing["high"], 0)
        sizing = self.cases["sizing"]["evidence"]
        market = sum(
            t["accounts"] * t["fit"] * t["annual_eur"] for t in sizing["tiers"]
        )
        self.assertEqual(
            [round(market * p) for p in sizing["penetration"]],
            sizing["annual_scenarios_eur"],
        )
