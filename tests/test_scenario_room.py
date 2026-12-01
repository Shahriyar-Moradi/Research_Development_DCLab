"""Synthetic workflow checks. These tests never create a real model client."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from dclab_rnd.scenario_room.__main__ import STATIC
from dclab_rnd.scenario_room.cases import CASES, evidence, options
from dclab_rnd.scenario_room.engine import Conflict, LiveAgents, ModelUnavailable, Room


class DeskAgents:
    def __init__(self):
        self.contexts = []

    def choose(self, context, allowed):
        self.contexts.append(context)
        # Take the optional detailed analysis first, then prefer closing the case.
        for action in ("brief", "enriched", *allowed):
            if action in allowed:
                return action, "This team has the necessary inputs."
        raise AssertionError("No eligible task")

    def handoff(self, context, team, action, message, facts):
        self.contexts.append(context)
        return f"{team} reviewed {context.get('desk_question', action)}."


class TestScenarioRoom(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.agents = DeskAgents()
        self.room = Room(Path(temp.name), self.agents)

    def step(self, case, action="step", **kwargs):
        return self.room.update(case["id"], case["revision"], action, **kwargs)

    def review(self, case):
        for _ in range(8):
            if case["status"] == "review":
                return case
            case = self.step(case)
        self.fail("The bounded task graph did not reach owner review")

    def test_multiple_scenarios_require_all_team_inputs_and_owner_approval(self):
        for key in CASES:
            with self.subTest(key=key):
                case = self.room.create(key, 18)
                with self.assertRaises(Conflict):
                    self.step(case, "approve")
                case = self.review(case)
                self.assertEqual(
                    set(case["completed"]),
                    {"scope", "audit", "enriched", "capacity", "terms", "brief"},
                )
                self.assertLess(
                    case["completed"].index("audit"),
                    case["completed"].index("enriched"),
                )
                self.assertEqual(len({e["team"] for e in case["events"]}), 5)
                saved = self.step(case, "approve")
                self.assertEqual(self.room.read(case["id"]), saved)
                with self.assertRaises(Conflict):
                    self.step(saved, "approve")

    def test_revision_reuses_model_and_rechecks_operating_limits(self):
        case = self.review(self.room.create("renewal", 18))
        proposal = case["events"][-1]["evidence"]
        self.assertEqual(proposal["max_funded_calls"], 12)
        original = proposal["proposed_call_list"]
        self.assertEqual(len(set(original)), 12)
        case = self.step(case, "revise", limit=0, note="Freeze outreach")
        self.assertNotIn("capacity", case["completed"])
        case = self.review(case)
        with self.assertRaises(Conflict):
            self.step(case, "approve")
        case = self.step(case, "revise", limit=6, note="Six calls are available")
        self.assertEqual(
            self.review(case)["events"][-1]["evidence"]["proposed_call_list"],
            original[:6],
        )

    def test_team_question_is_shared_without_completing_a_task(self):
        case = self.step(
            self.room.create("delivery", 6, note="Use dispatch-time inputs.")
        )
        reviewed = self.step(
            case, "consult", team="Data Science", note="Which timestamps are too late?"
        )
        self.assertEqual(case["completed"], reviewed["completed"])
        self.assertIn("timestamps", reviewed["events"][-1]["handoff"])
        self.step(reviewed)
        context = self.agents.contexts[-1]
        self.assertEqual(context["owner_note"], "Use dispatch-time inputs.")
        self.assertEqual(context["recent_events"][-1]["action"], "consult")
        with self.assertRaises(Conflict):
            self.step(case)
        with self.assertRaises(ValueError):
            self.step(
                self.room.read(case["id"]), "consult", team="Unknown", note="Status?"
            )

    def test_failed_or_invalid_action_is_retryable_and_atomic(self):
        case = self.room.create("price", 150)
        with (
            patch.object(
                self.agents, "handoff", side_effect=ModelUnavailable("Offline")
            ),
            self.assertRaises(ModelUnavailable),
        ):
            self.step(case)
        self.assertEqual(self.room.read(case["id"]), case)
        with (
            patch.object(self.agents, "choose", return_value=("approve", "skip")),
            self.assertRaises(ModelUnavailable),
        ):
            self.step(case)
        self.assertEqual(self.step(case)["revision"], 1)

    def test_numeric_evidence_and_available_tasks(self):
        self.assertEqual(set(options("renewal", [])), {"scope"})
        self.assertNotIn("enriched", options("delivery", ["scope", "terms"]))
        eta = evidence("delivery", True)
        self.assertGreater(eta["estimated_minutes"], 0)
        self.assertLess(
            eta["validation_mae_minutes"],
            evidence("delivery", False)["validation_mae_minutes"],
        )
        price = evidence("price", True)
        self.assertEqual(price["exposures_per_arm"], 600)
        lo, hi = price["interval_95_eur"]
        self.assertLess(lo, price["difference_eur"])
        self.assertGreater(hi, price["difference_eur"])

    def test_model_must_choose_an_available_action_and_return_a_finding(self):
        agents = LiveAgents.__new__(LiveAgents)
        agents.ask = Mock(return_value={"answer": "unknown", "reason": "invented"})
        with self.assertRaises(ModelUnavailable):
            agents.choose({}, {"audit": "Check the outcome"})
        agents.ask.return_value = {
            "answer": "Check the outcome",
            "reason": "Inspect the time of prediction.",
        }
        self.assertEqual(agents.choose({}, {"audit": "Check the outcome"})[0], "audit")
        agents.ask.return_value = {"findings": []}
        with self.assertRaises(ModelUnavailable):
            agents.handoff({}, "Data Science", "audit", "test", {})

    def test_truncated_reply_rechecks_budget_before_retry(self):
        agents = LiveAgents.__new__(LiveAgents)
        agents.cap = 0.05
        agents.gateway = Mock()
        agents.gateway.usage.spent.side_effect = [0, 0.05]
        client = Mock(spent_eur=0)
        client.complete.return_value = {"content": "", "finish_reason": "length"}
        agents.clients = {"decision_answer": client}
        with (
            patch(
                "dclab_rnd.scenario_room.engine.control.live_allowed", return_value=True
            ),
            self.assertRaisesRegex(ModelUnavailable, "budget"),
        ):
            agents.ask("decision_answer", "Choose a task.", {})
        client.complete.assert_called_once()

    def test_recordings_replay_legal_tasks_and_publish_only_visible_case_records(self):
        raw = (STATIC / "scenario-replays.js").read_text()
        saved = json.loads(
            raw.removeprefix("const scenarioReplays = ").removesuffix(";\n")
        )
        self.assertEqual({r["scenario"] for r in saved}, set(CASES))
        for recording in saved:
            done = []
            for event in recording["events"]:
                self.assertLessEqual(
                    set(event),
                    {
                        "action",
                        "team",
                        "task",
                        "reason",
                        "handoff",
                        "evidence",
                        "result",
                    },
                )
                action = event["action"]
                if action == "consult":
                    self.assertTrue(event["handoff"])
                elif action == "approve":
                    self.assertIn("brief", done)
                else:
                    self.assertIn(action, options(recording["scenario"], done))
                    done.append(action)
            self.assertEqual(recording["events"][-1]["action"], "approve")

    def test_offline_catalog_matches_the_live_scenarios(self):
        raw = (STATIC / "scenario-catalog.js").read_text()
        catalog = json.loads(
            raw.removeprefix("const scenarioCatalog = ").removesuffix(";\n")
        )
        self.assertEqual(catalog, {key: asdict(case) for key, case in CASES.items()})
