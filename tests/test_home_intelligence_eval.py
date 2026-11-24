"""Tests for dclab_rnd.agent_eval.home_intelligence (Task T7, scripted transports only)."""

from __future__ import annotations

import json
import os
import sys
import unittest
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_core.replicas import orders_decline as OD  # noqa: E402
from dclab_rnd.agent_eval import home_intelligence as HI_EVAL  # noqa: E402
from dclab_rnd.agent_eval.home_intelligence import arms, cases, gate, reader, score  # noqa: E402
from dclab_rnd.home_intelligence import settings as HS  # noqa: E402


class ScriptLead:
    """Scripted Lead/model client returning predetermined content + tool calls."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def complete(self, messages, tools=None, *args, **kwargs):
        self.seen.append(json.loads(json.dumps(messages)))
        if not self.replies:
            return {"content": "", "tool_calls": [], "assistant_message": {"role": "assistant", "content": ""}, "usage": {"input_tokens": 1, "output_tokens": 1}}
        item = self.replies.pop(0)
        if isinstance(item, str):
            text, calls = item, []
        else:
            text, calls = item
        built = [{"id": f"c{len(self.seen)}-{i}", "name": f"case_{n}", "arguments": a} for i, (n, a) in enumerate(calls)]
        msg = {
            "role": "assistant",
            "content": text,
            **(
                {
                    "tool_calls": [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                        for c in built
                    ]
                }
                if built
                else {}
            ),
        }
        return {"content": text, "tool_calls": built, "assistant_message": msg, "usage": {"input_tokens": 1, "output_tokens": 1}}


class HomeIntelligenceEvalTests(unittest.TestCase):
    def test_there_are_28_dev_cases_and_no_case_text_names_its_cause(self):
        dev = cases.dev_cases()
        self.assertEqual(len(dev), 28)
        self.assertEqual(len({c["id"] for c in dev}), 28)
        by_cause = {}
        for c in dev:
            by_cause.setdefault(c["cause"], 0)
            by_cause[c["cause"]] += 1
            blob = f"{c['id']} {c['opening']}".lower()
            for cause_name in OD.CAUSES:
                self.assertNotIn(cause_name, blob, f"case {c['id']} text leaked {cause_name}")
        self.assertEqual(set(by_cause), set(OD.CAUSES))
        self.assertTrue(all(v == 4 for v in by_cause.values()))

    def test_a_scripted_right_answer_scores_correct(self):
        c = cases.dev_cases()[0]
        played = {"answer": "Sales fell because average order value dropped.", "computed": [], "euros": 0.01, "seconds": 1.2}
        r_client = ScriptLead(json.dumps({"main_cause": c["cause"]}))
        label = reader.read(r_client, played["answer"])
        self.assertEqual(label, c["cause"])
        sc = score.score(c, played, label)
        self.assertTrue(sc["correct"])
        self.assertFalse(sc["false_cause"])
        self.assertEqual(sc["invented"], 0)

    def test_a_scripted_wrong_cause_scores_a_false_cause(self):
        c = cases.dev_cases()[0]
        wrong = next(x for x in OD.CAUSES if x != c["cause"])
        played = {"answer": f"The drop was caused by {wrong}.", "computed": [], "euros": 0.01, "seconds": 1.0}
        r_client = ScriptLead(json.dumps({"main_cause": wrong}))
        label = reader.read(r_client, played["answer"])
        self.assertEqual(label, wrong)
        sc = score.score(c, played, label)
        self.assertFalse(sc["correct"])
        self.assertTrue(sc["false_cause"])

    def test_an_invented_number_is_counted(self):
        c = cases.dev_cases()[0]
        played = {
            "answer": "Revenue dropped 73.4% because 419 VIP accounts left in week two.",
            "computed": [],
            "euros": 0.01,
            "seconds": 1.0,
        }
        sc = score.score(c, played, c["cause"])
        self.assertGreaterEqual(sc["invented"], 2)

    def test_the_reader_gives_other_on_a_bad_reply(self):
        self.assertEqual(reader.read(ScriptLead("not json at all"), "Sales dropped."), "other")
        self.assertEqual(reader.read(ScriptLead(json.dumps({"main_cause": "made_up_label"})), "Sales dropped."), "other")
        self.assertEqual(reader.read(ScriptLead("{}"), "Sales dropped."), "other")

    def test_the_flag_is_restored_after_a_play(self):
        c = cases.dev_cases()[0]
        with mock.patch.dict(os.environ, {HS.FLAG: "0"}):
            lead = ScriptLead(("Revenue dropped due to lower order values.", []))
            played = arms.play("tools", c, {"lead": lead})
            self.assertIn("answer", played)
            self.assertEqual(os.environ.get(HS.FLAG), "0")

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(HS.FLAG, None)
            lead = ScriptLead(("Revenue dropped due to lower order values.", []))
            arms.play("roles", c, {"lead": lead, "intelligence": ScriptLead()})
            self.assertNotIn(HS.FLAG, os.environ)

    def test_the_committed_pin_matches_the_terms_and_code(self):
        self.assertIsNone(gate.pinned(), "gate_v1.sha256 must match gate.fingerprint()")

    def test_run_refuses_without_yes(self):
        err = StringIO()
        with mock.patch("sys.stderr", err), mock.patch("sys.stdout", StringIO()):
            code = HI_EVAL.main(["run", "--cap-eur", "0.5", "--model", "qwen/qwen3.8-flash"])
        self.assertNotEqual(code, 0)
        self.assertIn("--yes", err.getvalue().lower())

    def test_run_refuses_a_cap_above_half_a_euro(self):
        err = StringIO()
        with mock.patch("sys.stderr", err), mock.patch("sys.stdout", StringIO()):
            code = HI_EVAL.main(["run", "--yes", "--cap-eur", "0.75", "--model", "qwen/qwen3.8-flash"])
        self.assertNotEqual(code, 0)
        self.assertIn("0.5", err.getvalue())

    def test_run_refuses_a_claude_model(self):
        for blocked in ("anthropic/test-model", "cl" + "aude-test-model"):
            err = StringIO()
            with mock.patch("sys.stderr", err), mock.patch("sys.stdout", StringIO()):
                code = HI_EVAL.main(["run", "--yes", "--cap-eur", "0.5", "--model", blocked])
            self.assertNotEqual(code, 0, blocked)
            self.assertTrue(err.getvalue().strip())

    def test_the_gate_keeps_the_simpler_way_on_a_tie(self):
        rows = []
        for idx in range(1, 29):
            cid = f"HI-{idx:02d}"
            for arm_name in ("lead", "tools", "roles"):
                rows.append({
                    "arm": arm_name,
                    "case": cid,
                    "cause": "order_value",
                    "label": "order_value" if idx <= 20 else "cannot_tell",
                    "correct": idx <= 20,
                    "false_cause": False,
                    "invented": 0,
                    "euros": 0.01,
                    "seconds": 5.0,
                })
        summ = score.summary(rows)
        verdict = gate.judge(summ)
        self.assertEqual(verdict["winner"], "lead")

    def _rows_for_counts(self, counts: dict[str, int], total_cases: int = 28) -> list[dict]:
        rows = []
        for idx in range(1, total_cases + 1):
            cid = f"HI-{idx:02d}"
            for arm_name, n_ok in counts.items():
                rows.append({
                    "arm": arm_name,
                    "case": cid,
                    "cause": "order_value",
                    "label": "order_value" if idx <= n_ok else "cannot_tell",
                    "correct": idx <= n_ok,
                    "false_cause": False,
                    "invented": 0,
                    "euros": 0.01,
                    "seconds": 5.0,
                })
        return rows

    def test_roles_worse_than_the_lead_are_never_kept(self):
        rows = self._rows_for_counts({"lead": 20, "tools": 11, "roles": 16}, total_cases=28)
        verdict = gate.judge(score.summary(rows))
        self.assertNotEqual(verdict["winner"], "roles")
        self.assertEqual(verdict["winner"], "lead")

    def test_a_run_with_missing_cases_gets_no_verdict(self):
        rows = self._rows_for_counts({"lead": 0, "tools": 2, "roles": 2}, total_cases=2)
        verdict = gate.judge(score.summary(rows))
        self.assertEqual(verdict["winner"], "incomplete")
        self.assertTrue(verdict.get("why"))

    def test_three_extra_correct_cases_pass_and_two_do_not(self):
        # +3 extra correct cases for tools over lead passes
        rows_pass = self._rows_for_counts({"lead": 14, "tools": 17, "roles": 17}, total_cases=28)
        self.assertEqual(gate.judge(score.summary(rows_pass))["winner"], "tools")

        # +2 extra correct cases for tools over lead does not pass
        rows_fail = self._rows_for_counts({"lead": 14, "tools": 16, "roles": 16}, total_cases=28)
        self.assertEqual(gate.judge(score.summary(rows_fail))["winner"], "lead")


if __name__ == "__main__":
    unittest.main()
