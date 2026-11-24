"""Tests for dclab_rnd.home_intelligence (Home intelligence tasks T4, T5, T6)."""

from __future__ import annotations

import ast
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_core.replicas import orders_decline as OD  # noqa: E402
from dclab_rnd.home_intelligence import run as HI_RUN  # noqa: E402
from dclab_rnd.home_intelligence import settings as HS  # noqa: E402


class ScriptClient:
    """Scripted model client returning predetermined responses or raising errors."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def complete(self, messages, tools=None, *args, **kwargs):
        self.seen.append(json.loads(json.dumps(messages)))
        reply = self.replies.pop(0) if self.replies else "{}"
        if isinstance(reply, Exception):
            raise reply
        return {"content": reply, "tool_calls": [], "usage": {"input_tokens": 1, "output_tokens": 1}}


COLS = {
    "date_column": "order_date",
    "value_column": "order_value",
    "customer_column": "customer_id",
    "by_columns": ("category",),
    "flag_columns": ("out_of_stock",),
    "cost_column": "cost",
}


class HomeIntelligenceTests(unittest.TestCase):
    def test_mode_reads_the_flag(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(HS.FLAG, None)
            self.assertEqual(HS.mode(), "off")
        for val in ("", "0", "off", "false", "no"):
            with mock.patch.dict(os.environ, {HS.FLAG: val}):
                self.assertEqual(HS.mode(), "off")
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            self.assertEqual(HS.mode(), "tools")
        for val in ("1", "on", "roles", "true", "yes"):
            with mock.patch.dict(os.environ, {HS.FLAG: val}):
                self.assertEqual(HS.mode(), "roles")

    def test_tools_mode_returns_evidence_and_no_reports(self):
        rep = OD.generate("order_value", seed=1)
        client = ScriptClient()
        out = HI_RUN.run(
            "Why did sales drop?",
            mode="tools",
            frame=rep.orders,
            columns=COLS,
            client=client,
            case_text="Goal: understand sales drop.",
            table_text="Table orders: order_date, order_value, customer_id.",
            said=["My sales went down."],
        )
        self.assertEqual(out["mode"], "tools")
        self.assertGreaterEqual(len(out["evidence"]), 6)
        self.assertEqual(out["reports"], [])
        self.assertEqual(client.seen, [])

    def test_roles_mode_asks_three_roles_in_order(self):
        rep = OD.generate("order_value", seed=1)
        client = ScriptClient(
            json.dumps({"findings": [{"type": "hypothesis", "text": "Average order value dropped.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "unknown", "text": "Confirm net vs gross revenue.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "fact", "text": "Main driver is order value.", "evidence": ["E1"]}]}),
        )
        out = HI_RUN.run(
            "Why did sales drop?",
            mode="roles",
            frame=rep.orders,
            columns=COLS,
            client=client,
            case_text="Goal: understand sales drop.",
            table_text="Table orders: order_date, order_value, customer_id.",
            said=["My sales went down."],
        )
        self.assertEqual([r["role"] for r in out["reports"]], ["framing", "business", "analyst"])
        self.assertTrue(all(r["status"] == "ok" for r in out["reports"]))
        self.assertEqual(len(client.seen), 3)

    def test_only_the_analyst_is_shown_the_evidence(self):
        rep = OD.generate("order_value", seed=1)
        client = ScriptClient(
            json.dumps({"findings": [{"type": "hypothesis", "text": "Price or mix shifted.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "hypothesis", "text": "Revenue equals buyers times orders times basket.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "fact", "text": "Average order value fell.", "evidence": ["E1"]}]}),
        )
        out = HI_RUN.run(
            "Why did sales drop?",
            mode="roles",
            frame=rep.orders,
            columns=COLS,
            client=client,
            case_text="Goal: understand sales drop.",
            table_text="Table orders.",
            said=["My sales went down."],
        )
        e1_text = out["evidence"][0]["text"]
        framing_user = client.seen[0][1]["content"]
        business_user = client.seen[1][1]["content"]
        analyst_user = client.seen[2][1]["content"]
        self.assertNotIn("E1:", framing_user)
        self.assertNotIn(e1_text, framing_user)
        self.assertNotIn("E1:", business_user)
        self.assertNotIn(e1_text, business_user)
        self.assertIn("E1:", analyst_user)
        self.assertIn(e1_text, analyst_user)

    def test_a_role_that_fails_gives_a_failed_report_and_the_others_still_run(self):
        rep = OD.generate("order_value", seed=1)
        client = ScriptClient(
            json.dumps({"findings": [{"type": "hypothesis", "text": "Order value fell.", "evidence": []}]}),
            RuntimeError("upstream timeout"),
            json.dumps({"findings": [{"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E1"]}]}),
        )
        out = HI_RUN.run(
            "Why did sales drop?",
            mode="roles",
            frame=rep.orders,
            columns=COLS,
            client=client,
            case_text="Goal: understand sales drop.",
            table_text="Table orders.",
            said=["My sales went down."],
        )
        by_role = {r["role"]: r for r in out["reports"]}
        self.assertEqual(by_role["framing"]["status"], "ok")
        self.assertEqual(by_role["business"]["status"], "failed")
        self.assertIn("timeout", by_role["business"]["error"])
        self.assertEqual(by_role["analyst"]["status"], "ok")

    def test_without_a_table_the_analyst_is_skipped_and_no_fact_survives(self):
        client = ScriptClient(
            json.dumps({"findings": [{"type": "fact", "text": "Customers stopped buying.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "fact", "text": "Discounts cut revenue.", "evidence": ["E1"]}]}),
        )
        out = HI_RUN.run(
            "Why did sales drop?",
            mode="roles",
            frame=None,
            columns={},
            client=client,
            case_text="Goal: understand sales drop.",
            table_text="No table shared.",
            said=["My sales went down."],
        )
        self.assertEqual(out["evidence"], [])
        by_role = {r["role"]: r for r in out["reports"]}
        self.assertEqual(by_role["analyst"]["status"], "skipped")
        self.assertEqual(len(client.seen), 2)
        for rep_item in out["reports"]:
            for f in rep_item["findings"]:
                self.assertNotEqual(f["type"], "fact")

    def test_a_number_in_a_role_answer_that_no_evidence_holds_is_dropped(self):
        rep = OD.generate("order_value", seed=1)
        client = ScriptClient(
            json.dumps({"findings": [{"type": "hypothesis", "text": "Churn jumped 67.3% last quarter.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "unknown", "text": "Confirm revenue definition.", "evidence": []}]}),
            json.dumps({"findings": [
                {"type": "fact", "text": "Revenue plunged 88.8% on Tuesday.", "evidence": ["E1"]},
                {"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E1"]},
            ]}),
        )
        out = HI_RUN.run(
            "Why did sales drop?",
            mode="roles",
            frame=rep.orders,
            columns=COLS,
            client=client,
            case_text="Goal: understand sales drop.",
            table_text="Table orders.",
            said=["My sales went down."],
        )
        self.assertGreaterEqual(len(out["dropped"]), 2)
        kept_texts = [f["text"] for r in out["reports"] for f in r["findings"]]
        self.assertFalse(any("67.3%" in t or "88.8%" in t for t in kept_texts))
        self.assertTrue(any("Average order value" in t for t in kept_texts))

    def test_the_new_module_never_imports_teamspace(self):
        pkg_dir = ROOT / "dclab_rnd" / "home_intelligence"
        files = sorted(pkg_dir.rglob("*.py"))
        self.assertTrue(files, "home_intelligence package has no python files")
        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("teamspace", alias.name.lower(), f"{path} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn("teamspace", mod.lower(), f"{path} imports from {mod}")
                    for alias in node.names:
                        self.assertNotIn("teamspace", alias.name.lower(), f"{path} imports {alias.name}")


if __name__ == "__main__":
    unittest.main()
