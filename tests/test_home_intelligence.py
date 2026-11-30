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


class LeadScript:
    """Scripted Lead client that also records the offered tool names."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []
        self.tools_seen: list[list[str]] = []

    def complete(self, messages, tools=None, *args, **kwargs):
        self.seen.append(json.loads(json.dumps(messages)))
        names = [t.get("function", {}).get("name") or t.get("name") or "" for t in (tools or [])]
        self.tools_seen.append(names)
        text, calls = self.replies.pop(0) if self.replies else ("", [])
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


ORDER_VIEW = [
    {"name": "order_id", "kind": "text", "noticed": ["identifier"]},
    {"name": "customer_id", "kind": "text", "noticed": ["identifier"]},
    {"name": "order_date", "kind": "date", "noticed": []},
    {"name": "order_value", "kind": "numeric", "noticed": []},
    {"name": "cost", "kind": "numeric", "noticed": []},
    {"name": "category", "kind": "category", "noticed": []},
    {"name": "out_of_stock", "kind": "numeric", "noticed": []},
]


def _lead_state(cause: str = "order_value", seed: int = 1, intelligence_client=None):
    from dclab_core import case as C
    from dclab_rnd.agents import case_agent as A

    rep = OD.generate(cause, seed=seed)
    return A.CaseState(
        case=C.new("case-intel", ["My sales went down in the last three months."]),
        table=A.table_of("orders.csv", ORDER_VIEW, len(rep.orders)),
        frame=rep.orders,
        intelligence_client=intelligence_client,
    )


class IntelligenceToolTests(unittest.TestCase):
    def test_with_the_flag_off_the_lead_is_offered_todays_tools(self):
        from dclab_rnd.agents import case_agent as A

        with mock.patch.dict(os.environ, {HS.FLAG: "0"}):
            off = A.offered()
            self.assertNotIn("case_intelligence", off)
            self.assertEqual(len(off), len(A.TOOL_NAMES) - 1)

    def test_with_the_flag_on_the_lead_is_offered_the_tool(self):
        from dclab_rnd.agents import case_agent as A

        for val in ("tools", "1"):
            with mock.patch.dict(os.environ, {HS.FLAG: val}):
                on = A.offered()
                self.assertIn("case_intelligence", on)
                self.assertEqual(on, A.TOOL_NAMES)

    def test_the_tool_adds_evidence_to_what_may_be_said(self):
        import re
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
                by_columns=["category"],
                flag_columns=["out_of_stock"],
                cost_column="cost",
            )
        self.assertNotIn("error", out)
        self.assertTrue(out["evidence"])
        rc = next(e for e in out["evidence"] if e["name"] == "revenue_chain")
        nums = re.findall(r"\d+(?:\.\d+)?%", rc["text"])
        self.assertTrue(nums, f"expected a percentage in revenue_chain text: {rc['text']}")
        dropped: list[str] = []
        sentence = f"Revenue moved by {nums[0]} in the recent window."
        kept = A.checked(sentence, s, dropped)
        self.assertIn(nums[0], kept)
        self.assertEqual(dropped, [])

    def test_a_third_call_on_one_case_is_refused(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            r1 = A._intelligence(s, "Q1", date_column="order_date", value_column="order_value")
            r2 = A._intelligence(s, "Q2", date_column="order_date", value_column="order_value")
            r3 = A._intelligence(s, "Q3", date_column="order_date", value_column="order_value")
        self.assertNotIn("error", r1)
        self.assertNotIn("error", r2)
        self.assertIn("error", r3)
        self.assertEqual(s.intelligence_calls, 2)

    def test_the_case_file_never_passes_thirty_findings(self):
        from dclab_core import case as C
        from dclab_rnd.agents import case_agent as A

        client = ScriptClient(
            json.dumps({"findings": [
                {"type": "hypothesis", "text": "H1 average order value shifted.", "evidence": []},
                {"type": "hypothesis", "text": "H2 mix changed.", "evidence": []},
            ]}),
            json.dumps({"findings": [
                {"type": "unknown", "text": "U1 confirm pricing change.", "evidence": []},
            ]}),
            json.dumps({"findings": [
                {"type": "fact", "text": "F1 average order value drove the drop.", "evidence": ["E1"]},
                {"type": "inference", "text": "I1 buyers stayed flat.", "evidence": ["E1"]},
            ]}),
        )
        s = _lead_state("order_value", seed=1, intelligence_client=client)
        existing = [C.CaseFinding(by="specialist", kind="fact", text=f"Existing finding {i}", field="") for i in range(28)]
        s.case = C.apply(s.case, "findings", existing, by="test", why="fill to 28")
        self.assertEqual(len(s.case.findings), 28)
        with mock.patch.dict(os.environ, {HS.FLAG: "1"}):
            out = A._intelligence(s, "Why did sales drop?", date_column="order_date", value_column="order_value")
        self.assertNotIn("error", out)
        self.assertEqual(len(s.case.findings), 30)
        # Calling again when already at 30 should still succeed without exceeding 30
        client2 = ScriptClient(
            json.dumps({"findings": [{"type": "hypothesis", "text": "Another hypothesis.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "unknown", "text": "Another unknown.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "fact", "text": "Another fact.", "evidence": ["E1"]}]}),
        )
        s.intelligence_client = client2
        with mock.patch.dict(os.environ, {HS.FLAG: "1"}):
            out2 = A._intelligence(s, "Check again", date_column="order_date", value_column="order_value")
        self.assertNotIn("error", out2)
        self.assertEqual(len(s.case.findings), 30)

    def test_the_result_is_saved_and_restored_with_the_session(self):
        from dclab_core import case as C
        from dclab_rnd.agents import case_agent as A
        from dclab_rnd.agents import case_session

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            A._intelligence(s, "Why did sales drop?", date_column="order_date", value_column="order_value")
        snap = case_session.snapshot(s)
        self.assertEqual(snap["intelligence_calls"], 1)
        self.assertIsNotNone(snap["intelligence"])

        restored = A.CaseState(case=C.CaseFile.read(snap["case"]))
        case_session.restore(restored, snap)
        self.assertEqual(restored.intelligence_calls, 1)
        self.assertEqual(restored.intelligence, s.intelligence)

    def test_a_full_turn_with_the_flag_on_ends_with_one_answer(self):
        import re
        from dclab_core import kpi_analysis as KA
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        ev = KA.run_all(s.frame, **COLS)
        rc = next(e for e in ev if e["name"] == "revenue_chain")
        pct = re.findall(r"\d+(?:\.\d+)?%", rc["text"])[0]
        lead = LeadScript(
            ("", [("intelligence", {"question": "Why did sales drop?", "date_column": "order_date", "value_column": "order_value",
                                    "customer_column": "customer_id", "by_columns": ["category"], "flag_columns": ["out_of_stock"],
                                    "cost_column": "cost"})]),
            (f"Revenue changed by {pct} mainly because average order value fell while buyers stayed steady.", []),
        )
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A.turn(s, lead, "My sales went down in the last three months. Can you find out why?")
        self.assertIn("case_intelligence", lead.tools_seen[0])
        self.assertIn(pct, out["text"])
        self.assertEqual(s.intelligence_calls, 1)

    def test_a_full_turn_with_the_flag_off_is_unchanged(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        lead = LeadScript(("Tell me what time window you care about.", [("ask", {"question": "Which window matters most?"})]))
        with mock.patch.dict(os.environ, {HS.FLAG: "0"}):
            out = A.turn(s, lead, "My sales went down in the last three months.")
        self.assertTrue(lead.tools_seen)
        for offered_tools in lead.tools_seen:
            self.assertNotIn("case_intelligence", offered_tools)
        self.assertIn("Which window matters most?", out["text"])


class CaptureTests(unittest.TestCase):
    def test_every_role_call_is_kept_as_an_exchange_with_its_purpose(self):
        import shutil
        import tempfile

        from dclab_rnd import experience
        from dclab_rnd.agents import case_agent as A
        from dclab_rnd.models import FileUsage
        from dclab_rnd.models import gateway as gw

        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)

        class T:
            thinking = {"type": "adaptive"}

            def __init__(self):
                self.replies = [
                    json.dumps({"findings": [{"type": "hypothesis", "text": "Average order value dropped.", "evidence": []}]}),
                    json.dumps({"findings": [{"type": "unknown", "text": "Confirm pricing changes.", "evidence": []}]}),
                    json.dumps({"findings": [{"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E1"]}]}),
                ]

            def complete(self, messages, tools=None, max_tokens=3000, **options):
                body = self.replies.pop(0)
                return {
                    "content": body,
                    "tool_calls": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                    "thinking": [{"text": "checking the signal"}],
                    "assistant_message": {"role": "assistant", "content": body},
                }

        clean = {
            k: ""
            for k in (
                "OPENAI_BASE_URL",
                "OPENAI_MODEL",
                "DCLAB_LLM_BASE_URL",
                "DCLAB_LLM_PROVIDER",
                "ANTHROPIC_API_KEY",
                "DCLAB_NO_LIVE_MODELS",
                "DCLAB_THINKING",
            )
        } | {"OPENAI_API_KEY": "k", "DCLAB_AGENT_HOME": str(home), "DCLAB_LOG_PROMPTS": "1", HS.FLAG: "1"}
        transport = T()
        with mock.patch.dict(os.environ, clean), mock.patch.object(experience, "current_log", lambda: None):
            gateway = gw.Gateway(usage=FileUsage(home / "model_usage.jsonl"), transport=lambda tier, purpose: transport)
            s = _lead_state("order_value", seed=1, intelligence_client=gateway.client(HS.PURPOSE, draft_id="exam:test:intel-ok"))
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
                by_columns=["category"],
                flag_columns=["out_of_stock"],
                cost_column="cost",
            )
        self.assertNotIn("error", out)
        docs = [json.loads(line) for p in sorted(home.rglob("model_exchanges/**/*.jsonl")) for line in p.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(docs), 3)
        for doc in docs:
            self.assertEqual(doc["purpose"], "case_intelligence")
            self.assertIn("thinking_asked", doc)
            self.assertTrue(doc["thinking_asked"])

    def test_a_failed_role_call_is_kept_too(self):
        import shutil
        import tempfile

        from dclab_rnd import experience
        from dclab_rnd.agents import case_agent as A
        from dclab_rnd.models import FileUsage
        from dclab_rnd.models import gateway as gw

        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)

        class T:
            thinking = {"type": "adaptive"}

            def __init__(self):
                self.n = 0

            def complete(self, messages, tools=None, max_tokens=3000, **options):
                self.n += 1
                if self.n == 2:
                    raise RuntimeError("provider error on role 2")
                body = json.dumps({"findings": [{"type": "hypothesis", "text": f"Role {self.n} hypothesis.", "evidence": []}]})
                return {
                    "content": body,
                    "tool_calls": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                    "thinking": [{"text": f"thought {self.n}"}],
                    "assistant_message": {"role": "assistant", "content": body},
                }

        clean = {
            k: ""
            for k in (
                "OPENAI_BASE_URL",
                "OPENAI_MODEL",
                "DCLAB_LLM_BASE_URL",
                "DCLAB_LLM_PROVIDER",
                "ANTHROPIC_API_KEY",
                "DCLAB_NO_LIVE_MODELS",
                "DCLAB_THINKING",
            )
        } | {"OPENAI_API_KEY": "k", "DCLAB_AGENT_HOME": str(home), "DCLAB_LOG_PROMPTS": "1", HS.FLAG: "1"}
        transport = T()
        with mock.patch.dict(os.environ, clean), mock.patch.object(experience, "current_log", lambda: None):
            gateway = gw.Gateway(usage=FileUsage(home / "model_usage.jsonl"), transport=lambda tier, purpose: transport)
            s = _lead_state("order_value", seed=1, intelligence_client=gateway.client(HS.PURPOSE, draft_id="exam:test:intel-fail"))
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
            )
        self.assertNotIn("error", out)
        by_role = {r["role"]: r for r in out["reports"]}
        self.assertEqual(by_role["business"]["status"], "failed")
        docs = [json.loads(line) for p in sorted(home.rglob("model_exchanges/**/*.jsonl")) for line in p.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(docs), 3)
        self.assertTrue(all(d["purpose"] == "case_intelligence" for d in docs))
        self.assertTrue(all("thinking_asked" in d for d in docs))
        self.assertTrue(any(d.get("outcome") != "ok" for d in docs))

    def test_a_role_that_sees_no_cells_keeps_its_exchange_whole_with_its_thinking(self):
        import shutil
        import tempfile

        from dclab_rnd import experience
        from dclab_rnd.agents import case_agent as A
        from dclab_rnd.models import FileUsage
        from dclab_rnd.models import gateway as gw

        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)

        class T:
            thinking = {"type": "adaptive"}

            def __init__(self):
                self.replies = [
                    (
                        json.dumps({"findings": [{"type": "hypothesis", "text": "Average order value dropped.", "evidence": []}]}),
                        [{"text": "framing thought: compare volume vs basket size"}],
                    ),
                    (
                        json.dumps({"findings": [{"type": "unknown", "text": "Confirm pricing changes.", "evidence": []}]}),
                        [{"text": "business thought: check net revenue definition"}],
                    ),
                    (
                        json.dumps({"findings": [{"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E2"]}]}),
                        [{"text": "analyst thought: E2 points to order value"}],
                    ),
                ]

            def complete(self, messages, tools=None, max_tokens=3000, **options):
                body, thought = self.replies.pop(0)
                return {
                    "content": body,
                    "tool_calls": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                    "thinking": thought,
                    "assistant_message": {"role": "assistant", "content": body},
                }

        clean = {
            k: ""
            for k in (
                "OPENAI_BASE_URL",
                "OPENAI_MODEL",
                "DCLAB_LLM_BASE_URL",
                "DCLAB_LLM_PROVIDER",
                "ANTHROPIC_API_KEY",
                "DCLAB_NO_LIVE_MODELS",
                "DCLAB_THINKING",
            )
        } | {"OPENAI_API_KEY": "k", "DCLAB_AGENT_HOME": str(home), "DCLAB_LOG_PROMPTS": "1", HS.FLAG: "1"}
        transport = T()
        with mock.patch.dict(os.environ, clean), mock.patch.object(experience, "current_log", lambda: None):
            gateway = gw.Gateway(usage=FileUsage(home / "model_usage.jsonl"), transport=lambda tier, purpose: transport)
            s = _lead_state("order_value", seed=1, intelligence_client=gateway.client(HS.PURPOSE, draft_id="exam:test:intel-whole"))
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
            )
        self.assertNotIn("error", out)
        docs = [json.loads(line) for p in sorted(home.rglob("model_exchanges/**/*.jsonl")) for line in p.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(docs), 3)
        framing_doc = docs[0]
        self.assertTrue(framing_doc["whole"])
        self.assertEqual(framing_doc["thinking"], [{"text": "framing thought: compare volume vs basket size"}])

    def test_the_analyst_exchange_with_segment_names_is_not_kept_whole_on_a_real_table(self):
        import shutil
        import tempfile

        from dclab_rnd import experience
        from dclab_rnd.agents import case_agent as A
        from dclab_rnd.models import FileUsage
        from dclab_rnd.models import gateway as gw

        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)

        class T:
            thinking = {"type": "adaptive"}

            def __init__(self):
                self.replies = [
                    json.dumps({"findings": [{"type": "hypothesis", "text": "Average order value dropped.", "evidence": []}]}),
                    json.dumps({"findings": [{"type": "unknown", "text": "Confirm revenue definition.", "evidence": []}]}),
                    json.dumps({"findings": [{"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E2"]}]}),
                ]

            def complete(self, messages, tools=None, max_tokens=3000, **options):
                body = self.replies.pop(0)
                return {
                    "content": body,
                    "tool_calls": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                    "thinking": [{"text": "checking segment data"}],
                    "assistant_message": {"role": "assistant", "content": body},
                }

        clean = {
            k: ""
            for k in (
                "OPENAI_BASE_URL",
                "OPENAI_MODEL",
                "DCLAB_LLM_BASE_URL",
                "DCLAB_LLM_PROVIDER",
                "ANTHROPIC_API_KEY",
                "DCLAB_NO_LIVE_MODELS",
                "DCLAB_THINKING",
            )
        } | {"OPENAI_API_KEY": "k", "DCLAB_AGENT_HOME": str(home), "DCLAB_LOG_PROMPTS": "1", HS.FLAG: "1"}
        transport = T()
        with mock.patch.dict(os.environ, clean), mock.patch.object(experience, "current_log", lambda: None):
            gateway = gw.Gateway(usage=FileUsage(home / "model_usage.jsonl"), transport=lambda tier, purpose: transport)
            s = _lead_state("order_value", seed=1, intelligence_client=gateway.client(HS.PURPOSE, draft_id="exam:test:intel-cells"))
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
                by_columns=["category"],
            )
        self.assertNotIn("error", out)
        docs = [json.loads(line) for p in sorted(home.rglob("model_exchanges/**/*.jsonl")) for line in p.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(docs), 3)
        self.assertTrue(docs[0]["whole"])
        self.assertTrue(docs[1]["whole"])
        self.assertFalse(docs[2]["whole"])


class PrivacyTests(unittest.TestCase):
    def test_a_personal_column_is_refused_and_the_call_is_not_counted(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        s.frame = s.frame.copy()
        s.frame["email"] = [f"u{i}@mail.example" for i in range(len(s.frame))]
        s.personal = {"email"}
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                by_columns=["email"],
            )
        self.assertIn("error", out)
        self.assertIn("email", out["error"])
        self.assertIn("personal data", out["error"])
        self.assertEqual(s.intelligence_calls, 0)
        self.assertEqual(s.computed, [])

    def test_an_identifier_column_is_refused_as_a_group(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                by_columns=["customer_id"],
            )
        self.assertIn("error", out)
        self.assertEqual(s.intelligence_calls, 0)

    def test_more_than_three_group_columns_are_refused(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                by_columns=["category", "discount_pct", "out_of_stock", "cost"],
            )
        self.assertIn("error", out)
        self.assertIn("3", out["error"])
        self.assertEqual(s.intelligence_calls, 0)

    def test_shown_segment_names_are_added_to_the_cases_group_names(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
                by_columns=["category"],
            )
        self.assertNotIn("error", out)
        self.assertTrue(s.group_names, "expected shown category names to be added to state.group_names")
        self.assertTrue(s.group_names <= set(OD.CATEGORIES))

    def test_past_the_name_limit_segment_results_are_left_out(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        s.group_names = {f"existing_{i}" for i in range(39)}
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
                by_columns=["category"],
            )
        self.assertNotIn("error", out)
        self.assertIn("note", out)
        self.assertIn("limit", out["note"])
        self.assertFalse(any(e["name"].startswith("by_segment") for e in out["evidence"]))
        self.assertEqual(len(s.group_names), 39)

    def test_the_analyst_request_is_marked_as_holding_cells_and_the_others_are_not(self):
        from dclab_rnd.agents import case_agent as A

        class RecordingClient:
            def __init__(self):
                self.request_cells = None
                self.recorded: list[bool] = []
                self.replies = [
                    json.dumps({"findings": [{"type": "hypothesis", "text": "Average order value dropped.", "evidence": []}]}),
                    json.dumps({"findings": [{"type": "unknown", "text": "Confirm revenue definition.", "evidence": []}]}),
                    json.dumps({"findings": [{"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E1"]}]}),
                ]

            def complete(self, messages, tools=None, *args, **kwargs):
                self.recorded.append(bool(self.request_cells))
                return {"content": self.replies.pop(0), "tool_calls": [], "usage": {"input_tokens": 1, "output_tokens": 1}}

        client = RecordingClient()
        s = _lead_state("order_value", seed=1, intelligence_client=client)
        with mock.patch.dict(os.environ, {HS.FLAG: "1"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
                by_columns=["category"],
            )
        self.assertNotIn("error", out)
        self.assertEqual(client.recorded, [False, False, True])

    def _recording(self):
        class RecordingClient:
            def __init__(self):
                self.request_cells = None
                self.recorded: list[bool] = []

            def complete(self, messages, tools=None, *args, **kwargs):
                self.recorded.append(bool(self.request_cells))
                body = json.dumps({"findings": [{"type": "unknown", "text": "Confirm the revenue definition.", "evidence": []}]})
                return {"content": body, "tool_calls": [], "usage": {"input_tokens": 1, "output_tokens": 1}}

        return RecordingClient()

    def test_after_segment_names_were_shown_every_role_request_is_marked(self):
        """G2: after a first call showed group names, the case file holds them, so every role request of the second call
        holds cells (it was marked only for the analyst)."""
        from dclab_rnd.agents import case_agent as A

        client = self._recording()
        s = _lead_state("order_value", seed=1, intelligence_client=client)
        kw = dict(date_column="order_date", value_column="order_value", customer_column="customer_id")
        with mock.patch.dict(os.environ, {HS.FLAG: "1"}):
            first = A._intelligence(s, "Why did sales drop?", by_columns=["category"], **kw)
            self.assertNotIn("error", first)
            self.assertTrue(s.group_names)
            client.recorded.clear()
            second = A._intelligence(s, "Which category fell the most?", **kw)
        self.assertNotIn("error", second)
        self.assertEqual(client.recorded, [True, True, True])

    def test_a_group_name_in_other_capitals_marks_the_request(self):
        """Third review, low note: "sports" in the question and "Sports" as the name matched only in the same capitals."""
        from dclab_rnd.home_intelligence import run as HI

        client = self._recording()
        HI.run("Why did SPORTS fall?", mode="roles", frame=None, columns=None, client=client, case_text="", table_text="",
               said=[], raw_evidence=[{"id": "E1", "name": "periods", "text": "Two periods."}], names=("sports",))
        self.assertEqual(client.recorded, [True, True, True])

    def test_a_case_with_no_group_names_keeps_role_requests_unmarked(self):
        from dclab_rnd.agents import case_agent as A

        client = self._recording()
        s = _lead_state("order_value", seed=1, intelligence_client=client)
        with mock.patch.dict(os.environ, {HS.FLAG: "1"}):
            out = A._intelligence(s, "Why did sales drop?", date_column="order_date", value_column="order_value",
                                  customer_column="customer_id")
        self.assertNotIn("error", out)
        self.assertEqual(client.recorded, [False, False, False])

    def test_a_specialist_is_not_shown_the_segment_evidence(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
                by_columns=["category"],
            )
        self.assertNotIn("error", out)
        self.assertTrue(any("by_segment" in c for c in s.computed))
        plain = [c for c in s.computed if '"groups_not_shown"' not in c]
        self.assertFalse(any("by_segment" in c for c in plain))


class RobustnessTests(unittest.TestCase):
    def test_a_date_column_that_holds_no_dates_gives_an_error_not_a_crash(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="category",
                value_column="order_value",
            )
        self.assertIn("error", out)
        self.assertIn("columns", out)
        self.assertEqual(s.intelligence_calls, 0)

    def test_unknown_column_names_give_the_real_names_and_use_no_call(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="date",
                value_column="order_value",
            )
        self.assertIn("error", out)
        self.assertIn("columns", out)
        self.assertIn("order_date", out["columns"])
        self.assertEqual(s.intelligence_calls, 0)

    def test_a_text_value_column_is_refused(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="category",
            )
        self.assertIn("error", out)
        self.assertIn("not a number column", out["error"])
        self.assertIn("columns", out)
        self.assertEqual(s.intelligence_calls, 0)

    def test_a_number_column_is_refused_as_the_date(self):
        """G5: date_column="cost" was read as dates in 1969 and used one of the case's two calls."""
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(s, "Why did sales drop?", date_column="cost", value_column="order_value")
        self.assertEqual(out["error"], "cost is not a date column")
        self.assertIn("order_date", out["columns"])
        self.assertEqual(s.intelligence_calls, 0)

    def test_dates_with_mixed_time_zones_do_not_crash(self):
        import pandas as pd
        from dclab_rnd.agents import case_agent as A

        rows = []
        for i in range(40):
            day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i * 4)
            tz = "+04:00" if i % 2 == 0 else "+00:00"
            rows.append({
                "order_id": f"ORD-{i:04d}",
                "customer_id": f"CUST-{i % 10:02d}",
                "order_date": day.strftime("%Y-%m-%dT10:00:00") + tz,
                "order_value": 100.0 if i < 20 else 80.0,
                "category": "apparel" if i % 2 == 0 else "home",
            })
        s = _lead_state("order_value", seed=1)
        s.frame = pd.DataFrame(rows)
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
                by_columns=["category"],
            )
        self.assertNotIn("error", out)
        self.assertTrue(out["evidence"])
        self.assertEqual(s.intelligence_calls, 1)

    def test_a_full_turn_survives_a_bad_call(self):
        from dclab_rnd.agents import case_agent as A

        s = _lead_state("order_value", seed=1)
        lead = LeadScript(
            ("", [("intelligence", {"question": "Why did sales drop?", "date_column": "category", "value_column": "order_value"})]),
            ("I need the real date column name before I can compare periods.", []),
        )
        with mock.patch.dict(os.environ, {HS.FLAG: "tools"}):
            out = A.turn(s, lead, "My sales dropped in the last three months.")
        self.assertIn("date column", out["text"])
        self.assertEqual(s.intelligence_calls, 0)


class RoleViewTests(unittest.TestCase):
    def test_a_number_written_in_words_that_no_evidence_holds_is_dropped(self):
        rep = OD.generate("order_value", seed=1)
        client = ScriptClient(
            json.dumps({"findings": [{"type": "hypothesis", "text": "Sales fell by twenty-two percent due to price cuts.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "unknown", "text": "Confirm pricing history.", "evidence": []}]}),
            json.dumps({"findings": [
                {"type": "fact", "text": "Revenue fell by twenty-two percent, entirely caused by price cuts.", "evidence": ["E2"]},
                {"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E2"]},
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
        kept_texts = [f["text"] for r in out["reports"] for f in r["findings"]]
        self.assertFalse(any("twenty-two" in t for t in kept_texts))
        self.assertTrue(any("Average order value drove the drop." in t for t in kept_texts))
        self.assertGreaterEqual(len(out["dropped"]), 2)

    def test_a_role_fact_enters_the_case_file_as_an_assumption(self):
        from dclab_rnd.agents import case_agent as A

        client = ScriptClient(
            json.dumps({"findings": [{"type": "hypothesis", "text": "Order value fell.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "unknown", "text": "Confirm gross vs net.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E2"]}]}),
        )
        s = _lead_state("order_value", seed=1, intelligence_client=client)
        with mock.patch.dict(os.environ, {HS.FLAG: "1"}):
            out = A._intelligence(
                s,
                "Why did sales drop?",
                date_column="order_date",
                value_column="order_value",
                customer_column="customer_id",
            )
        self.assertNotIn("error", out)
        self.assertIn("views", out["next"])
        intel_findings = [f for f in s.case.findings if f.by.startswith("intel:")]
        self.assertTrue(intel_findings)
        self.assertFalse(any(f.kind == "fact" for f in intel_findings))
        self.assertTrue(any(f.kind == "assumption" and "Average order value" in f.text for f in intel_findings))


if __name__ == "__main__":
    unittest.main()
