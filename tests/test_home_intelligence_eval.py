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


class RunSafetyTests(unittest.TestCase):
    def _clean_env(self, home: Path) -> dict[str, str]:
        return {
            "OPENAI_BASE_URL": "",
            "OPENAI_MODEL": "",
            "DCLAB_LLM_BASE_URL": "",
            "DCLAB_LLM_PROVIDER": "",
            "ANTHROPIC_API_KEY": "",
            "DCLAB_NO_LIVE_MODELS": "",
            "DCLAB_THINKING": "",
            "OPENAI_API_KEY": "k",
            "DCLAB_AGENT_HOME": str(home),
            "DCLAB_LOG_PROMPTS": "1",
        }

    def _make_gateway(self, out_dir: Path, transport):
        from dclab_rnd.models.gateway import Gateway, mark_invented_tables
        from dclab_rnd.models.usage import FileUsage

        gw = mark_invented_tables(
            Gateway(FileUsage(out_dir / "usage.jsonl"), transport=lambda tier, purpose: transport),
            "home intelligence test: invented orders tables",
        )
        gw.home = out_dir
        gw.shadows = None
        return gw

    def _simple_transport(self, *, fail_on_reader: bool = False, fail_on_lead: bool = False, cost_per_call_tokens: int = 10):
        class T:
            thinking = {"type": "adaptive"}

            def __init__(self):
                self.calls = 0

            def complete(self, messages, tools=None, max_tokens=1800, **options):
                self.calls += 1
                sys_msg = str((messages[0] or {}).get("content") or "")
                is_reader = "Classify the main cause" in sys_msg
                if is_reader:
                    if fail_on_reader:
                        raise RuntimeError("the provider had an error")
                    body = json.dumps({"main_cause": "order_value"})
                    return {
                        "content": body,
                        "tool_calls": [],
                        "usage": {"input_tokens": cost_per_call_tokens, "output_tokens": cost_per_call_tokens},
                        "thinking": [{"text": "reader classified order_value"}],
                        "assistant_message": {"role": "assistant", "content": body},
                    }
                if fail_on_lead:
                    raise RuntimeError("the model account has no credit left")
                body = "Sales fell because average order value dropped."
                return {
                    "content": body,
                    "tool_calls": [],
                    "usage": {"input_tokens": cost_per_call_tokens, "output_tokens": cost_per_call_tokens},
                    "thinking": [{"text": "lead reasoning summary"}],
                    "assistant_message": {"role": "assistant", "content": body},
                }

        return T()

    def test_the_readers_spend_counts_toward_the_cap(self):
        import shutil
        import tempfile
        from dclab_rnd import experience

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run1"
        out_dir.mkdir()
        sub_cases = cases.dev_cases()[:3]

        class PricedClient:
            def __init__(self, cost: float, reply_text: str):
                self.cost = cost
                self.reply_text = reply_text
                self.spent_eur = 0.0
                self.run_limit_eur = None

            def complete(self, messages, tools=None, *args, **kwargs):
                self.spent_eur += self.cost
                return {
                    "content": self.reply_text,
                    "tool_calls": [],
                    "assistant_message": {"role": "assistant", "content": self.reply_text},
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }

        class FakeGw:
            def __init__(self):
                self.home = out_dir

            def client(self, purpose, model=None, draft_id=None):
                if draft_id and draft_id.endswith(":read"):
                    return PricedClient(0.20, json.dumps({"main_cause": "order_value"}))
                return PricedClient(0.01, "Average order value dropped.")

        with mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None), \
                mock.patch.object(experience, "current_log", lambda: None):
            code = HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.35,
                yes=True,
                gateway=FakeGw(),
                out_dir=out_dir,
                dev_cases=sub_cases,
            )
        self.assertEqual(code, 0)
        scored = [json.loads(line) for line in (out_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        # Each play costs 0.01 (model) + 0.20 (reader) = 0.21 -> cap 0.35 allows 2nd check to stop after 2nd or 1st?
        # After play 1 spent=0.21 (<0.35), play 2 runs (spent=0.42 >= 0.35), play 3 MUST NOT run!
        self.assertEqual(len(scored), 2)

    def test_the_run_stops_before_a_play_when_the_cap_is_used(self):
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run_cap"
        out_dir.mkdir()
        sub_cases = cases.dev_cases()[:3]
        calls = {"n": 0}

        class ExpensiveClient:
            def __init__(self, is_reader: bool):
                self.is_reader = is_reader
                self.spent_eur = 0.0
                self.run_limit_eur = None

            def complete(self, messages, tools=None, *args, **kwargs):
                calls["n"] += 1
                self.spent_eur += 0.30
                text = json.dumps({"main_cause": "order_value"}) if self.is_reader else "Order value dropped."
                return {"content": text, "tool_calls": [], "assistant_message": {"role": "assistant", "content": text}, "usage": {"input_tokens": 1, "output_tokens": 1}}

        class FakeGw:
            def __init__(self):
                self.home = out_dir

            def client(self, purpose, model=None, draft_id=None):
                return ExpensiveClient(bool(draft_id and draft_id.endswith(":read")))

        with mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None):
            HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=FakeGw(),
                out_dir=out_dir,
                dev_cases=sub_cases,
            )
        scored = [json.loads(line) for line in (out_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        # Play 1 costs 0.60 >= 0.50; plays 2 and 3 must never start
        self.assertEqual(len(scored), 1)
        run_doc = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run_doc["status"], "stopped")

    def test_a_refused_retry_of_an_empty_reply_fails_the_play_and_is_never_scored(self):
        """Third review, finding 1: the thinking used the whole limit, the gateway's larger retry was refused by the play's
        budget, and the empty first answer was scored as a wrong answer."""
        import shutil
        import tempfile
        from dclab_rnd import experience

        class EmptyCut:
            thinking = {"type": "adaptive"}

            def complete(self, messages, tools=None, max_tokens=1800, **options):
                sys_msg = str((messages[0] or {}).get("content") or "")
                if "Classify the main cause" in sys_msg:
                    body = json.dumps({"main_cause": "none"})
                    return {"content": body, "tool_calls": [], "finish_reason": "stop", "thinking": [{"text": "read"}],
                            "usage": {"input_tokens": 50, "output_tokens": 20}, "assistant_message": {"role": "assistant", "content": body}}
                return {"content": "", "tool_calls": [], "finish_reason": "length", "thinking": [{"text": "long"}],
                        "usage": {"input_tokens": 50, "output_tokens": max_tokens or 1800},
                        "assistant_message": {"role": "assistant", "content": ""}}

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run_empty"
        out_dir.mkdir()
        with mock.patch.dict(os.environ, self._clean_env(tmp)), \
                mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None), \
                mock.patch.object(experience, "current_log", lambda: None):
            gw = self._make_gateway(out_dir, EmptyCut())
            code = HI_EVAL.run_eval(arm_names=("model",), model="qwen/qwen3.8-flash", cap_eur=0.003, yes=True, gateway=gw,
                                    out_dir=out_dir, dev_cases=cases.dev_cases()[:1])
        self.assertEqual(code, 3)
        scores = out_dir / "scores.jsonl"
        self.assertFalse(scores.exists() and scores.read_text(encoding="utf-8").strip())
        [failed] = [json.loads(x) for x in (out_dir / "failed.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertIn("BudgetExceeded", failed["reason"])

    def test_a_reader_failure_stops_the_run_and_scores_nothing(self):
        import shutil
        import tempfile
        from dclab_rnd import experience

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run_rf"
        out_dir.mkdir()
        transport = self._simple_transport(fail_on_reader=True)
        with mock.patch.dict(os.environ, self._clean_env(tmp)), \
                mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None), \
                mock.patch.object(experience, "current_log", lambda: None):
            gw = self._make_gateway(out_dir, transport)
            code = HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=gw,
                out_dir=out_dir,
                dev_cases=cases.dev_cases()[:2],
            )
        self.assertEqual(code, 3)
        self.assertFalse((out_dir / "scores.jsonl").exists() and (out_dir / "scores.jsonl").read_text(encoding="utf-8").strip())
        failed = [json.loads(line) for line in (out_dir / "failed.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(failed), 1)
        run_doc = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run_doc["status"], "stopped")

    def test_a_failed_role_makes_the_roles_play_failed_not_a_tools_play(self):
        c = cases.dev_cases()[0]

        class FailingIntelClient:
            def __init__(self):
                self.n = 0

            def complete(self, messages, tools=None, *args, **kwargs):
                self.n += 1
                if self.n == 2:
                    raise RuntimeError("provider error on role 2")
                body = json.dumps({"findings": [{"type": "hypothesis", "text": "Order value fell.", "evidence": []}]})
                return {"content": body, "tool_calls": [], "usage": {"input_tokens": 1, "output_tokens": 1}}

        lead = ScriptLead(
            ("", [("intelligence", {"question": "Why did sales drop?", "date_column": "order_date", "value_column": "order_value", "customer_column": "customer_id"})]),
            ("Average order value fell.", []),
            ("Average order value is the main cause.", []),
        )
        played_roles = arms.play("roles", c, {"lead": lead, "intelligence": FailingIntelClient()})
        self.assertTrue(played_roles.get("failed"), f"expected failed play, got {played_roles}")

        lead_tools = ScriptLead(
            ("", [("intelligence", {"question": "Why did sales drop?", "date_column": "order_date", "value_column": "order_value", "customer_column": "customer_id"})]),
            ("Average order value fell.", []),
            ("Average order value is the main cause.", []),
        )
        played_tools = arms.play("tools", c, {"lead": lead_tools, "intelligence": FailingIntelClient()})
        self.assertFalse(played_tools.get("failed"))

    def test_a_lead_failure_is_written_to_failed_and_not_scored(self):
        import shutil
        import tempfile
        from dclab_rnd import experience

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run_lf"
        out_dir.mkdir()
        transport = self._simple_transport(fail_on_lead=True)
        with mock.patch.dict(os.environ, self._clean_env(tmp)), \
                mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None), \
                mock.patch.object(experience, "current_log", lambda: None):
            gw = self._make_gateway(out_dir, transport)
            code = HI_EVAL.run_eval(
                arm_names=("lead",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=gw,
                out_dir=out_dir,
                dev_cases=cases.dev_cases()[:2],
            )
        self.assertEqual(code, 3)
        self.assertFalse((out_dir / "scores.jsonl").exists() and (out_dir / "scores.jsonl").read_text(encoding="utf-8").strip())
        failed = [json.loads(line) for line in (out_dir / "failed.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["arm"], "lead")

    def test_resume_skips_scored_plays_and_refuses_changed_code(self):
        import shutil
        import tempfile
        from dclab_rnd import experience

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run_resume"
        out_dir.mkdir()
        sub_cases = cases.dev_cases()[:2]

        t1 = self._simple_transport()
        with mock.patch.dict(os.environ, self._clean_env(tmp)), \
                mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None), \
                mock.patch.object(experience, "current_log", lambda: None):
            gw1 = self._make_gateway(out_dir, t1)
            code1 = HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=gw1,
                out_dir=out_dir,
                dev_cases=sub_cases[:1],
            )
            self.assertEqual(code1, 0)
            self.assertEqual(t1.calls, 2)  # 1 model + 1 reader

            # Resume with both cases: case 1 must be skipped, only case 2 runs
            t2 = self._simple_transport()
            gw2 = self._make_gateway(out_dir, t2)
            code2 = HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=gw2,
                resume=out_dir,
                dev_cases=sub_cases,
            )
            self.assertEqual(code2, 0)
            self.assertEqual(t2.calls, 2)  # only case 2 ran
            scored = [json.loads(line) for line in (out_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(scored), 2)

            # Mutate run.json fingerprint -> resume must refuse
            run_doc = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
            run_doc["gate_fingerprint"] = "0" * 64
            (out_dir / "run.json").write_text(json.dumps(run_doc), encoding="utf-8")
            code3 = HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=gw2,
                resume=out_dir,
                dev_cases=sub_cases,
            )
            self.assertNotEqual(code3, 0)

    def test_the_run_record_holds_the_fingerprint_and_the_commit(self):
        import shutil
        import tempfile
        from dclab_rnd import experience

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run_meta"
        out_dir.mkdir()
        transport = self._simple_transport()
        with mock.patch.dict(os.environ, self._clean_env(tmp)), \
                mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None), \
                mock.patch.object(experience, "current_log", lambda: None):
            gw = self._make_gateway(out_dir, transport)
            code = HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=gw,
                out_dir=out_dir,
                dev_cases=cases.dev_cases()[:1],
            )
        self.assertEqual(code, 0)
        run_doc = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run_doc["gate_fingerprint"], gate.fingerprint())
        self.assertTrue(len(str(run_doc.get("git_commit") or "")) >= 7)
        self.assertEqual(run_doc["cap_eur"], 0.5)
        self.assertEqual(run_doc["model"], "qwen/qwen3.8-flash")
        self.assertIn("thinking_kept", run_doc)

    def test_cases_are_played_by_seed_so_a_cut_run_covers_every_cause(self):
        dev = cases.dev_cases()
        first_seven_causes = [c["cause"] for c in dev[:7]]
        first_seven_seeds = [c["seed"] for c in dev[:7]]
        self.assertEqual(set(first_seven_causes), set(OD.CAUSES))
        self.assertEqual(set(first_seven_seeds), {1})

    def test_a_fable_model_id_is_refused(self):
        err = StringIO()
        with mock.patch("sys.stderr", err), mock.patch("sys.stdout", StringIO()):
            code = HI_EVAL.main(["run", "--yes", "--cap-eur", "0.5", "--model", "provider/fable-4"])
        self.assertNotEqual(code, 0)
        self.assertIn("fable", err.getvalue().lower())

    def test_every_exchange_of_a_run_is_kept_whole_under_the_run_folder(self):
        import shutil
        import tempfile
        from dclab_rnd import experience

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run_exchanges"
        out_dir.mkdir()
        transport = self._simple_transport()
        with mock.patch.dict(os.environ, self._clean_env(tmp)), \
                mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None), \
                mock.patch.object(experience, "current_log", lambda: None):
            gw = self._make_gateway(out_dir, transport)
            code = HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=gw,
                out_dir=out_dir,
                dev_cases=cases.dev_cases()[:1],
            )
        self.assertEqual(code, 0)
        exchanges = [
            json.loads(line)
            for p in sorted(out_dir.rglob("model_exchanges/**/*.jsonl"))
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(exchanges), 2)
        self.assertTrue(all(d.get("whole") is True for d in exchanges))
        self.assertTrue(all(d.get("thinking") for d in exchanges))
        run_doc = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run_doc["thinking_kept"], 2)
        self.assertEqual(run_doc["answered_exchanges"], 2)


class ProtocolAndPurposeTests(unittest.TestCase):
    def test_a_lead_arm_always_plays_two_turns_and_both_are_scored(self):
        c = cases.dev_cases()[0]
        self.assertIn("discount_pct", [col["name"] for col in c["table_view"]])
        lead = ScriptLead(
            ("First turn plan: I will inspect revenue and order values.", []),
            ("Second turn conclusion: average order value is the main cause.", []),
        )
        played = arms.play("lead", c, {"lead": lead})
        self.assertEqual(len(played.get("turns") or []), 2)
        self.assertIn("First turn plan", played["answer"])
        self.assertIn("Second turn conclusion", played["answer"])
        self.assertEqual(played["answer"], "\n\n".join(played["turns"]))

    def test_a_play_records_whether_the_tool_was_called_and_each_roles_status(self):
        c = cases.dev_cases()[0]
        intel_client = ScriptLead(
            json.dumps({"findings": [{"type": "hypothesis", "text": "Order value fell.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "unknown", "text": "Confirm gross vs net.", "evidence": []}]}),
            json.dumps({"findings": [{"type": "fact", "text": "Average order value drove the drop.", "evidence": ["E2"]}]}),
        )
        lead = ScriptLead(
            ("", [("intelligence", {"question": "Why did sales drop?", "date_column": "order_date", "value_column": "order_value", "customer_column": "customer_id"})]),
            ("Initial finding from evidence.", []),
            ("Main cause is average order value.", []),
        )
        played = arms.play("roles", c, {"lead": lead, "intelligence": intel_client})
        self.assertFalse(played.get("failed"))
        self.assertEqual(played.get("intelligence_calls"), 1)
        self.assertEqual(
            played.get("roles"),
            [
                {"role": "framing", "status": "ok"},
                {"role": "business", "status": "ok"},
                {"role": "analyst", "status": "ok"},
            ],
        )

    def test_the_model_arm_may_not_use_numbers_it_never_saw(self):
        import re
        from dclab_core import kpi_analysis as KA

        c = cases.dev_cases()[0]
        ev = KA.run_all(c["frame"], **c["columns"])
        rc = next(e for e in ev if e["name"] == "revenue_chain")
        pct = re.findall(r"\d+(?:\.\d+)?%", rc["text"])[0]
        played = {"answer": f"Revenue fell by {pct} due to lower order value.", "computed": [], "euros": 0.01, "seconds": 1.0}
        sc = score.score(c, played, c["cause"], arm="model")
        self.assertGreaterEqual(sc["invented"], 1)

    def test_the_reader_and_the_model_arm_use_exam_purposes(self):
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out_dir = tmp / "run_purp"
        out_dir.mkdir()
        requested: list[tuple[str, str]] = []

        class RecordingClient:
            def __init__(self, reply: str):
                self.reply = reply
                self.spent_eur = 0.0
                self.run_limit_eur = None

            def complete(self, messages, tools=None, *args, **kwargs):
                return {"content": self.reply, "tool_calls": [], "assistant_message": {"role": "assistant", "content": self.reply}, "usage": {"input_tokens": 1, "output_tokens": 1}}

        class RecordingGw:
            def __init__(self):
                self.home = out_dir

            def client(self, purpose, model=None, draft_id=None):
                requested.append((str(purpose), str(draft_id or "")))
                if str(draft_id or "").endswith(":read"):
                    return RecordingClient(json.dumps({"main_cause": "order_value"}))
                return RecordingClient("Average order value dropped.")

        with mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None):
            code = HI_EVAL.run_eval(
                arm_names=("model",),
                model="qwen/qwen3.8-flash",
                cap_eur=0.5,
                yes=True,
                gateway=RecordingGw(),
                out_dir=out_dir,
                dev_cases=cases.dev_cases()[:1],
            )
        self.assertEqual(code, 0)
        purposes = {p for p, _ in requested}
        self.assertIn("exam_plain", purposes)
        self.assertIn("exam_judge", purposes)
        self.assertNotIn("case_agent", purposes)
        self.assertNotIn("case_specialist", purposes)


class PinCoverageTests(unittest.TestCase):
    def test_a_change_in_the_replica_or_the_analysis_changes_the_fingerprint(self):
        base = gate.fingerprint()
        orig_digest = gate._digest

        for target_suffix in ("dclab_core/replicas/orders_decline.py", "dclab_core/kpi_analysis.py", "dclab_core/intelligence.py", "dclab_rnd/cited.py", "dclab_rnd/prompts/case_intelligence.md"):
            with mock.patch.object(
                gate,
                "_digest",
                lambda p, suf=target_suffix: "deadbeef" * 8 if str(p).replace("\\", "/").endswith(suf) else orig_digest(p),
            ):
                changed = gate.fingerprint()
            self.assertNotEqual(changed, base, f"changing {target_suffix} must change gate.fingerprint()")

    def test_the_pin_cannot_be_replaced_once_a_run_has_scores(self):
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        pin_file = tmp / "gate_v1.sha256"
        ok, _ = gate.pin(replace=False, pin_path=pin_file, live_tests_dir=tmp)
        self.assertTrue(ok)

        run_dir = tmp / "20261124T120000Z-home-intelligence-dev"
        run_dir.mkdir()
        (run_dir / "scores.jsonl").write_text('{"case": "HI-01", "arm": "lead"}\n', encoding="utf-8")

        ok2, msg = gate.pin(replace=True, pin_path=pin_file, live_tests_dir=tmp)
        self.assertFalse(ok2)
        self.assertIn("TERMS", msg)



class GateRootTests(unittest.TestCase):
    """G1: the pin must see the real files (no mocked digest, the real ROOT)."""

    def test_root_is_the_repository(self):
        self.assertTrue((gate.ROOT / "dclab_core" / "kpi_analysis.py").exists())
        self.assertTrue((gate.ROOT / "dclab_rnd").is_dir())

    def test_every_code_file_exists_and_has_a_digest(self):
        for rel in gate.CODE_FILES:
            path = gate.ROOT / rel
            self.assertTrue(path.is_file(), rel)
            self.assertEqual(len(gate._digest(path)), 64)
        self.assertIn("dclab_core/change.py", gate.CODE_FILES)
        with self.assertRaises(FileNotFoundError):
            gate._digest(gate.ROOT / "no_such_file.py")

    def test_the_home_intelligence_package_files_are_all_covered(self):
        package = sorted(p.relative_to(gate.ROOT).as_posix() for p in (gate.ROOT / "dclab_rnd" / "home_intelligence").glob("*.py"))
        self.assertTrue(package)
        for rel in package:
            self.assertIn(rel, gate.CODE_FILES)

    def test_no_key_holds_the_repository_folder_name(self):
        name = gate.ROOT.name
        for rel in gate.CODE_FILES:
            self.assertFalse(rel.startswith(name + "/"), rel)
            self.assertFalse(Path(rel).is_absolute(), rel)

    def test_the_scored_run_guard_looks_inside_the_repository(self):
        self.assertEqual(gate.LIVE_TESTS, gate.ROOT / "agent_runs" / "live_tests")
        self.assertTrue(str(gate.LIVE_TESTS).startswith(str(gate.ROOT)))

    def test_a_missing_pin_cannot_be_written_again_after_a_scored_run(self):
        import shutil
        import tempfile

        import inspect

        self.assertIsNone(inspect.signature(gate.pin).parameters["live_tests_dir"].default)  # the default is gate.LIVE_TESTS
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        run_dir = tmp / "20261130T120000Z-home-intelligence-dev"
        run_dir.mkdir()
        (run_dir / "scores.jsonl").write_text('{"case": "HI-01", "arm": "lead"}\n', encoding="utf-8")
        ok, msg = gate.pin(replace=False, pin_path=tmp / "missing.sha256", live_tests_dir=tmp)
        self.assertFalse(ok)
        self.assertIn("TERMS", msg)


class DistinctCaseTests(unittest.TestCase):
    """G6: an arm counts distinct cases, and every arm the same ones."""

    def _rows(self, arm, ids, correct=True):
        return [{"arm": arm, "case": i, "correct": correct, "false_cause": False, "invented": 0, "euros": 0.0, "seconds": 1.0}
                for i in ids]

    def test_the_same_case_scored_twice_counts_once(self):
        ids = [f"HI-{i:02d}" for i in range(14)]
        rows = self._rows("roles", ids + ids)
        arm = score.summary(rows)["arms"]["roles"]
        self.assertEqual((arm["n"], arm["rows"], arm["correct_count"]), (14, 28, 14))
        full = [f"HI-{i:02d}" for i in range(28)]
        rows = self._rows("lead", full, False) + self._rows("tools", full, False) + self._rows("roles", ids + ids)
        self.assertEqual(gate.judge(score.summary(rows))["winner"], "incomplete")

    def test_arms_with_different_case_ids_get_no_verdict(self):
        a = [f"HI-{i:02d}" for i in range(28)]
        b = [f"HI-{i:02d}" for i in range(1, 29)]
        rows = self._rows("lead", a, False) + self._rows("tools", a, False) + self._rows("roles", b)
        verdict = gate.judge(score.summary(rows))
        self.assertEqual(verdict["winner"], "incomplete")
        self.assertIn("same case ids", verdict["why"])


class _Priced:
    def __init__(self, cost, text="Average order value dropped."):
        self.cost, self.text, self.spent_eur, self.run_limit_eur, self.calls = cost, text, 0.0, None, 0

    def complete(self, messages, tools=None, *args, **kwargs):
        if self.run_limit_eur is not None and self.spent_eur + self.cost > self.run_limit_eur + 1e-9:
            raise RuntimeError("this run has used its budget")  # the gateway's own refusal
        self.calls += 1
        self.spent_eur += self.cost
        return {"content": self.text, "tool_calls": [], "assistant_message": {"role": "assistant", "content": self.text},
                "usage": {"input_tokens": 1, "output_tokens": 1}}


class PlayBudgetTests(unittest.TestCase):
    """G3 and G4."""

    def test_a_play_cannot_spend_past_what_is_left_across_its_clients(self):
        clients = [_Priced(0.15) for _ in range(5)]
        HI_EVAL.PlayBudget(0.50, clients)
        refused = 0
        for _ in range(3):
            for c in clients:
                try:
                    c.complete([])
                except RuntimeError:
                    refused += 1
        total = sum(c.spent_eur for c in clients)
        self.assertLessEqual(total, 0.50 + 0.15)
        self.assertGreater(refused, 0)

    def test_a_role_failure_on_the_first_call_fails_the_play_even_if_the_second_call_succeeds(self):
        c = cases.dev_cases()[0]

        class FailsFirst:
            def __init__(self):
                self.n = 0

            def complete(self, messages, tools=None, *args, **kwargs):
                self.n += 1
                if self.n == 2:  # the business role of the first tool call
                    raise RuntimeError("provider error on the first call")
                body = json.dumps({"findings": [{"type": "hypothesis", "text": "Order value fell.", "evidence": []}]})
                return {"content": body, "tool_calls": [], "usage": {"input_tokens": 1, "output_tokens": 1}}

        call = ("intelligence", {"question": "Why did sales drop?", "date_column": "order_date", "value_column": "order_value",
                                 "customer_column": "customer_id"})
        lead = ScriptLead(("", [call]), ("", [("intelligence", {**call[1], "question": "And the repeat buyers?"})]),
                          ("Average order value fell.", []), ("Average order value is the main cause.", []))
        played = arms.play("roles", c, {"lead": lead, "intelligence": FailsFirst()})
        self.assertIn("a role call failed: provider error on the first call", played.get("failed", ""))

    def _run(self, home_dir, **kw):
        class FakeGw:
            def __init__(self):
                self.home = home_dir

            def client(self, purpose, model=None, draft_id=None):
                if draft_id and draft_id.endswith(":read"):
                    return _Priced(0.02, json.dumps({"main_cause": "order_value"}))
                return _Priced(0.01)

        from dclab_rnd import experience

        with mock.patch.object(gate, "pinned", lambda *a, **k: None), \
                mock.patch("dclab_rnd.agent_eval.harness_ablation.owner_allows", lambda cap: None), \
                mock.patch.object(experience, "current_log", lambda: None):
            return HI_EVAL.run_eval(yes=True, gateway=FakeGw(), **kw)

    def test_resume_keeps_the_total_spend_of_every_session(self):
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out = tmp / "run"
        out.mkdir()
        dev = cases.dev_cases()[:4]
        # cap 0.05: play 1 costs 0.03; play 2 runs out before its reader, so it fails (never scored) and the run stops
        self.assertEqual(self._run(out, arm_names=("model",), model="qwen/qwen3.8-flash", cap_eur=0.05, out_dir=out, dev_cases=dev), 3)
        first = json.loads((out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(first["status"], "stopped")
        self.assertAlmostEqual(first["spent_eur_total"], 0.04, places=6)  # the failed play's model call is spent too
        self.assertEqual(self._run(out, arm_names=("model",), model="qwen/qwen3.8-flash", cap_eur=0.5, resume=out, dev_cases=dev), 0)
        second = json.loads((out / "run.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(second["spent_eur"], 0.03 * 3, places=6)  # this session: the three plays left
        self.assertAlmostEqual(second["spent_eur_total"], 0.04 + 0.09, places=6)  # every session

    def test_resume_with_another_model_is_refused(self):
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out = tmp / "run"
        out.mkdir()
        dev = cases.dev_cases()[:2]
        self._run(out, arm_names=("model",), model="qwen/qwen3.8-flash", cap_eur=0.03, out_dir=out, dev_cases=dev)
        code = self._run(out, arm_names=("model",), model="qwen/qwen3.8-plus", cap_eur=0.5, resume=out, dev_cases=dev)
        self.assertEqual(code, 2)

    def test_resume_after_the_leads_code_changed_is_refused(self):
        """Third review, finding 2: the lead's code is outside the pin; a resume joined plays of two different lead agents."""
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out = tmp / "run"
        out.mkdir()
        dev = cases.dev_cases()[:2]
        self._run(out, arm_names=("model",), model="qwen/qwen3.8-flash", cap_eur=0.03, out_dir=out, dev_cases=dev)
        doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(set(doc["lead_code"]), set(HI_EVAL.LEAD_CODE))
        changed = {**HI_EVAL.lead_code(), "dclab_rnd/agents/case_agent.py": "0" * 64}
        with mock.patch.object(HI_EVAL, "lead_code", lambda: changed):
            code = self._run(out, arm_names=("model",), model="qwen/qwen3.8-flash", cap_eur=0.5, resume=out, dev_cases=dev)
        self.assertEqual(code, 2)

    def test_a_play_that_raises_stops_the_run_and_keeps_the_spend_of_every_play(self):
        """Third review, finding 3: an error out of a play left run.json "running" with the old total."""
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out = tmp / "run"
        out.mkdir()
        dev = cases.dev_cases()[:3]
        real, n = arms.play, {"plays": 0}

        def play(*a, **k):
            n["plays"] += 1
            if n["plays"] == 3:
                raise ValueError("a bug in a play")
            return real(*a, **k)

        with mock.patch.object(arms, "play", play):
            code = self._run(out, arm_names=("model",), model="qwen/qwen3.8-flash", cap_eur=0.5, out_dir=out, dev_cases=dev)
        self.assertEqual(code, 3)
        doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["status"], "stopped")
        self.assertIn("ValueError", doc["stop_reason"])
        self.assertAlmostEqual(doc["spent_eur_total"], 0.06, places=6)  # two plays of 0.03

    def test_resume_with_other_arms_is_refused(self):
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        out = tmp / "run"
        out.mkdir()
        dev = cases.dev_cases()[:2]
        self._run(out, arm_names=("model",), model="qwen/qwen3.8-flash", cap_eur=0.03, out_dir=out, dev_cases=dev)
        code = self._run(out, arm_names=("model", "lead"), model="qwen/qwen3.8-flash", cap_eur=0.5, resume=out, dev_cases=dev)
        self.assertEqual(code, 2)

if __name__ == "__main__":
    unittest.main()
