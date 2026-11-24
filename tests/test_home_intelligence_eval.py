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


if __name__ == "__main__":
    unittest.main()
