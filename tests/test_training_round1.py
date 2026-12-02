"""Training Round 1, T4 to T7: the export, the classifiers, the pinned gate, the recipes, the bundle and the exam sitting."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

os.environ.setdefault("DCLAB_NO_LIVE_MODELS", "1")

from dclab_rnd.store.layout import Layout  # noqa: E402
from dclab_rnd.training import bundle, check, classifiers, gate, recipes, sit  # noqa: E402
from dclab_rnd.training import export as E  # noqa: E402
from tests.test_training_check import chat, decision, write  # noqa: E402

FREE = mock.patch.object(check, "store_running", return_value=None)


def passed_check(records: Path, sets: dict[str, str], store: Path | None = None) -> None:
    records.mkdir(parents=True, exist_ok=True)
    types = sorted({k.split("/", 1)[0] for k in sets})
    doc = {"checked_at": datetime.now(timezone.utc).isoformat(), "passed": True, "limit": None, "types": types,
           "store": str(Path(store).resolve()) if store else None,
           "sets": [{"model_type": k.split("/", 1)[0], "set": k.split("/", 1)[1], "verdict": v} for k, v in sets.items()]}
    (records / "TRAINING_CHECK.json").write_text(json.dumps(doc), encoding="utf-8")


def passed_check_here(test, sets: dict[str, str]) -> None:
    passed_check(test.records, sets, test.layout.root)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.layout = Layout(self.root / "store")
        self.records = self.root / "records"
        FREE.start()
        self.addCleanup(FREE.stop)

    def tearDown(self):
        self.tmp.cleanup()


class ExportTests(Base):
    def _chat_set(self):
        convo = chat(1, "forecast weekly sales for each store please")
        convo["messages"] += [{"role": "user", "content": "and by region"}, {"role": "assistant", "content": "a second answer, long enough", "no_reasoning": "a test"}]
        claude = chat(2, "a request a written person made for a test", answerer="claude:claude-sonnet-5-5")
        write(self.layout.sets("m4_workflow_llm", "understand_problem", "v1"), {"train": [convo, claude], "dev": [chat(3, "a dev request of enough words")]})
        passed_check_here(self, {"m4_workflow_llm/understand_problem": "train"})

    def test_nothing_is_exported_before_a_passed_check(self):
        with self.assertRaises(E.NotReady):
            E.export("m4_workflow_llm", self.root / "out", self.layout, records=self.root / "nowhere")

    def test_every_assistant_turn_becomes_an_example_and_the_meta_names_its_source(self):
        self._chat_set()
        with mock.patch("dclab_rnd.store.provider_outputs.may_train", return_value=True), \
                mock.patch.object(E, "sampled", return_value=True):  # every row kept: this test is about the turns, not the weight
            doc = E.export("m4_workflow_llm", self.root / "out", self.layout, records=self.records)
        lines = [json.loads(x) for x in (self.root / "out" / "train.jsonl").read_text().splitlines()]
        meta = [json.loads(x) for x in (self.root / "out" / "meta.train.jsonl").read_text().splitlines()]
        self.assertEqual(doc["examples"], {"train": 3, "valid": 1} if "valid" in doc["examples"] else {"train": 3, "dev": 1})
        self.assertEqual([len(x["messages"]) for x in lines], [2, 4, 2])  # each example ends at an assistant turn
        self.assertTrue(all(x["messages"][-1]["role"] == "assistant" for x in lines))
        self.assertEqual(sorted({m["source_class"] for m in meta}), ["commercial_model", "first_party"])
        self.assertTrue((self.root / "out" / "valid.jsonl").is_file())  # the name mlx_lm.lora reads
        self.assertIn("train.jsonl", doc["files"])

    def test_a_long_trajectory_gives_a_few_turns_each_fitting_the_context(self):
        from collections import Counter

        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "the problem"}]
        for i in range(40):
            msgs += [{"role": "assistant", "content": f"step {i}"}, {"role": "tool", "content": "x" * 300}]
        counts = Counter()
        out = E.per_turn({"messages": msgs, "tools": []}, chars=1200, turns=5, counts=counts)
        self.assertEqual(len(out), 5)
        self.assertEqual(out[-1]["messages"][-1]["content"], "step 39")  # the last turn is always one of them
        self.assertTrue(all(len(json.dumps(x)) <= 1400 for x in out))
        self.assertTrue(all(x["messages"][:2] == msgs[:2] for x in out))  # every example keeps the problem
        self.assertEqual(counts["turns left out of long rows (at most 5 a row)"], 35)

    def test_an_example_always_has_a_prompt_before_the_turn_it_learns(self):
        from collections import Counter

        counts = Counter()
        self.assertEqual(E.per_turn({"messages": [{"role": "assistant", "content": "alone"}]}, counts=counts), [])
        self.assertEqual(E.per_turn({"messages": [{"role": "user", "content": "no answer"}]}, counts=counts), [])
        self.assertEqual(counts, Counter({"assistant turns with nothing before them": 1, "rows with no assistant turn to learn": 1}))

    def test_the_ablation_leaves_the_providers_rows_out_and_counts_them(self):
        self._chat_set()
        with mock.patch("dclab_rnd.store.provider_outputs.may_train", return_value=True):
            doc = E.export("m4_workflow_llm", self.root / "out", self.layout, providers=False, records=self.records)
        self.assertEqual(doc["dropped"], {"train: a commercial model's row (the ablation without providers)": 1})

    def test_the_second_ablation_leaves_the_open_weights_rows_out_and_keeps_claudes(self):  # the owner, 2026-12-02
        from dclab_rnd.training import inventory
        qwen = chat(4, "a request a Qwen model answered for a test run", answerer="openrouter:qwen/qwen3.8-flash")
        claude = chat(2, "a request a written person made for a test", answerer="claude:claude-sonnet-5-5")
        write(self.layout.sets("m4_workflow_llm", "understand_problem", "v1"),
              {"train": [chat(1, "forecast weekly sales for each store please"), claude, qwen], "dev": [chat(3, "a dev request of enough words")]})
        passed_check_here(self, {"m4_workflow_llm/understand_problem": "train"})
        with mock.patch("dclab_rnd.store.provider_outputs.may_train", return_value=True), \
                mock.patch.object(inventory, "_qwen_status", return_value="closed 2026-12-02 by the owner"), \
                mock.patch.object(E, "sampled", return_value=True):
            every = E.export("m4_workflow_llm", self.root / "all", self.layout, records=self.records)
            doc = E.export("m4_workflow_llm", self.root / "out", self.layout, records=self.records, open_weights=False)
        self.assertIn("train/open_weights_model", every["by_source"])
        self.assertEqual(doc["dropped"], {"train: an open-weights model's row (the ablation without open-weights models)": 1})
        self.assertIn("train/commercial_model", doc["by_source"])
        self.assertNotIn("train/open_weights_model", doc["by_source"])
        self.assertFalse(doc["open_weights"])

    def test_while_the_licence_check_is_open_a_qwen_row_never_leaves(self):
        from dclab_rnd.training import inventory
        write(self.layout.sets("m4_workflow_llm", "understand_problem", "v1"),
              {"train": [chat(4, "a request a Qwen model answered for a test run", answerer="openrouter:qwen/qwen3.8-flash")]})
        passed_check_here(self, {"m4_workflow_llm/understand_problem": "train"})
        with mock.patch.object(inventory, "_qwen_status", return_value="open: read the licence first"):
            doc = E.export("m4_workflow_llm", self.root / "out", self.layout, records=self.records)
        self.assertEqual(doc["dropped"], {"train: rights (open_weights_model/restricted)": 1})

    def test_without_the_rights_review_a_providers_row_never_leaves(self):
        self._chat_set()
        from dclab_rnd.training import inventory
        inventory._commercial.cache_clear()
        with mock.patch("dclab_rnd.store.provider_outputs.may_train", return_value=False):
            doc = E.export("m4_workflow_llm", self.root / "out", self.layout, records=self.records)
        self.assertEqual(doc["dropped"], {"train: rights (commercial_model/restricted)": 1})
        inventory._commercial.cache_clear()

    def test_a_decision_row_learns_its_confirmed_label_else_the_rule_and_an_episode_its_steps(self):
        confirmed = E.classifier_rows(decision(1, "no", source="measured"), "p")[0]
        imitated = E.classifier_rows(dict(decision(2, "no"), label=None, label_source=None), "p")[0]
        # a yes/no label is the value the classifier reads its options as (a string "no" would never match the option no = False)
        self.assertEqual((confirmed["label"], imitated["label"]), ({"value": False, "source": "measured"}, {"value": False, "source": "rule"}))
        episode = {"id": "m6:e1", "split": "train", "provenance": {"draft": "d"}, "steps": [
            {"n": 0, "state": {"stage": "a"}, "options": ["go", "stop"], "action": "go"}, {"n": 1, "state": {"stage": "b"}, "options": [], "action": "stop"}]}
        rows = E.classifier_rows(episode, "job")
        self.assertEqual([(r["point"], r["label"]["value"], r["group"]) for r in rows], [("job.next_step", "go", "draft:d"), ("job.next_step", "stop", "draft:d")])

    def test_a_steps_identifier_is_not_its_class(self):  # 2026-12-02: walk.next_step had 125,660 classes and needed 91 GB
        self.assertEqual(E.step_label("draft_event:ccb4bcc8171d:1"), "draft_event")
        self.assertEqual(E.step_label("decision:dr46dfe26b84ed580c4597"), "decision")
        self.assertEqual(E.step_label("agent_run:run45d46b84991ba567"), "agent_run")
        self.assertEqual(E.step_label("agent_run:coordinator-469d0494115b"), "agent_run:coordinator")
        self.assertEqual(E.step_label("agent_run:task_175c1283d7e6e9131aa328d8"), "agent_run:task")
        self.assertEqual(E.step_label("agent_run:teamspace-7158bb145786"), "agent_run:teamspace")  # a name ending in hex letters stays whole
        self.assertEqual(E.step_label("agent_run:orchestra-0837c495c8ab"), "agent_run:orchestra")
        self.assertEqual(E.step_label("agent_run:20261026-011838-cabdda"), "agent_run")
        for kept in ("move:run_stage", "run_stage:WF-04>WF-05", "done:team_delivery", "go", "draft_event", "refused:run_stage"):
            self.assertEqual(E.step_label(kept), kept)
        episode = {"id": "m6:w", "split": "train", "provenance": {"draft": "d"}, "steps": [
            {"n": i, "state": {"step": i}, "action": f"draft_event:ccb4bcc8171d:{i}"} for i in range(3)]}
        self.assertEqual({r["label"]["value"] for r in E.classifier_rows(episode, "walk")}, {"draft_event"})

    def test_a_point_whose_labels_look_like_identifiers_is_refused_before_training(self):
        folder = self.root / "cls_ids" / "walk.next_step"
        folder.mkdir(parents=True)
        rows = [{"record": f"r{i}", "point": "walk.next_step", "state": {"step": i % 5}, "options": [], "group": f"draft:{i % 4}",
                 "split": "train", "label": {"value": f"event:{i}", "source": "recorded"}} for i in range(300)]
        (folder / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "dev.jsonl").write_text("")
        with mock.patch("dclab_core.decision_models.train", side_effect=AssertionError("never trained")):
            out = classifiers.train_point("walk.next_step", folder, self.root / "models_ids")
        self.assertFalse(out["trained"])
        self.assertIn("look like identifiers", out["why"])

    def test_silver_weight_is_applied_by_a_seeded_draw(self):  # the review of 2026-12-01 (I6)
        rows = [{"id": f"r{i}"} for i in range(4000)]
        kept = [E.sampled(r, 0.5) for r in rows]
        self.assertAlmostEqual(sum(kept) / len(kept), 0.5, delta=0.03)
        self.assertEqual(kept, [E.sampled(r, 0.5) for r in rows])  # the same rows on every rebuild
        self.assertTrue(all(E.sampled(r, 1.0) for r in rows))

    def test_classifiers_train_per_point_and_say_why_a_point_was_not(self):
        rows = [decision(i, "yes" if (i % 3) else "no", group=f"table:{i % 6}" if i < 70 else f"table:dev{i % 2}") for i in range(90)]
        for r in rows:
            r["state"] = {"signal": "high" if r["label"] == "yes" else "low"}
        write(self.layout.sets("m3_ml_decisions", "data.more_rows", "v1"), {"train": rows[:70], "dev": rows[70:]})
        write(self.layout.sets("m3_ml_decisions", "tiny", "v1"), {"train": [dict(decision(i, "yes" if i % 2 else "no", f"t:{i}"), point="tiny") for i in range(5)]})
        passed_check_here(self, {"m3_ml_decisions/data.more_rows": "train", "m3_ml_decisions/tiny": "pool"})
        E.export("m3_ml_decisions", self.root / "cls", self.layout, records=self.records)
        doc = classifiers.train_all(self.root / "cls", self.root / "models")
        by = {r["point"]: r for r in doc["points"]}
        self.assertTrue(by["data.more_rows"]["trained"])
        self.assertEqual((by["data.more_rows"]["dev"]["n"], by["data.more_rows"]["rule_dev"]["n"]), (20, 20))  # measured on dev beside the rule
        self.assertEqual(by["data.more_rows"]["label_sources"], {"measured": 70})
        self.assertFalse(by["tiny"]["trained"])
        self.assertIn("needs", by["tiny"]["why"])
        self.assertTrue((self.root / "models" / "data.more_rows.joblib").is_file())

    def test_a_label_of_one_group_is_set_aside_and_a_nested_point_is_found(self):  # 2026-12-02: walk.next_step and team/...
        export = self.root / "cls_nested"
        rows = [{"record": f"r{i}", "point": "team/orchestra.next_step", "state": {"step": i % 2}, "options": [], "group": f"draft:{i % 5}",
                 "split": "train", "label": {"value": "answer" if i % 2 else "critic", "source": "recorded"}} for i in range(60)]
        rows.append({**rows[0], "record": "rare", "group": "draft:9", "label": {"value": "draw_map", "source": "recorded"}})
        folder = export / "rows" / "team" / "orchestra.next_step"
        folder.mkdir(parents=True)
        (folder / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        doc = classifiers.train_all(export, self.root / "models_nested")
        (only,) = doc["points"]
        self.assertEqual(only["point"], "team/orchestra.next_step")
        self.assertTrue(only["trained"], only.get("why"))
        self.assertEqual((only["set_aside"]["labels"], only["set_aside"]["rows"]), (1, 1))


class GateAndRecipesTests(unittest.TestCase):
    def test_the_gate_is_pinned_and_refuses_moved_thresholds(self):
        self.assertTrue(gate.pinned(), "training_gate_v1 moved: a new gate is a new version")
        with mock.patch.dict(gate.THRESHOLDS["llm"], {"unanswered_max": 0.5}):
            with self.assertRaises(ValueError):
                gate.judge("llm", {})

    def test_a_missing_measurement_fails_its_criterion(self):
        v = gate.judge("llm", {"exam_mean_gain": 0.01, "forgotten_sections": [], "unanswered_share": 0.0, "harness_eval": "pass"})
        self.assertFalse(v["pass"])
        self.assertEqual([c["criterion"] for c in v["criteria"] if not c["pass"]], ["journeys_dev"])

    def test_a_forgotten_general_skill_fails_twice(self):
        v = gate.judge("llm", {"exam_mean_gain": 0.1, "forgotten_sections": ["persian"], "unanswered_share": 0.0,
                                "harness_eval": "pass", "journeys_dev": "pass"})
        self.assertEqual(sum(not c["pass"] for c in v["criteria"]), 2)

    def test_the_providers_rows_are_kept_only_when_better_by_a_whole_interval(self):
        groups = [i // 10 for i in range(200)]
        self.assertTrue(gate.keep_providers([1.0] * 200, [0.0] * 100 + [1.0] * 100, groups)["keep_providers"])
        self.assertFalse(gate.keep_providers([1.0, 0.0] * 100, [0.0, 1.0] * 100, groups)["keep_providers"])
        self.assertTrue(gate.keep_open_weights([1.0] * 200, [0.0] * 100 + [1.0] * 100, groups)["keep_open_weights"])
        self.assertFalse(gate.keep_open_weights([1.0, 0.0] * 100, [0.0, 1.0] * 100, groups)["keep_open_weights"])
        self.assertTrue(gate.pinned())  # a second ablation, the same pinned rule: the thresholds did not change

    def test_every_recipe_has_a_gate_section_a_machine_and_a_stable_hash(self):
        for r in recipes.RECIPES:
            self.assertIn(r.gate, gate.THRESHOLDS)
            self.assertIn(r.machine, ("this_mac", "m1_max"))
            self.assertEqual(r.doc()["hash"], r.doc()["hash"])
            if r.base:
                self.assertEqual(r.base.licence, "Apache-2.0")
        self.assertEqual(set(recipes.NOT_TRAINED), {"m7_judges", "m8_retrieval"})


class BundleTests(Base):
    def test_a_bundle_is_written_once_and_read_back_by_its_hashes(self):
        write(self.layout.sets("m4_workflow_llm", "understand_problem", "v1"), {"train": [chat(1, "forecast weekly sales for each store")]})
        passed_check_here(self, {"m4_workflow_llm/understand_problem": "train"})
        out = self.root / "bundle"
        with mock.patch.object(bundle, "LLM_TYPES", ("m4_workflow_llm",)), \
                mock.patch.object(sit, "write_questions", return_value={"items": 0}):
            doc = bundle.build(out, layout=self.layout, records=self.records, decisions=self.root / "none", gliner=self.root / "none", with_repo=False)
        self.assertTrue(bundle.verify(out)["ok"])
        for name in ("RUNBOOK.md", "requirements-train.txt", "scripts/run_mlx.py", "scripts/eval_llm.sh", "recipes/workflow_llm.json",
                     "gate/training_gate_v1.json", "data/m4_workflow_llm/train.jsonl", "data/m4_workflow_llm__no_providers/MANIFEST.json"):
            self.assertIn(name, doc["files"])
        self.assertNotIn("data/m4_workflow_llm__no_open_weights/MANIFEST.json", doc["files"])  # no Qwen rows here: no third set
        compile((out / "scripts" / "run_mlx.py").read_text(), "run_mlx.py", "exec")  # the scripts the M1 Max runs parse
        compile((out / "scripts" / "train_routing_gliner.py").read_text(), "g.py", "exec")
        (out / "data" / "m4_workflow_llm" / "train.jsonl").write_text("changed\n")
        self.assertEqual(bundle.verify(out)["differ"], ["data/m4_workflow_llm/train.jsonl"])
        with self.assertRaises(FileExistsError):
            bundle.build(out, layout=self.layout, records=self.records, with_repo=False)

    def test_the_bundle_is_written_on_this_mac_never_on_the_drive(self):  # the owner, 2026-12-02
        from dclab_rnd.training import intake
        self.assertFalse(str(bundle.DEFAULT_OUT).startswith("/Volumes"))
        self.assertEqual(bundle.DEFAULT_OUT.parent.parent, intake.REPO / "training_records")

    def test_a_model_whose_data_holds_qwen_rows_gets_a_third_set_without_them(self):
        from dclab_rnd.training import inventory
        write(self.layout.sets("m4_workflow_llm", "understand_problem", "v1"),
              {"train": [chat(1, "forecast weekly sales for each store"), chat(4, "a request a Qwen model answered", answerer="openrouter:qwen/qwen3.8-flash")]})
        passed_check_here(self, {"m4_workflow_llm/understand_problem": "train"})
        with mock.patch.object(bundle, "LLM_TYPES", ("m4_workflow_llm",)), mock.patch.object(sit, "write_questions", return_value={"items": 0}), \
                mock.patch.object(inventory, "_qwen_status", return_value="closed 2026-12-02 by the owner"), \
                mock.patch.object(E, "sampled", return_value=True):
            doc = bundle.build(self.root / "bundle", layout=self.layout, records=self.records, decisions=self.root / "none",
                               gliner=self.root / "none", with_repo=False)
        self.assertIn("data/m4_workflow_llm__no_open_weights/train.jsonl", doc["files"])
        man = json.loads((self.root / "bundle" / "data" / "m4_workflow_llm__no_open_weights" / "MANIFEST.json").read_text())
        self.assertFalse(man["open_weights"])
        self.assertNotIn("train/open_weights_model", man["by_source"])

    def test_the_m1_max_script_picks_the_ablations_folder_and_refuses_both_at_once(self):
        src = bundle.RUN_MLX
        self.assertIn('"__no_open_weights" if no_open', src)
        self.assertIn("one ablation a run", src)
        compile(src, "run_mlx.py", "exec")

    def test_a_run_can_change_a_setting_and_keeps_the_change_in_its_record(self):  # 2026-12-02: 1e-4 made the loss rise
        src = bundle.RUN_MLX
        self.assertIn('if f == "--set"', src)
        self.assertIn('"overrides": overrides', src)
        self.assertIn("not a setting of", src)  # a typo never runs silently with the recipe's value

    def test_refreshing_a_bundles_scripts_updates_its_manifest_and_it_still_verifies(self):
        out = self.root / "bundle_refresh"
        (out / "scripts").mkdir(parents=True)
        (out / "data.txt").write_text("rows")
        for name, text in bundle.SCRIPTS:
            (out / "scripts" / name).write_text("old " + name if name == "run_mlx.py" else text)
        files = sorted(p for p in out.rglob("*") if p.is_file())
        (out / "MANIFEST.json").write_text(json.dumps({"files": {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": E.sha256(p)} for p in files}}))
        doc = bundle.refresh_scripts(out)
        self.assertEqual(doc["changed"], ["run_mlx.py"])
        self.assertTrue(doc["ok"], doc)
        self.assertEqual((out / "scripts" / "run_mlx.py").read_text(), bundle.RUN_MLX)

    def test_collect_brings_records_and_exchanges_home_but_not_the_weights(self):
        run = self.root / "bundle" / "runs" / "workflow_llm" / "20261201T000000Z"
        (run / "adapter").mkdir(parents=True)
        (run / "adapter" / "adapters.safetensors").write_bytes(b"w")
        (run / "run.json").write_text("{}")
        (run / "live" / "exam_vault").mkdir(parents=True)
        (run / "live" / "exam_vault" / "x.jsonl").write_text("{}\n")
        copied = bundle.collect(self.root / "bundle", self.root / "evidence", self.root / "live")
        self.assertEqual(copied, {"records": 1, "exchanges": 1})
        self.assertFalse(list((self.root / "evidence").rglob("*.safetensors")))


class GlinerScriptTests(unittest.TestCase):
    def _run(self, *flags):
        import sys
        import types

        seen = {}
        stub = types.ModuleType("gliner2.training")
        stub.train_gliner2 = lambda base, train, **kw: seen.update(train=train, eval=kw.get("eval_data")) or {"ok": 1}
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            (here / "recipes").mkdir()
            (here / "recipes" / "routing_gliner.json").write_text(json.dumps(recipes.by_name("routing_gliner").doc(), default=str))
            for kind in ("real", "silver", "written"):
                (here / "data" / "routing_gliner" / "request.intent" / kind).mkdir(parents=True)
                (here / "data" / "routing_gliner" / "request.intent" / kind / "train.jsonl").write_text("{}\n")
            with mock.patch.dict(sys.modules, {"gliner2": types.ModuleType("gliner2"), "gliner2.training": stub}), \
                    mock.patch.object(sys, "argv", ["x", str(here), *flags]):
                exec(compile(bundle.GLINER, "train_routing_gliner.py", "exec"), {"__name__": "__main__"})
            runs = sorted(p.parent.parent.name for p in here.rglob("run.json"))
            return seen, runs

    def test_the_ablation_leaves_out_claudes_readings_and_the_written_requests(self):  # the review of 2026-12-01 (I7)
        seen, runs = self._run("--no-providers")
        self.assertEqual([Path(p).parent.name for p in seen["train"]], ["real"])
        self.assertEqual(runs, ["routing_gliner__no_providers"])
        seen, runs = self._run()
        self.assertEqual(sorted(Path(p).parent.name for p in seen["train"]), ["real", "silver", "written"])


class SitTests(unittest.TestCase):
    def test_answers_are_kept_one_per_item_and_a_rerun_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = Path(tmp) / "q.jsonl"
            q.write_text("".join(json.dumps({"item": f"i{n}", "check": "label", "options": ["yes", "no"]}) + "\n" for n in range(3)))
            out = Path(tmp) / "a.jsonl"
            seen = []
            counts = sit.answer(q, out, lambda p: seen.append(p["question"]["item"]) or {"answer": "yes"}, limit=2)
            self.assertEqual(counts["answered"], 2)
            self.assertEqual(seen, ["i0", "i1"])
            counts = sit.answer(q, out, lambda p: None)
            self.assertEqual((counts["skipped_done"], counts["no_answer"]), (2, 1))
            self.assertEqual(len(out.read_text().splitlines()), 3)

    def test_a_reply_is_read_for_its_first_json_object(self):
        self.assertEqual(sit._first_object('Sure.\n```json\n{"answer": "no"}\n```'), {"answer": "no"})
        self.assertIsNone(sit._first_object("no object here"))
        self.assertEqual(sit._first_object('<think>maybe {"answer": "yes"}</think>{"answer": "no"}'), {"answer": "no"})
        self.assertIsNone(sit._first_object('<think>cut while thinking {"answer": "yes"}'))

    def test_the_exam_is_served_only_by_a_tuned_model_on_this_machine(self):
        from dclab_rnd.models.gateway import Gateway

        env = {"DCLAB_TIER_TUNED_BASE_URL": "https://example.org/v1", "DCLAB_TIER_TUNED_MODEL": "m", "DCLAB_TIER_TUNED_API_KEY": "k"}
        with mock.patch.dict(os.environ, env):
            with self.assertRaises(SystemExit):
                sit.tuned_client(Gateway())

    def test_the_exam_sitters_exchanges_and_thinking_go_whole_to_the_vault_never_where_the_store_reads(self):
        from dclab_rnd import experience
        from dclab_rnd.models import gateway as gw

        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)

        class T:
            thinking = {"type": "adaptive"}

            def complete(self, messages, tools=None, max_tokens=1800, **options):
                return {"content": '{"answer": "yes"}', "tool_calls": [], "usage": {"input_tokens": 1, "output_tokens": 1},
                        "thinking": [{"text": "a tuned model's thought"}], "assistant_message": {"role": "assistant", "content": "x"}}

        clean = {k: "" for k in ("OPENAI_BASE_URL", "OPENAI_MODEL", "DCLAB_LLM_BASE_URL", "DCLAB_LLM_PROVIDER", "ANTHROPIC_API_KEY",
                                 "DCLAB_NO_LIVE_MODELS", "DCLAB_THINKING", "DCLAB_SEALED_RUN", "DCLAB_EXAM_VAULT", "DCLAB_LOG_PROMPTS")} | {
                     "OPENAI_API_KEY": "k", "DCLAB_AGENT_HOME": str(home)}
        transport = T()
        with mock.patch.object(gw, "_transport", lambda tier, purpose: transport), mock.patch.dict(os.environ, clean), \
                mock.patch.object(experience, "current_log", lambda: None):
            experience.sealed_run("sealed_exam_sit", vault=home / "exam_vault" / "v1")
            gw.Gateway(transport=gw._transport).client("exam_sit").complete([{"role": "user", "content": "a sealed item"}], None)
        log = [json.loads(line) for p in sorted((home / "model_exchanges").rglob("*.jsonl")) for line in p.read_text().splitlines()]
        vault = [json.loads(line) for p in sorted((home / "exam_vault").rglob("*.jsonl")) for line in p.read_text().splitlines()]
        self.assertNotIn("a tuned model's thought", json.dumps(log))
        self.assertEqual(vault[0]["thinking"], [{"text": "a tuned model's thought"}])
        self.assertEqual(vault[0]["messages"][0]["content"], "a sealed item")


if __name__ == "__main__":
    unittest.main()
