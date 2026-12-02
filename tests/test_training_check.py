"""Training Round 1, T1 and T3: every row's rights, and the one check before training (dclab_rnd.training)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

os.environ.setdefault("DCLAB_NO_LIVE_MODELS", "1")

from dclab_core.rights import SourceRights, trainable  # noqa: E402

from dclab_rnd.store.layout import Layout  # noqa: E402
from dclab_rnd.training import check, inventory  # noqa: E402

HOLD = "dclab_rnd.store.provider_outputs.may_train"


def decision(n: int, label: str = "yes", group: str = "table:a", *, entry: str | None = None, source: str = "measured",
             consent: str = "train", place: int | None = None) -> dict:
    entry = entry or f"decisions:dev:{n:012x}:v1"
    return {"id": f"m3_ml_decisions:{entry}#{place if place is not None else n}", "model_type": "m3_ml_decisions", "split": "train",
            "provenance": {"entry": entry, "workspace": "dev", "consent": consent, "source": "ledger/decisions.jsonl"},
            "schema_version": "dclab_core.decision_example.v3", "point": "data.more_rows", "split_group": group,
            "state": {"rows": f"band{n}"}, "options": ["yes", "no"], "answers": [{"by": "rule", "value": label}], "label": label, "label_source": source,
            "weight": 1.0}


def chat(n: int, words: str, answerer: str | None = None, draft: str | None = None) -> dict:
    row = {"id": f"m4_workflow_llm:conversations:dev:{n:012x}:v1#0", "model_type": "m4_workflow_llm", "split": "train",
           "provenance": {"entry": f"conversations:dev:{n:012x}:v1", "workspace": "dev", "consent": "train", "draft": draft,
                          "sha256": "0" * 64, "source": "db/draft.jsonl", "at": "2026-11-01T00:00:00+00:00"},
           "schema_version": "dclab_core.chat_example.v2", "task": "understand", "stage": "understand",
           "messages": [{"role": "user", "content": words}, {"role": "assistant", "content": "an answer of more than twenty letters", "no_reasoning": "a test"}],
           "tools": [], "check": {"answerer": answerer} if answerer else {}, "weight": 1.0}
    return row


def write(base: Path, rows: dict[str, list[dict]]) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / "MANIFEST.json").write_text("{}", encoding="utf-8")
    for split, items in rows.items():
        (base / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")


class RightsTests(unittest.TestCase):
    def test_an_unknown_licence_never_trains(self):
        with self.assertRaises(ValueError):
            SourceRights(source="x", source_class="public", licence="unknown", use="train")
        r = SourceRights(source="x", source_class="public", licence="CC-BY-4.0", use="evaluate")
        self.assertFalse(trainable(r))

    def test_each_kind_of_row_gets_its_class(self):
        self.assertEqual(inventory.rights_of(decision(1)).source_class, "first_party")
        self.assertEqual(inventory.rights_of(decision(1, source="person")).source_class, "human_labelled")
        self.assertEqual(inventory.rights_of(decision(1, source="benchmark")).source_class, "synthetic")
        excluded = inventory.rights_of(decision(1, consent="improve"))
        self.assertEqual(excluded.use, "excluded")
        qwen_row = chat(1, "a request written by a person", answerer="openrouter:qwen/qwen3.8-flash")
        # the owner's 2026-11-11 yes holds after its own licence check; while that check is open the rows wait (restricted)
        with mock.patch.object(inventory, "_qwen_status", return_value="open: read the licence first"):
            qwen = inventory.rights_of(qwen_row)
            self.assertEqual((qwen.source_class, qwen.use), ("open_weights_model", "restricted"))
            self.assertTrue(qwen.open_check)
        with mock.patch.object(inventory, "_qwen_status", return_value="closed 2026-12-02: the owner read the Qwen Community License"):
            self.assertEqual(inventory.rights_of(qwen_row).use, "train")
        # the owner closed it on 2026-12-02 ("i checked the liecence there is no problem we can experiment with them")
        self.assertEqual(inventory.rights_of(qwen_row).use, "train")

    def test_a_providers_row_trains_only_after_the_rights_review_and_at_silver_weight(self):
        row = chat(2, "a request", answerer="claude:claude-sonnet-5-5")
        inventory._commercial.cache_clear()
        with mock.patch(HOLD, return_value=False):
            held = inventory.rights_of(row)
        with mock.patch(HOLD, return_value=True):
            free = inventory.rights_of(row)
        self.assertEqual((held.source_class, held.use), ("commercial_model", "restricted"))
        self.assertEqual((free.use, free.weight), ("train", 0.5))
        self.assertIn("compete", free.open_check)

    def test_lake_origins_keep_the_lakes_own_eval_only_rule(self):
        self.assertEqual(inventory.rights_of_origin("teacher_claude").use, "evaluate")
        self.assertEqual(inventory.rights_of_origin("construction").source_class, "synthetic")
        self.assertEqual(inventory.rights_of_origin("no_such_origin").use, "excluded")


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.layout = Layout(Path(self.tmp.name) / "store")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self):
        with mock.patch.object(check, "lake_inventory", return_value={"read": False}), mock.patch.object(check, "store_running", return_value=None):
            return check.run(self.layout, ["m3_ml_decisions", "m4_workflow_llm"])

    def test_a_running_store_run_stops_the_check_and_a_torn_line_is_named(self):
        with mock.patch.object(check, "store_running", return_value="123 python -m dclab_rnd.store run"):
            with self.assertRaises(check.StoreBusy):
                check.run(self.layout, ["m3_ml_decisions"])
        base = self.layout.sets("m3_ml_decisions", "p", "v1")
        write(base, {"train": [decision(1)]})
        with (base / "train.jsonl").open("a") as fh:
            fh.write('{"id": "half a line\n')
        with self.assertRaises(check.StoreBusy):
            list(check._rows(base / "train.jsonl"))

    def test_a_row_identical_to_a_sealed_row_is_dropped_and_counted_not_trained(self):
        sealed = decision(900, group="table:s")
        copy = dict(sealed, id="m3_ml_decisions:decisions:dev:other:v1#0", provenance=dict(sealed["provenance"], entry="decisions:dev:other:v1"))
        train = [decision(i, "yes" if i % 2 else "no", group=f"table:{i}") for i in range(60)] + [copy]
        write(self.layout.sets("m3_ml_decisions", "data.more_rows", "v1"), {"train": train, "dev": [], "sealed": [sealed]})
        report = self._run()
        s = report["sets"][0]
        self.assertTrue(report["passed"])
        self.assertEqual(s["dropped"], {"train: identical to a sealed row": 1})
        self.assertEqual(s["trainable"]["train"], 60)
        self.assertEqual(s["verdict"], "train")

    def test_the_same_raw_row_in_train_and_sealed_blocks_the_set(self):
        sealed = decision(5, group="table:s")
        again = dict(decision(5, "no", group="table:t"))  # same entry and place: the same raw row, other content
        write(self.layout.sets("m3_ml_decisions", "data.more_rows", "v1"), {"train": [again], "dev": [], "sealed": [sealed]})
        report = self._run()
        self.assertFalse(report["passed"])
        self.assertEqual(report["blocked"], ["m3_ml_decisions/data.more_rows"])
        self.assertEqual(report["sets"][0]["verdict"], "blocked")

    def test_a_group_with_a_sealed_row_leaves_train_but_one_log_entry_is_not_a_group(self):
        base = self.layout.sets("m4_workflow_llm", "understand_problem", "v1")
        sealed = [chat(100, "the sealed request about churn in march", draft="d1")]
        train = [chat(i, f"request number {i} about something else entirely", draft="d1" if i < 3 else None) for i in range(40)]
        write(base, {"train": train, "dev": [], "sealed": sealed})
        s = self._run()["sets"][0]
        self.assertEqual(s["dropped"], {"train: its group is in sealed": 3})
        self.assertEqual(s["trainable"]["train"], 37)
        self.assertEqual(s["verdict"], "train")

    def test_the_same_words_as_a_dev_row_leave_train(self):
        base = self.layout.sets("m4_workflow_llm", "understand_problem", "v1")
        dev = [chat(200, "Forecast   weekly SALES for each store")]
        train = [chat(1, "forecast weekly sales for each store")] + [chat(i, f"another request {i} of enough words") for i in range(2, 40)]
        write(base, {"train": train, "dev": dev, "sealed": []})
        s = self._run()["sets"][0]
        self.assertEqual(s["dropped"], {"train: the same words as a dev row": 1})

    def test_a_train_row_with_the_words_of_another_sets_sealed_row_is_dropped(self):  # the review of 2026-12-01 (I1)
        write(self.layout.sets("m4_workflow_llm", "plan", "v1"), {"train": [chat(i, f"plan request {i} of enough words") for i in range(5)],
                                                                   "sealed": [chat(900, "forecast weekly sales for each store")]})
        base = self.layout.sets("m4_workflow_llm", "understand_problem", "v1")
        train = [chat(1000, "Forecast weekly sales for EACH store")] + [chat(i, f"another request {i} of enough words") for i in range(2000, 2040)]
        write(base, {"train": train, "dev": [], "sealed": []})
        by = {s["set"]: s for s in self._run()["sets"]}
        self.assertEqual(by["understand_problem"]["dropped"], {"train: the same words as a sealed row": 1})

    def test_the_same_raw_row_sealed_by_another_set_is_dropped_and_named_not_blocking(self):
        write(self.layout.sets("m3_ml_decisions", "other", "v1"), {"sealed": [decision(5, group="table:s")]})
        rows = [decision(i, "yes" if i % 2 else "no", group=f"table:{i}") for i in range(60, 120)] + [decision(5, group="table:t")]
        write(self.layout.sets("m3_ml_decisions", "data.more_rows", "v1"), {"train": rows})
        report = self._run()
        by = {s["set"]: s for s in report["sets"]}
        self.assertTrue(report["passed"])
        self.assertEqual(by["data.more_rows"]["dropped"], {"train: the same raw row as another set's sealed row (a store split conflict)": 1})

    def test_a_row_with_a_frozen_exams_words_is_dropped_wherever_it_sits(self):
        exam = {"keys": {}, "contents": {}, "groups": set(), "texts": {check.text_key(chat(1, "the exam's own question words"))}}
        cleaner = check.Cleaner([], None, exam)
        self.assertEqual(cleaner.drop(chat(5, "The exam's   own question words"), "train"), "the same words as a frozen exam's row")

    def test_a_check_of_another_store_or_without_the_type_passes_no_export(self):
        out = Path(self.tmp.name) / "records"
        out.mkdir()
        doc = {"checked_at": datetime.now(timezone.utc).isoformat(), "passed": True, "limit": None,
               "store": str((Path(self.tmp.name) / "scratch").resolve()), "types": ["m3_ml_decisions"]}
        (out / "TRAINING_CHECK.json").write_text(json.dumps(doc), encoding="utf-8")
        self.assertFalse(check.passed(out, store=self.layout.root)[0])
        self.assertFalse(check.passed(out, store=Path(self.tmp.name) / "scratch", model_type="m4_workflow_llm")[0])
        self.assertTrue(check.passed(out, store=Path(self.tmp.name) / "scratch", model_type="m3_ml_decisions")[0])

    def test_verdicts_skip_one_label_and_pool_a_small_set(self):
        write(self.layout.sets("m3_ml_decisions", "one_label", "v1"), {"train": [decision(i, "yes", f"table:{i}") for i in range(80)]})
        write(self.layout.sets("m3_ml_decisions", "small", "v1"), {"train": [decision(i, "yes" if i % 2 else "no", f"table:{i}") for i in range(10)]})
        by = {s["set"]: s for s in self._run()["sets"]}
        self.assertEqual(by["one_label"]["verdict"], "skip")
        self.assertEqual(by["small"]["verdict"], "pool")

    def test_only_the_latest_version_of_a_set_is_read(self):
        write(self.layout.sets("m3_ml_decisions", "p", "v1"), {"train": [decision(1)]})
        write(self.layout.sets("m3_ml_decisions", "p", "v2"), {"train": [decision(2)]})
        self.assertEqual([(f, v) for f, v, _ in check.latest_sets(self.layout, "m3_ml_decisions")], [("p", "v2")])

    def test_passed_refuses_a_missing_partial_stale_or_blocked_check(self):
        out = Path(self.tmp.name) / "records"
        self.assertFalse(check.passed(out)[0])
        now = datetime.now(timezone.utc)
        for doc, ok in (({"checked_at": now.isoformat(), "passed": True, "limit": None}, True),
                        ({"checked_at": now.isoformat(), "passed": True, "limit": 300}, False),
                        ({"checked_at": (now - timedelta(hours=30)).isoformat(), "passed": True, "limit": None}, False),
                        ({"checked_at": now.isoformat(), "passed": False, "blocked": ["x"], "limit": None}, False)):
            out.mkdir(exist_ok=True)
            (out / "TRAINING_CHECK.json").write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(check.passed(out)[0], ok, doc)

    def test_the_written_report_names_sets_never_rows(self):
        write(self.layout.sets("m3_ml_decisions", "p", "v1"), {"train": [decision(i, "yes" if i % 2 else "no", f"table:{i}") for i in range(60)]})
        report = self._run()
        paths = check.write(report, Path(self.tmp.name) / "records")
        text = paths[1].read_text(encoding="utf-8") + paths[2].read_text(encoding="utf-8")
        self.assertIn("m3_ml_decisions/p", text)
        self.assertNotIn("band1", text)  # a row's state is never written


if __name__ == "__main__":
    unittest.main()
