"""The few-shot section (2026-12-07): a table of any kind, a column to predict, k labelled rows, the GLiNER table model.

The rules (``dclab_core.fewshot``): which columns become a yes/no question and which are refused with their reason, and
which rows the model learns from. The host (``dclab_rnd.fewshot``): every upload format, both results (rows to predict;
a scored test beside a random forest), Stop killing the model's process, a crash said on the run, and the routes. The
model itself never runs here: its Python is replaced by this one and its script by a stand-in that answers from the
row's text. ``dclab_core.table_text`` must stay the published model's own ``table_text.py``.
"""
import ast
import io
import json
import os
import signal
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    import pandas as pd

    from dclab_core import fewshot as F
except ImportError as error:  # pydantic is not part of requirements/ci.txt
    MISSING = str(error)
else:
    MISSING = ""

# the stand-in for runner.py: no model; P(yes) is high when the row's text holds "plan: pro"
FAKE = textwrap.dedent("""
    import json, sys
    from pathlib import Path
    d = Path(sys.argv[1]) / "runner"
    spec = json.loads((d / "input.json").read_text())
    assert spec["labels"][0] == spec["positive"], spec
    lines = [json.loads(x) for x in (d / "train.jsonl").read_text().splitlines() if x.strip()]
    assert lines, "no training lines"
    print("PHASE learning", flush=True)
    rows = [json.loads(x) for x in (d / "predict.jsonl").read_text().splitlines() if x.strip()]
    with (d / "predictions.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps({"row": r["row"], "p": 0.9 if "plan: pro" in r["text"] else 0.1}) + "\\n")
    (d / "done.json").write_text(json.dumps({"device": "fake", "seconds": {"load": 0.1, "learn": 0.2, "predict": 0.3}}))
    print("PHASE done", flush=True)
""")
CRASH = "import sys\nprint('Traceback', file=sys.stderr)\nprint('RuntimeError: out of memory', file=sys.stderr)\nsys.exit(3)\n"
SLOW = textwrap.dedent("""
    import os, sys, time
    from pathlib import Path
    (Path(sys.argv[1]) / "runner" / "pid").write_text(str(os.getpid()))
    print("PHASE learning", flush=True)
    time.sleep(120)
""")


def churn(n=300, unknown=0, seed=0):
    """An invented table: people on the pro plan leave more often. The last ``unknown`` rows have no answer."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(["pro", "basic"], n)
    left = np.where(rng.random(n) < np.where(plan == "pro", 0.85, 0.1), "yes", "no").astype(object)
    if unknown:
        left[-unknown:] = None
    return pd.DataFrame({"customer_id": [f"c{i:05d}" for i in range(n)], "age": rng.integers(18, 80, n), "plan": plan,
                         "city": rng.choice(["Tehran", "Dubai", "Shiraz", "Doha"], n), "left": left})


def script(text):
    path = Path(tempfile.mkdtemp()) / "runner.py"
    path.write_text(text)
    return path


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@unittest.skipIf(MISSING, MISSING)
class RulesTest(unittest.TestCase):
    def test_two_values_are_used_as_they_are(self):
        f = F.frame_question(pd.Series([1, 0, 1, 0, 0, 1], name="has_left"))
        self.assertEqual((f.kind, f.task, f.labels), ("two_values", "has left", ["yes", "no"]))
        self.assertEqual(list(F.answers(pd.Series([1, 0, None, "true"], name="has_left"), f)[[0, 1, 3]]), ["yes", "no", "yes"])
        words = pd.Series(["gold"] * 3 + ["silver"] * 7, name="tier")
        f = F.frame_question(words)
        self.assertEqual((f.positive, f.negative), ("gold", "silver"))  # the rarer value is the one scored
        self.assertEqual(set(F.answers(words, f)), {"gold", "silver"})

    def test_more_values_need_one_named_and_a_number_asks_about_its_middle(self):
        tier = pd.Series(["gold", "silver", "bronze"] * 10, name="tier")
        with self.assertRaises(F.FramingError) as refused:
            F.frame_question(tier)
        self.assertEqual(set(refused.exception.options), {"gold", "silver", "bronze"})
        f = F.frame_question(tier, "gold")
        self.assertEqual((f.kind, f.task, f.yes_value), ("one_value", "tier is gold", "gold"))
        self.assertEqual(F.answers(tier, f).value_counts().to_dict(), {"no": 20, "yes": 10})
        with self.assertRaises(F.FramingError):
            F.frame_question(tier, "platinum")
        spend = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, None], name="monthly_spend")
        f = F.frame_question(spend)
        self.assertEqual((f.kind, f.threshold, f.task), ("above_middle", 3.5, "monthly spend above 3.5"))
        answer = F.answers(spend, f)
        self.assertEqual(list(answer[:6]), ["no"] * 3 + ["yes"] * 3)
        self.assertTrue(pd.isna(answer[6]))  # a row without a value has no answer: it is one to predict

    def test_yes_and_no_in_any_case_are_two_answers(self):
        mixed = pd.Series(["Yes"] * 10 + ["yes"] * 10 + ["No"] * 20 + [None] * 3, name="churned")
        for picked in (None, "yes"):  # a value picked on the page does not split one answer in two
            f = F.frame_question(mixed, picked)
            self.assertEqual((f.kind, f.labels), ("two_values", ["yes", "no"]), picked)
            self.assertEqual(F.answers(mixed, f).value_counts().to_dict(), {"yes": 20, "no": 20})
        self.assertEqual(F.frame_question(pd.Series(["1", "1.0", "0", "TRUE", "false"] * 8, name="x")).kind, "two_values")
        with self.assertRaises(F.FramingError) as refused:
            F.frame_question(pd.Series(["no"] * 15 + ["No"] * 15, name="churned"))  # one answer written two ways
        self.assertIn("only one value", str(refused.exception))

    def test_a_number_that_names_rows_is_not_predicted(self):
        rng = np.random.default_rng(0)
        for column in (pd.Series(range(1000, 1300), name="customer_id"), pd.Series(range(300), name="row"),
                       pd.Series(rng.permutation(10**6)[:300], name="order no")):
            with self.assertRaises(F.FramingError, msg=column.name) as refused:
                F.frame_question(column)
            self.assertIn("identifier", str(refused.exception))
        income = pd.Series(rng.permutation(90_000)[:300] + 20_000, name="income")  # whole numbers, all different, but an amount
        self.assertEqual(F.frame_question(income).kind, "above_middle")
        self.assertEqual(F.frame_question(pd.Series(rng.normal(size=300), name="score_id")).kind, "above_middle")  # not whole numbers

    def test_what_cannot_be_a_question_is_refused_with_its_reason(self):
        cases = {"only one value": pd.Series(["a"] * 30, name="x"),
                 "identifier": pd.Series([f"id{i}" for i in range(40)], name="x"),
                 "no values": pd.Series([None] * 10, name="x", dtype="object"),
                 "at least 2": pd.Series(["yes"] * 30 + ["no"], name="x")}
        for reason, column in cases.items():
            with self.assertRaises(F.FramingError, msg=reason) as refused:
                F.frame_question(column)
            self.assertIn(reason, str(refused.exception))

    def test_the_rows_learned_from_have_both_answers_and_never_a_row_without_one(self):
        answer = pd.Series(["no"] * 195 + ["yes"] * 3 + [None] * 12)
        for seed in range(20):
            rows = F.choose_rows(answer, 10, seed)
            self.assertEqual(len(rows.fit), 10)
            self.assertEqual(set(answer.iloc[rows.fit]), {"yes", "no"}, seed)  # 3 in 198: by chance most draws would miss it
            self.assertEqual(rows.unknown, list(range(198, 210)))
            self.assertFalse(set(rows.fit) & set(rows.check) or set(rows.fit) & set(rows.unknown))
            self.assertEqual(len(rows.check), 188)
        self.assertEqual(len(F.choose_rows(pd.Series(["a", "b"] * 600), 50).check), F.CHECK_ROWS)
        self.assertEqual(F.choose_rows(answer, 10, 4), F.choose_rows(answer, 10, 4))  # the same seed, the same rows
        with self.assertRaises(F.FramingError):
            F.choose_rows(answer.iloc[:40], 50)  # fewer answered rows than asked for
        with self.assertRaises(ValueError):
            F.choose_rows(answer, 7)

    def test_the_record_is_a_contract_of_counts_and_names(self):
        from dclab_core.contracts import CONTRACTS

        self.assertIs(CONTRACTS["fewshot_run"], F.FewshotRun)
        run = F.FewshotRun(run_id="fs1", status="ready", rows=10, columns=3, columns_read=0)
        self.assertEqual(F.FewshotRun.read(run.model_dump(mode="json")), run)
        with self.assertRaises(ValueError):
            F.FewshotRun(run_id="fs1", status="ready", rows=10, columns=3, columns_read=0, rows_text=["a cell"])

    def test_table_text_is_the_published_models_own_file(self):
        released = ROOT / "training_records" / "hf_release" / "dclab-gliner-tables-v1" / "table_text.py"
        if not released.exists():
            self.skipTest("the release folder is not on this machine")

        def code(path):  # everything but the module's docstring
            body = ast.parse(path.read_text()).body
            return ast.dump(ast.Module(body=body[1:] if isinstance(body[0], ast.Expr) else body, type_ignores=[]))

        self.assertEqual(code(ROOT / "dclab_core" / "table_text.py"), code(released))


@unittest.skipIf(MISSING, MISSING)
class ServiceTest(unittest.TestCase):
    def setUp(self):
        from dclab_rnd.fewshot import service

        self.service, self.home = service, Path(tempfile.mkdtemp())

    def run_it(self, frame, target="left", runner=FAKE, k=20, **kw):
        s = self.service
        run = s.create(self.home, "people.csv", frame.to_csv(index=False).encode())
        s.frame_and_choose(self.home, run["run_id"], target, kw.pop("yes_value", None), k, 0)
        with mock.patch.object(s, "RUNNER", script(runner)):
            return run["run_id"], s.execute(self.home, run["run_id"], py=sys.executable, **kw)

    def test_every_format_becomes_the_same_table(self):
        frame = churn(60)
        excel, parquet = io.BytesIO(), io.BytesIO()
        frame.to_parquet(parquet, index=False)
        bodies = {"people.csv": frame.to_csv(index=False).encode(), "people.tsv": frame.to_csv(index=False, sep="\t").encode(),
                  "people.parquet": parquet.getvalue(), "people.json": frame.to_json(orient="records").encode(),
                  "people.jsonl": frame.to_json(orient="records", lines=True).encode()}
        try:
            frame.to_excel(excel, index=False)
            bodies["people.xlsx"] = excel.getvalue()
        except ImportError:
            pass
        for name, body in bodies.items():
            run = self.service.create(self.home, name, body)
            self.assertEqual((run["rows"], run["columns"], run["status"]), (60, 5, "ready"), name)
            self.assertEqual(run["meta"]["suggested"], "left", name)
            by_name = {c["name"]: c for c in run["meta"]["columns"]}
            self.assertEqual(by_name["left"]["values"], frame["left"].value_counts().to_dict(), name)
            self.assertFalse((self.home / "fewshot" / run["run_id"] / "upload").exists())  # the raw upload is not kept
        self.assertEqual(len(self.service.runs(self.home)), len(bodies))
        for bad in (b"just one column\n1\n2\n", b"\x00\x01\x02 not a table"):
            with self.assertRaises(ValueError):
                self.service.create(self.home, "bad.csv", bad)
        self.assertEqual(len(self.service.runs(self.home)), len(bodies))  # a refused upload leaves no folder

    def test_a_table_with_every_answer_is_a_scored_test_beside_a_forest(self):
        phases = []
        run_id, run = self.run_it(churn(300), progress=lambda **kw: phases.append(kw["phase"]))
        self.assertEqual((run.status, run.kind, run.k, run.labelled_rows, run.check_rows, run.unknown_rows), ("done", "two_values", 20, 300, 280, 0))
        self.assertEqual(run.device, "fake")
        self.assertGreater(run.scores["model_roc_auc"], 0.8)  # the stand-in reads the plan, which decides most answers
        self.assertTrue({"model_pr_auc", "forest_roc_auc", "forest_pr_auc"} <= set(run.scores))
        self.assertEqual(run.columns_read, 4)
        self.assertIn("writing rows", phases)
        self.assertIn("learning", phases)
        d = self.home / "fewshot" / run_id
        lines = [json.loads(x) for x in (d / "runner" / "train.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), 20)
        self.assertNotIn("left:", json.dumps(lines))  # the column to predict is never in a row's text
        view = self.service.view(self.home, run_id)
        self.assertEqual(len(view["predictions"]), 50)
        csv = pd.read_csv(io.BytesIO(self.service.predictions_csv(self.home, run_id)))
        self.assertEqual(len(csv), 280)
        self.assertIn("P(yes): left", csv.columns)
        self.assertIn("random forest P", csv.columns)
        self.assertEqual(set(csv["kind of row"]), {"had an answer (used to score)"})

    def test_rows_without_an_answer_are_predicted(self):
        run_id, run = self.run_it(churn(300, unknown=40))
        self.assertEqual((run.labelled_rows, run.check_rows, run.unknown_rows), (260, 240, 40))
        csv = pd.read_csv(io.BytesIO(self.service.predictions_csv(self.home, run_id)))
        predicted = csv[csv["kind of row"] == "no answer (predicted)"]
        self.assertEqual(len(predicted), 40)
        self.assertEqual(sorted(predicted["row"]), list(range(261, 301)))  # the page counts rows from 1
        self.assertTrue(predicted["left"].isna().all())
        self.assertTrue(((predicted["P(yes): left"] == 0.9) == (predicted["plan"] == "pro")).all())
        shown = self.service.view(self.home, run_id)["predictions"]  # the page shows the rows that were asked about
        self.assertEqual(({r["role"] for r in shown}, len(shown)), ({"predict"}, 40))
        self.assertEqual([r["p"] for r in shown], sorted((r["p"] for r in shown), reverse=True))

    def test_a_question_about_one_value_and_a_rerun(self):
        frame = churn(200)
        run_id, run = self.run_it(frame, target="city", yes_value="Dubai")
        self.assertEqual(run.kind, "one_value")
        self.assertEqual(self.service.view(self.home, run_id)["framing"]["task"], "city is Dubai")
        again = self.service.frame_and_choose(self.home, run_id, "age", None, 10, 1)  # the same table, another question
        self.assertEqual(again["framing"]["kind"], "above_middle")
        self.assertFalse((self.home / "fewshot" / run_id / "predictions.parquet").exists())  # the old answers are gone
        with self.assertRaises(ValueError):
            self.service.frame_and_choose(self.home, run_id, "age", None, 10, 1)  # it is marked running until a job ends
        with self.assertRaises(F.FramingError):
            self.run_it(frame, target="customer_id")

    def test_a_crash_is_said_on_the_run_and_stop_kills_the_process(self):
        s = self.service
        run = s.create(self.home, "people.csv", churn(120).to_csv(index=False).encode())
        run_id = run["run_id"]
        s.frame_and_choose(self.home, run_id, "left", None, 10, 0)
        with mock.patch.object(s, "RUNNER", script(CRASH)), self.assertRaises(RuntimeError) as failed:
            s.execute(self.home, run_id, py=sys.executable)
        self.assertIn("out of memory", str(failed.exception))
        s.settle(self.home, run_id, "failed", str(failed.exception))
        got = s.view(self.home, run_id)
        self.assertEqual(got["status"], "failed")
        self.assertIn("out of memory", got["error"])
        s.settle(self.home, run_id, "stopped", "later")  # only a running run is settled
        self.assertEqual(s.view(self.home, run_id)["status"], "failed")

        s.frame_and_choose(self.home, run_id, "left", None, 10, 0)
        pid_file = self.home / "fewshot" / run_id / "runner" / "pid"

        class Stop(Exception):
            pass

        def checkpoint():
            if pid_file.exists():
                raise Stop

        started = time.monotonic()
        with mock.patch.object(s, "RUNNER", script(SLOW)), self.assertRaises(Stop):
            s.execute(self.home, run_id, checkpoint=checkpoint, py=sys.executable)
        self.assertLess(time.monotonic() - started, 30)
        self.assertFalse(alive(int(pid_file.read_text())))
        s.settle(self.home, run_id, "stopped", "Stopped by a person")
        self.assertEqual(s.view(self.home, run_id)["status"], "stopped")

    def test_dates_and_true_false_columns_do_not_break_the_forest_and_a_broken_forest_keeps_the_models_answers(self):
        s = self.service
        frame = churn(200)
        frame["joined"] = pd.date_range("2024-01-01", periods=200, freq="D")
        frame["waited"] = pd.to_timedelta(np.arange(200), unit="h")
        frame["active"] = pd.array([True, False, None, True] * 50, dtype="boolean")
        frame["visits"] = pd.array([1, None, 3, 4] * 50, dtype="Int64")
        body = io.BytesIO()
        frame.to_parquet(body, index=False)
        run_id = s.create(self.home, "people.parquet", body.getvalue())["run_id"]
        s.frame_and_choose(self.home, run_id, "left", None, 20, 0)
        with mock.patch.object(s, "RUNNER", script(FAKE)):
            run = s.execute(self.home, run_id, py=sys.executable)
        self.assertEqual(run.status, "done")
        self.assertIn("forest_roc_auc", run.scores)
        s.frame_and_choose(self.home, run_id, "left", None, 20, 0)
        with mock.patch.object(s, "RUNNER", script(FAKE)), mock.patch.object(s, "forest", side_effect=TypeError("cannot cast")):
            run = s.execute(self.home, run_id, py=sys.executable)
        self.assertEqual(run.status, "done")  # the yardstick failed; the model's answers are kept
        self.assertGreater(run.scores["model_roc_auc"], 0.8)
        self.assertNotIn("forest_roc_auc", run.scores)
        self.assertNotIn("random forest P", pd.read_csv(io.BytesIO(s.predictions_csv(self.home, run_id))).columns)

    def test_the_forest_codes_only_the_rows_it_uses(self):
        s = self.service
        frame = churn(3000)  # customer_id: 3,000 different words, one column each if the whole table were coded
        y = (frame["left"] == "yes").to_numpy().astype(int)
        seen = []
        real = s.codes
        with mock.patch.object(s, "codes", side_effect=lambda X: seen.append(X.shape) or real(X)):
            p = s.forest(frame.drop(columns=["left"]), y, list(range(20)), list(range(20, 520)), 0)
        self.assertEqual((len(p), seen), (500, [(520, 4)]))

    def test_one_model_trains_at_a_time_on_the_machine_and_waiting_can_be_stopped(self):
        import fcntl

        s = self.service
        run_id = s.create(self.home, "people.csv", churn(120).to_csv(index=False).encode())["run_id"]
        s.frame_and_choose(self.home, run_id, "left", None, 10, 0)
        phases = []

        class Stop(Exception):
            pass

        def checkpoint():
            if "waiting for another run to finish" in phases:
                raise Stop

        with s.LOCK.open("w") as held:  # another workspace's run holds the machine's turn
            fcntl.flock(held, fcntl.LOCK_EX)
            with mock.patch.object(s, "RUNNER", script(FAKE)), self.assertRaises(Stop):
                s.execute(self.home, run_id, checkpoint=checkpoint, progress=lambda **kw: phases.append(kw["phase"]), py=sys.executable)
        self.assertEqual(phases, ["waiting for another run to finish"])  # nothing was written or started while waiting
        with mock.patch.object(s, "RUNNER", script(FAKE)):
            self.assertEqual(s.execute(self.home, run_id, py=sys.executable).status, "done")  # the turn is free again

    def test_a_half_made_folder_is_not_a_run_and_the_error_line_is_the_one_that_names_it(self):
        s = self.service
        (self.home / "fewshot" / "fsabc" / "upload").mkdir(parents=True)  # an upload still being read
        self.assertEqual(s.runs(self.home), [])
        log = "Training:  50%|#####     | 5/10\nTraceback (most recent call last):\n  File x\nRuntimeError: MPS backend out of memory\nwarnings.warn(\n"
        self.assertEqual(s.reason(log), "RuntimeError: MPS backend out of memory")
        self.assertEqual(s.reason(""), "no message")

    def test_without_the_models_python_the_section_says_so(self):
        s = self.service
        with mock.patch.dict(os.environ, {"DCLAB_FEWSHOT_PYTHON": "/nowhere/python"}):
            self.assertEqual((s.python(), s.status()["available"]), (None, False))
            run = s.create(self.home, "people.csv", churn(60).to_csv(index=False).encode())  # the preview needs no model
            s.frame_and_choose(self.home, run["run_id"], "left", None, 10, 0)
            with self.assertRaises(s.NotAvailable):
                s.execute(self.home, run["run_id"])
        with mock.patch.dict(os.environ, {"DCLAB_FEWSHOT_PYTHON": sys.executable, "DCLAB_FEWSHOT_MODEL": "someone/a-model"}):
            self.assertEqual((s.status()["available"], s.status()["model"]), (True, "someone/a-model"))
        for bad in ("../x", "", "fs0000000000"):
            with self.assertRaises(KeyError):
                s.view(self.home, bad)


@unittest.skipIf(MISSING, MISSING)
class RoutesTest(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi.testclient import TestClient

            from dclab_rnd.agentic.server import create_app
        except ImportError as error:
            self.skipTest(f"Studio dependencies not installed: {error}")
        from dclab_rnd.fewshot import service

        self.service, self.home = service, Path(tempfile.mkdtemp())
        env = mock.patch.dict(os.environ, {"DCLAB_FEWSHOT_PYTHON": sys.executable})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(create_app(self.home))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.s = self.client.app.state.services
        self.h = {"X-DCLab-Token": self.client.get("/api/config").json()["csrf"]}

    def upload(self, frame, name="people.csv"):
        r = self.client.put("/api/fewshot/runs", params={"filename": name}, content=frame.to_csv(index=False).encode(), headers=self.h)
        self.assertEqual(r.status_code, 200, r.text[:300])
        return r.json()

    def wait(self, run_id, seconds=30.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            run = self.client.get(f"/api/fewshot/runs/{run_id}").json()
            if run["status"] != "running":
                return run
            time.sleep(0.1)
        raise AssertionError("the run did not end")

    def test_upload_start_result_download_delete(self):
        self.assertTrue(self.client.get("/api/fewshot/status").json()["available"])
        run = self.upload(churn(300, unknown=30))
        run_id = run["run_id"]
        self.assertEqual((run["rows"], run["meta"]["suggested"]), (300, "left"))
        rows = [r for r in self.s.audit.query(50, 0)[1] if r.get("move") == "fewshot_upload"]
        self.assertEqual(len(rows), 1)
        self.assertIn("people.csv", json.dumps(rows, default=str))
        self.assertNotIn("Tehran", json.dumps(rows, default=str))  # the audit row names the file, never a cell
        r = self.client.post(f"/api/fewshot/runs/{run_id}/start", json={"target": "city", "k": 20}, headers=self.h)
        self.assertEqual(r.status_code, 422)
        self.assertEqual(set(r.json()["detail"]["options"]), {"Tehran", "Dubai", "Shiraz", "Doha"})  # values to pick from
        self.assertEqual(self.client.post(f"/api/fewshot/runs/{run_id}/start", json={"target": "left", "k": 7}, headers=self.h).status_code, 422)
        self.assertEqual(self.client.post(f"/api/fewshot/runs/{run_id}/start", json={"target": "nope", "k": 10}, headers=self.h).status_code, 422)
        self.assertEqual(self.client.get(f"/api/fewshot/runs/{run_id}/predictions.csv").status_code, 404)
        with mock.patch.object(self.service, "RUNNER", script(FAKE)):
            r = self.client.post(f"/api/fewshot/runs/{run_id}/start", json={"target": "left", "k": 20}, headers=self.h)
            self.assertEqual(r.status_code, 200, r.text[:300])
            self.assertEqual(r.json()["chosen"], {"framing": r.json()["framing"], "fit": 20, "check": 250, "unknown": 30})
            job_id = r.json()["job"]
            done = self.wait(run_id)
        self.assertEqual((done["status"], done["unknown_rows"], done["device"]), ("done", 30, "fake"), done.get("error"))
        self.assertGreater(done["scores"]["model_roc_auc"], 0.8)
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").json()["status"], "done")
        csv = self.client.get(f"/api/fewshot/runs/{run_id}/predictions.csv")
        self.assertEqual(csv.status_code, 200)
        self.assertEqual(len(pd.read_csv(io.BytesIO(csv.content))), 280)
        self.assertEqual([r["run_id"] for r in self.client.get("/api/fewshot/runs").json()], [run_id])
        self.assertEqual(self.client.delete(f"/api/fewshot/runs/{run_id}", headers=self.h).status_code, 200)
        self.assertEqual(self.client.get(f"/api/fewshot/runs/{run_id}").status_code, 404)
        self.assertFalse((self.home / "fewshot" / run_id).exists())
        gone = [r for r in self.s.audit.query(50, 0)[1] if r.get("move") == "delete_fewshot_run"]
        self.assertEqual(len(gone), 1)  # the deletion leaves its tombstone in the audit
        self.assertIn(run_id, json.dumps(gone, default=str))

    def test_one_run_at_a_time_stop_and_a_crash(self):
        a, b = self.upload(churn(120))["run_id"], self.upload(churn(120, seed=1))["run_id"]
        with mock.patch.object(self.service, "RUNNER", script(SLOW)):
            r = self.client.post(f"/api/fewshot/runs/{a}/start", json={"target": "left", "k": 10}, headers=self.h)
            self.assertEqual(r.status_code, 200, r.text[:300])
            job_id = r.json()["job"]
            second = self.client.post(f"/api/fewshot/runs/{b}/start", json={"target": "left", "k": 10}, headers=self.h)
            self.assertEqual(second.status_code, 409)  # the GPU trains one model at a time
            self.assertEqual(self.client.get(f"/api/fewshot/runs/{b}").json()["status"], "ready")
            self.assertEqual(self.client.delete(f"/api/fewshot/runs/{a}", headers=self.h).status_code, 409)
            pid_file = self.home / "fewshot" / a / "runner" / "pid"
            deadline = time.monotonic() + 20
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            pid = int(pid_file.read_text())
            self.assertEqual(self.client.post(f"/api/jobs/{job_id}/stop", headers=self.h).status_code, 200)
            stopped = self.wait(a)
        self.assertEqual(stopped["status"], "stopped")
        deadline = time.monotonic() + 5
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if alive(pid):  # never leave the stand-in behind
            os.kill(pid, signal.SIGKILL)
            self.fail("Stop left the model's process running")
        with mock.patch.object(self.service, "RUNNER", script(CRASH)):
            r = self.client.post(f"/api/fewshot/runs/{b}/start", json={"target": "left", "k": 10}, headers=self.h)
            self.assertEqual(r.status_code, 200, r.text[:300])
            failed = self.wait(b)
        self.assertEqual(failed["status"], "failed")
        self.assertIn("out of memory", failed["error"])

    def test_a_start_the_queue_refuses_never_leaves_the_run_running_and_retry_is_followed(self):
        run_id = self.upload(churn(120))["run_id"]
        start = lambda: self.client.post(f"/api/fewshot/runs/{run_id}/start", json={"target": "left", "k": 10}, headers=self.h)  # noqa: E731
        with mock.patch.object(self.s.job_store, "enqueue", side_effect=OSError("disk full")):
            self.assertEqual(start().status_code, 500)
        got = self.client.get(f"/api/fewshot/runs/{run_id}").json()
        self.assertEqual((got["status"], got["job"]), ("failed", None))
        # a run left "running" with no job behind it (a server that died between the two writes) is settled, not locked
        d = self.service.folder(self.home, run_id)
        self.service._save(d, status="running", error=None)
        with mock.patch.object(self.service, "RUNNER", script(CRASH)):
            r = start()
            self.assertEqual(r.status_code, 200, r.text[:300])
            job_id = r.json()["job"]
            self.assertEqual(self.wait(run_id)["status"], "failed")
        deadline = time.monotonic() + 10
        while self.client.get(f"/api/jobs/{job_id}").json()["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.05)
        with mock.patch.object(self.service, "RUNNER", script(SLOW)):  # Retry on the Compute page: the run reads "running" again
            self.assertEqual(self.client.post(f"/api/jobs/{job_id}/retry", headers=self.h).status_code, 200)
            self.assertEqual(self.client.get(f"/api/fewshot/runs/{run_id}").json()["status"], "running")
            self.assertEqual(self.client.delete(f"/api/fewshot/runs/{run_id}", headers=self.h).status_code, 409)
            pid_file = self.home / "fewshot" / run_id / "runner" / "pid"
            deadline = time.monotonic() + 20
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(self.client.post(f"/api/jobs/{job_id}/stop", headers=self.h).status_code, 200)
            self.assertEqual(self.wait(run_id)["status"], "stopped")
        self.service._save(d, status="running", error=None)
        self.assertEqual(self.client.delete(f"/api/fewshot/runs/{run_id}", headers=self.h).status_code, 200)  # no job: settled, then deleted

    def test_no_python_is_503_and_bad_uploads_are_refused(self):
        with mock.patch.dict(os.environ, {"DCLAB_FEWSHOT_PYTHON": "/nowhere/python"}):
            status = self.client.get("/api/fewshot/status").json()
            self.assertEqual((status["available"], "DCLAB_FEWSHOT_PYTHON" in status["why"]), (False, True))
            run_id = self.upload(churn(60))["run_id"]  # looking at a table needs no model
            r = self.client.post(f"/api/fewshot/runs/{run_id}/start", json={"target": "left", "k": 10}, headers=self.h)
            self.assertEqual(r.status_code, 503)
        self.assertEqual(self.client.put("/api/fewshot/runs", params={"filename": "a.csv"}, content=b"", headers=self.h).status_code, 422)
        self.assertEqual(self.client.put("/api/fewshot/runs", params={"filename": "a.csv"}, content=b"one\n1\n", headers=self.h).status_code, 422)
        self.assertEqual(self.client.post("/api/fewshot/runs/fsnone/start", json={"target": "left", "k": 10}, headers=self.h).status_code, 404)
        self.assertEqual(self.client.get("/api/fewshot/runs/..%2Fx").status_code, 404)


if __name__ == "__main__":
    unittest.main()
