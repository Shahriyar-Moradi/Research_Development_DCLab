"""Option scoring (2026-12-02): a decision as a probability over its options, calibrated on dev rows only."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from dclab_rnd.training import option_scoring as OS


def write_rows(path: Path, rows: list[tuple[str, list[str], str]]) -> None:
    with path.open("w") as fh:
        for i, (point, options, gold) in enumerate(rows):
            user = {"options": options, "point": point, "question": "?", "state": {"column": f"c{i}"}}
            fh.write(json.dumps({"messages": [{"role": "system", "content": "sys"},
                                              {"role": "user", "content": json.dumps(user)},
                                              {"role": "assistant", "content": json.dumps({"answer": gold})}]}) + "\n")


def scorer_from(table: dict[str, dict[str, float]]):
    def score(messages, options):
        col = json.loads(messages[1]["content"])["state"]["column"]
        return [table[col][o] for o in options]
    return score


class OptionScoringTests(unittest.TestCase):
    def test_the_answer_is_scored_exactly_as_training_writes_it(self):
        self.assertEqual(OS.answer_text("no"), '{"answer": "no"}')

    def test_rows_are_capped_per_point_with_a_seed_and_a_gold_outside_the_options_is_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "valid.jsonl"
            write_rows(p, [("a", ["yes", "no"], "yes")] * 50 + [("b", ["x", "y"], "y")] * 5 + [("b", ["x", "y"], "z")])
            rows = OS.load_rows(p, per_point=10, seed=0)
            self.assertEqual(sum(r["point"] == "a" for r in rows), 10)
            self.assertEqual(sum(r["point"] == "b" for r in rows), 5)
            self.assertEqual(rows, OS.load_rows(p, per_point=10, seed=0))
            self.assertEqual(rows[0]["messages"][-1]["role"], "user", "the answer is never shown to the scorer")

    def test_probabilities_follow_the_scores_and_sum_to_one(self):
        p = OS.softmax([math.log(0.7), math.log(0.2), math.log(0.1)])
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertAlmostEqual(float(p[0]), 0.7, places=6)

    def test_an_overconfident_model_gets_a_temperature_above_one_and_a_lower_ece(self):
        # Always 99 % sure, right only 70 % of the time: calibration must soften it.
        rows = []
        for i in range(400):
            gold = "yes" if i % 10 < 7 else "no"
            rows.append({"key": f"{i * 7919:016x}", "point": "a", "options": ["yes", "no"], "gold": gold,
                         "logprobs": [math.log(0.99), math.log(0.01)]})
        cal, temps = OS.cross_fit(rows)
        self.assertGreater(temps["all"], 1.0)
        doc = OS.summary(cal, temps)
        self.assertLess(doc["all"]["calibrated"]["ece"], doc["all"]["raw"]["ece"])
        self.assertEqual(doc["all"]["calibrated"]["accuracy"], 0.7)

    def test_a_row_is_calibrated_with_the_other_halfs_temperature(self):
        rows = [{"key": f"{i:016x}", "point": "a", "options": ["yes", "no"], "gold": "yes",
                 "logprobs": [math.log(0.6), math.log(0.4)] if i % 2 else [math.log(0.99), math.log(0.01)]} for i in range(40)]
        cal, temps = OS.cross_fit(rows)
        for r in cal:
            expected = OS.softmax(r["logprobs"], temps[f"half_{OS.half(r)}"]).tolist()
            self.assertEqual(r["p_cal"], expected)

    def test_the_abstain_curve_answers_fewer_rows_at_a_higher_threshold(self):
        rows = [{"key": f"{i:016x}", "point": "a", "options": ["yes", "no"], "gold": "yes",
                 "logprobs": [math.log(c), math.log(1 - c)]} for i, c in enumerate([0.55, 0.65, 0.75, 0.85, 0.97] * 10)]
        cal, temps = OS.cross_fit(rows)
        curve = OS.summary(cal, temps)["all"]["raw"]["abstain_curve"]
        answered = [c["answered"] for c in curve]
        self.assertEqual(answered, sorted(answered, reverse=True))
        self.assertEqual(curve[0]["answered"], 1.0)

    def test_a_scorer_that_gives_too_few_or_infinite_scores_is_refused(self):
        row = {"key": "0" * 16, "point": "a", "options": ["yes", "no"], "gold": "yes", "messages": []}
        with self.assertRaises(ValueError):
            OS.score_rows([row], lambda m, o: [0.0])
        with self.assertRaises(ValueError):
            OS.score_rows([row], lambda m, o: [0.0, float("-inf")])

    def test_the_whole_path_writes_every_rows_scores_and_a_summary(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "valid.jsonl"
            write_rows(p, [("a", ["yes", "no"], "yes"), ("a", ["yes", "no"], "no"), ("b", ["x", "y", "z"], "z")])
            table = {"c0": {"yes": -0.1, "no": -2.5}, "c1": {"yes": -0.3, "no": -1.4}, "c2": {"x": -3.0, "y": -2.0, "z": -0.2}}
            scored = OS.score_rows(OS.load_rows(p), scorer_from(table))
            cal, temps = OS.cross_fit(scored)
            doc = OS.summary(cal, temps)
            paths = OS.write(Path(d) / "out", cal, doc)
            lines = paths[0].read_text().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(set(json.loads(lines[0])), {"key", "point", "options", "gold", "logprobs", "p_raw", "p_cal"})
            self.assertNotIn("messages", lines[0], "the prompt is not copied: the dev file holds it, the key finds it")
            self.assertEqual(doc["points"]["b"]["raw"]["accuracy"], 1.0)
            self.assertAlmostEqual(doc["all"]["raw"]["accuracy"], 2 / 3, places=3)

    def test_the_command_refuses_a_sealed_file_and_needs_one_model(self):
        from dclab_rnd.training.__main__ import main

        with self.assertRaises(SystemExit):
            main(["score-options"])
        with self.assertRaises(SystemExit):
            main(["score-options", "--base", "x", "--data", "/tmp/decisions_sealed/valid.jsonl"])


class TryDecisionTests(unittest.TestCase):
    def test_a_column_name_gives_its_tokens(self):
        from dclab_rnd.training.try_decision import name_tokens
        self.assertEqual(name_tokens("customerID"), ["customer", "id"])
        self.assertEqual(name_tokens("Customer-Id_2"), ["customer", "id", "2"])

    def test_an_edit_changes_the_facts_and_never_the_original(self):
        from dclab_rnd.training.try_decision import apply_edits
        user = {"point": "p", "options": ["yes", "no"], "state": {"column": "a", "name_tokens": ["a"], "nulls": "none"}}
        out = apply_edits(user, ["column=order_total", "nulls=some", "rows=3"])
        self.assertEqual(out["state"], {"column": "order_total", "name_tokens": ["order", "total"], "nulls": "some", "rows": 3})
        self.assertEqual(user["state"]["column"], "a")
        with self.assertRaises(ValueError):
            apply_edits(user, ["nonsense"])

    def test_a_session_shows_the_probabilities_marks_right_and_keeps_every_question(self):
        from dclab_rnd.training import try_decision as TD
        with tempfile.TemporaryDirectory() as d:
            dev = Path(d) / "valid.jsonl"
            write_rows(dev, [("column.is_identifier", ["yes", "no"], "yes")] * 3)
            said: list[str] = []
            typed = iter(["1", "column=amount", "b", "q"])
            scorer = lambda m, o: [-0.1, -2.5] if "c" in json.loads(m[1]["content"])["state"]["column"] else [-3.0, -0.1]
            log = Path(d) / "run" / "try_sessions" / "s.jsonl"
            asked = TD.session(scorer, dev, log, 1.0, read=lambda _: next(typed), say=said.append)
            self.assertEqual(asked, 2)
            text = "\n".join(said)
            self.assertIn("Right.", text)
            self.assertIn("no right answer is known", text)
            kept = [json.loads(l) for l in log.read_text().splitlines()]
            self.assertEqual([k["pick"] for k in kept], ["yes", "no"])
            self.assertEqual(kept[1]["user"]["state"]["column"], "amount")
            self.assertIsNone(kept[1]["gold"])

    def test_the_run_temperature_is_read_from_its_latest_scoring(self):
        from dclab_rnd.training.try_decision import temperature_of
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            self.assertEqual(temperature_of(run), 1.0)
            for stamp, t in (("20261202-1", 1.5), ("20261202-2", 2.5)):
                (run / "option_scoring" / stamp).mkdir(parents=True)
                (run / "option_scoring" / stamp / "SUMMARY.json").write_text(json.dumps({"temperatures": {"all": t}}))
            self.assertEqual(temperature_of(run), 2.5)


if __name__ == "__main__":
    unittest.main()
