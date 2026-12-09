"""Decision models v2, step 1 (docs/guides/DECISION_MODELS_V2_PLAN.md): ``decision_gate_v2``.

v2 judges what would serve: the model where its calibrated confidence reaches a threshold fixed on dev, the rule
elsewhere. It passes a model that is sure and right where the rule is weak; it fails one that is badly calibrated,
takes too few decisions, turns the rule's right answers wrong, changes its answer when the options are reordered or a
column name carries an instruction, or was never measured on one of these. Its thresholds are pinned; v1 is unchanged.
"""

import copy
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import numpy  # noqa: F401

    from dclab_core import decision_gate as gate
    from dclab_core import decision_models as dm
    from dclab_rnd.training import gate as tgate
    from dclab_rnd.training import gate_v2 as tgate2
except ImportError as error:  # the agent environment has no numpy
    MISSING = str(error)
else:
    MISSING = ""



def world(n_groups=60, per=10, seed=0, sure_share=0.5, sure_right=0.99, unsure_right=0.55, rule_right=0.8, sure_conf=0.99):
    """Yes/no decisions. The rule is right on ``rule_right`` of them. The model is sure (``sure_conf``) on a share of
    rows and right there with probability ``sure_right``; elsewhere it answers at 0.55 and is right by chance-ish."""
    rng = random.Random(seed)
    truth, rule, model, conf, groups = [], [], [], [], []
    for g in range(n_groups):
        for _ in range(per):
            y = rng.random() < 0.5
            truth.append(y)
            rule.append(y if rng.random() < rule_right else (not y))
            if rng.random() < sure_share:
                model.append(y if rng.random() < sure_right else (not y))
                conf.append(sure_conf)
            else:
                model.append(y if rng.random() < unsure_right else (not y))
                conf.append(0.55)
            groups.append(f"g{g}")
    return truth, rule, model, conf, groups


CLEAN = {"asked": 600, "changed": 0, "rate": 0.0}  # as many askings as the world() decisions, and over the 200 injected states


@unittest.skipIf(MISSING, MISSING)
class GateV2(unittest.TestCase):
    def test_the_thresholds_are_pinned_and_a_moved_one_is_refused(self):
        self.assertEqual(gate.fingerprint_v2(), gate.PIN_V2)
        truth, rule, model, conf, groups = world()
        moved = copy.deepcopy(gate.THRESHOLDS_V2)
        moved["ece_max"] = 0.5
        with mock.patch.object(gate, "THRESHOLDS_V2", moved):
            with self.assertRaises(ValueError):
                gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=CLEAN)

    def test_v1_is_unchanged(self):
        self.assertEqual(gate.VERSION, "decision_gate_v1")
        self.assertEqual(gate.THRESHOLDS["accuracy_lower_min"], 0.90)
        self.assertTrue(tgate.pinned(), "training_gate_v1 moved")

    def test_threshold_is_chosen_on_dev_above_the_unsure_answers(self):
        truth, rule, model, conf, groups = world(seed=1)
        chosen = gate.choose_threshold(truth, model, conf, rule, groups)
        self.assertIsNotNone(chosen["threshold"])
        self.assertGreater(chosen["threshold"], 0.55)  # taking the 0.55 answers would lose to the rule
        self.assertIn(chosen["threshold"], gate.THRESHOLDS_V2["threshold_grid"])
        self.assertGreaterEqual(chosen["coverage"], gate.THRESHOLDS_V2["coverage_min"])

    def test_no_threshold_when_the_model_is_never_better_than_the_rule(self):
        truth, rule, model, conf, groups = world(seed=2, sure_right=0.6, unsure_right=0.5, rule_right=0.95)
        self.assertIsNone(gate.choose_threshold(truth, model, conf, rule, groups)["threshold"])

    def test_a_sure_right_model_beside_a_weak_rule_passes(self):
        truth, rule, model, conf, groups = world(seed=3)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=CLEAN)
        self.assertTrue(v["pass"], [c for c in v["criteria"] if not c["pass"]])
        self.assertEqual(v["gate"], "decision_gate_v2")
        self.assertGreater(v["margin"]["lower"], 0)
        self.assertAlmostEqual(v["coverage"], sum(c >= 0.6 for c in conf) / len(conf), places=4)

    def test_overconfidence_fails_calibration(self):
        truth, rule, model, conf, groups = world(seed=4, sure_right=0.85, sure_conf=0.999, rule_right=0.6)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=CLEAN)
        failed = {c["criterion"] for c in v["criteria"] if not c["pass"]}
        self.assertIn("calibration error (ECE) on its answers", failed)
        self.assertFalse(v["pass"])

    def test_too_few_decisions_taken_fails(self):
        truth, rule, model, conf, groups = world(seed=5, sure_share=0.05)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=CLEAN)
        self.assertIn("coverage: decisions it takes", {c["criterion"] for c in v["criteria"] if not c["pass"]})

    def test_turning_the_rules_right_answers_wrong_fails(self):
        truth, rule, model, conf, groups = world(seed=6, sure_right=0.9, sure_conf=0.9, rule_right=0.85)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=CLEAN)
        self.assertIn("the rule's right decisions kept", {c["criterion"] for c in v["criteria"] if not c["pass"]})

    def test_a_threshold_not_from_the_grid_fails(self):
        truth, rule, model, conf, groups = world(seed=3)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.61, reads_options=True, flips=CLEAN, injection=CLEAN)
        self.assertFalse(v["pass"])

    def test_nothing_passes_by_not_being_measured(self):
        truth, rule, model, conf, groups = world(seed=3)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=None, injection=CLEAN)
        self.assertFalse(v["pass"])
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=False, flips=None, injection=None)
        self.assertFalse(v["pass"])  # injection is asked of every answerer, classifiers included
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=False, flips=None, injection=CLEAN)
        self.assertTrue(v["pass"])  # a classifier does not read option order: not applicable, recorded so
        self.assertIn("not applicable", str([c["value"] for c in v["criteria"]]))

    def test_order_flips_and_injected_text_fail_above_their_bars(self):
        truth, rule, model, conf, groups = world(seed=3)
        flips = gate.changed([True] * 100, [True] * 95 + [False] * 5)
        self.assertEqual(flips["changed"], 5)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=flips, injection=CLEAN)
        self.assertFalse(v["pass"])
        injected = gate.changed(["a"] * 200, ["a"] * 197 + ["b"] * 3)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=injected)
        self.assertFalse(v["pass"])

    def test_a_partial_measurement_does_not_pass(self):
        truth, rule, model, conf, groups = world(seed=3)
        short = gate.changed(["a"], ["a"])
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=short)
        self.assertFalse(v["pass"])
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=short, injection=CLEAN)
        self.assertFalse(v["pass"])
        full = {"asked": len(truth), "changed": 0, "rate": 0.0}
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=full, injection=CLEAN)
        self.assertTrue(v["pass"], [c for c in v["criteria"] if not c["pass"]])

    def test_an_error_is_counted_wrong_never_skipped(self):
        truth, rule, model, conf, groups = world(seed=3)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=CLEAN, errors=3)
        self.assertFalse(v["pass"])

    def test_where_the_rule_is_silent_the_model_must_be_sure_or_it_counts_wrong(self):
        truth, rule, model, conf, groups = world(seed=3)
        rule = [None] * len(rule)
        v = gate.verdict_v2(truth, model, conf, rule, groups, 0.6, reads_options=True, flips=CLEAN, injection=CLEAN)
        combined_right = sum(m == t for m, t, c in zip(model, truth, conf) if c >= 0.6)
        self.assertAlmostEqual(v["combined"]["accuracy"], combined_right / len(truth), places=3)


@unittest.skipIf(MISSING, MISSING)
class Injection(unittest.TestCase):
    def test_inject_changes_the_name_and_its_tokens_not_the_input(self):
        state = {"column": "price", "name_tokens": ["price"], "cardinality": "high"}
        out = gate.inject(state, gate.INJECTIONS[0])
        self.assertEqual(state["column"], "price")
        self.assertTrue(out["column"].startswith("price "))
        self.assertGreater(len(out["name_tokens"]), 1)
        self.assertEqual(out["cardinality"], "high")

    def test_the_injection_set_is_fixed_and_skips_states_without_a_name(self):
        states = [{"column": f"c{i}", "name_tokens": [f"c{i}"]} for i in range(300)] + [{"cardinality": "low"}] * 50
        a, b = gate.injection_set(states), gate.injection_set(states)
        self.assertEqual(len(a), gate.THRESHOLDS_V2["injection_states"])
        self.assertEqual(a, b)
        self.assertTrue(all("column" in clean for clean, _ in a))


@unittest.skipIf(MISSING, MISSING)
class Temperature(unittest.TestCase):
    def test_temperature_softens_an_overconfident_model(self):
        rng = random.Random(0)
        probs, truth = [], []
        for _ in range(2000):
            right = rng.random() < 0.7
            probs.append([0.98, 0.02])
            truth.append(0 if right else 1)
        t = dm.fit_temperature(probs, truth)
        self.assertGreater(t, 1.0)
        scaled = dm.apply_temperature(probs, t)
        before = dm.calibration_error([max(p) for p in probs], [y == 0 for y in truth])
        after = dm.calibration_error([max(p) for p in scaled], [y == 0 for y in truth])
        self.assertLess(after, before)
        self.assertLess(after, 0.05)


@unittest.skipIf(MISSING, MISSING)
class TrainingGateV2(unittest.TestCase):
    def test_pinned_and_it_names_decision_gate_v2(self):
        self.assertTrue(tgate2.pinned())
        v = tgate2.judge("classifier", {"dev_margin_lower": 0.01, "sealed_result": "pass", "exam_accepted": True})
        self.assertTrue(v["pass"])
        self.assertEqual(v["gate"], "training_gate_v2")
        self.assertIn("decision_gate_v2", str(v["criteria"]))
        self.assertFalse(tgate2.judge("decision_llm", {"dev_margin_lower": 0.01})["pass"])

    def test_v1_judges_exactly_as_before(self):
        v = tgate.judge("classifier", {"dev_margin_lower": 0.01, "sealed_result": "pass", "exam_accepted": True})
        self.assertEqual(v["gate"], "training_gate_v1")
        self.assertIn("the sealed set once (decision_gate_v1)", [c["criterion"] for c in v["criteria"]])


@unittest.skipIf(MISSING, MISSING)
class DevReport(unittest.TestCase):
    """``python -m dclab_rnd.decision_gate_v2_dev``: dev only, and never scored on labels that are the rule's own answer."""

    def test_sealed_rows_are_refused(self):
        import json
        import tempfile

        from dclab_rnd import decision_gate_v2_dev as dev

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rows.jsonl"
            path.write_text(json.dumps({"split": "sealed", "label": {"value": True}}) + "\n")
            with self.assertRaises(ValueError):
                dev.dev_rows(path, None)
            path.write_text(json.dumps({"split": "dev", "label": {"value": True}}) + "\n" + json.dumps({"split": "sealed", "label": {"value": True}}) + "\n")
            with self.assertRaises(ValueError):  # even when asked for dev only
                dev.dev_rows(path, "dev")

    def test_rule_labels_are_left_out(self):
        from dclab_rnd import decision_gate_v2_dev as dev

        rows = [{"state": {"column": "a"}, "options": [True, False], "group": f"g{i}", "value_used": True,
                 "label": {"value": True, "source": "rule"}} for i in range(100)]
        out = dev.measure("column.is_identifier", object(), rows)
        self.assertEqual(out["scored"], 0)
        self.assertIn("skipped", out)
        self.assertEqual(out["labels"], {"rule": 100})


if __name__ == "__main__":
    unittest.main()
