"""Stage 2b's context cards (research/table-text-classifier/experiments/stage2/cards.py): the gateway's ``table_card``
purpose keeps the whole exchange and the model's thinking (CLAUDE.md rule 8), the code checks refuse a card that predicts
or misses a column, and the renderer turns one row into each arm's text the same way every time."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/table-text-classifier/experiments/stage2"))

import cards as C  # noqa: E402
from dclab_rnd import prompts  # noqa: E402
from dclab_rnd.models import gateway as gw  # noqa: E402
from dclab_rnd.models import settings  # noqa: E402

X = pd.DataFrame({"Term": [84, 120, 60, 240], "Bank state": ["CA", "NY", "CA", "TX"], "V7": [0.1, 0.4, 0.2, 0.9]})
FACTS = C.facts("kaggle/x/sba-loans", {"name": "SBA loans", "source": "kaggle", "description": "U.S. small-business loans."},
                "MIS Status", ["CHGOFF", "P I F"], X)
GOOD = {"question": "Will this small-business loan default?", "row": "one small-business loan",
        "labels": {"CHGOFF": "the loan defaulted", "P I F": "the loan was repaid"},
        "fields": {"Term": {"meaning": "loan term", "unit": "months"}, "Bank state": {"meaning": "state of the lending bank", "unit": ""}},
        "unknown": ["V7"], "sure": "high"}


class Transport:
    thinking = None

    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, messages, tools=None, max_tokens=None, **options):
        return {"content": self.replies.pop(0), "tool_calls": [], "usage": {"input_tokens": 10, "output_tokens": 5},
                "thinking": [{"text": "Term is in months for SBA loans; V7 is coded."}]}


def bound(home, replies):
    g = gw.Gateway()
    t = Transport(replies)
    g.transport = lambda tier, p: t
    b = gw.Bound(g, C.PURPOSE, settings.purpose(C.PURPOSE), {"name": "standard", "model": "qwen4:35b-a3b-nvfp4"}, None, "table-cards:test")
    return b


class CardsTest(unittest.TestCase):
    def test_facts_show_columns_never_a_label_per_row(self):
        self.assertEqual([c["name"] for c in FACTS["columns"]], ["Term", "Bank state", "V7"])
        self.assertEqual(FACTS["columns"][0]["range"], ["60", "102", "240"])
        self.assertEqual(FACTS["columns"][1]["values"][0], "CA")
        shown = json.loads(C.user_message(FACTS))
        self.assertNotIn("sha256", shown)
        self.assertNotIn("MIS Status", [c["name"] for c in shown["columns"]])   # the outcome is a name and its words only

    def test_the_checks(self):
        self.assertEqual(C.check(GOOD, FACTS), [])
        bad = {**GOOD, "fields": {**GOOD["fields"], "Term": {"meaning": "longer terms are more likely to default", "unit": "months"}}}
        self.assertTrue(any("predicts" in i for i in C.check(bad, FACTS)))
        self.assertTrue(any("neither" in i for i in C.check({**GOOD, "unknown": []}, FACTS)))
        self.assertTrue(any("exactly" in i for i in C.check({**GOOD, "labels": {"CHGOFF": "defaulted"}}, FACTS)))
        same = {**GOOD, "labels": {"CHGOFF": "x", "P I F": "X"}}
        self.assertTrue(any("own meaning" in i for i in C.check(same, FACTS)))
        self.assertTrue(any("not columns" in i for i in C.check({**GOOD, "unknown": ["V7", "ghost"]}, FACTS)))
        self.assertEqual(C.check(None, FACTS), ["the answer is not one JSON object"])
        plain = C.parse(json.dumps({**GOOD, "fields": {"Term": "loan term", "Bank state": {"meaning": "bank's state", "unit": ""}}}))
        self.assertEqual(plain["fields"]["Term"], {"meaning": "loan term", "unit": ""})
        self.assertEqual(C.check(plain, FACTS), [])

    def test_the_renderer_is_fixed_and_one_to_one(self):
        to_text = lambda row, bands: "; ".join(f"{k}: {v}" for k, v in row.items())  # noqa: E731
        row = X.iloc[0]
        x0 = C.render(row, {}, "X0", "MIS Status", FACTS["label_words"], None, to_text)
        self.assertEqual(x0, ("c1: 84; c2: CA; c3: 0.1", "outcome", {"CHGOFF": "A", "P I F": "B"}))
        x1 = C.render(row, {}, "X1", "MIS Status", FACTS["label_words"], None, to_text)
        self.assertEqual(x1[0], "Term: 84; Bank state: CA; V7: 0.1")
        x2 = C.render(row, {}, "X2", "MIS Status", FACTS["label_words"], GOOD, to_text)
        self.assertEqual(x2[0], "one small-business loan. loan term (months): 84; state of the lending bank: CA; V7: 0.1")
        self.assertEqual(x2[1:], ("Will this small-business loan default?", {"CHGOFF": "the loan defaulted", "P I F": "the loan was repaid"}))
        self.assertEqual(x2, C.render(row, {}, "X2", "MIS Status", FACTS["label_words"], GOOD, to_text))
        with self.assertRaises(ValueError):
            C.render(row, {}, "X2", "MIS Status", FACTS["label_words"], None, to_text)

    def test_a_refused_card_is_asked_once_more_and_every_exchange_keeps_its_thinking(self):
        home = Path(tempfile.mkdtemp())
        bad = json.dumps({**GOOD, "unknown": []})
        b = bound(home, [bad, "```json\n" + json.dumps(GOOD) + "\n```"])
        with mock.patch.object(gw, "_exchange_home", lambda gateway, live=False: home), \
                mock.patch.dict(os.environ, {"DCLAB_LOG_PROMPTS": "1"}):
            res = C.draft_one(b, prompts.text(C.PURPOSE), FACTS)
        self.assertTrue(res["ok"])
        self.assertEqual([len(t["issues"]) > 0 for t in res["tries"]], [True, False])
        self.assertTrue(all(t["thought"] for t in res["tries"]))
        lines = [json.loads(x) for f in (home / "model_exchanges").rglob("*.jsonl") for x in f.read_text().splitlines()]
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertEqual(line["purpose"], "table_card")
            self.assertTrue(line["whole"])                                  # public tables: no cell of a person's data
            self.assertEqual(line["thinking"][0]["text"], "Term is in months for SBA loans; V7 is coded.")
        self.assertIn("refused by the checks", lines[1]["messages"][-1]["content"])

    def test_the_purpose_is_a_model_use_that_thinks(self):
        from dclab_rnd.agents import harness
        self.assertIn(C.PURPOSE, harness.MODEL_USES)
        self.assertEqual(settings.purpose(C.PURPOSE).cell_values, 0)
        with mock.patch.dict(os.environ, {"DCLAB_THINKING": ""}):
            self.assertEqual(settings.thinking_for(C.PURPOSE), "adaptive")


if __name__ == "__main__":
    unittest.main()
