"""Tests for dclab_core.intelligence contracts and validation rules (Home intelligence task T3)."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_core import intelligence as I  # noqa: E402
from dclab_core.contracts import CONTRACTS  # noqa: E402

NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")


def _fake_unsaid(text: str, sources: list[str]) -> list[str]:
    source_nums: set[str] = set()
    for src in sources:
        source_nums.update(NUM_RE.findall(str(src)))
    return [n for n in NUM_RE.findall(str(text)) if n not in source_nums]


class IntelligenceContractsTests(unittest.TestCase):
    def setUp(self):
        self.evidence = [
            I.Evidence(id="E1", name="revenue_chain", text="Revenue changed -19.0% (from 1000 to 810). Average order value changed -20.0%."),
            I.Evidence(id="E2", name="coverage", text="Window B had 0 empty days."),
        ]

    def test_a_fact_with_evidence_and_matching_numbers_is_kept(self):
        raw = [{"type": "fact", "text": "Revenue fell -19.0% while average order value fell -20.0%.", "evidence": ["E1"]}]
        kept, dropped = I.validate(raw, self.evidence, said=[], unsaid=_fake_unsaid)
        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].type, "fact")
        self.assertFalse(kept[0].downgraded)
        self.assertEqual(kept[0].evidence, ["E1"])

    def test_a_fact_without_evidence_becomes_a_hypothesis(self):
        raw = [{"type": "fact", "text": "Competitors lowered their prices.", "evidence": []}]
        kept, dropped = I.validate(raw, self.evidence, said=[], unsaid=_fake_unsaid)
        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].type, "hypothesis")
        self.assertTrue(kept[0].downgraded)

    def test_a_finding_with_a_number_no_evidence_holds_is_dropped(self):
        raw = [{"type": "fact", "text": "Revenue fell 42.5% this quarter.", "evidence": ["E1"]}]
        kept, dropped = I.validate(raw, self.evidence, said=[], unsaid=_fake_unsaid)
        self.assertEqual(kept, [])
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["reason"], "number_not_in_evidence")
        self.assertIn("42.5%", dropped[0]["numbers"])

    def test_an_unknown_evidence_id_is_removed(self):
        raw = [{"type": "fact", "text": "Revenue fell -19.0%.", "evidence": ["E1", "E99"]}]
        kept, dropped = I.validate(raw, self.evidence, said=[], unsaid=_fake_unsaid)
        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].evidence, ["E1"])

        # If the only evidence id was unknown, Rule 1 removes it and Rule 3 downgrades the fact to hypothesis.
        raw_bad = [{"type": "fact", "text": "Sales dropped recently.", "evidence": ["E99"]}]
        kept2, dropped2 = I.validate(raw_bad, self.evidence, said=[], unsaid=_fake_unsaid)
        self.assertEqual(dropped2, [])
        self.assertEqual(kept2[0].evidence, [])
        self.assertEqual(kept2[0].type, "hypothesis")
        self.assertTrue(kept2[0].downgraded)

    def test_more_than_six_findings_are_cut(self):
        payload = {"findings": [{"type": "hypothesis", "text": f"Idea {i}", "evidence": []} for i in range(10)]}
        parsed, problems = I.parse(payload)
        self.assertEqual(len(parsed), I.MAX_FINDINGS)
        self.assertEqual(len(parsed), 6)
        self.assertTrue(problems)

    def test_a_reply_that_is_not_findings_gives_a_problem(self):
        parsed, problems = I.parse({"answer": "not findings"})
        self.assertEqual(parsed, [])
        self.assertTrue(problems)
        parsed2, problems2 = I.parse("plain string")
        self.assertEqual(parsed2, [])
        self.assertTrue(problems2)

    def test_digest_prefers_facts(self):
        result = I.IntelligenceResult(
            question="Why did sales fall?",
            mode="roles",
            evidence=self.evidence,
            reports=[
                I.RoleReport(
                    role="framing",
                    status="ok",
                    findings=[
                        I.Finding(type="unknown", text="Check pricing history.", evidence=[]),
                        I.Finding(type="hypothesis", text="Discounting increased.", evidence=[]),
                        I.Finding(type="hypothesis", text="Downgraded claim.", evidence=[], downgraded=True),
                    ],
                ),
                I.RoleReport(
                    role="analyst",
                    status="ok",
                    findings=[
                        I.Finding(type="fact", text="Revenue changed -19.0%.", evidence=["E1"]),
                        I.Finding(type="fact", text="Window B had 0 empty days.", evidence=["E2"]),
                        I.Finding(type="inference", text="Order value drove the decline.", evidence=["E1"]),
                    ],
                ),
            ],
            dropped=[],
        )
        top = I.digest(result, limit=4)
        self.assertEqual(len(top), 4)
        self.assertEqual(top[0].type, "fact")
        self.assertEqual(top[1].type, "fact")
        self.assertEqual(top[2].type, "hypothesis")
        self.assertFalse(any(f.downgraded for f in top))
        self.assertIn("intelligence_result", CONTRACTS)
        roundtrip = I.IntelligenceResult.read(result.model_dump_json())
        self.assertEqual(roundtrip, result)


if __name__ == "__main__":
    unittest.main()
