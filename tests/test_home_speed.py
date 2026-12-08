"""2026-12-08: how long a Home turn takes, read from the records (``dclab_rnd.experience.speed``)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_rnd.experience import speed  # noqa: E402


def event(second: int, kind: str, /, **data):
    return {"at": f"2026-12-08T10:00:{second:02d}+00:00", "kind": kind, "data": data}


class SpeedTest(unittest.TestCase):
    def test_a_turn_held_to_its_end_shows_its_first_word_at_the_end(self):
        events = [event(0, "chat", role="user", text="never read"), event(0, "status", thinking=True, step="Reading your message"),
                  event(8, "status", thinking=True, step="Step 1 · Drafting a plan without data"),
                  event(50, "chat", role="agent", kind="no_data_solution"), event(50, "chat", role="agent", kind="text"),
                  event(50, "status", thinking=False)]
        requests = [{"at": "2026-12-08T10:00:08+00:00", "purpose": "case_agent", "seconds": 8.0, "output_tokens": 900, "model_request": "r1"},
                    {"at": "2026-12-08T10:00:44+00:00", "purpose": "no_data_architect", "seconds": 36.0, "output_tokens": 9000, "model_request": "r2"},
                    {"at": "2026-12-08T10:00:50+00:00", "purpose": "case_agent", "seconds": 5.5, "output_tokens": 300, "model_request": "r3"}]
        row, = speed.report("d1", events, requests, {})
        self.assertEqual((row["total_s"], row["first_word_s"], row["first_card_s"], row["streamed"]), (50.0, 50.0, 50.0, False))
        self.assertEqual([c["purpose"] for c in row["calls"]], ["case_agent", "no_data_architect", "case_agent"])
        self.assertAlmostEqual(row["model_s"], 49.5, places=1)
        self.assertNotIn("never read", str(row))  # numbers and step names only

    def test_a_streamed_turn_shows_its_first_word_early_and_calls_at_once_count_once(self):
        events = [event(0, "chat", role="user"), event(3, "token", id="m1", delta="I will"), event(20, "chat", role="agent", kind="no_data_solution", more=True),
                  event(21, "chat", role="agent", kind="text"), event(21, "status", thinking=False),
                  event(30, "status", thinking=True, since="2026-12-08T10:00:30+00:00", step="Reading the table"),  # a turn nobody typed
                  event(34, "chat", role="agent", kind="text"), event(34, "status", thinking=False)]
        requests = [{"at": "2026-12-08T10:00:04+00:00", "purpose": "route_check", "seconds": 4.0, "model_request": "a"},
                    {"at": "2026-12-08T10:00:06+00:00", "purpose": "case_agent", "seconds": 6.0, "model_request": "b"},
                    {"at": "2026-12-08T10:00:33+00:00", "purpose": "case_agent", "seconds": 3.0, "model_request": "c"}]
        timings = {"b": {"started_at": "2026-12-08T10:00:00.200+00:00", "first_token_s": 2.8, "streamed": True}}
        first, second = speed.report("d1", events, requests, timings)
        self.assertEqual((first["first_word_s"], first["first_card_s"], first["total_s"], first["streamed"]), (3.0, 20.0, 21.0, True))
        self.assertAlmostEqual(first["model_s"], 6.0, places=1)  # the route check ran beside the agent's call
        self.assertEqual(first["calls"][1]["first_token_s"], 2.8)
        self.assertEqual((second["total_s"], [c["purpose"] for c in second["calls"]]), (4.0, ["case_agent"]))

    def test_a_step_keeps_no_heading_a_model_wrote_and_a_turn_nobody_ended_stops_at_the_next(self):
        events = [event(0, "chat", role="user"), event(5, "status", thinking=True, step="Designing the solution · writing: Our secret plan"),
                  event(30, "chat", role="user"), event(33, "chat", role="agent", kind="text"), event(33, "status", thinking=False)]
        requests = [{"at": "2026-12-08T10:00:09+00:00", "purpose": "case_agent", "seconds": 8.0, "model_request": "a"},
                    {"at": "2026-12-08T10:00:33+00:00", "purpose": "case_agent", "seconds": 2.5, "model_request": "b"}]
        cut, later = speed.report("d1", events, requests, {})
        self.assertEqual((cut["steps"], cut["total_s"], len(cut["calls"]), len(later["calls"])), (["Designing the solution"], None, 1, 1))
        self.assertNotIn("secret", str(cut))

    def test_a_dropped_bubble_is_not_a_first_word(self):
        events = [event(0, "chat", role="user"), event(2, "token", id="m1", drop=True), event(9, "chat", role="agent", kind="text"),
                  event(9, "status", thinking=False)]
        row, = speed.report("d1", events, [], {})
        self.assertEqual((row["first_word_s"], row["streamed"]), (9.0, False))


if __name__ == "__main__":
    unittest.main()
