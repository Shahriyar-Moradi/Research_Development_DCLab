"""2026-12-08: the solution without data written as an outline, then its parts at once (``dclab_rnd.nodata.parallel``),
behind ``DCLAB_NO_DATA_PARALLEL``. Scripted models only."""
import contextvars
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_rnd import experience, nodata, prompts  # noqa: E402
from dclab_rnd.models import gateway as gw  # noqa: E402
from dclab_rnd.models import settings  # noqa: E402
from dclab_rnd.nodata import checks, parallel  # noqa: E402
from tests.test_nodata_v2 import CLEAN, GOOD, GYM  # noqa: E402

PARTS = checks.sections(GOOD)
OUTLINE = """Need: full

## Outline
- Decision: which members the trainers call, each week.
- One row: a member on a list date.
- Chosen option: call the members whose visits fell; second, call everyone.
- Label: quit, known after the month.
- Columns: member_id, list_date, visits_recent, payment_stopped, quit
- Kind: binary classification
- Language: English"""
TAG = contextvars.ContextVar("tag", default=None)


def part(headings, broken=()):
    return "\n\n".join(f"## {h}\n{'1. Only one step.' if h in broken else PARTS[h]}" for h in headings)


class Writers:
    """One scripted model behind every client: the outline, or the part its message asks for. Each request waits
    ``pause`` seconds, so parts written at once end together."""

    def __init__(self, outline=OUTLINE, pause=0.0, broken=(), fail=()):
        self.outline, self.pause, self.broken, self.fail = outline, pause, set(broken), set(fail)
        self.asked, self.threads, self.tags, self.lock = [], set(), [], threading.Lock()
        self.made = 0

    def client(self):
        writers = self

        class One:
            spent_eur = 0.0

            def complete(self, messages, tools=None, **kwargs):
                said = messages[-1]["content"]
                with writers.lock:
                    writers.asked.append(said)
                    writers.threads.add(threading.get_ident())
                    writers.tags.append(TAG.get())
                self.spent_eur += 0.01
                time.sleep(writers.pause)
                if "Do not write the answer yet" in said:
                    return {"content": writers.outline}
                fixing = "does not pass these checks" in said
                asked = next(m["content"] for m in messages if m["role"] == "user")  # a fix is asked under the part's own request
                headings = [h for h in checks.HEADINGS if f"## {h}\n" in asked.split("The agreed outline:")[0]]
                if not fixing and set(headings) & writers.fail:
                    raise RuntimeError("the provider failed")
                return {"content": "Need: full\n\n" + part(headings, () if fixing else writers.broken)}

        self.made += 1
        return One()


class Gateway:
    def __init__(self, writers):
        self.writers = writers

    def client(self, purpose, **kwargs):
        return self.writers.client()


def switched(on=True):
    return mock.patch.dict(os.environ, {parallel.SWITCH: "1" if on else "0", "DCLAB_NO_LIVE_MODELS": "0"})


class Card:
    """The page's card as the parts see it: the steps said and every whole answer shown, with the thread that showed it."""

    def __init__(self):
        self.steps, self.shown, self.threads = [], [], set()

    def step(self, text):
        self.steps.append(text)
        self.threads.add(threading.get_ident())

    def settle(self, text):
        self.shown.append(text)
        self.threads.add(threading.get_ident())


class ParallelTests(unittest.TestCase):
    def test_the_parts_are_written_at_once_and_the_answer_is_the_same_as_one_request(self):
        writers = Writers(pause=0.4)
        card = Card()
        token = TAG.set("turn-7")
        try:
            with switched():
                clock = time.monotonic()
                out = nodata.solve(GYM, gateway=Gateway(writers), live=card)
                took = time.monotonic() - clock
        finally:
            TAG.reset(token)
        self.assertEqual(out["calls"], ["architect_outline", "architect_parts:3"])
        self.assertLess(took, 1.2)  # outline 0.4 s + three parts of 0.4 s at once; one after another would be 1.6 s
        self.assertEqual(len(writers.threads), 4)
        self.assertEqual(set(writers.tags), {"turn-7"})  # every part's request carries the turn's ids into its records
        self.assertEqual(out["need"], "full")
        self.assertFalse(checks.failed(out["checks"]), out["checks"])
        self.assertEqual(checks.sections(out["text"]), PARTS)
        self.assertEqual(writers.made, 4)  # the outline's client and one of its own for each part
        self.assertAlmostEqual(out["cost_eur"], 0.04, places=6)  # every client's spend counted once
        self.assertEqual(card.steps[:2], ["agreeing the outline", "writing 3 parts at once"])
        self.assertEqual(card.steps[-1], "3 of 3 parts written")
        self.assertEqual(card.threads, {threading.get_ident()})  # the page is told from the turn's own thread only
        self.assertTrue(card.shown[-1].startswith("Need: full\n\n## The problem"))

    def test_each_part_is_told_the_outline_and_only_its_own_headings(self):
        writers = Writers()
        with switched():
            nodata.solve(GYM, gateway=Gateway(writers))
        first, *parts = writers.asked
        self.assertIn(prompts.text("no_data_skeleton"), first)
        self.assertEqual(len(parts), 3)
        for said in parts:
            self.assertIn("Chosen option: call the members whose visits fell", said)
            self.assertIn(GYM, said)
        self.assertTrue(any("## Data to record\n## Model" in s for s in parts))

    def test_a_business_answer_sends_no_part_for_data_or_a_model(self):
        writers = Writers(outline=OUTLINE.replace("Need: full", "Need: business"))
        with switched():
            out = nodata.solve(GYM, gateway=Gateway(writers))
        self.assertEqual(out["calls"][:2], ["architect_outline", "architect_parts:2"])
        self.assertNotIn("Model", out["parts"])
        self.assertNotIn("Data to record", out["parts"])

    def test_only_the_part_a_check_is_about_is_written_again(self):
        writers = Writers(broken={"Plan"})
        with switched():
            out = nodata.solve(GYM, gateway=Gateway(writers))
        self.assertEqual(out["first_failed"], ["plan"])
        self.assertTrue(out["repaired"])
        fixes = [s for s in writers.asked if "does not pass these checks" in s]
        self.assertEqual(len(fixes), 1)
        self.assertIn("\"Plan\" needs at least", fixes[0])
        self.assertFalse(checks.failed(out["checks"]))
        self.assertEqual(len(writers.asked), 5)  # outline, three parts, one fix: never the whole answer again

    def test_a_part_that_fails_is_asked_again_and_an_outline_nobody_can_read_falls_back_to_one_request(self):
        writers = Writers(fail={"Plan"})
        with switched():
            out = nodata.solve(GYM, gateway=Gateway(writers))
        self.assertIn("RuntimeError", out["errors"])
        self.assertTrue(out["repaired"])
        self.assertFalse(checks.failed(out["checks"]))

        class Whole(Writers):
            def client(self):
                inner = super().client()
                original = inner.complete

                def complete(messages, tools=None, **kwargs):
                    if "Do not write the answer yet" in messages[-1]["content"] or "agreed outline" in messages[-1]["content"]:
                        return original(messages, tools, **kwargs)
                    return {"content": GOOD}
                inner.complete = complete
                return inner

        writers = Whole(outline="I am not sure what you mean.")
        with switched():
            out = nodata.solve(GYM, gateway=Gateway(writers))
        self.assertEqual(out["calls"], ["architect_outline", "architect"])
        self.assertFalse(checks.failed(out["checks"]))

    def test_a_test_arm_sees_a_failed_part_and_a_fix_of_one_heading_keeps_the_others(self):
        """The review of 2026-12-08: a failed part was scored as the design's answer (the single request raises), and a
        fix that rewrote only the failed heading took the part's other headings away."""
        with switched():
            with self.assertRaises(RuntimeError):
                nodata.solve(GYM, gateway=Gateway(Writers(fail={"Plan"})), on_error="raise")

        class OnlyPlan(Writers):
            def client(self):
                inner = super().client()
                original = inner.complete

                def complete(messages, tools=None, **kwargs):
                    out = original(messages, tools, **kwargs)
                    if "does not pass these checks" in messages[-1]["content"]:
                        return {"content": "## Plan\n" + PARTS["Plan"]}
                    return out
                inner.complete = complete
                return inner

        with switched():
            out = nodata.solve(GYM, gateway=Gateway(OnlyPlan(broken={"Plan"})))
        self.assertTrue(out["repaired"])
        self.assertEqual(checks.sections(out["text"]), PARTS)
        self.assertFalse(checks.failed(out["checks"]))

    def test_errors_of_a_fix_are_kept_and_no_client_is_shared_across_threads(self):
        class FixFails(Writers):
            def client(self):
                inner = super().client()
                original = inner.complete

                def complete(messages, tools=None, **kwargs):
                    if "does not pass these checks" in messages[-1]["content"]:
                        raise TimeoutError("slow provider")
                    return original(messages, tools, **kwargs)
                inner.complete = complete
                return inner

        with switched():
            out = nodata.solve(GYM, gateway=Gateway(FixFails(broken={"Plan"})))
        self.assertIn("TimeoutError", out["errors"])
        self.assertEqual(out["first_failed"], ["plan"])

        writers, made = Writers(), []

        def some(purpose, **kwargs):  # the second part's client cannot be made: nothing is shared, one request answers
            made.append(1)
            return None if len(made) == 3 else writers.client()

        class Whole:
            spent_eur = 0.0

            def complete(self, messages, tools=None, **kwargs):
                return {"content": GOOD}

        first = Whole()
        gateway = type("G", (), {"client": lambda self, purpose, **k: first if not made and not made.append(0) else some(purpose)})()
        with switched():
            out = nodata.solve(GYM, gateway=gateway)
        self.assertEqual(out["calls"], ["architect_outline", "architect"])
        self.assertEqual(writers.asked, [])

    def test_an_outline_without_its_heading_is_read(self):
        """HAB-072: Haiku wrote the outline's lines right under the need line, without "## Outline" (3 of 16)."""
        bare = OUTLINE.replace("## Outline\n", "")
        self.assertEqual(parallel.outline_of(bare)[0], "full")
        self.assertIn("Chosen option", parallel.outline_of(bare)[1])
        self.assertEqual(parallel.outline_of("Need: full\n\nI am not sure what you mean."), (None, ""))
        with switched():
            out = nodata.solve(GYM, gateway=Gateway(Writers(outline=bare)))
        self.assertEqual(out["calls"][:2], ["architect_outline", "architect_parts:3"])

    def test_switched_off_one_request_writes_the_whole_answer_as_before(self):
        writers = Writers()

        class Whole:
            spent_eur = 0.0

            def complete(self, messages, tools=None, **kwargs):
                writers.asked.append(messages[-1]["content"])
                return {"content": GOOD}

        with switched(False):
            out = nodata.solve(GYM, gateway=type("G", (), {"client": lambda self, purpose, **k: Whole()})())
        self.assertEqual((out["calls"], len(writers.asked)), (["architect"], 1))
        self.assertFalse(parallel.enabled())
        self.assertIn(parallel.SWITCH, (ROOT / ".env.example").read_text(encoding="utf-8"))


def reply(text, why):
    return {"content": text, "tool_calls": [], "usage": {"input_tokens": 1, "output_tokens": 1}, "thinking": [{"text": why}],
            "assistant_message": {"role": "assistant", "content": text}}


class ThinkingKeptTests(unittest.TestCase):
    def test_every_request_of_the_parts_keeps_its_thinking_whole(self):
        """Rule 8: the outline and each part are requests of their own; each keeps its exchange and its thinking."""
        home = Path(tempfile.mkdtemp())

        class Transport:
            thinking = None

            def complete(self, messages, tools=None, max_tokens=1800, **options):
                said = messages[-1]["content"]
                if "Do not write the answer yet" in said:
                    return reply(OUTLINE, "why this outline")
                headings = [h for h in checks.HEADINGS if f"## {h}\n" in said.split("The agreed outline:")[0]]
                return reply(part(headings), "why part " + headings[0])

        transport = Transport()
        with mock.patch.object(gw, "_transport", lambda tier, purpose: transport), \
                mock.patch.dict(os.environ, {**CLEAN, "DCLAB_AGENT_HOME": str(home), parallel.SWITCH: "1"}), \
                mock.patch.object(experience, "current_log", lambda: None):
            out = nodata.solve(GYM, gateway=gw.Gateway(transport=gw._transport))
        self.assertEqual(out["calls"], ["architect_outline", "architect_parts:3"])
        docs = [json.loads(line) for p in sorted(home.rglob("model_exchanges/**/*.jsonl")) for line in p.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(docs), 4)
        thoughts = " ".join(json.dumps(d.get("thinking")) for d in docs)
        for why in ("why this outline", "why part The problem", "why part Data to record", "why part Plan"):
            self.assertIn(why, thoughts)
        self.assertTrue(all(d["whole"] and d["purpose"] == "no_data_architect" for d in docs))


if __name__ == "__main__":
    unittest.main()
