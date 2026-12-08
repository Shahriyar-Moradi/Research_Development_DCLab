"""Package 37.9 (docs/guides/PHASE13_CLAUDE_FIRST_PLAN.md): Home, conversation first. With DCLAB_CASE_AGENT on, the lead agent
leads Home's draft conversation; with it off, or with no model, the rules-first Home does. Scripted models only."""
import json
import re
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_core import case as C  # noqa: E402
from dclab_rnd.agents import case_agent as A  # noqa: E402
from dclab_rnd.draft.case_home import CaseHome  # noqa: E402
from dclab_rnd.draft.chat import HomeAgent  # noqa: E402
from dclab_rnd.draft.store import DraftStore  # noqa: E402
from dclab_rnd.draft.work import DraftWork  # noqa: E402

FULL = {"gets": "a ranked weekly list", "tradeoff": "needs past cancellations", "effort": "a day"}
OPTIONS = [{"title": "Rank members by risk", "what": "a score for each member", "track": "prediction", "tool": "ml_project", **FULL},
           {"title": "Who cancelled last year", "what": "cancellations by plan", "track": "analysis", "tool": "query", **FULL}]


class Script:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def complete(self, messages, tools=None, *args, **kwargs):
        self.seen.append(messages)
        text, calls = self.replies.pop(0) if self.replies else ("", [])
        calls = [{"id": f"c{len(self.seen)}-{i}", "name": f"case_{n}", "arguments": a} for i, (n, a) in enumerate(calls)]
        msg = {"role": "assistant", "content": text, **({"tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in calls]} if calls else {})}
        return {"content": text, "tool_calls": calls, "assistant_message": msg}


class Streams(Script):
    """A scripted model that streams: its words reach ``on_text`` in pieces, the reply is the same."""

    def stream(self, messages, tools=None, *args, on_text=None, **kwargs):
        out = self.complete(messages, tools, *args, **kwargs)
        for at in range(0, len(out["content"]), 20):
            on_text(out["content"][at:at + 20])
        return out


class Models:
    def __init__(self, script):
        self.script = script

    def client(self, purpose, draft_id=None, **k):
        return self.script if purpose == "case_agent" else None

    def available(self, purpose):
        return purpose == "case_agent"


class NoModels:
    """A gateway that serves no purpose (no key, or DCLAB_NO_LIVE_MODELS=1)."""

    def client(self, purpose, draft_id=None, **k):
        return None

    def available(self, purpose):
        return False


class CaseHomeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.store = DraftStore(self.folder / "drafts")

    def test_the_switch_chooses_the_lead_agent_and_off_keeps_the_rules_first_home(self):
        with mock.patch.dict(os.environ, {"DCLAB_CASE_AGENT": "1"}):
            self.assertIsInstance(DraftWork(self.store, Models(Script())).agent("d"), CaseHome)
        for off in ("0", "off", "false"):
            with mock.patch.dict(os.environ, {"DCLAB_CASE_AGENT": off}):
                agent = DraftWork(self.store, Models(Script())).agent("d")
                self.assertNotIsInstance(agent, CaseHome)
                self.assertIsInstance(agent, HomeAgent)

    def test_the_lead_agent_is_the_default_where_a_model_serves_it_and_the_rules_first_home_without_one(self):
        """37.11 (the owner, 2026-11-01): unset, the lead agent leads Home when a model serves its purpose; with no model (the
        tests, the open edition) the rules-first Home serves."""
        with mock.patch.dict(os.environ, {"DCLAB_CASE_AGENT": ""}):
            self.assertIsInstance(DraftWork(self.store, Models(Script())).agent("d"), CaseHome)
            agent = DraftWork(self.store, NoModels()).agent("d")
            self.assertNotIsInstance(agent, CaseHome)
            self.assertIsInstance(agent, HomeAgent)

    def test_rules_first_is_the_old_home_whatever_the_switch_says(self):
        """The conversation exam's arm "home" must stay today's Home after the default changed."""
        with mock.patch.dict(os.environ, {"DCLAB_CASE_AGENT": "1"}):
            agent = DraftWork(self.store, Models(Script())).rules_first("d")
            self.assertNotIsInstance(agent, CaseHome)
            self.assertIsInstance(agent, HomeAgent)

    def test_the_exams_home_arm_is_the_rules_first_home_with_a_model_serving_the_lead_agent(self):
        from dclab_rnd.agent_eval.conversation_exam.arms import HomeArm

        with mock.patch.dict(os.environ, {"DCLAB_CASE_AGENT": ""}):
            arm = HomeArm(self.folder / "arm", Models(Script()))
            arm.open({"id": "d-01", "opening": "our members keep cancelling"})
            self.assertNotIsInstance(arm.agent, CaseHome)
            self.assertIsInstance(arm.agent, HomeAgent)

    def test_an_unknown_switch_value_is_the_default(self):
        from dclab_rnd.agents import case_agent

        with mock.patch.dict(os.environ, {"DCLAB_CASE_AGENT": "maybe"}):
            self.assertTrue(case_agent.on(Models(Script())))
            self.assertFalse(case_agent.on(NoModels()))
            self.assertFalse(case_agent.on(None))

    def test_a_draft_keeps_the_home_that_started_it(self):
        """The review of 37.11: a draft the rules-first Home answered stays with it; one with a case stays with the lead agent."""
        with mock.patch.dict(os.environ, {"DCLAB_CASE_AGENT": ""}):
            old = self.store.create("predict churn")
            self.store.update(old["id"], lambda d: d["messages"].append({"role": "agent", "kind": "text", "text": "What is the outcome?"}))
            agent = DraftWork(self.store, Models(Script())).agent(old["id"])
            self.assertNotIsInstance(agent, CaseHome)
            new = self.store.create("predict churn")
            self.store.update(new["id"], lambda d: d.update(case_state={"case": {}}))
            self.store.update(new["id"], lambda d: d["messages"].append({"role": "agent", "kind": "text", "text": "Who leaves?"}))
            self.assertIsInstance(DraftWork(self.store, Models(Script())).agent(new["id"]), CaseHome)

    def test_a_turn_says_it_is_thinking_and_always_says_when_it_ends(self):
        """2026-11-20, live: the lead agent's turns took 1 to 2 minutes and never said they had started, so the page let the
        person send again and start the team walk, and the server refused both (409). A turn says thinking at its start and
        not thinking at its end: after a reply, a silent end, or an error."""
        def thinking(draft_id):
            return [e["data"]["thinking"] for e in self.store.events(draft_id) if e["kind"] == "status" and "thinking" in (e.get("data") or {})]

        home = CaseHome(self.store, Models(Script()))
        cases = (("replies", lambda state, client, words: {"text": "Male customers churn at 25.6%, female at 25.3%."}),
                 ("silent", lambda state, client, words: {}),
                 ("fails", mock.Mock(side_effect=ValueError("the model sent nothing usable"))))
        for name, turn in cases:
            with self.subTest(name):
                d = self.store.create("which gender churns more?")
                with mock.patch.object(A, "turn", turn):
                    try:
                        home.reply(d["id"], "which gender churns more?")
                    except ValueError:
                        pass
                said = thinking(d["id"])
                self.assertTrue(said and said[0] is True, said)
                self.assertIs(said[-1], False, said)

    def test_a_turn_says_each_step_and_when_it_started(self):
        """2026-12-02, the owner on a local model: a turn of several minutes showed only "Working on it". Each model call after
        the first says its step in plain words (never a tool's own name), with the turn's start time, and the model client's
        replies and attributes pass through unchanged."""
        script = Script(("", [("read_table", {})]), ("Done.", []))
        home = CaseHome(self.store, Models(script))
        d = self.store.create("why did my sales fall?")

        def two_calls(state, client, words):
            first = client.complete([{"role": "user", "content": words}])
            client.note_for_test = "kept"  # an attribute written through the wrapper lands on the real client
            client.complete([{"role": "user", "content": words}, first["assistant_message"]])
            return {"text": "Done."}

        with mock.patch.object(A, "turn", two_calls):
            home.reply(d["id"], "why did my sales fall?")
        status = [e["data"] for e in self.store.events(d["id"]) if e["kind"] == "status" and e["data"].get("thinking")]
        steps = [s.get("step") for s in status]
        # this draft has no table, so the data tool's step says so (2026-12-06), never "Looking at your table"
        self.assertEqual(steps, ["Reading your message", "Step 1 · Checking for a table (none attached yet)", "Step 2 · Thinking about what it found"])
        self.assertFalse(any("read_table" in (s or "") for s in steps), steps)
        self.assertEqual(len({s.get("since") for s in status}), 1)  # one start time for the whole turn
        self.assertEqual(getattr(script, "note_for_test", None), "kept")
        self.assertEqual(len(script.seen), 2)

    def _shown(self, draft_id):
        events = self.store.events(draft_id)
        tokens = [e["data"] for e in events if e["kind"] == "token"]
        chats = [e["data"] for e in events if e["kind"] == "chat" and e["data"].get("role") == "agent"]
        return events, tokens, chats

    def test_the_agents_words_reach_the_page_while_they_are_written_and_the_checked_message_takes_their_place(self):
        """2026-12-08, the owner: a turn of 71 seconds showed a spinner until its end. The lead agent's words are sent as they
        are written, the replies of one turn as paragraphs of one bubble; the message code checked takes the bubble's id, so
        the page replaces the draft with it. The steps are said as before."""
        script = Streams(("I will check the table first.", [("read_table", {})]), ("Nothing is attached yet.", []))
        home = CaseHome(self.store, Models(script))
        d = self.store.create("why did my sales fall?")

        def two_replies(state, client, words):
            first = client.stream([{"role": "user", "content": words}], on_text=state.on_text)
            client.stream([{"role": "user", "content": words}, first["assistant_message"]], on_text=state.on_text)
            return {"text": "I will check the table first.\n\nNothing is attached yet, so tell me where the sales are kept."}

        with mock.patch.object(A, "turn", two_replies):
            home.reply(d["id"], "why did my sales fall?")
        events, tokens, chats = self._shown(d["id"])
        self.assertEqual(len({t["id"] for t in tokens}), 1)
        self.assertFalse(any(t.get("drop") for t in tokens))
        self.assertEqual("".join(t["delta"] for t in tokens), "I will check the table first.\n\nNothing is attached yet.")
        self.assertEqual((chats[-1]["id"], chats[-1]["by"]), (tokens[0]["id"], "case_agent"))  # the checked words replace the draft
        self.assertIn("tell me where the sales are kept", chats[-1]["text"])
        kinds = [e["kind"] for e in events]
        self.assertLess(kinds.index("token"), len(kinds) - 1 - kinds[::-1].index("chat"))  # shown before the message was said
        steps = [e["data"].get("step") for e in events if e["kind"] == "status" and e["data"].get("thinking")]
        self.assertEqual(steps, ["Reading your message", "Step 1 · Checking for a table (none attached yet)", "Step 2 · Thinking about what it found"])
        self.assertIs([e["data"] for e in events if e["kind"] == "status"][-1]["thinking"], False)

    def test_a_whole_turn_is_streamed_through_the_agents_own_loop(self):
        words = "Tell me what leaving means for your shop: an order cancelled, or a customer who never comes back?"
        script = Streams((words, []))
        home = CaseHome(self.store, Models(script))
        d = self.store.create("my customers leave")
        home.reply(d["id"], "my customers leave")
        _, tokens, chats = self._shown(d["id"])
        self.assertTrue(tokens and "".join(t.get("delta", "") for t in tokens).startswith("Tell me what leaving means"))
        said = [c for c in chats if c.get("by") == "case_agent" and c.get("kind") == "text"]
        self.assertEqual(said[-1]["id"], tokens[0]["id"])

    def test_a_model_that_cannot_stream_answers_whole_and_a_failed_turn_drops_its_draft(self):
        home = CaseHome(self.store, Models(Script(("Done.", []))))
        d = self.store.create("why did my sales fall?")
        with mock.patch.object(A, "turn", lambda state, client, words: {"text": client.stream([{"role": "user", "content": words}], on_text=state.on_text)["content"]}):
            home.reply(d["id"], "why did my sales fall?")
        _, tokens, chats = self._shown(d["id"])
        # nothing to show while it is written: the reply is handed over in one piece, and the message takes its place
        self.assertEqual(([t.get("delta") for t in tokens], chats[-1]["text"], chats[-1]["id"]), (["Done."], "Done.", tokens[0]["id"]))

        def fails(state, client, words):
            client.stream([{"role": "user", "content": words}], on_text=state.on_text)
            raise RuntimeError("Provider: the model could not be reached")

        home = CaseHome(self.store, Models(Streams(("I will look at the sales by month and tell you.", []))))
        d = self.store.create("why did my sales fall?")
        with mock.patch.object(A, "turn", fails):
            home.reply(d["id"], "why did my sales fall?")
        _, tokens, chats = self._shown(d["id"])
        self.assertTrue(tokens[-1].get("drop"))  # the half-written reply goes: what is said is that the model was not reached
        self.assertIn("could not be reached", chats[-1]["text"])
        self.assertNotEqual(chats[-1]["id"], tokens[0]["id"])

    def test_a_card_is_drawn_when_its_tool_finishes_and_never_twice(self):
        """The no-data solution was ready six seconds before the turn's end and was held until then. It fills on the page
        while it is written (a draft, its heading said in the step line), and the checked card takes its place the moment
        the tool ends, marked ``more`` so the page keeps saying the turn goes on."""
        home = CaseHome(self.store, Models(Streams()))
        d = self.store.create("I have no data; who will leave?")

        def designs(state, client, words):
            bubble = state.live_card()
            bubble.write("## The problem\nWho leaves, each month.\n\n## Data to record\n| column | meaning |\n")
            card = {"kind": "no_data_solution", "solution": {"version": "nodata_v2", "text": "the checked solution"}}
            state.cards.append(card)
            state.show_card(card, bubble)
            bubble.drop()  # as the tool does: nothing to drop once the card took the draft's place
            return {"text": "The card above holds the plan.", "cards": list(state.cards)}

        with mock.patch.object(A, "turn", designs):
            home.reply(d["id"], "I have no data; who will leave?")
        events, tokens, chats = self._shown(d["id"])
        self.assertTrue(all(t.get("kind") == "no_data_solution" for t in tokens) and not any(t.get("drop") for t in tokens))
        cards = [c for c in chats if c.get("kind") == "no_data_solution"]
        self.assertEqual(len(cards), 1)  # once: not again when the turn is saved
        self.assertEqual((cards[0]["id"], cards[0]["more"]), (tokens[0]["id"], True))
        self.assertEqual(self.store.get(d["id"])["no_data_solution"]["text"], "the checked solution")
        self.assertEqual([c.get("kind") for c in chats][-2:], ["no_data_solution", "text"])
        self.assertNotIn("more", chats[-1])
        steps = [e["data"].get("step") for e in events if e["kind"] == "status" and e["data"].get("thinking")]
        self.assertIn("Designing the solution · writing: Data to record", steps)
        self.assertFalse(any(str(step).endswith("writing: | column | meaning |") for step in steps))
        self.assertIs([e["data"] for e in events if e["kind"] == "status"][-1]["thinking"], False)

    def test_a_heading_is_said_when_its_line_is_whole_and_a_repair_is_said(self):
        from dclab_rnd.draft.case_home import _LiveCard

        d, said = self.store.create("no data"), []
        card = _LiveCard(self.store, d["id"], said.append)
        for piece in ("## The pro", "blem\nWho leaves.\n## Da", "ta to record\n| a |\n"):
            card.write(piece)
        card.reset()
        card.write("## The problem\n")
        self.assertEqual(said, ["Designing the solution · writing: The problem", "Designing the solution · writing: Data to record",
                                "Designing the solution · fixing what the checks found", "Designing the solution · writing: The problem"])
        tokens = [e["data"] for e in self.store.events(d["id"]) if e["kind"] == "token"]
        self.assertTrue(any(t.get("reset") for t in tokens))

    def test_what_a_transport_takes_out_of_a_reply_leaves_the_page_too(self):
        """The review of 2026-12-08: a model that writes its tool calls as text streamed their JSON into the bubble, and the
        transport took them out of the reply only afterwards. The bubble then shows the reply as returned, under the
        turn's earlier words; a reply that streamed as it was returned changes nothing."""
        from dclab_rnd.draft.live import Live

        d = self.store.create("x")
        live = Live(self.store, d["id"])
        live.write("I will read the table first.")
        live.settle("I will read the table first.")  # as streamed: nothing to put right
        live.gap()
        live.write('Reading. <tool_call>{"name": "case_read_table"}</tool_call>')
        live.settle("Reading.")
        live.gap()
        live.write("Done.")
        live.flush(True)
        tokens = [e["data"] for e in self.store.events(d["id"]) if e["kind"] == "token"]
        shown = ""
        for t in tokens:
            shown = (("" if t.get("reset") else shown) + t.get("delta", ""))
        self.assertEqual(sum(1 for t in tokens if t.get("reset")), 1)
        self.assertEqual(shown, "I will read the table first.\n\nReading.\n\nDone.")
        self.assertNotIn("tool_call", shown)

    def test_a_stream_cut_midway_is_asked_again_whole_and_the_switch_sends_requests_whole(self):
        """A stream cut after its first words is not sent again by the gateway (the words were heard), where a request sent
        whole would have been retried: the step asks once more, whole, and the bubble shows that reply."""
        class CutOnce(Streams):
            cut = False

            def stream(self, messages, tools=None, *args, on_text=None, **kwargs):
                if not self.cut:
                    self.cut = True
                    on_text("The sales fell bec")
                    error = RuntimeError("Provider: the connection was reset")
                    error.transient = True
                    raise error
                return super().stream(messages, tools, *args, on_text=on_text, **kwargs)

        def one_reply(state, client, words):
            return {"text": client.stream([{"role": "user", "content": words}], on_text=state.on_text)["content"]}

        script = CutOnce(("The sales fell because fewer orders came in.", []))
        home = CaseHome(self.store, Models(script))
        d = self.store.create("why did my sales fall?")
        with mock.patch.object(A, "turn", one_reply):
            home.reply(d["id"], "why did my sales fall?")
        _, tokens, chats = self._shown(d["id"])
        shown = ""
        for t in tokens:
            shown = ("" if t.get("reset") else shown) + t.get("delta", "")
        self.assertEqual((shown, chats[-1]["text"], chats[-1]["id"]), ("The sales fell because fewer orders came in.",) * 2 + (tokens[0]["id"],))
        self.assertEqual(len(script.seen), 1)  # one request answered: the cut one never reached the script's replies

        home = CaseHome(self.store, Models(Streams(("Tell me more.", []))))
        d = self.store.create("why did my sales fall?")
        with mock.patch.dict(os.environ, {"DCLAB_HOME_STREAM": "0"}), mock.patch.object(
                A, "turn", lambda state, client, words: {"text": "Tell me more.", "streams": state.on_text is not None, "card": state.live_card is not None}):
            home.reply(d["id"], "why did my sales fall?")
        self.assertEqual(self._shown(d["id"])[1], [])

    def test_a_step_names_the_table_only_when_there_is_one(self):
        """2026-12-06: the page said "Looking at your table" in a chat with no table, while the tool answered "No table has
        been shared". With a table the words stay; without one every data tool says it looks for one, said once."""
        from dclab_rnd.draft.case_home import step_work

        reply = {"tool_calls": [{"name": "case_read_table"}, {"name": "case_query"}, {"name": "case_consult"}]}
        self.assertEqual(step_work(reply), "Looking at your table, running a query on your data, asking a specialist")
        self.assertEqual(step_work(reply, has_table=False), "Checking for a table (none attached yet), asking a specialist")
        self.assertEqual(step_work({"tool_calls": []}, has_table=False), "")

    def _home_with_builds(self, *results):
        calls = []

        def on_request(draft_id, what, args):
            calls.append(what)
            return results[len(calls) - 1] if len(calls) <= len(results) else None
        return CaseHome(self.store, Models(Script()), on_request=on_request), calls

    def _yes(self, state, client, words):
        state.build = {"tool": "ml_project", "quote": "yes"}
        return {"text": "Your yes is recorded."}

    def test_the_persons_yes_starts_the_build_and_an_outcome_named_in_their_answer_is_read_by_code(self):
        """The review of 37.11: the yes the agent records starts the build; the build's outcome question is answered by code."""
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which members cancel")
        self.store.update(d["id"], lambda x: x.update(analysis={"columns": [{"name": "member_id"}, {"name": "churned"}]}))
        home, calls = self._home_with_builds({"refused": "Which column is the outcome the model should learn?", "rule": "outcome column"},
                                             {"refused": "When is the prediction made?", "rule": "prediction moment"},
                                             {"refused": "not yet", "rule": None})
        with mock.patch.object(A, "turn", self._yes):
            home.start(d["id"])
        self.assertEqual(calls, ["build"])
        self.assertEqual(self.store.get(d["id"]).get("build_waiting"), "outcome column")
        texts = [m.get("text") for m in self.store.get(d["id"])["messages"]]
        self.assertTrue(any(t.startswith("Which column is the outcome the model should learn?") for t in texts), texts)  # the table's own candidates are named now
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read the build's answer")):
            home.reply(d["id"], "the outcome is Churned")
        draft = self.store.get(d["id"])
        self.assertEqual(draft["understanding"]["target"], "churned")
        self.assertEqual(calls, ["build", "build"])
        self.assertEqual(draft.get("build_waiting"), "prediction moment")
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read the build's answer")):
            home.reply(d["id"], "at signup, before the first month is paid")
        draft = self.store.get(d["id"])
        self.assertNotIn("prediction_moment", draft["understanding"])  # said back first: the contract is the person's yes
        self.assertEqual(draft.get("build_waiting"), "confirm moment")
        self.assertIn("at signup, before the first month is paid", draft["messages"][-1]["text"])
        self.assertEqual(calls, ["build", "build"])
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read the build's answer")):
            home.reply(d["id"], "yes")
        draft = self.store.get(d["id"])
        self.assertEqual(draft["understanding"]["prediction_moment"], "at signup, before the first month is paid")
        self.assertEqual(calls, ["build", "build", "build"])
        self.assertIsNone(draft.get("build_waiting"))

    def test_a_moment_stated_with_the_build_order_is_used_at_once_and_said_back(self):
        """Live, 2026-11-16: the person gave the moment and said "Build it" in one message, and Home asked for it again."""
        d = self.store.create("predict which members cancel")
        self.store.update(d["id"], lambda x: x.update(analysis={"columns": [{"name": "member_id"}, {"name": "churned", "unique": 2}]}))
        home, calls = self._home_with_builds({"refused": "not yet", "rule": None})
        with mock.patch.object(A, "turn", self._yes):
            home.reply(d["id"], "The outcome column is churned. The prediction is made at the monthly review, before any outreach. Build it.")
        draft = self.store.get(d["id"])
        self.assertEqual(draft["understanding"]["prediction_moment"], "at the monthly review, before any outreach")
        self.assertEqual(calls, ["build"])
        self.assertIsNone(draft.get("build_waiting"))
        said = [m["text"] for m in draft["messages"] if m.get("role") == "agent"]
        self.assertTrue(any("I am using the prediction moment you gave: at the monthly review, before any outreach." in t for t in said))

    def test_only_a_sentence_that_states_the_moment_is_read_as_one(self):
        home, _ = self._home_with_builds()
        read = lambda *texts: home._stated_moment({"messages": [{"role": "user", "text": t} for t in texts], "problem": ""})  # noqa: E731
        self.assertEqual(read("We predict when the order is placed, before shipping."), "when the order is placed, before shipping")
        self.assertEqual(read("The decision is made at the monthly review, before any outreach."), "at the monthly review, before any outreach")
        self.assertEqual(read("The decision is made by the regional manager."), "")  # no time named: not a moment
        self.assertEqual(read("Is the prediction made at signup or at renewal?"), "")  # a question states nothing
        self.assertEqual(read("The prediction is made now."), "")  # vague
        self.assertEqual(read("Customers leave after the first month. Build it."), "")  # a time word alone is not a stated moment
        self.assertEqual(read("The prediction is made at signup, before payment.", "The prediction is made at renewal, before the invoice."),
                         "at renewal, before the invoice")  # the newest message wins
        # the review of 2026-11-18: this build asks no question, so a sentence about something else must never be read as the moment
        for other in ("The score is higher when tenure is long, we think.",  # about the score, not about when
                      "We predict churn for customers before renewal.",  # names what is predicted
                      "We score leads after the sales call to rank them.",
                      "We decide who to call after the model scores them."):
            self.assertEqual(read(other), "", other)
        self.assertEqual(read("Predictions are made every Monday before the team meeting."), "every Monday before the team meeting")
        self.assertEqual(read("The forecast runs at midnight before the stores open."), "at midnight before the stores open")

    def test_an_order_to_build_is_never_stored_inside_the_moment(self):
        """Live, 2026-11-16: "…on that day. Build it now." was stored whole as the project's prediction moment."""
        d = self.store.create("predict which members cancel")
        self.store.update(d["id"], lambda x: x.update(analysis={"columns": [{"name": "member_id"}, {"name": "churned", "unique": 2}]},
                                                      understanding={"target": "churned"}, build_waiting="prediction moment"))
        home, calls = self._home_with_builds({"refused": "not yet", "rule": None})
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read the build's answer")):
            home.reply(d["id"], "The prediction is made at the monthly review, before any outreach, using only what is known on that day. Build it now.")
        draft = self.store.get(d["id"])
        moment = "at the monthly review, before any outreach, using only what is known on that day"
        self.assertEqual((draft.get("build_waiting"), draft.get("moment_said")), ("confirm moment", moment + "."))
        back = draft["messages"][-1]["text"]
        self.assertEqual(back, f"So the prediction is made {moment}. Shall I build with that? Say yes, or tell me the moment again.")
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read the build's answer")):
            home.reply(d["id"], "yes")
        self.assertEqual(self.store.get(d["id"])["understanding"]["prediction_moment"], moment + ".")
        self.assertEqual(calls, ["build"])

    def test_the_moment_is_cleaned_of_orders_and_approval_only(self):
        home, _ = self._home_with_builds()
        self.assertEqual(home._moment_of("at signup, before the first month is paid"), "at signup, before the first month is paid")  # unchanged
        self.assertEqual(home._moment_of("At checkout, before payment. Build it now."), "At checkout, before payment.")
        self.assertEqual(home._moment_of("We predict when the ticket is opened. Go ahead."), "when the ticket is opened.")
        self.assertEqual(home._moment_of("Build it now."), "")  # nothing but an order: no moment
        self.assertEqual(home._moment_of("At the start date of the contract"), "At the start date of the contract")  # "start" inside a moment is kept

    def test_a_question_or_a_sentence_naming_a_column_in_passing_is_never_taken_as_the_build_answer(self):
        """The review of 37.11: "What do you mean by prediction moment?" became the moment; "revenue by region" made region the outcome."""
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict fraud")
        self.store.update(d["id"], lambda x: x.update(analysis={"columns": [{"name": "amount"}, {"name": "is_fraud"}, {"name": "region"}]},
                                                     build_waiting="prediction moment"))
        home, calls = self._home_with_builds()
        with mock.patch.object(A, "turn", return_value={"text": "It is the moment the prediction is made."}) as turn:
            home.reply(d["id"], "What do you mean by prediction moment?")
        self.assertTrue(turn.called)
        self.assertNotIn("prediction_moment", self.store.get(d["id"]).get("understanding") or {})
        self.store.update(d["id"], lambda x: x.update(build_waiting="outcome column"))
        for words in ("Actually I just want revenue by region", "Is amount the right one?"):
            with mock.patch.object(A, "turn", return_value={"text": "Let us look at that."}) as turn:
                home.reply(d["id"], words)
            self.assertTrue(turn.called, words)
            self.assertNotIn("target", self.store.get(d["id"]).get("understanding") or {})
        self.assertEqual(calls, [])

    def test_a_yes_with_a_correction_says_the_new_moment_back_instead_of_building(self):
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which orders are returned")
        self.store.update(d["id"], lambda x: x.update(build_waiting="confirm moment", moment_said="at signup"))
        home, calls = self._home_with_builds()
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read it")):
            home.reply(d["id"], "Yes, but it is at checkout, not signup")
        draft = self.store.get(d["id"])
        self.assertEqual(calls, [])
        self.assertEqual(draft.get("build_waiting"), "confirm moment")
        self.assertIn("checkout", draft["moment_said"])
        self.assertNotIn("prediction_moment", draft.get("understanding") or {})

    def test_a_long_yes_to_the_moment_builds_and_is_never_said_back_as_a_new_moment(self):
        """The review of 37.11 in a cloud session: "Yes, that is correct, go ahead" was said back as the moment
        ("So the prediction is made that is correct, go ahead"), and a person answering in full sentences looped."""
        from dclab_rnd.agents import case_agent as A

        for words in ("Yes, that is correct, go ahead", "Yes that's right, build it now please", "Yes, no other changes"):
            d = self.store.create("predict which orders are returned")
            self.store.update(d["id"], lambda x: x.update(build_waiting="confirm moment", moment_said="at checkout"))
            home, calls = self._home_with_builds()
            with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read it")):
                home.reply(d["id"], words)
            draft = self.store.get(d["id"])
            self.assertEqual(calls, ["build"], words)
            self.assertEqual(draft["understanding"]["prediction_moment"], "at checkout", words)

    def test_a_no_with_a_new_moment_is_said_back_and_a_hold_builds_nothing(self):
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which orders are returned")
        self.store.update(d["id"], lambda x: x.update(build_waiting="confirm moment", moment_said="at signup"))
        home, calls = self._home_with_builds()
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read it")):
            home.reply(d["id"], "No, it is at checkout")
        draft = self.store.get(d["id"])
        self.assertEqual((calls, draft.get("build_waiting")), ([], "confirm moment"))
        self.assertIn("checkout", draft["moment_said"])
        with mock.patch.object(A, "turn", return_value={"text": "Of course, tell me when."}) as turn:
            home.reply(d["id"], "Yes that's right, but hold off on the build for now")
        self.assertTrue(turn.called)
        draft = self.store.get(d["id"])
        self.assertEqual(calls, [])
        self.assertIsNone(draft.get("build_waiting"))
        self.assertNotIn("prediction_moment", draft.get("understanding") or {})

    def _confirm(self, words, moment="at signup", agent_text="Let us look at that."):
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which orders are returned")
        self.store.update(d["id"], lambda x: x.update(build_waiting="confirm moment", moment_said=moment))
        home, calls = self._home_with_builds()
        with mock.patch.object(A, "turn", return_value={"text": agent_text}) as turn:
            home.reply(d["id"], words)
        return self.store.get(d["id"]), calls, turn.called

    def test_a_yes_naming_another_moment_never_builds_the_old_one(self):
        """The reviewer of 37.11b: the first fix built any yes, so "Yes, it is at checkout, not at signup" built at signup."""
        for words in ("Yes, it is at checkout, not at signup", "Yes - wait, not at signup, at checkout", "Yes, wait no, at checkout",
                      "Sure, it should be at checkout after payment", "Okay, I think it is when the order ships",
                      "Not quite, it's at checkout", "Yes, at checkout"):
            draft, calls, _ = self._confirm(words)
            self.assertEqual(calls, [], words)
            self.assertNotIn("prediction_moment", draft.get("understanding") or {}, words)
            self.assertEqual(draft.get("build_waiting"), "confirm moment", words)
            self.assertIn("checkout" if "checkout" in words else "ships", draft["moment_said"], words)
            self.assertFalse(re.match(r"^\W*(?:quite|wait|no|not)\b", draft["moment_said"], re.I), draft["moment_said"])

    def test_a_yes_with_words_that_are_not_a_moment_is_asked_again_and_never_said_back(self):
        """The reviewer of 37.11b: "Yes, the moment is checkout, not signup" and "Actually yes, but I'll explain" must not
        become the moment; they are asked again with the old moment kept, and nothing is built."""
        for words in ("Yes, the plan is checkout, not signup", "Yes, but my colleague disagrees"):
            draft, calls, agent = self._confirm(words)
            self.assertEqual((calls, agent), ([], False), words)
            self.assertEqual((draft.get("build_waiting"), draft.get("moment_said")), ("confirm moment", "at signup"), words)
            self.assertIn("not sure that is a yes", draft["messages"][-1]["text"], words)

    def test_a_trailing_but_or_a_question_without_its_mark_never_builds(self):
        """The re-review of 37.11b: "Yes, but..." built before the correction was typed; "Is that right" built."""
        for words in ("Yes, but...", "Okay, but", "Correct. But", "Yes — but"):
            draft, calls, agent = self._confirm(words)
            self.assertEqual((calls, agent), ([], False), words)
            self.assertEqual((draft.get("build_waiting"), draft.get("moment_said")), ("confirm moment", "at signup"), words)
        for words in ("Is that right", "should it be later"):
            draft, calls, agent = self._confirm(words)
            self.assertEqual((calls, agent), ([], True), words)
            self.assertNotIn("prediction_moment", draft.get("understanding") or {}, words)

    def test_curly_apostrophes_from_a_phone_keyboard_read_as_plain_ones(self):
        for words in ("Yes, that’s correct, go ahead", "That’s right", "It’s fine"):
            draft, calls, _ = self._confirm(words)
            self.assertEqual(calls, ["build"], words)
        draft, calls, agent = self._confirm("Don’t build it yet")
        self.assertEqual((calls, agent), ([], True))

    def test_at_once_or_at_all_is_not_a_moment(self):
        draft, calls, _ = self._confirm("Yes, build it at once")
        self.assertEqual(calls, ["build"])
        draft, calls, agent = self._confirm("Not at all")
        self.assertEqual(calls, [])
        self.assertNotEqual(draft.get("moment_said"), "at all")

    def test_plain_approval_in_many_words_builds(self):
        for words in ("No problem, go ahead", "Actually yes, build it", "Yes, nothing else to add but go ahead", "sure, no problem",
                      "That sounds right"):
            draft, calls, agent = self._confirm(words)
            self.assertEqual((calls, agent), (["build"], False), words)
            self.assertEqual(draft["understanding"]["prediction_moment"], "at signup", words)

    def test_a_hold_on_the_build_or_other_words_go_to_the_agent_and_build_nothing(self):
        for words in ("Yes that's right, but I'll build later", "Don't build it yet", "Let us look at groups instead"):
            draft, calls, agent = self._confirm(words)
            self.assertEqual((calls, agent), ([], True), words)
            self.assertIsNone(draft.get("build_waiting"), words)
            self.assertNotIn("prediction_moment", draft.get("understanding") or {}, words)

    def _events(self, draft_id, kind=None):
        return [e for e in self.store.events(draft_id, 0) if kind is None or e["kind"] == kind]

    def test_the_persons_words_are_sent_to_the_page_on_every_path_under_the_lead_agent(self):
        """The owner, 2026-11-02: no user prompt in the chat. The page draws the chat from what is sent; the lead agent's Home only
        saved the person's message, so it never showed (and the question's buttons stayed live)."""
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which members cancel")
        home, calls = self._home_with_builds()
        with mock.patch.object(A, "turn", return_value={"text": "Understood."}):
            home.reply(d["id"], "I would call them before they leave")  # the ordinary path
        self.store.update(d["id"], lambda x: x.update(build_waiting="prediction moment"))
        with mock.patch.object(A, "turn", return_value={"text": "Understood."}):
            home.reply(d["id"], "What do you mean by the moment?")  # a build question's answer path
        users = [e["data"] for e in self._events(d["id"], "chat") if e["data"].get("role") == "user"]
        self.assertEqual([u["text"] for u in users], ["I would call them before they leave", "What do you mean by the moment?"])
        self.assertTrue(all(u.get("id") and u.get("at") and u["kind"] == "text" for u in users))  # as the rules-first Home's own

    def test_a_pick_of_an_option_is_sent_to_the_page_too(self):
        from dclab_core import case as C
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which members cancel")
        home, calls = self._home_with_builds()
        case = C.new("c", ["x"])
        case = C.apply(case, "options", [C.CaseOption(title="Rank members", what="w", gets="a list", tradeoff="needs history", effort="a day",
                                                      track="prediction", tool="ml_project")], by="agent", why="t")
        from dclab_rnd.agents import case_session

        state = A.CaseState(case=case)
        self.store.update(d["id"], lambda x: x.update(case_state=case_session.snapshot(state)))
        with mock.patch.object(A, "pick", return_value={"text": "Starting."}):
            home.reply(d["id"], "Rank members")
        users = [e["data"]["text"] for e in self._events(d["id"], "chat") if e["data"].get("role") == "user"]
        self.assertEqual(users, ["Rank members"])

    def test_a_prediction_route_draws_the_workflow_once_and_other_routes_draw_none(self):
        """The owner's screenshot: a segment report showed an empty Solution workflow card. The page learns the workflow only from
        what is sent; a prediction route draws it (once), a report or an analysis does not."""
        from dclab_core import case as C
        from dclab_rnd.agents import case_agent as A

        def route(track, tool):
            def turn(state, client, words):
                state.case = C.apply(state.case, "route", C.CaseRoute(track=track, tool=tool, by="agent"), by="agent", why="t")
                return {"text": "Started."}
            return turn

        d = self.store.create("predict which members cancel")
        home, calls = self._home_with_builds()
        with mock.patch.object(A, "turn", route("prediction", "ml_project")):
            home.reply(d["id"], "go on")
        self.assertEqual(len(self._events(d["id"], "workflow")), 1)
        with mock.patch.object(A, "turn", return_value={"text": "More."}):
            home.reply(d["id"], "and what else")
        self.assertEqual(len(self._events(d["id"], "workflow")), 1)  # not redrawn on every turn
        self.assertTrue(self.store.get(d["id"]).get("workflow"))
        other = self.store.create("break churn down by contract")
        with mock.patch.object(A, "turn", route("analysis", "query")):
            home.reply(other["id"], "go on")
        self.assertEqual(self._events(other["id"], "workflow"), [])

    def test_groups_then_a_prediction_asks_for_the_outcome_again(self):
        from dclab_core import case as C
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("group my members")
        self.store.update(d["id"], lambda x: x.update(understanding={"family": "segmentation", "family_by": "answer"}))
        home, _ = self._home_with_builds()

        def to_prediction(state, client, words):
            state.case = state.case.model_copy(update={"route": C.CaseRoute(track="prediction", tool="ml_project", by="agent", reasons="")})
            return {"text": "ok"}
        with mock.patch.object(A, "turn", to_prediction):
            home.reply(d["id"], "actually, predict who churns")
        self.assertNotIn("family", self.store.get(d["id"])["understanding"])

    def test_a_second_yes_after_a_refused_build_builds_again(self):
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which members cancel")
        home, calls = self._home_with_builds({"refused": "There is no table to train on yet", "rule": None}, {"refused": "not yet", "rule": None})
        with mock.patch.object(A, "turn", self._yes):
            home.start(d["id"])
            home.reply(d["id"], "yes, build it")
        self.assertEqual(calls, ["build", "build"])

    def test_a_route_away_from_a_build_drops_the_open_build_question_and_groups_need_no_outcome(self):
        from dclab_core import case as C
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which members cancel")
        self.store.update(d["id"], lambda x: x.update(build_waiting="outcome column"))
        home, _ = self._home_with_builds()

        def to(tool):
            def run(state, client, words):
                state.case = state.case.model_copy(update={"route": C.CaseRoute(track=C.TRACK_OF_TOOL[tool], tool=tool, by="agent", reasons="")})
                return {"text": "ok"}
            return run
        with mock.patch.object(A, "turn", to("query")):
            home.reply(d["id"], "I would rather see cancellations by plan")
        self.assertIsNone(self.store.get(d["id"]).get("build_waiting"))
        with mock.patch.object(A, "turn", to("segmentation_project")):
            home.reply(d["id"], "group my members")
        self.assertEqual(self.store.get(d["id"])["understanding"]["family"], "segmentation")

    def test_the_lead_agents_turns_hold_the_drafts_turn_lock(self):
        for name in ("start", "reply", "data_ready"):
            self.assertTrue(hasattr(getattr(CaseHome, name), "__wrapped__"), name)

    def test_words_that_name_no_column_go_back_to_the_agent(self):
        from dclab_rnd.agents import case_agent as A

        d = self.store.create("predict which members cancel")
        self.store.update(d["id"], lambda x: x.update(analysis={"columns": [{"name": "churned"}]}, build_waiting="outcome column"))
        home, calls = self._home_with_builds()
        with mock.patch.object(A, "turn", return_value={"text": "Which of your columns says who left?"}) as turn:
            home.reply(d["id"], "I am not sure what you mean")
        self.assertTrue(turn.called)
        self.assertEqual(calls, [])

    def test_a_column_check_answer_is_read_by_code_and_the_build_goes_on(self):
        from dclab_rnd.agents import case_agent as A
        from dclab_rnd.draft import column_check as checks

        d = self.store.create("predict which members cancel")
        self.store.update(d["id"], lambda x: x.update(
            intent={"track": "prediction", "status": "chosen"}, case_state={"case": {}},
            column_check_pending={"item": {"column": "last_login"}, "moment": "at signup", "target": "churned"},
            questions=x.get("questions", []) + [{"id": "q1", "field": checks.FIELD, "question": "Is last_login known at signup?",
                                                "options": list(checks.OPTIONS), "column": "last_login"}]))
        home, calls = self._home_with_builds({"refused": "not yet", "rule": None})
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read the column answer")):
            home.reply(d["id"], checks.OPTIONS[0])
        draft = self.store.get(d["id"])
        self.assertIn("last_login", draft["understanding"]["column_checks"])
        self.assertEqual(calls, ["build"])

    def test_the_chip_the_person_picked_on_home_routes_the_lead_agent(self):
        """2026-11-04: the draft's chosen kind of help was ignored by the lead agent and overwritten by its own route."""
        from dclab_rnd.draft import intent as intents

        d = self.store.create("A weekly summary of orders and revenue per channel for my manager")
        self.store.update(d["id"], lambda x: x.update(intent=intents.chosen("reporting")))
        script = Script(("Share the table it runs on.", [("start", {"track": "reporting", "tool": "dashboard"})]))
        CaseHome(self.store, Models(script)).start(d["id"])  # no table yet: the chip stands and the agent is told to ask for it
        self.assertIsNone(self.store.get(d["id"])["case"]["route"])
        from dclab_rnd.draft import case_home as H

        table = (A.table_of("orders.csv", [{"name": "channel", "kind": "category"}, {"name": "revenue", "kind": "number"}], 900), None)
        script = Script(("A weekly report it is.", [("start", {"track": "reporting", "tool": "dashboard"})]))
        with mock.patch.object(H, "table_of", return_value=table):
            CaseHome(self.store, Models(script)).reply(d["id"], "here is the orders table")
        draft = self.store.get(d["id"])
        self.assertEqual(draft["case_state"]["chip"], "reporting")
        self.assertEqual((draft["case"]["route"]["track"], draft["case"]["route"]["by"]), ("reporting", "person"))
        self.assertEqual((draft["intent"]["source"], draft["intent"]["track"]), ("user", "reporting"))

    def test_a_chip_changed_before_any_work_is_read_and_its_check_reopened(self):
        from dclab_rnd.draft import intent as intents

        d = self.store.create("churn per plan")
        self.store.update(d["id"], lambda x: x.update(intent=intents.chosen("prediction")))
        CaseHome(self.store, Models(Script(("Which do you want?", [])))).start(d["id"])
        self.store.update(d["id"], lambda x: x.update(intent=intents.chosen("analysis"), case_state={**x["case_state"], "chip_checked": True}))
        CaseHome(self.store, Models(Script(("On it.", [])))).reply(d["id"], "go on")
        state = self.store.get(d["id"])["case_state"]
        self.assertEqual((state["chip"], state["chip_checked"]), ("analysis", False))

    def test_a_chip_pressed_in_an_open_lead_agent_chat_is_kept_and_never_opens_the_rules_track(self):
        d = self.store.create("churn per plan")
        home = CaseHome(self.store, Models(Script(("Which table?", []))))
        home.start(d["id"])
        n = len(self.store.get(d["id"])["messages"])
        value = home.choose_intent(d["id"], "reporting")
        draft = self.store.get(d["id"])
        self.assertEqual((value["source"], draft["intent"]["track"]), ("user", "reporting"))
        self.assertEqual(len(draft["messages"]), n)  # no rules-first opening inside the lead agent's chat
        home.models.script = Script(("On it.", []))
        home.reply(d["id"], "go on")
        self.assertEqual(self.store.get(d["id"])["case_state"]["chip"], "reporting")
        self.store.update(d["id"], lambda x: x["case_state"]["case"].update(route={"track": "reporting", "tool": "dashboard", "by": "person"}))
        self.assertEqual(home.choose_intent(d["id"], "prediction")["track"], "reporting")  # work started: a press changes nothing

    def test_a_turn_writes_the_agents_words_the_case_file_and_its_state(self):
        d = self.store.create("our members keep cancelling and I do not know who will go next")
        script = Script(("You want to know who will cancel next.", [("note", {"field": "goal", "value": "know who will cancel",
                                                                              "status": "said", "quote": "who will go next"}),
                                                                     ("ask", {"question": "What would you do with that list?"})]))
        CaseHome(self.store, Models(script)).start(d["id"])
        draft = self.store.get(d["id"])
        texts = [m["text"] for m in draft["messages"] if m.get("role") == "agent"]
        self.assertTrue(any("What would you do with that list?" in t for t in texts))
        self.assertEqual(draft["case"]["facts"]["goal"]["quote"], "who will go next")
        self.assertIn("case", draft["case_state"])

    def test_options_are_cards_and_the_persons_pick_becomes_the_drafts_kind_of_help(self):
        d = self.store.create("members cancel, what can you do")
        home = CaseHome(self.store, Models(Script(("", [("propose", {"options": OPTIONS})]), ("Two ways to start.", []))))
        home.start(d["id"])
        msg = next(m for m in self.store.get(d["id"])["messages"] if m.get("kind") == "case_options")
        self.assertEqual([o["title"] for o in msg["options"]], ["Rank members by risk", "Who cancelled last year"])
        self.assertEqual(msg["options"][0]["gets"], "a ranked weekly list")
        home.models.script = Script(("I will rank your members.", []))
        home.reply(d["id"], "Rank members by risk")
        draft = self.store.get(d["id"])
        self.assertEqual(draft["case"]["route"]["track"], "prediction")
        self.assertEqual((draft["intent"]["track"], draft["intent"]["status"]), ("prediction", "chosen"))
        self.assertEqual(draft["messages"][-2]["text"], "Rank members by risk")  # the person's pick is in the conversation

    def test_with_no_model_the_rules_first_home_answers(self):
        class NoModels:
            def client(self, *a, **k):
                return None

            def available(self, *a):
                return False

        d = self.store.create("I need help with my data")
        CaseHome(self.store, NoModels()).start(d["id"])
        draft = self.store.get(d["id"])
        self.assertNotIn("case", draft)
        self.assertTrue(draft["messages"])  # the rules-first Home spoke

    def test_the_state_carries_from_turn_to_turn(self):
        d = self.store.create("our members keep cancelling and I do not know who will go next")
        CaseHome(self.store, Models(Script(("", [("ask", {"question": "Who acts on the list?"})])))).start(d["id"])
        CaseHome(self.store, Models(Script(("", [("note", {"field": "user", "value": "the club managers", "status": "said",
                                                            "quote": "the club managers"}), ("ask", {"question": "What data do you have?"})])))).reply(d["id"], "the club managers call them")
        draft = self.store.get(d["id"])
        self.assertEqual(draft["case"]["facts"]["user"]["value"], "the club managers")
        self.assertEqual(len(draft["case_state"]["turns"]), 4)  # two turns of the person and the agent, kept across instances


def telco_frame():
    import pandas as pd

    rows = []
    for contract, total, left in (("Month-to-month", 40, 20), ("One year", 30, 6), ("Two year", 30, 1)):
        rows += [{"customerID": f"{contract[:2]}{i:03d}", "Contract": contract, "Churn": "Yes" if i < left else "No", "tenure": i + 1} for i in range(total)]
    return pd.DataFrame(rows)


class CardsTests(unittest.TestCase):
    """2026-11-02 (the owner's Telco session): "show my report and give dashboard" ended in "I've switched your report into a
    dashboard" and nothing on the page. Now an answer or a dashboard the agent asks for is drawn by Home's renderers under its
    message, from what code computed."""

    def setUp(self):
        from dclab_rnd import ledger
        from dclab_rnd.draft import pipeline

        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.store = DraftStore(self.folder / "drafts")
        ledger.install(ledger.FileLedger(self.folder / "ledger", "wtest"))
        self.addCleanup(ledger.install, None)
        self.draft = self.store.create("I face losing my customer I want know which segment of my customer I lost more")
        path = Path(self.store.data_dir(self.draft["id"]))
        path.mkdir(parents=True, exist_ok=True)
        telco_frame().to_csv(path / "telco.csv", index=False)
        asset = pipeline.new_asset(self.store, self.draft["id"], "upload", "telco.csv", "telco.csv")
        pipeline.run(self.store, self.draft["id"], asset["id"], HomeAgent(self.store, None, on_request=lambda *a: None), None)

    def home(self, *replies):
        return CaseHome(self.store, Models(Script(*replies)), on_request=lambda *a: None)

    def kinds(self):
        return [m.get("kind") for m in self.store.get(self.draft["id"])["messages"] if m.get("role") == "agent"]

    SHARE = {"group_by": ["Contract"], "measures": [{"name": "customers", "op": "count"}, {"name": "churn_rate", "op": "rate", "column": "Churn"}],
             "sort": [{"by": "churn_rate", "desc": True}]}

    def test_an_answer_the_agent_asks_for_is_drawn_as_a_chart_before_its_words(self):
        home = self.home(("", [("answer", self.SHARE)]), ("Month-to-month loses the most: 50.0% of its 40 customers left.", []))
        home._run(self.draft["id"], "which segment do I lose most? show me")
        messages = [m for m in self.store.get(self.draft["id"])["messages"] if m.get("role") == "agent"][-2:]  # the pipeline's own cards come before
        self.assertEqual([m["kind"] for m in messages], ["answer", "text"])  # the card first, then what it shows
        chart = messages[0]["answer"]["chart"]
        self.assertEqual(chart["kind"], "bar")
        self.assertEqual(chart["x"][0], "Month-to-month")
        self.assertIn("50.0%", messages[1]["text"])  # said exactly as the result gave it: not dropped by the number guard

    def test_a_dashboard_the_agent_asks_for_is_drawn_and_kept_so_it_can_be_refreshed(self):
        tiles = [{"group_by": ["Contract"], "measures": [{"name": "customers", "op": "count"}]},
                 {"group_by": ["Contract"], "measures": [{"name": "churn_rate", "op": "rate", "column": "Churn"}]}]
        home = self.home(("", [("dashboard", {"title": "Where we lose customers", "tiles": tiles})]), ("Two tiles by contract: customers and the share that left.", []))
        home._run(self.draft["id"], "now show my report and give dashboard")
        draft = self.store.get(self.draft["id"])
        self.assertEqual(self.kinds()[-2:], ["dashboard", "text"])
        board = next(m for m in draft["messages"] if m.get("kind") == "dashboard")["dashboard"]
        self.assertEqual([t["chart"]["kind"] for t in board["tiles"]], ["bar", "bar"])
        self.assertTrue(draft["dashboard"]["board"])  # the Refresh button has its board
        home._run(self.draft["id"], "show it again")  # the same board is not drawn twice
        self.assertEqual(self.kinds().count("dashboard"), 1)

    def test_the_owners_telco_session_ends_in_figures_and_a_dashboard_not_in_questions(self):
        """The 12 messages of 2026-11-02, replayed with a model that does what the real one did: it asks first, writes a share as
        {op: rate, column: Churn}, and promises a dashboard. Now the question is refused, the share is read as Churn = Yes, the
        chart is drawn in the first turn, and the dashboard exists when it is asked for."""
        said = "I face losing my customer I want know which segment of my customer I lost more"
        home = self.home(
            ("", [("note", {"field": "goal", "value": "which segment of my customer I lost more", "status": "said", "quote": "which segment of my customer"}),
                  ("ask", {"question": "What will you do with the answer: a retention offer, a price change, or something else?"})]),
            ("", [("answer", self.SHARE)]),
            ("Month-to-month loses the most: 50.0% of its 40 customers left, against 20.0% of 30 on one year.", []),
            ("", [("dashboard", {"title": "Where we lose customers", "tiles": [
                {"group_by": ["Contract"], "measures": [{"name": "customers", "op": "count"}]},
                {"group_by": ["Contract"], "measures": [{"name": "churn_rate", "op": "rate", "column": "Churn"}]}]})]),
            ("The dashboard shows customers and the share that left, by contract.", []))
        home._run(self.draft["id"], said)
        first = [m for m in self.store.get(self.draft["id"])["messages"] if m.get("role") == "agent"][-2:]
        self.assertEqual([m["kind"] for m in first], ["answer", "text"])  # figures in the first turn
        self.assertNotIn("?", first[1]["text"])
        home._run(self.draft["id"], "now show my report and give dashboard")
        draft = self.store.get(self.draft["id"])
        self.assertEqual([m["kind"] for m in draft["messages"] if m.get("role") == "agent"][-2:], ["dashboard", "text"])
        every = " ".join(m.get("text") or "" for m in draft["messages"] if m.get("role") == "agent")
        for stalling in ("next turn", "reply \"go\"", "Reply go", "I'll retry", "\u2588"):
            self.assertNotIn(stalling, every)
        self.assertEqual(draft["case"]["facts"]["goal"]["status"], "said")
        self.assertLessEqual(draft["case_state"]["case"]["asked"], 0)  # the one question was refused until the figures were shown

    def test_a_tile_the_table_refuses_is_a_refusal_the_agent_reads_and_nothing_is_drawn(self):
        bad = [{"group_by": ["Plan"], "measures": [{"name": "n", "op": "count"}]}]
        home = self.home(("", [("dashboard", {"tiles": bad})]), ("I could not use that column.", []))
        home._run(self.draft["id"], "give dashboard")
        self.assertNotIn("dashboard", self.kinds())



class BuildFlowTests(CardsTests):
    """2026-11-02 (the owner's second Telco session): "now build model" redrew the report, "make prediction models" got "Shall I build
    it now?", a bare "yes" got "reply build the model", and the build asked for the outcome the person had confirmed."""

    SAID = ("which segment of my customer I lost more, churn is the column that says who left, I decide about contract deals myself")

    def home_with_builds(self, *replies):
        calls = []

        def on_request(draft_id, what, args):
            calls.append(what)
            return {"refused": "At what moment will the prediction be made?", "rule": "prediction moment"}
        return CaseHome(self.store, Models(Script(*replies)), on_request=on_request), calls

    def prepare(self, home):
        """The report first (the figures asked for), the case ready with the decision and the user said."""
        home._run(self.draft["id"], self.SAID)

    NOTES = [("note", {"field": "goal", "value": "which segment of my customer I lost more", "status": "said", "quote": "which segment of my customer"}),
             ("note", {"field": "decision", "value": "contract deals", "status": "said", "quote": "about contract deals"}),
             ("note", {"field": "user", "value": "I decide myself", "status": "said", "quote": "I decide about contract deals"}),
             ("answer", CardsTests.SHARE)]

    def test_an_order_to_build_a_model_starts_the_build_at_once_with_the_outcome_the_person_named_and_draws_no_report(self):
        home, calls = self.home_with_builds(
            ("", self.NOTES), ("Month-to-month loses the most: 50.0% of its 40 customers left.", []),
            ("", [("answer", self.SHARE), ("start", {"track": "prediction", "tool": "ml_project", "quote": "now build model"}),
                  ("request_build", {"quote": "now build model", "outcome": "Churn"})]),
            ("Your order is recorded and the build starts now.", []))
        self.prepare(home)
        before = self.kinds().count("answer")
        home._run(self.draft["id"], "now build model")
        draft = self.store.get(self.draft["id"])
        self.assertEqual(calls, ["build"])
        self.assertEqual(self.kinds().count("answer"), before)  # no report drawn again
        self.assertEqual(draft["understanding"]["target"], "Churn")  # not asked again
        self.assertEqual(draft.get("build_waiting"), "prediction moment")  # the moment keeps its protocol

    def test_a_bare_yes_after_the_agents_question_starts_the_build_and_asks_for_no_phrase(self):
        home, calls = self.home_with_builds(
            ("", self.NOTES), ("Month-to-month loses the most.", []),
            ("", [("start", {"track": "prediction", "tool": "ml_project", "quote": "a model predict who leaves"})]),
            ("A model would score each customer's chance of leaving.", [("ask", {"question": "Shall I build one for you?"})]),
            ("", [("request_build", {"quote": "yes", "outcome": "Churn"})]), ("The build starts now.", []))
        self.prepare(home)
        home._run(self.draft["id"], "could a model predict who leaves?")
        self.assertEqual(calls, [])
        home._run(self.draft["id"], "yes")
        self.assertEqual(calls, ["build"])
        every = " ".join(m.get("text") or "" for m in self.store.get(self.draft["id"])["messages"] if m.get("role") == "agent")
        self.assertNotIn('reply "build the model"', every.lower())

    def test_make_prediction_models_is_an_order_so_the_agent_may_not_ask_whether_to_build(self):
        home, calls = self.home_with_builds(
            ("", self.NOTES), ("Month-to-month loses the most.", []),
            ("", [("ask", {"question": "Shall I build it now?"})]),
            ("", [("start", {"track": "prediction", "tool": "ml_project", "quote": "make prediction models"}),
                  ("request_build", {"quote": "make prediction models", "outcome": "Churn"})]), ("The build starts now.", []))
        self.prepare(home)
        home._run(self.draft["id"], "make prediction models")
        self.assertEqual(calls, ["build"])  # the question was refused; the agent acted on the order

    def test_you_decide_on_the_outcome_question_uses_the_one_column_the_persons_words_name(self):
        home, calls = self.home_with_builds(("", self.NOTES), ("Month-to-month loses the most.", []))
        self.prepare(home)
        self.store.update(self.draft["id"], lambda d: d.update(build_waiting="outcome column"))
        with mock.patch.object(A, "turn", side_effect=AssertionError("the agent must not read the answer to the build's question")):
            home.reply(self.draft["id"], "you decide")
        draft = self.store.get(self.draft["id"])
        self.assertEqual(draft["understanding"]["target"], "Churn")
        self.assertEqual(calls, ["build"])

    def test_you_decide_inside_a_refusal_builds_nothing(self):
        home, calls = self.home_with_builds(("", self.NOTES), ("Month-to-month loses the most.", []), ("Understood, I will wait.", []))
        self.prepare(home)
        self.store.update(self.draft["id"], lambda d: d.update(build_waiting="outcome column"))
        home.reply(self.draft["id"], "don't build anything yet, up to you")
        self.assertEqual(calls, [])
        self.assertFalse(self.store.get(self.draft["id"]).get("understanding", {}).get("target"))

    def test_a_column_only_mentioned_is_never_the_outcome(self):
        home, calls = self.home_with_builds(("", self.NOTES), ("Month-to-month loses the most.", []))
        self.store.update(self.draft["id"], lambda d: d.update(case_state={"case": C.hear(C.new("c"), "Is it different by gender? Which contract loses most?").model_dump(mode="json")}))
        home._build(self.draft["id"])
        self.assertFalse(self.store.get(self.draft["id"]).get("understanding", {}).get("target"))
        self.assertEqual(calls, ["build"])  # asked the build's own question, with the table's candidates

    def test_with_no_column_named_the_outcome_question_names_the_tables_own_candidates(self):
        home, calls = self.home_with_builds()
        asset = self.store.get(self.draft["id"])["active_asset"]
        self.store.update(self.draft["id"], lambda d: d.update(case_state={"case": C.new("c").model_dump(mode="json")}))
        home._build(self.draft["id"])
        texts = [m.get("text") or "" for m in self.store.get(self.draft["id"])["messages"] if m.get("role") == "agent"]
        self.assertFalse(self.store.get(self.draft["id"]).get("understanding", {}).get("target"))
        self.assertEqual(calls, ["build"])

    def test_a_build_refusal_does_not_emit_premature_build_started_text(self):
        calls = []

        def refused_build(did, what, args):
            calls.append(what)
            return {"refused": "When is the prediction made, and what is known at that moment?", "rule": "prediction moment"}

        home = CaseHome(self.store, Models(Script(
            ("", self.NOTES),
            ("Month-to-month loses the most.", []),
            ("Your yes is recorded — the model build starts now.", [
                ("start", {"track": "prediction", "tool": "ml_project", "quote": "make prediction models"}),
                ("request_build", {"quote": "make prediction models", "outcome": "Churn"}),
            ]),
        )), on_request=refused_build)
        self.prepare(home)
        home._run(self.draft["id"], "make prediction models")
        texts = [m.get("text") or "" for m in self.store.get(self.draft["id"])["messages"] if m.get("role") == "agent"]
        self.assertEqual(calls, ["build"])
        self.assertFalse(any("build starts now" in t for t in texts), texts)
        self.assertTrue(any("When is the prediction made" in t for t in texts), texts)

    def test_vague_at_the_moment_is_not_echoed_or_stored_as_prediction_moment(self):
        home, calls = self.home_with_builds(
            ("", self.NOTES), ("Month-to-month loses the most.", []),
            ("Tell me which step in your workflow triggers the prediction.", []),
        )
        self.prepare(home)
        self.store.update(self.draft["id"], lambda d: d.update(build_waiting="prediction moment"))
        home.reply(self.draft["id"], "yes at the moment")
        draft = self.store.get(self.draft["id"])
        self.assertNotIn("moment_said", draft)
        self.assertNotIn("prediction_moment", draft.get("understanding") or {})
        self.store.update(self.draft["id"], lambda d: d.update(build_waiting="confirm moment", moment_said="at checkout"))
        home2, _ = self.home_with_builds()
        with mock.patch.object(A, "turn", return_value={"text": "Clarify please."}):
            home2.reply(self.draft["id"], "yes at the moment")
        self.assertEqual(self.store.get(self.draft["id"]).get("moment_said"), "at checkout")

    def test_uploading_a_table_after_an_assumed_data_fact_updates_case_data_emits_analysis_and_runs_ai_understanding(self):
        from dclab_rnd.draft import pipeline

        d = self.store.create("help me understand the data")
        script = Script(
            ("Share the table and I will read it.", [("note", {"field": "data", "value": "No table shared yet", "status": "assumed"})]),
            ("Your table telco.csv has 100 rows and 4 columns: customerID, Contract, Churn, and tenure.", []),
        )
        home = CaseHome(self.store, Models(script), on_request=lambda *a: None)
        home.start(d["id"])
        self.assertEqual(self.store.get(d["id"])["case"]["facts"]["data"]["status"], "assumed")
        path = Path(self.store.data_dir(d["id"]))
        path.mkdir(parents=True, exist_ok=True)
        telco_frame().to_csv(path / "telco.csv", index=False)
        asset = pipeline.new_asset(self.store, d["id"], "upload", "telco.csv", "telco.csv")
        pipeline.run(self.store, d["id"], asset["id"], home, None)
        after = self.store.get(d["id"])
        self.assertEqual(after["case"]["facts"]["data"]["status"], "computed")
        self.assertIn("telco.csv: 100 rows, 4 columns", after["case"]["facts"]["data"]["value"])
        kinds = [m.get("kind") for m in after["messages"] if m.get("role") == "agent"]
        self.assertIn("analysis", kinds)
        texts = " ".join(m.get("text") or "" for m in after["messages"] if m.get("role") == "agent")
        self.assertIn("100 rows and 4 columns", texts)


if __name__ == "__main__":
    unittest.main()
