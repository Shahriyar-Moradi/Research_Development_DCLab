"""Packages 19.2 and 19.3: the studio records every session in one log. One flow through the real API, from the
problem's first sentence on Home to a stage run in the worker and a question to the project's agent, comes back as
one ordered timeline of one visit, every event carrying the ids it should; a second browser is a second visit; an
event the contract refuses is dropped without stopping the person's work; a model's prompt and reply are kept only
when the workspace keeps them. The same test runs on PostgreSQL under ``make test-pg``."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    import pandas as pd
    from fastapi.testclient import TestClient

    from dclab_core import experience as contract
    from dclab_rnd import experience
    from dclab_rnd.agentic.server import VISIT_COOKIE, create_app
    from tests.test_draft_flow import wait
except ImportError as error:  # the agent environment has no pandas
    MISSING = str(error)
else:
    MISSING = ""

PROBLEM = "Predict which orders arrive late, at the moment the order is placed"


def orders(n=400, seed=0):
    rng = np.random.default_rng(seed)
    distance = rng.uniform(0.5, 12, n)
    return pd.DataFrame({"order_id": np.arange(10_000, 10_000 + n), "created_at": pd.date_range("2025-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M"),
                         "distance_km": distance.round(2), "fare": (20 + distance * 3 + rng.normal(0, 2, n)).round(1),
                         "late": (rng.random(n) < 0.15 + 0.04 * distance).astype(int)})


# Every route that changes state, and what it leaves in the record (19.3). A route added to the API without a line here
# fails `test_every_write_route_says_what_it_records`: each one is a decision, never an omission.
EVENTS, NONE = "events", "none"
WRITE_ROUTES = {
    "POST /api/drafts": (EVENTS, ["draft.created"]),
    "POST /api/drafts/{draft_id}/map": (EVENTS, ["graph.move"]),  # 24.2: drawing it again (redraw true) is a move; the first drawing is kept without one, as a map.size decision in the ledger
    "POST /api/drafts/{draft_id}/map/edit": (EVENTS, ["graph.move"]),  # 24.2: a person's add, remove, merge or confirm, allowed or refused with its checks
    "POST /api/ledger/blind/{record_id}": (NONE, "a blind label is the ledger's own record (decision_label), not a session event"),
    "POST /api/projects/{project_id}/disagreements/{record_id}": (NONE, "29.10: a person's answer to a note is the ledger's own record (an exposed decision_label naming what was shown)"),
    "POST /api/feedback": (EVENTS, ["feedback.given"]),
    "PUT /api/consent": (EVENTS, ["decision.accepted"]),  # the switch, audited as a policy
    "PUT /api/twin/settings": (EVENTS, ["decision.accepted"]),  # 25.4: the owner's switch for Claude beside the system, audited as a policy
    "PUT /api/team/settings": (EVENTS, ["decision.accepted"]),  # 28.8: the team's switch and budgets, audited as a policy
    "PUT /api/team-brains/{role}": (EVENTS, ["decision.accepted"]),  # B1: a team role's brain, audited as routing (point routing:team_brain:<role>)
    "POST /api/drafts/{draft_id}/twin/messages": (EVENTS, ["chat.person"]),  # 25.4: a message to Claude alone (surface twin); Claude's lane is the twin folder
    "POST /api/drafts/{draft_id}/twin/pick": (EVENTS, ["decision.accepted"]),  # 25.5: the person's pick between the two answers (point twin.pick)
    "PUT /api/projects/{project_id}/brief": (EVENTS, ["decision.accepted"]),  # 30.14: the person's Solution Brief (point solution.brief); signing is the gate's approval
    "POST /api/drafts/{draft_id}/fit/accept": (EVENTS, ["decision.accepted"]),  # 30.13: the person accepts G2's card edits (point data.fit_verdict)
    "POST /api/drafts/{draft_id}/understanding": (EVENTS, ["chat.person"]),  # 25.5: a correction in the person's words, a message of the conversation
    "POST /api/drafts/{draft_id}/twin/budget": (EVENTS, ["decision.accepted"]),  # 25.10: a draft's Claude budget raised, audited
    "PUT /api/workspace/budgets/{user_id}": (EVENTS, ["decision.accepted"]),  # 25.10: one person's monthly limit set by the owner, audited
    "POST /api/projects/{project_id}/twin": (EVENTS, ["job.started", "run.recorded"]),  # 25.6: a twin run of the project as a job
    "PATCH /api/drafts/{draft_id}": (EVENTS, ["draft.edited"]),
    "DELETE /api/drafts/{draft_id}": (NONE, "the deletion is audited (its tombstone) and what the draft left is removed from the record (19.10)"),
    # the few-shot page (2026-12-07): the upload is an audited data import (data.uploaded, source "fewshot"); the start
    # queues a job (job.started when the worker takes it); a deletion is audited (its tombstone) and removes the run's folder
    "PUT /api/fewshot/runs": (EVENTS, ["data.uploaded"]),
    "POST /api/fewshot/runs/{run_id}/start": (EVENTS, ["job.started"]),
    "DELETE /api/fewshot/runs/{run_id}": (NONE, "the deletion is audited (its tombstone, move delete_fewshot_run) and the run's folder is removed"),
    "PUT /api/drafts/{draft_id}/data": (EVENTS, ["data.uploaded", "data.cleaned", "data.analysed", "run.recorded"]),  # a label file: no analysis of its own
    "POST /api/drafts/{draft_id}/data/sample": (EVENTS, ["data.uploaded"]),
    "POST /api/drafts/{draft_id}/data/from-draft": (EVENTS, ["data.uploaded"]),  # 21.3: another draft's table, brought here
    "POST /api/drafts/{draft_id}/data/synthetic": (EVENTS, ["data.uploaded"]),
    "POST /api/drafts/{draft_id}/data/kaggle": (EVENTS, ["data.uploaded"]),
    "POST /api/drafts/{draft_id}/data/hf": (EVENTS, ["data.uploaded"]),
    "POST /api/drafts/{draft_id}/data/database": (EVENTS, ["data.uploaded"]),
    "POST /api/drafts/{draft_id}/data/cloud": (EVENTS, ["data.uploaded"]),
    "POST /api/drafts/{draft_id}/messages": (EVENTS, ["chat.person", "chat.agent"]),
    "POST /api/drafts/{draft_id}/no-data-solution": (EVENTS, ["chat.agent"]),  # 22ad1bf8: the no-data blueprint (or the note that nothing to predict was named) is a message of the conversation
    "POST /api/projects/{project_id}/task-plan/confirm": (EVENTS, ["graph.move"]),  # 6b9e9af3: the owner's clarification of a recorded task plan, audited as the move confirm_catalog_owner
    "POST /api/projects/{project_id}/notebook/run": (NONE, "a cell's run is kept whole in the workspace's code runs (code, what it printed, its error, its pictures, who ran it): the store's code-run records, not a session event"),
    "POST /api/projects/{project_id}/notebook/cells": (NONE, "a cell the person wrote is kept on the project; its run is kept whole in the workspace's code runs, which is where its content is recorded"),
    "DELETE /api/projects/{project_id}/notebook/cells/{cell_id}": (NONE, "a cell taken out of the notebook; every run of it stays whole in the workspace's code runs, which is where its content is recorded"),
    "POST /api/projects/{project_id}/data-value": (EVENTS, ["decision.proposed"]),  # 34.13: would more rows help, the rule's answer proposed
    "POST /api/projects/{project_id}/decision/what-if": (EVENTS, ["decision.proposed"]),  # 34.4: a what-if asked, the decision core's answer
    "POST /api/projects/{project_id}/retrain": (EVENTS, ["decision.proposed"]),  # 34.11: a challenger compared, the rule's promote or keep
    "POST /api/projects/{project_id}/collect-next": (EVENTS, ["decision.proposed"]),  # 34.14: what to collect next, the rule's advice
    "PUT /api/projects/{project_id}/newer-rows/{name}": (NONE, "34.11: newer labelled rows kept beside the project for a comparison; the comparison that reads them is the recorded decision"),
    "POST /api/projects/{project_id}/improve": (NONE, "a job (its state is the job table); its ways are the project's improvements record and a report in its chat"),
    "POST /api/projects/{project_id}/improve/adopt": (NONE, "the person's choice of a way is kept on the project (adopted_improvement) and used by the next final run, which is recorded as a run"),
    "POST /api/projects/{project_id}/notebook/restart": (NONE, "a kernel restart changes no project data: the next run of a cell is a code run, and the person's click is a ui.action of the visit"),
    "POST /api/projects/{project_id}/notebook/write": (NONE, "the model's request and reply are the gateway's model.request (the purpose notebook_cell); the proposal is kept on the project with the person's answer"),
    "POST /api/projects/{project_id}/notebook/cells/{cell_id}/answer": (NONE, "a person's accept or reject of the agent's cell is a correction in the ledger (what notebook_cell, the proposal before, the answer after)"),
    "POST /api/drafts/{draft_id}/data/synthetic/design": (EVENTS, ["chat.person", "chat.agent"]),  # 2026-10-20: the person's description and the design shown, as chat messages; nothing is created
    "POST /api/drafts/{draft_id}/pack": (NONE, "the pack is in the draft and in the next solution.proposed's kind; no kind of its own yet"),
    "POST /api/drafts/{draft_id}/solution/proposal": (EVENTS, ["solution.proposed"]),
    "PUT /api/drafts/{draft_id}/solution": (EVENTS, ["solution.saved"]),
    "PUT /api/drafts/{draft_id}/settings": (EVENTS, ["decision.accepted"]),
    "POST /api/drafts/{draft_id}/build": (EVENTS, ["draft.built"]),  # or draft.refused, for a list of cases alone
    "POST /api/drafts/{draft_id}/team": (EVENTS, ["team.handoff", "team.interrupt"]),  # 28.8: the walk's hand-offs and pauses (team.recorded at its end)
    "POST /api/projects/{project_id}/team": (EVENTS, ["team.handoff", "team.interrupt"]),  # 28.8: the solution team's
    "POST /api/drafts/{draft_id}/build/run": (EVENTS, ["draft.built", "chat.agent"]),  # 25.13: the build, and the task DCLab wrote for its agent (never the person's words)
    "POST /api/projects": (NONE, "an empty project; its data, solution and stages are events"),
    "PATCH /api/projects/{project_id}": (EVENTS, ["decision.accepted"]),  # settings, gates, the opt-in; a name or a goal leaves none
    "DELETE /api/projects/{project_id}": (NONE, "the deletion is audited (its tombstone) and the project's events are removed (19.10)"),
    "DELETE /api/experience/sessions/{visit}": (NONE, "the session's events are removed; the audit keeps its tombstone (19.10)"),
    "POST /api/experience/ui": (EVENTS, ["ui.page_viewed", "ui.action", "ui.upload_started", "ui.upload_finished", "ui.error_shown"]),  # 23.2: the browser's own events, as the person
    "POST /api/projects/{project_id}/outcome": (EVENTS, ["outcome.observed"]),  # 23.5: a business number, as the outcome of every decision
    "PUT /api/projects/{project_id}/data": (EVENTS, ["data.uploaded"]),
    "PUT /api/projects/{project_id}/tables/{name}": (EVENTS, ["data.uploaded"]),  # 16.15 C: a related table, its audit row a data import
    "POST /api/projects/{project_id}/pipeline/rerun": (EVENTS, ["job.started", "run.recorded"]),  # 20.8: a step rerun as a job
    "POST /api/projects/{project_id}/programme/run": (EVENTS, ["graph.move", "job.started"]),  # 24.5: the move run_programme, then the programme as a job; its record kinds are package 24.7's
    "POST /api/projects/{project_id}/programme/drop": (EVENTS, ["graph.move"]),  # 24.5: the move drop_leaf, allowed or refused with its checks
    "POST /api/decide": (NONE, "a question answered from a state: nothing is decided or kept"),
    "POST /api/decide/choose": (NONE, "a person's answer is the decision ledger's own record and label, not a session event"),
    "POST /api/ledger/routing": (NONE, "a decision point's routing is the workspace's routing document and its audit row, not a session event"),
    "POST /api/projects/{project_id}/data/sample": (EVENTS, ["data.uploaded"]),
    "PUT /api/projects/{project_id}/solution": (EVENTS, ["graph.move", "solution.saved"]),
    "POST /api/projects/{project_id}/solution/proposal": (NONE, "the project page's audit is shown, not saved: the saved solution is the event"),
    "POST /api/projects/{project_id}/stages/{stage}/run": (EVENTS, ["job.started", "stage.started", "stage.finished", "run.recorded", "job.stopped"]),
    "POST /api/projects/{project_id}/run": (EVENTS, ["job.started", "stage.started", "stage.finished", "run.recorded", "job.stopped"]),
    "POST /api/projects/{project_id}/stages/{stage}/approve": (EVENTS, ["graph.move", "stage.approved"]),
    "POST /api/projects/{project_id}/approvals": (EVENTS, ["decision.accepted"]),
    "POST /api/projects/{project_id}/review": (EVENTS, ["graph.move"]),  # 20.7: confirmed alerts become labels, audited as a move
    "POST /api/projects/{project_id}/ask": (EVENTS, ["chat.person", "chat.agent"]),
    "POST /api/projects/{project_id}/graph/check": (NONE, "reads whether a move would be allowed; changes nothing"),
    "POST /api/projects/{project_id}/lessons": (NONE, "proposes lessons for review; the review is the event"),
    "POST /api/projects/{project_id}/review/fixes": (NONE, "a notebook review's fixes, written by a model: its model.request is the event"),
    "DELETE /api/projects/{project_id}/memory/{note_id}": (EVENTS, ["decision.overridden"]),
    "POST /api/lessons/{lesson_id}/review": (EVENTS, ["decision.accepted"]),
    "POST /api/memory/{item_id}/correct": (EVENTS, ["memory.written", "memory.retired"]),  # 35.3: the correction, and a stored item retired
    "POST /api/memory/{item_id}/review": (EVENTS, ["memory.written", "memory.retired"]),  # 35.3: accepted or edited; rejected or replaced
    "POST /api/memory/proposals": (EVENTS, ["memory.proposed"]),  # 35.3: a preference proposed; nothing when the words state none
    "POST /api/memory/{item_id}/retire": (EVENTS, ["memory.retired"]),  # 35.7: a person retires a stored line, no replacement
    "POST /api/datasets/failures/{candidate_id}/review": (NONE, "19.12: the owner's verdict on a failure candidate, kept in "
                                                              "datasets/failures/reviews.json for the next build and in the audit trail"),
    "POST /api/drafts/{draft_id}/intent": (NONE, "H2: the person's choice of the kind of help is a label of the request.intent decision in the "
                                                  "decision ledger (draft/capture.intent_chosen), not an event of its own"),
    "POST /api/drafts/{draft_id}/answers/{n}/save": (EVENTS, ["track.outcome"]),  # 36.2: the person's keep or let-go, when the verdict changes
    "POST /api/drafts/{draft_id}/answers/{n}/edit": (EVENTS, ["track.outcome"]),  # 36.2: a changed answer, when the verdict changes
    "POST /api/drafts/{draft_id}/brief": (NONE, "H4: the person corrects one field of what DCLab understood for this kind of help; "
                                                "kept on the draft's track brief with source user, no session event of its own"),
    "POST /api/drafts/{draft_id}/dashboard/refresh": (NONE, "H10: the tiles computed again on the table now, recorded as the agent's "
                                                            "refresh_dashboard step; 36.2: a refresh is no verdict, so no track.outcome"),
    "POST /api/intern/sessions": (EVENTS, ["chat.person", "agent.step", "chat.agent"]),
    "POST /api/intern/sessions/{session_id}/message": (EVENTS, ["chat.person", "chat.agent"]),
    "DELETE /api/intern/sessions/{session_id}": (NONE, "the session's events stay until retention (19.6)"),
    "POST /api/jobs/{job_id}/stop": (EVENTS, ["job.stopped"]),
    "POST /api/jobs/{job_id}/retry": (EVENTS, ["job.started", "job.stopped"]),
    "POST /api/models/routing": (EVENTS, ["decision.accepted"]),
    "POST /api/evidence/ask": (NONE, "a search of the evidence library; changes nothing"),
    "POST /api/connectors/kaggle/search": (NONE, "a search; changes nothing"),
    "POST /api/runs": (NONE, "the legacy research campaign: its own ledger (research.sqlite3)"),
    "POST /api/runs/{run_id}/pause": (NONE, "the legacy research campaign"),
    "POST /api/runs/{run_id}/resume": (NONE, "the legacy research campaign"),
    "POST /api/auth/password": (NONE, "account administration: audited (sign_in, role_change), not a step of solving"),
    "POST /api/auth/signout": (NONE, "account administration"),
    "POST /api/admin/signin": (NONE, "the Admin area's own sign-in: audited (kind admin), not a step of solving"),
    "POST /api/admin/signout": (NONE, "the Admin area's own sign-out: audited (kind admin)"),
    "POST /api/admin/password": (NONE, "the Admin area's password change: audited (kind admin)"),
    "POST /api/admin/control": (NONE, "the owner's control switches: audited (kind admin), not a step of solving"),
    "POST /api/admin/control/resume-models": (NONE, "the owner's control: audited (kind admin)"),
    "POST /api/admin/control/stop-jobs": (NONE, "the owner's control: audited (kind admin); each job's stop is its own event"),
    "POST /api/auth/tokens": (NONE, "account administration"),
    "DELETE /api/auth/tokens/{token_id}": (NONE, "account administration"),
    "POST /api/auth/workspace": (NONE, "the next request's workspace; its events are that workspace's"),
    "POST /api/workspace/members": (NONE, "account administration"),
    "PATCH /api/workspace/members/{user_id}": (NONE, "account administration"),
    "DELETE /api/workspace/members/{user_id}": (NONE, "account administration"),
    # 2026-11-20: the problem-memory, team and pricing routes (their events are the memory store's, the audit is beside them)
    "POST /api/projects/{project_id}/problems": (EVENTS, ["decision.accepted"]),  # memory scope: the problem made, a problem.created decision
    "POST /api/projects/{project_id}/memory/base": (EVENTS, ["memory.written", "memory.proposed", "memory.retired", "decision.refused"]),  # a fact written or proposed, the one it replaces retired; a stale revision refused
    "POST /api/projects/{project_id}/memory/base/{entry_id}/correct": (EVENTS, ["memory.written", "memory.retired", "decision.refused"]),
    "POST /api/projects/{project_id}/memory/base/{entry_id}/retire": (EVENTS, ["memory.retired", "decision.refused"]),
    "POST /api/projects/{project_id}/memory/base/reconcile": (EVENTS, ["team.task.stale", "decision.refused"]),  # W6 follow-up: the work a correction left
    "POST /api/workspace/teams/{team_id}/memory/base": (EVENTS, ["memory.written", "memory.proposed", "memory.retired", "decision.refused"]),
    "POST /api/workspace/teams/{team_id}/memory/base/{entry_id}/correct": (EVENTS, ["memory.written", "memory.retired", "decision.refused"]),
    "POST /api/projects/{project_id}/memory/base/{entry_id}/confirm": (EVENTS, ["memory.written", "memory.retired", "decision.refused"]),  # a draft accepted or rejected
    "POST /api/projects/{project_id}/leakage/decide": (EVENTS, ["graph.move", "solution.saved"]),  # excluding a column saves the solution as a person does; compare and keep are kept on the leakage record
    "POST /api/projects/{project_id}/price-scenarios/assumptions": (NONE, "a read: the assumptions are worked out from the request and nothing is stored"),
    "POST /api/projects/{project_id}/price-scenarios/prepare": (NONE, "the prepared study is kept on the project (price_study), where the Decision page reads it"),
    "POST /api/workspace/teams": (EVENTS, ["team.created"]),  # W7: and the audit trail says who made it
    "PATCH /api/workspace/teams/{team_id}": (EVENTS, ["team.renamed"]),
    "DELETE /api/workspace/teams/{team_id}": (EVENTS, ["team.removed"]),
    "POST /api/workspace/teams/{team_id}/members": (EVENTS, ["team.member_added"]),
    "DELETE /api/workspace/teams/{team_id}/members/{user_id}": (EVENTS, ["team.member_removed"]),
    # W3: a team's thread opened, a message posted (W4's kind, its ``what`` thread.opened or thread.message; never the words)
    "POST /api/projects/{project_id}/problems/{problem_id}/team-threads": (EVENTS, ["team.handoff"]),
    "POST /api/projects/{project_id}/team-threads/{thread_id}/messages": (EVENTS, ["team.handoff"]),
}


@unittest.skipIf(MISSING, MISSING)
class OneSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = mock.patch.dict(os.environ, {"OPENAI_API_KEY": "", "DCLAB_LLM_BASE_URL": "https://api.openai.com/v1", "DCLAB_LOG_PROMPTS": ""})
        cls.env.start()
        cls.client = TestClient(create_app(Path(tempfile.mkdtemp())))
        cls.client.__enter__()
        c, h = cls.client, {"X-DCLab-Token": cls.client.get("/api/config").json()["csrf"]}
        cls.h = h
        d = c.post("/api/drafts", json={"problem": PROBLEM}, headers=h).json()
        cls.draft = d["id"]
        c.put(f"/api/drafts/{d['id']}/data?filename=orders.csv", content=orders().to_csv(index=False).encode(), headers=h)
        wait(lambda: any(a["status"] == "ready" for a in c.get(f"/api/drafts/{d['id']}").json()["assets"]))
        proposal = c.post(f"/api/drafts/{d['id']}/solution/proposal", json={"target": "late"}, headers=h).json()
        solution = {"target": "late", "task": "binary", "positive_label": "1", "prediction_moment": "When the order is placed, before dispatch",
                    "forbidden": [], "identifiers": ["order_id"], "time_column": "created_at", "group_column": None, "text_columns": [],
                    "metric": proposal["metric"], "notes": ""}
        assert c.put(f"/api/drafts/{d['id']}/solution", json=solution, headers=h).status_code == 200
        c.put(f"/api/drafts/{d['id']}/settings", json={"split": "time", "folds": 3, "quick": True, "max_rows": 400, "budget": {}}, headers=h)
        c.post(f"/api/drafts/{d['id']}/map", json={}, headers=h)  # 24.2: the map is drawn, confirmed and drawn again: moves in the draft's conversation
        c.post(f"/api/drafts/{d['id']}/map/edit", json={"action": "confirm"}, headers=h)
        c.post(f"/api/drafts/{d['id']}/map", json={"redraw": True}, headers=h)
        built = c.post(f"/api/drafts/{d['id']}/build", json={}, headers=h)
        assert built.status_code == 201, built.text
        cls.project = built.json()["id"]
        ran = c.post(f"/api/projects/{cls.project}/stages/data/run?wait=true", headers=h)
        assert ran.status_code == 200, ran.text
        approved = c.post(f"/api/projects/{cls.project}/stages/data/approve", json={}, headers=h)
        assert approved.status_code == 200, approved.text
        asked = c.post(f"/api/projects/{cls.project}/ask", json={"question": "Which split did the data stage use?"}, headers=h)
        assert asked.status_code == 200, asked.text
        cls.edited = c.post("/api/drafts", json={"problem": "Find the fraud"}, headers=h).json()["id"]
        assert c.patch(f"/api/drafts/{cls.edited}", json={"problem": "Find the fake deliveries among the orders"}, headers=h).status_code == 200
        # what went wrong the owner's morning, recorded: a key refused as the outcome, a list of cases built alone
        assert c.post(f"/api/drafts/{d['id']}/solution/proposal", json={"target": "order_id"}, headers=h).status_code == 422
        from dclab_core.replicas import delivery_fraud as dfr

        cases = dfr.generate(seed=0, n_orders=6000, n_bikers=240).sample.assign(final_status="DELIVERED")
        cls.cases_draft = c.post("/api/drafts", json={"problem": "I want build anomaly detection"}, headers=h).json()["id"]
        c.put(f"/api/drafts/{cls.cases_draft}/data?filename=known.csv", content=cases.to_csv(index=False).encode(), headers=h)
        wait(lambda: any(a["status"] == "ready" for a in c.get(f"/api/drafts/{cls.cases_draft}").json()["assets"]))
        assert c.post(f"/api/drafts/{cls.cases_draft}/build", json={}, headers=h).status_code == 409
        with mock.patch("dclab_rnd.studio.agent.answer", side_effect=RuntimeError("boom")):  # a route that raises
            cls.raised = c.post(f"/api/projects/{cls.project}/ask", json={"question": "Again?"}, headers=h)
        cls.visit = c.cookies.get(VISIT_COOKIE)
        cls.services = cls.client.app.state.services
        cls.events = cls.services.experience.read()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.env.stop()

    def kinds(self, events=None):
        return [e.kind for e in (events if events is not None else self.events)]

    def test_the_flow_is_one_visit_in_order(self):
        self.assertRegex(self.visit or "", r"^v[0-9a-f]{16}$")
        self.assertEqual({e.ids.visit for e in self.events}, {self.visit})
        kinds = self.kinds()
        for kind in ("visit.started", "draft.created", "data.uploaded", "data.analysed", "solution.proposed", "solution.saved",
                     "draft.built", "graph.move", "job.started", "stage.started", "stage.finished", "job.stopped", "chat.person", "chat.agent"):
            self.assertIn(kind, kinds, kind)
        order = [kinds.index(k) for k in ("visit.started", "draft.created", "data.uploaded", "solution.proposed", "draft.built", "stage.started")]
        self.assertEqual(order, sorted(order))  # in the order it happened
        self.assertEqual(kinds.count("visit.started"), 1)

    def test_every_write_route_says_what_it_records(self):
        spec = self.client.get("/openapi.json").json()
        routes = {f"{m.upper()} {p}" for p, ops in spec["paths"].items() for m in ops if m in ("post", "put", "patch", "delete")}
        self.assertEqual(routes, set(WRITE_ROUTES), "a write route must say what it records (or why nothing)")
        for route, (what, detail) in WRITE_ROUTES.items():
            if what == EVENTS:
                self.assertTrue(set(detail) <= set(contract.KINDS), route)
            else:
                self.assertTrue(len(detail) > 20, route)  # a reason, not a shrug
        exercised = ("POST /api/drafts", "PATCH /api/drafts/{draft_id}", "PUT /api/drafts/{draft_id}/data",
                     "POST /api/drafts/{draft_id}/solution/proposal", "PUT /api/drafts/{draft_id}/solution", "POST /api/drafts/{draft_id}/build",
                     "POST /api/projects/{project_id}/stages/{stage}/run", "POST /api/projects/{project_id}/stages/{stage}/approve",
                     "POST /api/projects/{project_id}/ask")
        kinds = set(self.kinds())
        for route in exercised:  # the flow above went through these: their events are in the record
            self.assertTrue(set(WRITE_ROUTES[route][1]) <= kinds, (route, set(WRITE_ROUTES[route][1]) - kinds))
        moves = {e.payload["move"] for e in self.events if e.kind == "graph.move" and e.ids.conversation == self.draft}
        self.assertTrue({"map:confirm", "map:redraw"} <= moves, moves)  # the two map routes record what they say they record
        edit = next(e for e in self.events if e.kind == "draft.edited")
        self.assertEqual((edit.ids.conversation, edit.payload["before"], edit.payload["after"]),
                         (self.edited, "Find the fraud", "Find the fake deliveries among the orders"))

    def test_every_event_carries_the_ids_it_should(self):
        workspace = {e.ids.workspace for e in self.events}
        self.assertEqual(len(workspace), 1)
        for e in self.events:
            if e.kind.startswith(("draft.", "data.uploaded", "data.analysed", "solution.proposed")) and e.ids.project is None:  # Home, not the project's import
                self.assertIn(e.ids.conversation, (self.draft, self.edited, self.cases_draft), e.kind)
            if e.kind.startswith("stage.") or (e.kind.startswith("job.") and e.payload.get("kind") == "stage"):
                self.assertEqual(e.ids.project, self.project, e.kind)
            if e.kind.startswith("job.") and e.payload.get("kind") == "pipeline":  # a draft's data pipeline
                self.assertIn(e.ids.conversation, (self.draft, self.cases_draft), e.kind)
        stage = [e for e in self.events if e.kind in ("job.started", "stage.started", "stage.finished", "job.stopped")]
        self.assertTrue(stage and all(e.ids.job for e in stage))  # the worker's events know their job …
        self.assertTrue(all(e.ids.request for e in stage))  # … and the request that queued it
        self.assertTrue(all(e.ids.request for e in self.events if e.kind in ("draft.created", "solution.saved", "draft.built")))
        finished = next(e for e in self.events if e.kind == "stage.finished")
        self.assertEqual(finished.payload["stage"], "data")
        stopped = next(e for e in self.events if e.kind == "job.stopped")
        self.assertEqual(stopped.payload["status"], "done")

    def test_the_sequence_is_exactly_the_flow_on_either_store(self):
        """Every event of the main draft and its project, in order (the Home agent's replies, which come from a background
        turn, left out). This runs on the file store and, under make test-pg, on PostgreSQL: both must give this."""
        mine = [(e.kind, e.payload.get("stage") or e.payload.get("point") or e.payload.get("move") or e.payload.get("surface") or "")
                for e in self.events if ((e.ids.conversation == self.draft or e.ids.project == self.project) and e.kind != "chat.agent"
                                         or (e.kind == "chat.agent" and e.ids.project == self.project))
                and not (e.kind.startswith("job.") and e.payload.get("kind") == "pipeline")  # a background job's end races the next request
                and not (e.kind == "run.recorded" and e.payload.get("run_kind") in ("agent", "pipeline"))  # background: they race the next request
                and not (e.kind in ("agent.step", "tool.call") and e.ids.run == self.draft)  # the Home agent's moves: a background turn too
                and not e.kind.startswith("pipeline.step_")]  # 23.8: each step of a run is two events: counted in test_steps, not in the flow
        self.assertEqual(mine, [
            ("draft.created", "home"), ("data.uploaded", ""), ("data.cleaned", ""), ("data.analysed", ""), ("solution.proposed", ""), ("solution.saved", ""), ("decision.accepted", "settings"), ("problem.mapped", ""), ("solution.routed", ""), ("graph.move", "map:confirm"), ("problem.part_changed", ""),
            ("graph.move", "map:redraw"), ("problem.mapped", ""), ("graph.move", "set_solution"), ("decision.accepted", "problem.created"), ("draft.built", ""), ("job.started", ""), ("stage.started", "data"), ("stage.finished", "data"), ("run.recorded", ""), ("graph.move", "run_stage"),
            ("job.stopped", ""), ("graph.move", "approve_stage"), ("stage.approved", "data"), ("chat.person", "project"), ("chat.agent", "project"),
            ("solution.refused", "")])  # the raising /ask failed before its question was logged; its error is the visit's, not the project's

    def test_the_background_runs_are_on_the_record(self):
        pipeline = [e for e in self.events if e.kind == "run.recorded" and e.payload.get("run_kind") == "pipeline" and e.ids.conversation == self.draft]
        self.assertEqual([e.payload["status"] for e in pipeline], ["completed"])  # the one upload, read and cleaned
        analysed = next(e for e in self.events if e.kind == "data.analysed" and e.ids.conversation == self.draft)
        self.assertEqual(analysed.ids.run, pipeline[0].ids.run)  # the pipeline's events carry its run

    def test_the_home_agents_scripted_moves_are_steps_of_its_conversation(self):
        # 21.1: with no model, the Home agent's questions are steps of the harness like a model's, in its conversation
        moves = [e for e in self.events if e.kind == "agent.step" and e.ids.conversation == self.draft]
        self.assertTrue(moves and all(e.payload["agent"] == "home.script" for e in moves))
        self.assertIn("ask_user", [e.payload["tool"] for e in moves])
        self.assertTrue(all(e.ids.model_request is None for e in moves))  # no model chose them

    def test_one_action_is_one_event(self):
        kinds = [e.kind for e in self.events if e.ids.conversation == self.draft or e.ids.project == self.project]
        self.assertEqual(kinds.count("solution.saved"), 1)  # saved once in the wizard; the build's copy is not a save
        uploads = [e for e in self.events if e.kind == "data.uploaded" and e.ids.conversation == self.draft]
        self.assertEqual(len(uploads), 1)  # not again from the audit, nor from the build's copy
        settings = [e for e in self.events if e.kind == "decision.accepted" and e.payload.get("point") == "settings"]
        self.assertTrue(settings and settings[0].payload["choice"].get("max_rows") == 400)

    def test_what_went_wrong_is_in_the_record(self):
        refused = next(e for e in self.events if e.kind == "solution.refused")
        self.assertEqual((refused.payload["target"], refused.ids.conversation), ("order_id", self.draft))
        cases = [e for e in self.events if e.ids.conversation == self.cases_draft]
        self.assertIn("data.cases_found", [e.kind for e in cases])
        self.assertIn("draft.refused", [e.kind for e in cases])
        self.assertEqual(self.raised.status_code, 500)
        error = next(e for e in self.events if e.kind == "error.raised")
        self.assertEqual((error.payload["code"], error.ids.visit, error.payload["status"]), ("RuntimeError", self.visit, "500"))
        self.assertEqual(len(error.payload["fingerprint"]), 12)  # 23.4: grouped by the type and the frame of ours
        self.assertIn(VISIT_COOKIE, self.raised.headers.get("set-cookie", ""))  # the browser keeps its visit through an error

    def test_the_project_agent_answer_is_kept_and_the_card_sums_the_visit(self):
        answer = [e for e in self.events if e.kind == "chat.agent" and e.payload.get("surface") == "project"]
        self.assertTrue(answer and answer[0].payload["text"])  # dropped before 19.3: only the question was logged
        card = contract.session_card(self.events)
        self.assertEqual((card.visit, card.outcome, card.problem), (self.visit, "ran", PROBLEM))
        self.assertIn(self.project, card.projects)
        self.assertIn(self.draft, card.conversations)
        self.assertTrue(experience.lines(self.events))
        self.assertIn(self.visit, [c.visit for c in experience.sessions(self.services.experience)])

    def test_a_second_browser_is_a_second_visit_and_probes_are_none(self):
        other = TestClient(self.client.app)
        h = {"X-DCLab-Token": other.get("/api/config").json()["csrf"]}
        other.post("/api/drafts", json={"problem": "Forecast tomorrow's demand per store"}, headers=h)
        second = other.cookies.get(VISIT_COOKIE)
        self.assertTrue(second and second != self.visit)
        self.assertNotIn("set-cookie", {k.lower() for k in self.client.get("/healthz").headers})
        before = len(self.services.experience.visits())
        for _ in range(3):  # a client that keeps no cookie, polling: no visit is recorded until something happens
            TestClient(self.client.app).get("/api/config")
        self.assertEqual(len(self.services.experience.visits()), before)
        self.assertIn(second, self.services.experience.visits())

    def test_a_refused_event_never_stops_the_work(self):
        before = experience.DROPPED["count"]
        r = self.client.post("/api/drafts", json={"problem": "Predict churn; our key is " + "sk-" + "proj-abcdefghijklmnopqrstuvwxyz0123"}, headers=self.h)
        self.assertEqual(r.status_code, 201)  # the draft exists; its event, holding a credential, was not recorded
        self.assertGreaterEqual(experience.DROPPED["count"], before + 1)  # the Home agent's echo of it is refused too, later
        self.assertFalse(any("sk-proj" in e.model_dump_json() for e in self.services.experience.read()))


@unittest.skipIf(MISSING, MISSING)
class AgentsTest(unittest.TestCase):
    def test_an_intern_turn_is_recorded_with_its_steps(self):
        from dclab_rnd.intern import Intern, SessionStore
        from dclab_rnd.intern.tools import Toolbox
        from dclab_rnd.studio import ProjectStore, data as sd

        home = Path(tempfile.mkdtemp())
        log = experience.FileLog(home / "experience", "wtest")
        projects = ProjectStore(home / "projects")
        project = projects.create("Late orders", "general", "late orders")
        orders().to_csv(projects.data_dir(project["id"]) / "orders.csv", index=False)
        sd.attach_data(projects, project["id"], "orders.csv")
        intern = Intern(SessionStore(home / "sessions"), Toolbox(projects), None, traces=None)
        experience.install(log)
        try:
            with experience.bind(visit="v00000000000000aa"):
                session = intern.start("Predict whether an order is late; the outcome is the late column", project_id=project["id"])
                intern.run(session["id"])
        finally:
            experience.install(None)
        events = log.read(visit="v00000000000000aa")
        kinds = [e.kind for e in events]
        self.assertEqual(kinds[0], "chat.person")
        self.assertIn("tool.call", kinds)
        self.assertIn("agent.step", kinds)
        self.assertIn(kinds[-1], ("chat.agent", "error.raised"))
        self.assertTrue(all(e.ids.conversation == session["id"] for e in events if e.kind in ("chat.person", "chat.agent", "agent.step")))

    def test_a_home_turn_through_the_gateway_joins_its_model_request_to_its_step(self):
        from dclab_rnd.draft.chat import HomeAgent
        from dclab_rnd.draft.store import DraftStore
        from dclab_rnd.models.usage import FileUsage
        from tests.test_models_gateway import CLEAN, gateway as scripted

        home = Path(tempfile.mkdtemp())
        log = experience.FileLog(home / "experience", "wtest")
        store = DraftStore(home / "drafts")
        with mock.patch.dict(os.environ, {**CLEAN, "OPENAI_API_KEY": "sk-never-logged", "OPENAI_MODEL": "std-model"}):
            call = {"id": "c1", "name": "ask_user", "arguments": {"field": "target", "question": "Which deliveries count as fake?",
                                                                   "why": "It is the outcome.", "options": ["Confirmed fakes", "No label"]}}
            plan = [{"content": "I will ask what counts as fake.", "tool_calls": [call], "usage": {"input_tokens": 50, "output_tokens": 9},
                     "assistant_message": {"role": "assistant", "content": "I will ask what counts as fake.", "tool_calls": [
                         {"id": "c1", "type": "function", "function": {"name": "ask_user", "arguments": '{"field": "target"}'}}]}}]
            gw, _ = scripted(FileUsage(home / "usage.jsonl"), plan)
            experience.install(log)
            try:
                with experience.bind(visit="v00000000000000bb"):
                    d = store.create("I want build anomaly detection")
                    HomeAgent(store, None).start(d["id"])
                    HomeAgent(store, gw.client("home_agent", draft_id=d["id"])).reply(d["id"], "it is anomaly detection")
            finally:
                experience.install(None)
        events = log.read(visit="v00000000000000bb")
        request = next(e for e in events if e.kind == "model.request")
        step = next(e for e in events if e.kind == "agent.step" and e.payload.get("tool") == "ask_user" and e.payload["agent"] == "home")
        script = next(e for e in events if e.kind == "agent.step" and e.payload["agent"] == "home.script")  # the opening question, no model
        self.assertIsNone(script.ids.model_request)
        self.assertTrue(request.ids.model_request and request.ids.model_request == step.ids.model_request)
        self.assertEqual(step.payload["reply"], "I will ask what counts as fake.")  # the model's own words, kept
        self.assertEqual(request.ids.conversation, d["id"])


@unittest.skipIf(MISSING, MISSING)
class ModelTextTest(unittest.TestCase):
    def test_a_prompt_and_a_reply_are_kept_only_when_the_workspace_keeps_them(self):
        from dclab_rnd.experience import hooks

        log = experience.FileLog(Path(tempfile.mkdtemp()), "wtest")
        entry = {"purpose": "home_agent", "model": "m", "input_tokens": 10, "output_tokens": 2, "cost_eur": 0.001, "seconds": 0.5, "outcome": "ok"}
        messages = [{"role": "user", "content": "I want build anomaly detection"}]
        experience.install(log)
        try:
            with experience.bind(visit="v0000000000000001"):
                with mock.patch.dict(os.environ, {"DCLAB_LOG_PROMPTS": ""}):
                    hooks.from_model_request(entry, messages, "ask_user(target)")
                with mock.patch.dict(os.environ, {"DCLAB_LOG_PROMPTS": "1"}):
                    hooks.from_model_request(entry, messages, "ask_user(target)")
        finally:
            experience.install(None)
        first, second = log.read()
        self.assertNotIn("prompt", first.payload)
        self.assertNotIn("reply", first.payload)
        self.assertEqual((first.payload["cost"], first.payload["currency"]), (0.001, "EUR"))
        self.assertIn("anomaly detection", second.payload["prompt"])
        self.assertEqual(second.payload["reply"], "ask_user(target)")
        self.assertEqual(contract.redact(second, contract.SHAREABLE).redacted, ["prompt:model_text", "reply:model_text"])

    def test_a_replayed_activity_entry_is_not_recorded_again(self):
        from dclab_rnd.studio import ProjectStore

        log = experience.FileLog(Path(tempfile.mkdtemp()), "wtest")
        store = ProjectStore(Path(tempfile.mkdtemp()))
        project = store.create("p", "general", "g")
        experience.install(log)
        try:
            store.log(project["id"], "stage_started", {"stage": "data"})  # fresh: recorded
            store.log(project["id"], "stage_started", {"stage": "data"}, at="2026-01-01T00:00:00+00:00")  # an import of history: not again
        finally:
            experience.install(None)
        self.assertEqual([e.kind for e in log.read()], ["stage.started"])

    def test_outside_a_workspace_nothing_is_written(self):
        experience.install(None)
        self.assertIsNone(experience.record("chat.person", "person", {"text": "hello"}))


if __name__ == "__main__":
    unittest.main()
