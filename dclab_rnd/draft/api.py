"""HTTP routes for drafts, mounted by ``dclab_rnd.agentic.server.create_app``.

    GET    /api/packs                         the domain packs (cards on Home and in the solution draft)
    GET    /api/drafts                        recent drafts
    POST   /api/drafts {problem, pack?}       start a draft; the agent answers on the event stream
    GET    /api/drafts/{id}                   the draft
    DELETE /api/drafts/{id}
    POST   /api/drafts/{id}/messages {text}   a user turn
    POST   /api/drafts/{id}/pack {key}        the user picks a pack (wins over detection)
    POST   /api/drafts/{id}/intent {track}    the user picks the kind of help (prediction, analysis, ...; package H2)
    POST   /api/drafts/{id}/brief {track, field, value}  the user corrects one field of the track's brief (package H4)
    PUT    /api/drafts/{id}/data?filename=    upload a file (raw body), processed in the background
    POST   /api/drafts/{id}/data/sample {key} a dataset the R&D already studied
    POST   /api/drafts/{id}/data/synthetic {prompt?, rows?, template?}  simulated rows, labelled synthetic
    GET    /api/synthetic/templates           the built-in templates, and whether a model designs the table instead
    GET    /api/connectors                    what each data connector can do on this server (no secrets)
    POST   /api/connectors/kaggle/search {query, page?}       Kaggle datasets
    POST   /api/drafts/{id}/data/kaggle {ref, file?}           a Kaggle dataset (largest table, or one file)
    POST   /api/drafts/{id}/data/hf {dataset, revision?, split?, config?}  a Hugging Face dataset split
    POST   /api/drafts/{id}/data/database {connection, table? | query?, limit?}  a read-only query on a server-defined connection
    POST   /api/drafts/{id}/data/cloud {uri}                  one s3:// or gs:// object
    GET    /api/drafts/{id}/events            server-sent events (resume with Last-Event-ID or ?after=)
    PATCH  /api/drafts/{id} {problem}         edit the problem sentence (wizard step 1)
    POST   /api/drafts/{id}/solution/proposal {target, task?}  the column audit on the cleaned table (step 3)
    PUT    /api/drafts/{id}/solution          accept the solution draft (validated like a project's solution)
    PUT    /api/drafts/{id}/settings          rows, folds, where it runs, budget (step 4); the split follows the solution
    POST   /api/drafts/{id}/build             turn the draft into a project; returns the project
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import shutil
from pathlib import Path
from typing import Any, Callable

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from ..agentic.api_models import OCTET, AnyObject, Doc, Draft, DraftCreate, Page, Project, Router, download  # module level: annotations resolve here

from .. import connectors
from . import intent as intents
from . import pack as packs
from . import plan as plans
from . import pipeline
from .chat import HomeAgent
from .store import DraftStore

MAX_UPLOAD = 200 * 1024 * 1024
STREAM_SECONDS = 600  # the browser's EventSource reconnects and resumes from Last-Event-ID


def turn_held(drafts: DraftStore, draft_id: str) -> bool:
    """Whether an agent turn holds this draft now, on any app instance (the turn lock: an advisory lock on PostgreSQL,
    package 10.5, whose ``acquire`` only probes; a thread lock on files). The routes and the chat's tools (A7) ask this."""
    lock = drafts.turn(draft_id)
    if hasattr(lock, "release"):  # files: a re-entrant thread lock; this thread never holds it
        if lock.acquire(blocking=False):
            lock.release()
            return False
        return True
    return not lock.acquire(0)


def register(app: FastAPI, drafts: DraftStore, projects, models, jobs: dict[str, asyncio.Task], traces: Any = None, services: Any = None) -> None:
    """``models`` is the model gateway (dclab_rnd.models.Gateway): each use names its purpose, so it is routed, timed and counted.
    ``traces`` (``agents.traces``) keeps a row per step of the Home agent's model turns, under the draft's id. ``jobs``
    holds the Home agent's turns (asyncio tasks in this process); the data pipelines and synthetic data are jobs in the
    job table (package 10.3), queued through ``services`` and run by a worker."""
    router = Router()  # package 10.1: the draft routes are one router; a body is a typed JSON object (a 422 otherwise)
    from ..studio import data as studio_data
    from .work import DraftWork

    fallback = None if services is not None else DraftWork(drafts, models, traces)

    def work_now() -> DraftWork:
        """The request's workspace's draft work (package 10.2: read per call, never kept from registration)."""
        return services.draft_work if services is not None else fallback

    def dump(payload: Any) -> dict[str, Any]:
        return payload.model_dump(exclude_unset=True) if payload is not None else {}

    def get(draft_id: str) -> dict[str, Any]:
        try:
            return drafts.get(draft_id)
        except KeyError:
            raise HTTPException(404, "Draft not found") from None

    def prediction_only(draft: dict[str, Any]) -> None:
        """H2: an ML solution and a project are for predictions; another kind of help is changed first."""
        track = HomeAgent.track(draft)
        if track != "prediction":
            raise HTTPException(409, f"This draft is not a prediction ({track}); change the type of help to a prediction first")

    def agent(draft_id: str | None = None) -> HomeAgent:
        return work_now().agent(draft_id)

    def workspace() -> tuple[Path, Any]:
        """The request's workspace folder and gateway (package 10.2: read per call), for the twin (25.4)."""
        from .. import context

        ctx = context.services() or services
        if ctx is not None and getattr(ctx, "store", None) is not None:
            home = Path(ctx.store.home)
        else:  # a test without services: the configured workspace folder
            from ..settings import Settings

            home = Path(Settings().agent_home)
        return home, getattr(ctx, "gateway", None) or models

    def closed(name: str, what: str) -> Any:
        """A part of the full edition (the twin lane, the understanding team), or a 404 in the open one."""
        from ..extensions import optional

        module = optional(name)
        if module is None:
            raise HTTPException(404, f"{what} is not part of this edition")
        return module

    def twin_after(draft_id: str, event: str, text: str | None = None, to: str = "both") -> None:
        """25.4: Claude's turn beside the system's, in a thread of its own; nothing when the owner's switch is off."""
        from ..extensions import optional

        twin_home = optional("twin.home")
        if twin_home is None:  # the open edition has no twin lane
            return

        home, gateway = workspace()
        twin_home.after_turn(drafts, gateway, home, draft_id, event, text, to)

    def drafts_exists(draft_id: str) -> bool:
        try:
            drafts.get(draft_id)
            return True
        except Exception:  # noqa: BLE001
            return False

    def background(key: str, fn, *args) -> None:
        async def go():
            try:
                await asyncio.to_thread(fn, *args)
            except (KeyError, FileNotFoundError):  # the draft was deleted while this ran: nothing left to do
                if drafts_exists(key.split(":")[0]):
                    raise
            finally:
                jobs.pop(key, None)
        task = asyncio.get_running_loop().create_task(go())
        jobs[key] = task

    def answering(draft_id: str) -> bool:
        """Whether an agent turn holds this draft now, on any app instance. This instance's own queued turn is checked by the caller."""
        return turn_held(drafts, draft_id)

    def process(draft_id: str, asset_id: str) -> None:
        """The pipeline of one asset, as a job (in a task of this process when no job table is wired)."""
        if services is None:
            background(f"{draft_id}:{asset_id}", work_now().process, draft_id, asset_id)
            return
        services.submit("pipeline", f"{draft_id}:{asset_id}", {"draft_id": draft_id, "asset_id": asset_id})

    @router.get("/api/packs", response_model=list[Doc])
    async def list_packs():
        return packs.cards()  # labelled from the capability matrix (16.2)

    @router.get("/api/drafts", response_model=list[Doc])
    async def list_drafts():
        return [{k: d.get(k) for k in ("id", "problem", "status", "updated", "project_id", "pack")} | {"assets": len(d.get("assets", []))}
                for d in drafts.list()]

    @router.post("/api/drafts", status_code=201, response_model=Draft)
    async def create_draft(payload: DraftCreate):
        body = dump(payload)
        problem = str(body.get("problem", "")).strip()
        if len(problem) < 8:
            raise HTTPException(422, "Describe the problem in one sentence first")
        key = body.get("pack") if body.get("pack") in packs.KEYS else None
        if body.get("intent") not in (None, "", *intents.TRACKS):
            raise HTTPException(422, "Unknown type of help: " + ", ".join(intents.TRACKS))
        draft = drafts.create(problem[:2000], key)
        if body.get("intent"):  # H2: chosen before Home reads the sentence (the New-project wizard asks for a prediction)
            draft = drafts.update(draft["id"], lambda d: d.update(intent=intents.chosen(body["intent"])))
        from .. import experience  # 19.3: the problem as the person first wrote it

        experience.record("draft.created", "person", {"problem": problem[:2000], "pack": key, "surface": experience.chat_surface()},
                          conversation=draft["id"])  # A7: surface "mcp" when an external chat started it
        background(draft["id"] + ":agent", lambda: (agent(draft["id"]).start(draft["id"]), twin_after(draft["id"], "start")))
        return draft

    def trace_of(draft_id: str) -> list[dict[str, Any]]:
        try:
            return traces.steps(draft_id) if traces is not None else []
        except Exception:  # noqa: BLE001 — a damaged trace never breaks the draft page
            return []

    @router.get("/api/drafts/{draft_id}", response_model=Draft)
    async def read_draft(draft_id: str):
        draft = get(draft_id)
        return {**_public(draft), "trace": trace_of(draft_id)}

    def _public(draft: dict[str, Any]) -> dict[str, Any]:
        """A draft as a route returns it: the Lead's cards held for a turn's end left out (not posted yet), and the Lead's
        posted cards only for the reader who may see them (review F5, 2026-11-21: every route, not only the read)."""
        out = {k: v for k, v in draft.items() if k != "team_held"}
        out["messages"] = _cards_for_reader(draft.get("messages") or [])
        return out

    def _cards_for_reader(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """2026-11-21: the Lead's cards in a Home chat are their person's (and the owner's), as their Home thread is: a reader
        of the shared draft who may not read that thread does not see them."""
        if services is None or not any(isinstance(m, dict) and m.get("team") for m in messages):
            return messages
        from ..accounts.principal import LOCAL_OWNER, current
        from ..memory.scope import auth_enabled
        from ..teamspace import lead

        who, on = current() or LOCAL_OWNER, auth_enabled()
        return [m for m in messages if lead.card_visible(services, m, who, auth_on=on)]

    @router.delete("/api/drafts/{draft_id}", status_code=204, response_class=Response)
    async def delete_draft(draft_id: str):
        draft = get(draft_id)
        from ..storage.files import files_for
        try:
            files = files_for(drafts)
            prefix = files.key_of(drafts.data_dir(draft_id).parent)
        except Exception:  # noqa: BLE001 — a draft is always deletable
            files = prefix = None
        await asyncio.to_thread(drafts.delete, draft_id)  # it waits for a write in progress: never on the event loop
        forgotten: list[str] = []
        if files is not None:
            try:
                forgotten = files.forget(prefix)  # the records of its files go with it (package 9.3)
            except Exception:  # noqa: BLE001
                pass
        from .. import audit  # the draft and its files are gone; who deleted it stays (package 12.5)
        from ..experience import retention  # 19.10: and what it left in the session record and the decision ledger

        gone = await asyncio.to_thread(retention.forget, draft=draft_id, usage=getattr(models, "usage", None))
        try:  # 25.4: and its twin session
            twin_home = closed("twin.home", "The twin lane")

            gone["twin_sessions"] = await asyncio.to_thread(twin_home.Sessions(workspace()[0]).forget, draft_id)
        except Exception:  # noqa: BLE001
            pass
        audit.record_for(drafts, "deletion", "human", draft_id=draft_id, move="delete_draft", status="allowed",
                         assets=len(draft.get("assets") or []), project_id=draft.get("project_id"), files=len(forgotten), **gone)
        try:
            if traces is not None:
                traces.delete(draft_id)
        except Exception:  # noqa: BLE001 — the draft is gone either way; a stray trace row is harmless
            pass

    @router.patch("/api/drafts/{draft_id}", response_model=Draft)
    async def edit_draft(draft_id: str, payload: AnyObject):
        get(draft_id)
        body = dump(payload)
        problem = str(body.get("problem", "")).strip()
        if problem:
            if len(problem) < 8:
                raise HTTPException(422, "Describe the problem in one sentence first")
            before = drafts.get(draft_id)["problem"]
            drafts.update(draft_id, lambda d: d.update(problem=problem[:2000]))
            if problem[:2000] != before:  # what was read from the old sentence is read again from the new one
                from .. import experience  # 19.3: a rewritten problem is a signal of what was not understood

                experience.record("draft.edited", "person", {"field": "problem", "before": before, "after": problem[:2000]}, conversation=draft_id)
                await asyncio.to_thread(HomeAgent(drafts, None).replan, draft_id)
        return _public(drafts.get(draft_id))

    @router.post("/api/drafts/{draft_id}/no-data-solution", response_model=Doc)
    async def draft_no_data_solution(draft_id: str, payload: AnyObject | None = Body(None)):
        get(draft_id)
        body = dump(payload)
        refresh = bool(body.get("refresh", True))
        ask_sim = bool(body.get("ask_simulate", False))
        note = str(body.get("note") or body.get("problem") or "").strip()
        econ = body.get("economics") if isinstance(body.get("economics"), dict) else None
        from . import no_data as _no_data

        try:  # a number the person typed is checked before anything is built: "abc" or a negative cost is a 422, never a 500
            econ = _no_data.checked_overrides(econ) or None
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        draft = drafts.get(draft_id)
        from ..nodata import product as _nodata_v2

        v2 = _nodata_v2.enabled()  # the rebuilt design answers any need without data, so neither refusal below applies to it
        if v2 and any(a.get("status") == "ready" for a in draft.get("assets") or []):  # a table is shared: work on it (as the lead agent's tool says)
            raise HTTPException(409, "This draft has a table: a solution without data is for a person with none to share")
        if not v2 and HomeAgent.track(draft) not in ("prediction", "undecided"):  # a kind of help not chosen yet is no refusal: the fit check below reads the words
            raise HTTPException(409, f"This draft is not a prediction ({HomeAgent.track(draft)}): a model blueprint does not answer it")
        said = " ".join([str(draft.get("problem") or ""), note] + [str(m.get("text") or "") for m in draft.get("messages") or [] if m.get("role") == "user"])
        fit = {"fits": True, "why": ""} if v2 else _no_data.blueprint_fit(said)

        def _run() -> dict[str, Any]:
            ha = HomeAgent(drafts, None)
            if v2:
                ha.models = models  # the rebuilt design is written by a model: the gateway, read by provide_no_data_solution; the first design's route stays on its rules
            if not fit["fits"]:  # nothing to predict was named: no model plan is drawn; the person is told what is needed
                ha.say(draft_id, _no_data.NOT_A_BLUEPRINT, kind="no_data_note")
                return {"solution": None, "fit": fit, "draft": drafts.get(draft_id)}
            sol = ha.provide_no_data_solution(draft_id, note=note, refresh=refresh, economics_overrides=econ)
            if v2:  # made-up data begins with the questions, never with a one-click table; typed economics are not used: its numbers are the person's own words
                if ask_sim:
                    ha.ask_synthetic_first(draft_id, sol)
                return {"solution": None if _nodata_v2.is_note(sol) else sol, "fit": fit, "draft": drafts.get(draft_id), "economics_used": False}
            if ask_sim:
                ha.offer_synthetic(draft_id, sol["simulation"]["seed_description"])
            return {"solution": sol, "fit": fit, "draft": drafts.get(draft_id)}

        return await asyncio.to_thread(_run)

    def clean_frame(draft: dict[str, Any]):
        import pandas as pd

        asset = next((a for a in draft["assets"] if a["id"] == draft.get("active_asset") and a.get("status") == "ready"), None)
        if asset is None:
            raise HTTPException(409, "Bring the data first: the solution draft is checked against the table")
        return pd.read_parquet(drafts.data_dir(draft["id"]) / asset.get("clean_file", "clean.parquet")), asset

    @router.post("/api/drafts/{draft_id}/solution/proposal", response_model=Doc)
    async def draft_proposal(draft_id: str, payload: AnyObject | None = Body(None)):
        from ..studio import solution as studio_solution

        draft = get(draft_id)
        prediction_only(draft)
        body = dump(payload)
        frame, asset = clean_frame(draft)
        profile = (draft.get("analysis") or {}).get("profile") or studio_data.profile_table(frame)
        # the target the caller names, else what the chat established or the sample's own; never a guess from the profile's
        # ranking: a column chosen because it has few values became the outcome once (customer_id, 2026-10-13)
        hinted = [(draft.get("understanding") or {}).get("target"), (asset.get("suggestion") or {}).get("target"),
                  studio_data.named_outcome(profile, " ".join(m.get("text", "") for m in draft.get("messages") or [] if m.get("role") == "user")
                                            + " " + str(draft.get("problem") or ""))]
        target = str(body["target"]) if body.get("target") else next((str(t) for t in hinted if t and str(t) in frame.columns), "")
        if not target:
            raise HTTPException(422, "Choose the outcome column: DCLab does not pick it for you")
        refused = studio_data.target_refusal(next((c for c in profile.get("columns") or [] if c.get("name") == target), None))
        if refused:
            from .. import experience

            experience.record("solution.refused", "system", {"target": target[:200], "reason": refused, "rule": "Target can be an outcome"},
                              conversation=draft_id)
            raise HTTPException(422, refused)
        hint = asset.get("suggestion") or {}
        try:  # a studied sample's time column orders the rows the proposal reads, as it will order the run's split
            from ..kinds.propose import said_of
            from .card import card_of

            proposal = await asyncio.to_thread(studio_solution.propose, frame, profile, target, body.get("task"),
                                               (draft.get("pack") or {}).get("key"), hint.get("time_column"),
                                               card_of(draft).family.value,  # S9: the kind the card understood
                                               said_of(draft.get("understanding") or {}), ())  # S9.3: what the person said of it
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        proposal["rule"] = {k: proposal.get(k) for k in ("identifiers", "forbidden", "time_candidates", "group_candidates", "modifiers", "modifier_facts")}  # 19.7: the rules' own
        if hint:  # a studied sample: merge the solution the R&D wrote for it (same rule as a project's proposal)
            known = {f["column"] for f in proposal["forbidden"]}
            proposal["forbidden"] = [{**f, "proof": ["DCLAB-R01"]} for f in hint.get("forbidden") or [] if f["column"] not in known] + proposal["forbidden"]
            proposal["identifiers"] = sorted(set(proposal["identifiers"]) | set(hint.get("identifiers") or []))
            if hint.get("prediction_moment"):
                proposal["prediction_moment"] = hint["prediction_moment"]
            if hint.get("time_column"):
                proposal["time_candidates"] = [hint["time_column"]] + [c for c in proposal["time_candidates"] if c != hint["time_column"]]
        # the moment the wizard's sheet shows (the person may have edited it), else the chat's answer
        moment = str(body.get("prediction_moment") or "").strip() or (draft.get("understanding") or {}).get("prediction_moment")
        if moment:
            proposal["prediction_moment"] = moment
        # "prediction_moment" is a real moment (the chat's answer, or the studied sample's own); when it is missing the
        # page shows "prediction_moment_hint" as guidance only, so an instruction is never saved as the moment (DCLAB-R01)
        proposal.setdefault("prediction_moment", None)
        proposal["decision"] = proposal_decision(draft.get("understanding") or {}, proposal.get("task"))  # 34.4: for the sheet's fields
        # The leakage reviewer (A3.2): the audit's flags stay ticked; what the moment or a model adds is shown, never applied.
        from ..studio import leakage_review
        proposal["review"] = await asyncio.to_thread(
            leakage_review.review, profile, proposal["prediction_moment"] or hint.get("prediction_moment"), proposal["forbidden"], target,
            proposal["identifiers"], models.client("leakage_review", draft_id=draft_id))
        drafts.update(draft_id, lambda d: d.update(proposal=proposal))
        from .. import experience  # 19.3: what was proposed, to compare with what the person saved

        experience.record("solution.proposed", "system", {"by": "audit", "target": target[:200], "task": proposal.get("task"), "kind": proposal.get("kind"),
                                                          "forbidden": [str(f["column"])[:120] for f in proposal["forbidden"]][:200] or None},
                          conversation=draft_id)
        return proposal

    @router.put("/api/drafts/{draft_id}/solution", response_model=Draft)
    async def draft_solution(draft_id: str, payload: AnyObject):
        return await save_solution(draft_id, dump(payload), "human")

    async def save_solution(draft_id: str, body: dict[str, Any], actor: str) -> dict[str, Any]:
        """The draft's solution, checked and saved. ``actor``: "human" for the sheet, "agent" when DCLab accepted the audit's
        proposal on "build it" (25.13: never recorded as the person's choice in the audit or the decision ledger)."""
        from pydantic import ValidationError
        from ..studio import solution as studio_solution

        draft = get(draft_id)
        prediction_only(draft)
        frame, _ = clean_frame(draft)
        try:
            solution = studio_solution.Solution(**body)
            solution.check_columns([str(c) for c in frame.columns])
            profile = (draft.get("analysis") or {}).get("profile") or studio_data.profile_table(frame)
            refused = studio_data.target_refusal(next((c for c in profile.get("columns") or [] if c.get("name") == solution.target), None))
            if refused:  # the same rule as the project's set_solution check
                from .. import experience

                experience.record("solution.refused", "system", {"target": solution.target[:200], "reason": refused, "rule": "Target can be an outcome"},
                                  conversation=draft_id)
                raise ValueError(refused)
        except ValidationError as exc:
            raise HTTPException(422, "; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        value = solution.model_dump()
        if actor == "human":  # 32.19: a person's solution over the agent's or the proposal, kept whole as before and after
            from .. import corrections

            proposal = draft.get("proposal") or {}
            earlier = (draft.get("solution") if draft.get("solution_by") == "agent" else
                       {k: proposal.get(k) for k in value if k in proposal and k != "decision"} or None)  # the heard amounts are no proposal of the audit
            if earlier and any(earlier.get(k) != value.get(k) for k in earlier):
                corrections.record("solution", earlier, value, draft=draft_id)

        def put(d):
            d["solution"] = value
            d["solution_by"] = actor
            d["decision_declined"] = declined(body, actor)  # 34.4: the wizard's box unticked: the build adds no heard decision
            d.setdefault("understanding", {}).update(target=value["target"], prediction_moment=value["prediction_moment"])
            if d.get("settings"):
                d["settings"]["split"] = split_of(d)
        drafts.update(draft_id, put)
        from .. import audit

        if draft.get("solution") != value:
            audit.solution(drafts, draft, value, actor, draft=True)
            from ..ledger import capture  # 19.7: the person's choices against the proposal, as decisions

            active = next((a for a in draft.get("assets") or [] if a.get("id") == draft.get("active_asset")), None) or {}
            await asyncio.to_thread(capture.solution_saved, draft.get("proposal"), profile, value, actor, active.get("suggestion"),
                                    draft=draft_id, conversation=draft_id)
        HomeAgent(drafts, None).refresh_workflow(draft_id)
        return _public(drafts.get(draft_id))

    @router.put("/api/drafts/{draft_id}/settings", response_model=Draft)
    async def draft_settings(draft_id: str, payload: AnyObject):
        draft = get(draft_id)
        body = dump(payload)
        budget = body.get("budget") or {}
        settings = {
            # the solution decides the split (engine.split_for), so the stored value is what will run, whatever was sent
            "split": split_of(draft),
            "quick": bool(body.get("quick", True)),
            "max_rows": max(200, min(int(body.get("max_rows") or 20000), 200000)),
            "folds": max(2, min(int(body.get("folds") or 3), 10)),
            "where": body.get("where") if body.get("where") in ("local", "sandbox", "gpu") else "local",
            "budget": {"max_steps": max(1, min(int(budget.get("calls") or 24), 80)), "max_minutes": max(1, min(int(budget.get("minutes") or 20), 240)),
                       "eur": max(0.0, min(float(budget.get("eur") or 5), 1000.0))},
            "ask_over_eur": bool(body.get("ask_over_eur", True)),
        }
        before = draft.get("settings") or {}
        drafts.update(draft_id, lambda d: d.update(settings=settings))
        from ..experience import hooks  # 19.3: how it will run, as the person set it

        hooks.settings_changed({k: v for k, v in settings.items() if k != "budget" and before.get(k) != v}, conversation=draft_id)
        return _public(drafts.get(draft_id))

    def _teams_waiting(draft_id: str, project_id: Any) -> Any:
        """The Lead's task from this draft that waits for the person's answer, or None (no project, or nothing waits)."""
        if not project_id or services is None:
            return None
        from ..teamspace import lead

        try:  # only the person the question was asked of answers it; anyone else's message goes to the agent as before
            return lead.waiting(services, str(project_id), draft_id, person=lead.person_of(None)[0])
        except Exception:  # noqa: BLE001 — the team work cannot be read: the message goes to the agent as before
            return None

    def _still_waiting(draft_id: str, task: Any) -> None:
        """After Home answered a message that was not the answer, the chat says the teams' question still waits for it: once
        a question (the review of 2026-11-22: it was said after every message)."""
        from ..teamspace.lead import flush_held, still_waiting_due
        from .store import now

        if not still_waiting_due(drafts.get(draft_id).get("messages") or [], task):
            flush_held(drafts, draft_id)
            return
        said = {"id": "m" + secrets.token_hex(5), "role": "agent", "kind": "text", "at": now(),
                "text": "The teams' question above still waits for your answer; reply to it here when you are ready.",
                "team": {"from": "lead", "kind": "still_waiting", "task_id": task.id, "project_id": task.project_id,
                         "thread_id": task.requester.thread_id}}
        drafts.update(draft_id, lambda d: d["messages"].append(said))
        drafts.emit(draft_id, "chat", said)
        flush_held(drafts, draft_id)  # a card held under a lock no turn's end flushed follows (review F4)

    def _answer_teams(draft_id: str, text: str, project_id: str, task: Any) -> None:
        """The person's words join the chat, and go to the Lead as their answer (recorded as theirs, carried to the team)."""
        from ..teamspace import lead
        from .store import now

        said = {"id": "u" + secrets.token_hex(5), "role": "user", "kind": "text", "text": text[:2000], "at": now()}
        drafts.update(draft_id, lambda d: d["messages"].append(said))
        drafts.emit(draft_id, "chat", said)
        person, initiator = lead.person_of(None)
        out = lead.answer(services, project_id, task.id, person=person, text=text, initiator=initiator)
        words = lead.answered_words(out)  # "given to the teams" only when a step recorded it (the review of 2026-11-22)
        told = {"id": "m" + secrets.token_hex(5), "role": "agent", "kind": "text", "text": words, "at": now(),
                "team": {"from": "lead", "kind": "answered", "task_id": task.id, "project_id": project_id,
                         "thread_id": task.requester.thread_id}}
        drafts.update(draft_id, lambda d: d["messages"].append(told))
        drafts.emit(draft_id, "chat", told)
        lead.flush_held(drafts, draft_id)  # this route holds no turn: a card held meanwhile follows the answer (review F4)

    @router.post("/api/drafts/{draft_id}/messages", status_code=202, response_model=Doc)
    async def message(draft_id: str, payload: AnyObject):
        get(draft_id)
        text = str(dump(payload).get("text", "")).strip()
        if not text:
            raise HTTPException(422, "Write a message first")
        busy = await asyncio.to_thread(answering, draft_id)  # first: nothing awaits between the check below and registering the turn
        if busy or ((draft_id + ":agent") in jobs and not jobs[draft_id + ":agent"].done()):
            raise HTTPException(409, "The agent is still answering")
        built = get(draft_id).get("project_id")
        waiting = _teams_waiting(draft_id, built)
        from ..teamspace import lead as _lead

        if waiting is not None and _lead.is_answer(text, waiting):  # 2026-11-21: the teams asked this person a question: this answers it
            background(draft_id + ":agent", lambda: _answer_teams(draft_id, text, built, waiting))
            return {"accepted": True}
        if built and projects is not None and services is not None:  # a built project's chat: the Home orchestrator and its team answer
            from .orchestrator import Orchestrator

            home = agent(draft_id)

            def built_turn() -> None:
                home.reply_built(draft_id, text, Orchestrator(services, home), built)
                if waiting is not None:  # a question of their own, or the request again: the teams' question still waits, said once
                    _still_waiting(draft_id, waiting)
            background(draft_id + ":agent", built_turn)
            return {"accepted": True}
        background(draft_id + ":agent", lambda: (agent(draft_id).reply(draft_id, text), twin_after(draft_id, "reply", text)))
        return {"accepted": True}

    @router.post("/api/drafts/{draft_id}/twin/messages", status_code=202, response_model=Doc)
    async def twin_message(draft_id: str, payload: AnyObject):
        """25.4: a message to Claude alone (the system never sees it); Claude answers in its own lane."""
        get(draft_id)
        text = str(dump(payload).get("text", "")).strip()
        if not text:
            raise HTTPException(422, "Write a message first")
        twin_home = closed("twin.home", "The twin lane")

        home, _gateway = workspace()
        if not twin_home.settings(home)["on"]:
            raise HTTPException(409, "Claude beside the system is off in this workspace (the owner's switch)")
        from .. import experience  # every action is in the session record: a message to Claude alone too

        experience.record("chat.person", "person", {"text": text[:4000], "surface": "twin"}, conversation=draft_id)
        await asyncio.to_thread(twin_after, draft_id, "message", text[:4000], "claude")
        return {"accepted": True}

    @router.post("/api/drafts/{draft_id}/understanding", response_model=Doc)
    async def edit_understanding(draft_id: str, payload: AnyObject):
        """25.5: the person corrects a field of the understanding ({"field", "value"}); recorded from their words through the draft guard."""
        get(draft_id)
        body = dump(payload)
        field, value = str(body.get("field") or ""), str(body.get("value") or "")
        if await asyncio.to_thread(answering, draft_id):
            raise HTTPException(409, "The agent is still answering")
        try:
            result = await asyncio.to_thread(lambda: HomeAgent(drafts, None).edit(draft_id, field, value))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if "error" in result:
            raise HTTPException(422, result["error"])
        twin_after(draft_id, "edit", f"{field}: {value}")
        return _public(drafts.get(draft_id))

    @router.post("/api/drafts/{draft_id}/twin/pick", response_model=Doc)
    async def twin_pick(draft_id: str, payload: AnyObject):
        """25.5: the person says which answer to a Home step is right ({"step", "arm": "system" | "ai_first"}): the step's truth, a person's pick."""
        get(draft_id)
        body = dump(payload)
        twin_home = closed("twin.home", "The twin lane")

        home, gateway = workspace()
        try:
            out = await asyncio.to_thread(twin_home.HomeTwin(drafts, gateway, home).pick, draft_id, str(body.get("step") or ""), str(body.get("arm") or ""))
        except (KeyError, ValueError) as exc:
            raise HTTPException(422, str(exc).strip("'")) from None
        from .. import experience

        experience.record("decision.accepted", "person", {"point": "twin.pick", "choice": {"step": out["step"], "arm": out["arm"]}, "by": "person"},
                          conversation=draft_id)
        return out

    @router.post("/api/drafts/{draft_id}/twin/budget", response_model=Doc)
    async def twin_budget(draft_id: str, payload: AnyObject):
        """25.10: add to this draft's Claude budget ({"add_eur": n}; 1.5 by default), within the person's own monthly limit; audited."""
        get(draft_id)
        from .. import audit, limits
        from ..accounts.principal import current
        from ..experience import hooks
        twin_home = closed("twin.home", "The twin lane")

        body = dump(payload)
        add = body.get("add_eur", twin_home.RAISE_STEP)
        home, gateway = workspace()
        who = current()
        room = None
        if limits.on() and who is not None and who.user_id:  # what is left of the person's own month
            from ..models.usage import month_start

            usage = getattr(gateway, "usage", None)
            cap = limits.user_monthly(who.user_id, home)
            spent = usage.spent(month_start(), user_id=who.user_id) if usage is not None else 0.0
            room = None if cap is None else max(0.0, cap - spent)
        try:
            out = await asyncio.to_thread(twin_home.HomeTwin(drafts, gateway, home).raise_budget, draft_id, add,
                                          getattr(who, "user_id", None) or "owner", room)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        audit.record_for(drafts, "policy", "human", draft_id=draft_id, move="raise_twin_budget", status="allowed",
                         args={"before": out["before"], "after": out["session_eur"]})
        hooks.settings_changed({"twin_session_eur": out["session_eur"]}, conversation=draft_id)
        return out

    @router.get("/api/drafts/{draft_id}/twin", response_model=Doc)
    async def twin_view(draft_id: str):
        """25.4: Claude's lane on this draft: its conversation, its last record, and each Home step's two answers."""
        get(draft_id)
        from ..extensions import optional

        twin_home = optional("twin.home")
        if twin_home is None:  # the open edition: no lane to show (the page reads it as off)
            return {"on": False, "available": False}
        home, gateway = workspace()
        return await asyncio.to_thread(twin_home.HomeTwin(drafts, gateway, home).view, draft_id)

    @router.post("/api/drafts/{draft_id}/pack", response_model=Draft)
    async def choose_pack(draft_id: str, payload: AnyObject):
        get(draft_id)
        key = dump(payload).get("key")
        a = agent(draft_id)
        if key in (None, "", "auto"):
            det = packs.detect(drafts.get(draft_id)["problem"], drafts.get(draft_id).get("analysis"))
            a.set_pack(draft_id, det["key"], det["source"], det["why"])
        elif key in packs.KEYS:
            a.set_pack(draft_id, key, "user", "You chose this pack.")
            await asyncio.to_thread(a.pack_chosen, draft_id)  # H2: a pack is a prediction's: choosing one is choosing a prediction
        else:
            raise HTTPException(422, "Unknown pack")
        a.refresh_workflow(draft_id)
        return _public(drafts.get(draft_id))

    @router.post("/api/drafts/{draft_id}/intent", response_model=Draft)
    async def choose_intent(draft_id: str, payload: AnyObject):
        """H2: the person's choice of the kind of help wins over Home's reading and labels it."""
        get(draft_id)
        track = dump(payload).get("track")
        if track in (None, ""):
            await asyncio.to_thread(agent(draft_id).clear_intent, draft_id)
            return _public(drafts.get(draft_id))
        if track not in intents.TRACKS:
            raise HTTPException(422, "Unknown type of help: " + ", ".join(intents.TRACKS))
        await asyncio.to_thread(agent(draft_id).choose_intent, draft_id, track)
        return _public(drafts.get(draft_id))

    @router.post("/api/drafts/{draft_id}/brief", response_model=Draft)
    async def set_brief(draft_id: str, payload: AnyObject):
        """H4: the person changes one field of what DCLab understood for this kind of help; their words, source user."""
        get(draft_id)
        body = dump(payload)
        try:
            await asyncio.to_thread(agent(draft_id).set_brief, draft_id, str(body.get("track") or ""), str(body.get("field") or ""),
                                    str(body.get("value") or ""))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return _public(drafts.get(draft_id))

    @router.post("/api/drafts/{draft_id}/answers/{n}/save", response_model=Draft)
    async def save_answer(draft_id: str, n: int, payload: AnyObject):
        """H7c: the person keeps an answer for the notebook export (saved: false lets it go)."""
        get(draft_id)
        try:
            await asyncio.to_thread(agent(draft_id).save_answer, draft_id, n, bool(dump(payload).get("saved", True)))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return _public(drafts.get(draft_id))

    @router.post("/api/drafts/{draft_id}/answers/{n}/edit", response_model=Draft)
    async def edit_answer(draft_id: str, n: int, payload: AnyObject):
        """H7c: one control changes an answer (op, split or grain), applied by code; the new answer joins the chat."""
        get(draft_id)
        change = {k: v for k, v in dump(payload).items() if k in ("op", "split", "grain")}
        if len(change) != 1:
            raise HTTPException(422, "Change one thing at a time: op, split or grain")
        try:
            await asyncio.to_thread(agent(draft_id).edit_answer, draft_id, n, change)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return _public(drafts.get(draft_id))

    @router.get("/api/drafts/{draft_id}/answers/notebook", response_class=Response, responses=download("application/zip"))
    async def answers_notebook(draft_id: str):
        """H7c: the saved answers as a notebook beside the cleaned table; running it computes each answer again and checks
        it against the numbers the chat showed."""
        from .. import home_notebook

        draft = get(draft_id)
        try:
            body = await asyncio.to_thread(home_notebook.archive, drafts, draft)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        await asyncio.to_thread(agent(draft_id).acted, draft_id, "notebook")  # 36.2: the person took the answers away
        return Response(body, media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="answers.zip"'})

    @router.post("/api/drafts/{draft_id}/dashboard/refresh", response_model=Draft)
    async def refresh_dashboard(draft_id: str):
        """H10: every tile of the draft's dashboard computed again on its table now, the run recorded."""
        draft = get(draft_id)
        if not (draft.get("dashboard") or {}).get("board"):
            raise HTTPException(404, "No dashboard yet")
        said = await asyncio.to_thread(agent(draft_id).build_dashboard, draft_id, True)
        if said is None:  # nothing ran (another kind of help now, a question open): never claimed as refreshed
            raise HTTPException(409, "Nothing was refreshed: the conversation is not on its dashboard now, or a question waits for your answer")
        return _public(drafts.get(draft_id))

    @router.get("/api/drafts/{draft_id}/prepared", response_class=Response, responses=download("application/octet-stream"))
    async def prepared_table(draft_id: str, format: str = "csv"):
        """H9: the prepared table (a new file beside the original) as CSV, Excel or Parquet."""
        import io

        import pandas as pd

        from . import prepare

        draft = get(draft_id)
        rec = draft.get("recipe") or {}
        path = drafts.data_dir(draft_id) / str(rec.get("file") or prepare.PREPARED)
        if not rec.get("done") or not path.is_file():
            raise HTTPException(404, "No prepared table yet")
        fmt = prepare.FORMATS.get(format.lower())
        if fmt is None:
            raise HTTPException(422, "Formats: csv, excel, parquet")
        frame = await asyncio.to_thread(pd.read_parquet, path)
        if fmt in ("csv", "xlsx"):  # a text cell that would open as a live formula in a spreadsheet stays text
            frame = prepare.safe_cells(frame)
        out = io.BytesIO()
        if fmt == "csv":
            await asyncio.to_thread(lambda: out.write(frame.to_csv(index=False).encode("utf-8")))
        elif fmt == "xlsx":
            await asyncio.to_thread(lambda: frame.to_excel(out, index=False))
        else:
            await asyncio.to_thread(lambda: frame.to_parquet(out, index=False))
        media = {"csv": "text/csv", "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "parquet": "application/octet-stream"}[fmt]
        await asyncio.to_thread(agent(draft_id).acted, draft_id, "export")  # 36.2: the person took the prepared table
        return Response(out.getvalue(), media_type=media, headers={"Content-Disposition": f'attachment; filename="prepared.{fmt}"'})

    @router.put("/api/drafts/{draft_id}/data", response_model=Doc, openapi_extra=OCTET)
    async def upload(draft_id: str, request: Request, filename: str):
        get(draft_id)
        name = studio_data.safe_name(filename)
        if not name:
            raise HTTPException(422, "Give the file a name")
        body = await request.body()
        if not body:
            raise HTTPException(422, "The file is empty")
        if len(body) > MAX_UPLOAD:
            raise HTTPException(413, "Files up to 200 MB; for larger tables connect the source instead")
        from ..agentic.services import charge_upload

        if services is not None:
            await asyncio.to_thread(services.job_room)  # its pipeline is a job: refused before anything is stored or charged (package 10.6)
        await asyncio.to_thread(charge_upload, len(body))  # the day's allowance
        (drafts.data_dir(draft_id) / name).write_bytes(body)
        asset = await asyncio.to_thread(pipeline.new_asset, drafts, draft_id, "upload", name, name, bytes=len(body))
        process(draft_id, asset["id"])
        return asset

    @router.post("/api/drafts/{draft_id}/data/from-draft", response_model=Doc)
    async def bring_table(draft_id: str, payload: AnyObject):
        """{"draft": another draft's id}: that draft's table, copied into this one (21.3), so a file of cases and the
        table it labels are read together; the other draft is left as it was."""
        get(draft_id)
        if services is not None:
            await asyncio.to_thread(services.job_room)  # its pipeline is a job (package 10.6)
        try:
            brought = await asyncio.to_thread(bring_from_draft, drafts, draft_id, str(dump(payload).get("draft") or ""))
        except BringRefused as refused:
            raise HTTPException(refused.status, str(refused)) from None
        process(draft_id, brought["id"])
        return brought

    @router.post("/api/drafts/{draft_id}/data/sample", response_model=Doc)
    async def sample(draft_id: str, payload: AnyObject):
        get(draft_id)
        if services is not None:
            await asyncio.to_thread(services.job_room)  # its pipeline is a job (package 10.6): refused before a copy is made
        key = str(dump(payload).get("key", ""))
        if key not in {s["key"] for s in studio_data.sample_catalog()}:
            raise HTTPException(404, "Unknown sample dataset")
        frame, policy = await asyncio.to_thread(studio_data.load_sample, key)
        name = f"{key}.parquet"
        await asyncio.to_thread(pipeline._to_parquet, frame, drafts.data_dir(draft_id) / name)
        asset = await asyncio.to_thread(pipeline.new_asset, drafts, draft_id, "sample", key, name, suggestion=_suggestion(policy))
        process(draft_id, asset["id"])
        return asset

    @router.post("/api/drafts/{draft_id}/data/synthetic", status_code=202, response_model=Doc)
    async def synthetic_data(draft_id: str, payload: AnyObject):
        """Body ``{proposal}`` (a design's id from /data/synthetic/design, its rows kept), or ``{prompt, rows, template}``
        (rows 100 to 200,000, default 5,000). Generates the table in the background and attaches it to the draft."""
        get(draft_id)
        body = dump(payload)
        from . import synthetic

        rows = max(100, min(int(body.get("rows") or 5000), 200_000))
        template = body.get("template") or None
        if template is not None and template not in synthetic.TEMPLATES:
            raise HTTPException(422, "Unknown template")
        proposal = str(body.get("proposal") or "") or None  # the design the person approved in the chat
        if proposal:
            from . import synthetic_design

            try:
                spec, _ = synthetic_design.stored(drafts, draft_id, proposal)
            except KeyError as exc:
                raise HTTPException(409, exc.args[0]) from None
            rows, template = spec.rows, None
        payload = {"draft_id": draft_id, "prompt": str(body.get("prompt", "")), "rows": rows, "template": template, "proposal": proposal}
        if services is None:
            background(f"{draft_id}:synthetic", work_now().simulate, draft_id, payload["prompt"], rows, template, "human", proposal)
        else:
            services.submit("synthetic", f"{draft_id}:synthetic", payload, busy="Synthetic data is already being generated for this draft")
        return {"accepted": True, "rows": rows, "template": template}

    @router.post("/api/drafts/{draft_id}/data/synthetic/design", response_model=Doc)
    async def design_synthetic(draft_id: str, payload: AnyObject):
        """Body ``{description, rows}`` (rows 100 to 200,000, default 5,000; say the count here, not in the description), or
        ``{cancel: true}``. The second way to simulate data: describe the table in the chat, see its design as a message, approve it (POST
        /data/synthetic with its id) or describe a change (this again). ``{cancel: true}`` drops the design. Nothing is
        created here."""
        get(draft_id)
        body = dump(payload)
        from . import synthetic_design

        if body.get("cancel"):
            await asyncio.to_thread(synthetic_design.close, drafts, draft_id)
            return {"cancelled": True}
        rows = max(100, min(int(body.get("rows") or 5000), 200_000))
        client = models.client("synthetic_schema", draft_id=draft_id)
        try:
            proposal = await asyncio.to_thread(synthetic_design.propose, drafts, work_now().agent(draft_id), client, draft_id, str(body.get("description") or ""), rows)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return {"proposal": proposal["id"], "summary": proposal["summary"]}

    @router.get("/api/synthetic/templates", response_model=Page)
    async def synthetic_templates():
        """The built-in synthetic tables, and whether a model is configured to design one from a description instead."""
        from . import synthetic

        return {"model": models.available("synthetic_schema"), "templates": synthetic.template_catalog()}

    # ------------------------------------------------------------------ data connectors (dclab_rnd/connectors)
    # Each import downloads into the draft's data folder in a worker thread, then registers the file as an
    # asset and processes it in the background exactly like an upload. Credentials live on the server only.
    def text_field(body: dict[str, Any], key: str, required: bool = False, limit: int = 300) -> str | None:
        value = body.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            if required:
                raise HTTPException(422, f"{key} is required")
            return None
        if not isinstance(value, str) or len(value) > limit:
            raise HTTPException(422, f"{key} must be text of at most {limit:,} characters")
        return value.strip()

    async def connect(draft_id: str, kind: str, name: str, fetch: Callable[[Path], dict[str, Any]]) -> dict[str, Any]:
        get(draft_id)
        if services is not None:
            await asyncio.to_thread(services.job_room)  # its pipeline is a job (package 10.6): refused before anything is downloaded
        directory = drafts.data_dir(draft_id)
        try:
            meta = await asyncio.to_thread(fetch, directory)
        except connectors.BadInput as exc:
            raise HTTPException(422, str(exc)) from None
        except connectors.ConnectorError as exc:
            raise HTTPException(400, str(exc)) from None
        size = (directory / meta["filename"]).stat().st_size
        from ..agentic.services import charge_upload

        try:
            await asyncio.to_thread(charge_upload, size)  # a connector's import counts against the day's allowance too (package 10.6)
        except HTTPException:
            (directory / meta["filename"]).unlink(missing_ok=True)
            raise
        asset = await asyncio.to_thread(pipeline.new_asset, drafts, draft_id, kind, name, meta["filename"], source=meta["source"], bytes=size)
        process(draft_id, asset["id"])
        return asset

    @router.get("/api/connectors", response_model=Page)
    async def connectors_status():
        return await asyncio.to_thread(connectors.status)

    @router.post("/api/connectors/kaggle/search", response_model=list[Doc])
    async def kaggle_search(payload: AnyObject):
        from ..connectors import kaggle

        body = dump(payload)
        query = text_field(body, "query", required=True, limit=200)
        try:
            page = int(body.get("page") or 1)
        except (TypeError, ValueError):
            raise HTTPException(422, "page must be a number") from None
        try:
            return await asyncio.to_thread(kaggle.search, query, page)
        except connectors.BadInput as exc:
            raise HTTPException(422, str(exc)) from None
        except connectors.ConnectorError as exc:
            raise HTTPException(400, str(exc)) from None

    @router.post("/api/drafts/{draft_id}/data/kaggle", response_model=Doc)
    async def data_kaggle(draft_id: str, payload: AnyObject):
        from ..connectors import kaggle

        get(draft_id)
        body = dump(payload)
        ref = text_field(body, "ref", required=True, limit=200)
        file = text_field(body, "file", limit=255)
        if not kaggle.valid_ref(ref):
            raise HTTPException(422, "A Kaggle dataset is written owner/dataset-name")
        name = ref + (f" · {file}" if file else "")
        return await connect(draft_id, "kaggle", name, lambda directory: kaggle.download(ref, directory, file))

    @router.post("/api/drafts/{draft_id}/data/hf", response_model=Doc)
    async def data_hf(draft_id: str, payload: AnyObject):
        hf = closed("connectors.hf", "The Hugging Face connector")

        get(draft_id)
        body = dump(payload)
        dataset = text_field(body, "dataset", required=True, limit=200)
        revision, config = text_field(body, "revision", limit=200), text_field(body, "config", limit=100)
        split = text_field(body, "split", limit=100) or "train"
        name = f"{dataset} · {config + ' · ' if config else ''}{split}"
        return await connect(draft_id, "hf", name, lambda directory: hf.fetch(dataset, directory, revision, split, config))

    @router.post("/api/drafts/{draft_id}/data/database", response_model=Doc)
    async def data_database(draft_id: str, payload: AnyObject):
        from ..connectors import db

        get(draft_id)
        body = dump(payload)
        connection = text_field(body, "connection", required=True, limit=60)
        table, query = text_field(body, "table", limit=200), text_field(body, "query", limit=db.MAX_QUERY)
        if (table is None) == (query is None):
            raise HTTPException(422, "Give either a table name or a query")
        try:
            limit = int(body.get("limit") or 200_000)
        except (TypeError, ValueError):
            raise HTTPException(422, "limit must be a number") from None
        name = f"{connection.lower()} · {table or 'query'}"
        return await connect(draft_id, "database", name, lambda directory: db.fetch(connection, directory, table, query, limit))

    @router.post("/api/drafts/{draft_id}/data/cloud", response_model=Doc)
    async def data_cloud(draft_id: str, payload: AnyObject):
        cloud = closed("connectors.cloud", "The cloud storage connector")

        get(draft_id)
        body = dump(payload)
        uri = text_field(body, "uri", required=True, limit=1100)
        return await connect(draft_id, "cloud", uri, lambda directory: cloud.fetch(uri, directory))

    def _close_cut_turn(draft_id: str, history: list[dict[str, Any]]) -> None:
        """2026-12-02: a turn whose server stopped (a restart, Ctrl-C) never said it ended, so every later page showed
        "Working on it" for ever and kept the person's message from being sent. When the history's last word on thinking is
        "thinking" and no turn holds the draft, the end is written once, with a note."""
        said = [e["data"]["thinking"] for e in history if e.get("kind") == "status" and "thinking" in (e.get("data") or {})]
        if not said or said[-1] is not True:
            return
        if answering(draft_id) or ((draft_id + ":agent") in jobs and not jobs[draft_id + ":agent"].done()):
            return
        # 2026-12-08: what the cut turn was writing on the page (a reply's words, the no-data card's draft) was never
        # checked and no message took its place: it goes, or every later page would show it under "writing"
        tokens = [e.get("data") or {} for e in history if e.get("kind") == "token"]
        gone = {t.get("id") for t in tokens if t.get("drop")} | {(e.get("data") or {}).get("id") for e in history if e.get("kind") == "chat"}
        for live in dict.fromkeys(t.get("id") for t in tokens):
            if live and live not in gone:
                drafts.emit(draft_id, "token", {"id": live, "drop": True})
        drafts.emit(draft_id, "status", {"thinking": False, "note": "The last answer was cut off before it finished (the server stopped). Send your message again."})

    @router.get("/api/drafts/{draft_id}/events", response_class=StreamingResponse, responses={200: {"content": {"text/event-stream": {}}, "description": "The draft's events, as server-sent events"}})
    async def events(draft_id: str, request: Request, after: int = 0, wait: float = STREAM_SECONDS):
        get(draft_id)
        start = int(request.headers.get("last-event-id") or after or 0)
        limit = max(0.0, min(float(wait), STREAM_SECONDS))  # how long to keep the stream open (tests use a short one)

        # On PostgreSQL the stream sleeps until an instance commits an event for this draft (LISTEN/NOTIFY, package 10.5),
        # with a slow poll as the fallback; on files it polls, as one process writes them.
        listening = drafts.wait_for_events() if hasattr(drafts, "wait_for_events") else None

        async def stream():
            loop = asyncio.get_running_loop()
            seq, began, quiet = start, loop.time(), loop.time()
            yield "retry: 1500\n\n"
            # subscribed before the first read: an event committed between a read and the wait still wakes the stream
            woken = listening.subscribe(draft_id) if listening is not None else None
            replay = start == 0  # a page reading the whole history: a turn cut off earlier is closed before it is shown
            try:
                first = True
                while first or loop.time() - began < limit:
                    first = False
                    if await request.is_disconnected():
                        break
                    if woken is not None:
                        woken.clear()
                    new = await asyncio.to_thread(drafts.events, draft_id, seq)
                    if replay:
                        replay = False
                        await asyncio.to_thread(_close_cut_turn, draft_id, new)
                        new += await asyncio.to_thread(drafts.events, draft_id, new[-1]["seq"] if new else seq)
                    for event in new:
                        seq = event["seq"]
                        if event["kind"] == "chat" and isinstance(event.get("data"), dict) and event["data"].get("team") \
                                and not _cards_for_reader([event["data"]]):
                            continue  # another person's card from the Lead (see _cards_for_reader)
                        yield f"id: {seq}\nevent: {event['kind']}\ndata: {json.dumps(event['data'], ensure_ascii=False, default=str)}\n\n"
                    if new:
                        quiet = loop.time()
                        continue
                    left = max(0.05, limit - (loop.time() - began))
                    if woken is not None and listening.connected.is_set():
                        try:
                            await asyncio.wait_for(woken.wait(), min(2.0, left))
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(min(0.4, left))
                    if loop.time() - quiet >= 15:
                        yield ": keep-alive\n\n"
                        quiet = loop.time()
            finally:
                if woken is not None:
                    listening.unsubscribe(draft_id, woken)
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @router.get("/api/drafts/{draft_id}/card", response_model=Doc)
    async def draft_card(draft_id: str):
        """The problem card (20.1): the family, the label situation, the questions still open and whether a project
        can be built yet, with why not."""
        from .card import card_of, meeting

        draft = get(draft_id)
        card = await asyncio.to_thread(card_of, draft)
        met, verdict = await asyncio.to_thread(meeting, draft, drafts, True)  # 20.4: what the problem and the data disagree on; 30.13: G2
        return {**card.model_dump(mode="json"), "meets_data": met.model_dump(mode="json") if met is not None else None,
                "fit": verdict.model_dump(mode="json") if verdict is not None else None}

    @router.post("/api/drafts/{draft_id}/fit/accept", response_model=Doc)
    async def draft_fit_accept(draft_id: str, payload: AnyObject):
        """30.13: the person accepts the fit verdict's edits (all, or those named by field): each is written as their
        answer, the card is built again from it, and the new verdict is returned."""
        from .card import accept_fit, meeting

        from .card import card_of

        draft = get(draft_id)
        checked, verdict = await asyncio.to_thread(meeting, draft, drafts, True)
        if verdict is None:
            raise HTTPException(409, "There is no table yet: the problem cannot be checked against data.")
        if not verdict.edits:
            raise HTTPException(409, "The data fits the problem as it is: there is nothing to accept.")
        fields = (dump(payload) or {}).get("fields")
        if fields is not None and not (isinstance(fields, list) and all(isinstance(f, str) for f in fields)):
            raise HTTPException(422, "fields is a list of the card fields to accept, for example [\"unit\"].")
        named = set(fields or [])
        edits = [e.model_dump() for e in verdict.edits if not named or e.field in named]
        if not edits:
            raise HTTPException(422, "None of the fields named is an edit the verdict proposes.")
        owned = {"target_column", "family", "time_column"} & {e["field"] for e in edits}
        if draft.get("solution") and owned:  # the wizard's saved solution is read first: an answer here would change nothing
            raise HTTPException(409, f"The solution is saved in the wizard: change {', '.join(sorted(owned))} there.")
        before, accepted_before = dict(draft.get("understanding") or {}), list(draft.get("fit_accepted") or [])
        card = await asyncio.to_thread(card_of, draft)
        changed: list[str] = []
        drafts.update(draft_id, lambda d: changed.extend(accept_fit(d, edits)))
        _, after = await asyncio.to_thread(meeting, get(draft_id), drafts, True)
        again = {(e.field, e.value) for e in (after.edits if after is not None else [])} & {(e["field"], e["value"]) for e in edits}
        if again:  # the edit came back: it changes nothing the check reads, so it is undone rather than kept as an answer
            drafts.update(draft_id, lambda d: d.update(understanding=before, fit_accepted=accepted_before))
            raise HTTPException(409, "Accepting " + ", ".join(sorted(f for f, _ in again)) + " does not change what the check reads: "
                                     "answer it in the chat instead.")
        from ..ledger import capture  # the person's decision, beside the rule's verdict (the point's truth)

        capture.fit_verdict(get(draft_id), verdict, checked, card, accepted=True)
        from .. import experience

        experience.record("decision.accepted", "person", {"point": "data.fit_verdict", "choice": {"fields": changed}, "by": "person"},
                          conversation=draft_id)
        drafts.emit(draft_id, "fit", {"accepted": changed, "verdict": after.verdict if after is not None else None})
        return {"accepted": changed, "fit": after.model_dump(mode="json") if after is not None else None}

    def asset_frame(draft_id: str, asset_id: str):
        """A ready table of the draft, as cleaned (what the project would get)."""
        import pandas as pd

        draft = get(draft_id)
        asset = next((a for a in draft["assets"] if a["id"] == asset_id), None)
        if asset is None or asset.get("status") != "ready":
            raise HTTPException(404, "No ready table with that id in this draft")
        return pd.read_parquet(drafts.data_dir(draft_id) / asset.get("clean_file", "clean.parquet")), asset

    @router.get("/api/drafts/{draft_id}/assets/{asset_id}/download", response_class=Response, responses=download("text/csv"))
    async def download_asset(draft_id: str, asset_id: str):
        """25.13 (the owner: "synthetic data created, but where is it?"): the table as cleaned, a synthetic one too, as CSV."""
        frame, asset = await asyncio.to_thread(asset_frame, draft_id, asset_id)
        body = await asyncio.to_thread(lambda: frame.to_csv(index=False).encode("utf-8"))
        name = studio_data.safe_name(Path(asset.get("name") or "data").stem + (" (synthetic)" if asset.get("synthetic") else "") + ".csv") or "data.csv"
        return Response(body, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @router.get("/api/drafts/{draft_id}/assets/{asset_id}/rows", response_model=Doc)
    async def asset_rows(draft_id: str, asset_id: str, offset: int = 0, limit: int = 50):
        """25.13: a page of the table's rows, for the person to look at (never sent to a model)."""
        import json as _json

        frame, asset = await asyncio.to_thread(asset_frame, draft_id, asset_id)
        offset, limit = max(0, offset), max(1, min(limit, 200))
        page = frame.iloc[offset:offset + limit]
        rows = _json.loads(page.to_json(orient="values", date_format="iso", default_handler=str))
        return {"columns": [str(c) for c in frame.columns], "rows": rows, "offset": offset, "total": int(len(frame)),
                "synthetic": bool(asset.get("synthetic")), "name": asset.get("name")}

    @router.get("/api/drafts/{draft_id}/map", response_model=Doc)
    async def draft_map(draft_id: str):
        """The problem map (24.2): the problem as parts and sub-problems with what each reads of the others and how their results combine,
        the reviewer's questions, and whether the person confirmed it. A draft with no stored map shows the rules' proposal; looking writes nothing."""
        from . import map as problem_map

        draft = get(draft_id)
        return await asyncio.to_thread(problem_map.view, draft, problem_map.advisor_for(models, draft_id=draft_id))

    @router.get("/api/drafts/{draft_id}/solution-map", response_model=Doc)
    async def draft_solution_map(draft_id: str):
        """The solution map (24.4): the problem map answered, a block per part (its approach, its split, the steps of its workflow), the composition's
        steps and one holdout design for the whole, read once by the composition. Looking writes nothing and asks no model."""
        from . import map as problem_map

        draft = get(draft_id)
        return await asyncio.to_thread(problem_map.solution_view, draft)

    @router.post("/api/drafts/{draft_id}/map", response_model=Doc)
    async def draw_map(draft_id: str, payload: AnyObject = None):
        """Draw the map and keep it as the draft's (``redraw`` true draws it again, which drops the person's edits and confirmation)."""
        from . import map as problem_map

        prediction_only(get(draft_id))  # H2 (the review): the problem map and its routes are a prediction's
        redraw = dump(payload).get("redraw") is True  # only a JSON true: "false" and 1 are not a request to drop the person's edits
        return await asyncio.to_thread(problem_map.draw, drafts, draft_id, advisor=problem_map.advisor_for(models, draft_id=draft_id), redraw=redraw)

    @router.post("/api/drafts/{draft_id}/map/edit", response_model=Doc)
    async def edit_map(draft_id: str, payload: AnyObject):
        """A person's change to the map: ``action`` is add (title, family, ...), remove (part), merge (keep, other) or confirm. The validator
        refuses a change that would make the map unsound, with its reasons (409), and the map stays as it was."""
        from dclab_core.mapping import MapEditRefused

        from . import map as problem_map

        prediction_only(get(draft_id))  # H2 (the review)
        body = dump(payload)
        action = body.get("action")
        allowed = {k: v for k, v in body.items() if k in {key for keys in problem_map.EDIT_KEYS.values() for key in keys}}  # the edit's own arguments, nothing else
        try:
            return await asyncio.to_thread(lambda: problem_map.edit(drafts, draft_id, action if isinstance(action, str) else "", advisor=problem_map.advisor_for(models, draft_id=draft_id), **allowed))
        except MapEditRefused as refused:
            raise HTTPException(409, "; ".join(refused.issues)) from None

    @router.post("/api/drafts/{draft_id}/build", status_code=201, response_model=Project)
    async def build(draft_id: str):
        """The wizard's build: direct whatever the team's switch (``orchestra/settings.py``): the person set the solution here."""
        draft = get(draft_id)
        if draft.get("project_id"):
            try:
                return projects.get(draft["project_id"])
            except KeyError:
                pass
        prediction_only(draft)
        try:
            return await asyncio.to_thread(build_project, drafts, projects, draft_id)
        except BuildRefused as exc:
            from .. import experience

            experience.record("draft.refused", "system", {"reason": str(exc)[:2000], "rule": exc.rule}, conversation=draft_id)
            raise HTTPException(409, str(exc)) from None

    # ------------------------------------------------------------------------------------------------ 28.8: the team's walk
    @router.get("/api/drafts/{draft_id}/team", response_model=Doc)
    async def team_board(draft_id: str):
        """The understanding walk on this draft as it stands: its last board (the node that worked, what it found), the pause
        waiting for the person, and its last record. Nothing runs."""
        get(draft_id)
        team = closed("orchestra.service", "The understanding team")

        home, _ = workspace()
        return await asyncio.to_thread(team.view, home, f"draft:{draft_id}")

    @router.post("/api/drafts/{draft_id}/team", response_model=Doc)
    async def team_walk(draft_id: str, payload: AnyObject | None = Body(None)):
        """Start the understanding walk, or resume it: ``{"answer": "..."}`` answers the question it waits on, ``{"approve": true}``
        (or false) the confirmation or approval; it runs until its next pause or its end, and says which."""
        prediction_only(get(draft_id))  # H2 (the review): the understanding walk leads to a build, a prediction's
        if (draft_id + ":agent") in jobs or await asyncio.to_thread(answering, draft_id):
            raise HTTPException(409, "the agent is answering this draft: try again when it is done")
        team = closed("orchestra.service", "The understanding team")

        home, gateway = workspace()
        try:
            resume = await asyncio.to_thread(team.resume_value, home, f"draft:{draft_id}", dump(payload))
            return await asyncio.to_thread(team.walk_draft, home, drafts, projects, agent(draft_id), draft_id, resume, gateway)
        except team.WrongAnswer as exc:  # words for a question, a yes or no for a confirmation or an approval
            raise HTTPException(422, str(exc)[:300]) from None
        except ValueError as exc:  # nothing to resume: no pause is open
            raise HTTPException(409, str(exc)[:300]) from None

    def team_on() -> bool:
        """28.8: the workspace's switch: Home's build goes through the understanding team's walk."""
        from ..extensions import optional

        team_settings = optional("orchestra.settings")
        if team_settings is None:  # the open edition has no understanding team: Home builds directly
            return False
        home, _ = workspace()
        return bool(team_settings.settings(home)["on"])

    async def build_through_team(draft_id: str, inline: bool = False) -> None:
        """28.8: the switch on: the understanding walk builds (``orchestra.service.build_draft``), or a 409 says what it asks
        first or why it stopped. ``inline``: called from the Home agent's own turn ("build it", its build tool): the walk runs in
        this thread, which holds the draft's turn (another thread would wait on it for ever: the review of 28.8)."""
        team = closed("orchestra.service", "The understanding team")

        home, gateway = workspace()
        try:
            if inline:
                team.build_draft(home, drafts, projects, agent(draft_id), draft_id, gateway)
            else:
                await asyncio.to_thread(team.build_draft, home, drafts, projects, agent(draft_id), draft_id, gateway)
        except team.TeamWaits as waits:
            raise HTTPException(409, str(waits), headers={"X-DCLab-Rule": waits.rule}) from None

    async def quick_build(draft_id: str, inline: bool = False, team: bool = False) -> dict[str, Any]:
        """25.13: "build it" in one step (the owner, 2026-10-16: the wizard and a page of stages to start by hand were not
        practical). The solution the audit proposes is accepted as it stands (its forbidden columns, identifiers and
        time column, as the wizard ticks them by default), the project is built and its five stages start as a job.
        Every check of the step-by-step path still runs: the target rule, the leakage review, the build's blockers and
        the graph's move; a refusal is a 409 that says what is missing, for the chat to ask."""
        from .. import context
        from .card import card_of

        draft = get(draft_id)
        svc = context.services() or services
        if not draft.get("project_id"):
            prediction_only(draft)  # H2: "build it" is a prediction's
        if draft.get("project_id"):
            try:
                project = projects.get(draft["project_id"])
                return {"project_id": project["id"], "name": project.get("name"), "started": False,
                        "note": "This draft is a project already: open it to run or follow its stages."}
            except KeyError:
                pass
        asset = next((a for a in draft.get("assets") or [] if a.get("id") == draft.get("active_asset") and a.get("status") == "ready"), None)
        if asset is None:
            raise HTTPException(409, "There is no table to train on yet: upload or connect one, or say “simulate data” and I'll make a synthetic one.")
        u = draft.get("understanding") or {}
        columns = [str(c.get("name")) for c in (draft.get("analysis") or {}).get("columns") or []]
        said = [u.get("target")] + [q.get("answered") for q in draft.get("questions") or [] if q.get("field") == "target"]
        said.append((asset.get("suggestion") or {}).get("target"))
        named = next((str(v) for v in said if isinstance(v, str) and v in columns), None)
        # live, 2026-10-16: words that read "nothing labelled" built an anomaly project on a table whose simulated label
        # column was named: a named outcome column means a supervised solution, whatever the card inferred
        unlabelled = card_of(draft).family.value == "anomaly" and plans.label_asset(draft) is None and named is None
        # 28.8: the switch on, or the Team panel's own approval (``team``): the walk builds, which handles a problem of several parts
        through_team = team or await asyncio.to_thread(team_on)
        from ..kinds.propose import FAMILY_KINDS, NO_OUTCOME

        # S9 (the review): a kind that reads no outcome (segments, a ranking) is built from the card, never asked for an outcome column
        no_outcome = FAMILY_KINDS.get(str(card_of(draft).family.value or "")) in NO_OUTCOME and named is None
        if not draft.get("solution") and not unlabelled and not no_outcome and not (through_team and named is None):
            target = named
            if target is None:
                raise HTTPException(409, "Which column is the outcome the model should learn? Name it (for example “the outcome is is_fraud”), then say build again.",
                                    headers={"X-DCLab-Rule": "outcome column"})  # read by code in the lead agent's Home (case_home)
            asked = {"target": target, **({"prediction_moment": u["prediction_moment"]} if u.get("prediction_moment") else {})}
            proposal = await draft_proposal(draft_id, AnyObject.model_validate(asked))
            moment = str(proposal.get("prediction_moment") or u.get("prediction_moment") or "").strip()
            if len(moment) < 8:
                raise HTTPException(409, "When is the prediction made, and what is known at that moment? Tell me in a sentence, then say build again.",
                                    headers={"X-DCLab-Rule": "prediction moment"})
            task = proposal.get("task")
            time_column = (proposal.get("time_candidates") or [None])[0]
            # the owner, 2026-10-20: the audit flagged the time column (signup_date alone separated the classes) and the build was refused
            # on every "yes", the chat telling the person to untick a box it does not show. The plan the chat gave orders the split by
            # this column; as the time column it is never a feature, so it leaves the forbidden list and its flag is kept in the notes.
            flagged = next((f for f in proposal.get("forbidden") or [] if f["column"] == time_column), None) if time_column else None
            note = "Accepted as the audit proposed it, from “build it” on Home."
            if flagged is not None:
                note += (f" `{time_column}` orders the time split and is never a feature; the audit flagged it ({str(flagged.get('reason') or 'a leak signal')[:300]}): "
                         "check that it is known before the prediction moment.")
            # H3.1 (live, HyperAck 2026-10-28): a column kept out on statistics alone, or one the leakage reviewer reads as
            # available, is asked about first, one at a time, with its evidence; the answers decide (column_check.py)
            from . import column_check as checks

            given = (get(draft_id).get("understanding") or {}).get("column_checks") or {}
            answers = {c: a for c, a in given.items() if checks.current(a, target, moment)}  # about this outcome and moment only
            items = checks.disputed(proposal, time_column)
            waiting = [i for i in items if i["column"] not in answers]
            if waiting:
                drafts.update(draft_id, lambda d: d.update(column_check_pending={"item": waiting[0], "moment": moment, "target": target}))
                raise HTTPException(409, checks.question(waiting[0], moment), headers={"X-DCLab-Rule": "column check"})
            decided = {i["column"]: checks.decide(i, answers[i["column"]]) for i in items}
            # H5: a column the person just said is known at the prediction moment is theirs to keep: the plan never keeps it out
            drafts.update(draft_id, lambda d: d.update(person_kept=sorted(c for c, (keep, _why) in decided.items() if keep)))
            note += "".join(" " + why for _, why in decided.values())
            kinded = proposal.get("kind_proposed") is not None  # S9 (the review): the kind the card understood, with its fields and metric
            body = {"target": proposal.get("target") if kinded else target, "task": task, "prediction_moment": moment,
                    **({"kind": proposal["kind"], "kind_fields": proposal.get("kind_fields") or {}} if kinded else {}),
                    "positive_label": str(proposal["positive_label"]) if task == "binary" and proposal.get("positive_label") is not None else None,
                    "forbidden": [{"column": f["column"], "reason": f.get("reason") or "declared unavailable at the prediction moment"}
                                  for f in proposal.get("forbidden") or [] if f["column"] != time_column
                                  and not decided.get(f["column"], (False, ""))[0]],
                    "identifiers": list(proposal.get("identifiers") or []), "time_column": time_column,
                    "group_column": proposal.get("group_column"), "text_columns": list(proposal.get("text_columns") or []), "metric": proposal.get("metric"),
                    "label_source_column": proposal.get("label_source_column"),  # 30.12: the labels' source, never a feature
                    "notes": note}
            await save_solution(draft_id, body, "agent")
        if not get(draft_id).get("settings"):
            rows = int(asset.get("rows") or ((get(draft_id).get("analysis") or {}).get("summary") or {}).get("rows") or 20000)
            # the whole table up to 50,000 rows (live, 2026-10-16: quick mode trained on 3,000 of 100,000 rows and its interval was too wide to use)
            await draft_settings(draft_id, AnyObject.model_validate({"quick": False, "max_rows": min(rows, 50000), "folds": 3}))
        if not get(draft_id).get("project_id") and through_team:
            await build_through_team(draft_id, inline)  # 28.8: the team's walk builds, or says what it asks first
        if not get(draft_id).get("project_id"):
            blockers = await asyncio.to_thread(build_blockers, drafts, draft_id)
            if blockers:  # said with its rule, so the chat can offer the step that clears it (a map to confirm, a question)
                from .. import experience

                experience.record("draft.refused", "system", {"reason": str(blockers[0])[:2000], "rule": blockers[0].rule}, conversation=draft_id)
                raise HTTPException(409, str(blockers[0]), headers={"X-DCLab-Rule": blockers[0].rule})
        built_id = get(draft_id).get("project_id")
        project = projects.get(built_id) if built_id else await build(draft_id)
        plan_note = None
        if project.get("solution"):
            # H5 (the owner, 2026-11-16: "Yes, do it"): the plan is made and what it catches is applied before the first
            # stage runs. Here the rules' plan (instant, no model); the model's plan, which takes minutes, is made in the
            # stages' job. Build project itself is unchanged: this runs after it, on the project it made.
            try:
                from ..tasks import path as task_path

                kept = list(get(draft_id).get("person_kept") or [])
                plan_note = task_path.says(await asyncio.to_thread(lambda: task_path.plan_project(projects, project["id"], person_kept=kept)))
                project = projects.get(project["id"])
            except Exception:  # noqa: BLE001 - a plan that cannot be made never stops a build
                plan_note = None
        draft = get(draft_id)
        plan = [f"{n.get('label')}: {str(n.get('detail') or '').strip()}"[:220].rstrip(": ")
                for n in (draft.get("workflow") or {}).get("nodes") or [] if n.get("label")]
        session_id = None
        if svc is not None and project.get("solution"):
            # the agentic way (the owner, 2026-10-16): the intern takes the project, writes its plan and carries it out (each
            # stage run, checked and approved through the graph's validator, the notebook exported, a report), within the
            # draft's budget; with no model configured it follows the standard plan
            st = draft.get("settings") or {}
            budget = {k: v for k, v in (st.get("budget") or {}).items() if k in ("max_steps", "max_minutes")} or None
            task = (f"{draft['problem']} Build and evaluate a leakage-safe model on the project's table: the solution is set "
                    "(its target, prediction moment and forbidden columns); plan, run and check each stage, then report.")
            try:
                session = await asyncio.to_thread(svc.intern().start, task[:4000], budget, project["id"], by="system")
                # plan_first: this build's own job may make the model's plan before its first stage (jobs/handlers.py)
                await asyncio.to_thread(svc.start_intern_job, session["id"], {"action": "run", "plan_first": True}, False)
                session_id = session["id"]
            except HTTPException as exc:  # a job limit reached: the project stands, and the person is told how to go on
                reason = exc.detail.get("message") if isinstance(exc.detail, dict) else str(exc.detail)
                return {"project_id": project["id"], "name": project.get("name"), "started": False, "session_id": None, "plan": plan[:10],
                        "plan_note": plan_note,
                        "note": f"The project is built, but the agent could not start: {reason} Open the project to start its stages."}
        return {"project_id": project["id"], "name": project.get("name"), "started": session_id is not None, "session_id": session_id,
                "plan": plan[:10], "plan_note": plan_note,
                "note": None if session_id else "The project is built; start its stages from the project page."}

    @router.post("/api/drafts/{draft_id}/build/run", status_code=201, response_model=Doc)
    async def build_and_run(draft_id: str, payload: AnyObject | None = Body(None)):
        """25.13: build the project and start its five stages in one step (what "Let's build the solution" and "build it" do).
        ``{"team": true}`` (28.8, the Team panel's approval of the build): through the understanding walk, whatever the switch."""
        try:
            return await quick_build(draft_id, team=bool(dump(payload).get("team")))
        except HTTPException as exc:
            if (exc.headers or {}).get("X-DCLab-Rule") == "column check":
                # H3.1 (the review of 2026-10-28): a build from a button (the summary's or the Team panel's) asks the column's
                # question in the chat too, so the person's reply there is read as the answer, as after "build it"
                await asyncio.to_thread(agent(draft_id).ask_column_check, draft_id)
            raise

    def build_from_chat(draft_id: str) -> dict[str, Any]:
        """The Home agent's "build it", from its own thread: the same step as the button, a refusal said as its reason."""
        from .. import experience

        if not experience.chat_may_build():  # A7: an external chat builds only through home_build (the Home agent's and the orchestrator's builds alike)
            return {"refused": "A build asked through an external chat goes through home_build, which its host asks the person about first.",
                    "rule": "chat_build"}
        try:
            return asyncio.run(quick_build(draft_id, inline=True))  # the agent's turn is held by this thread
        except HTTPException as exc:
            detail = exc.detail.get("message") if isinstance(exc.detail, dict) else exc.detail
            return {"refused": str(detail), "rule": (exc.headers or {}).get("X-DCLab-Rule")}
        except Exception as exc:  # noqa: BLE001 — the chat always says what happened, never silence
            return {"refused": f"The build failed: {type(exc).__name__}: {str(exc)[:200]}"}

    if fallback is not None:
        fallback.builder = build_from_chat
    else:
        services.build_from_chat = build_from_chat

    app.include_router(router)


def split_of(draft: dict[str, Any]) -> str:
    """The split the engine will use for this draft's solution (stratified until a solution names a time or group column)."""
    from ..studio import engine as studio_engine

    return studio_engine.split_for(draft.get("solution") or {})


def _suggestion(policy: dict[str, Any] | None) -> dict[str, Any] | None:
    if not policy:
        return None
    return {k: policy.get(k) for k in ("target", "task", "positive_label", "forbidden", "identifiers", "time_column", "prediction_moment") if k in policy}


def _coverage(answer: Any) -> str:
    """"complete" only when the answer says every case is labelled and nothing says otherwise; partial by default (a
    wrong "complete" would present a precision floor as exact)."""
    text = str(answer or "").lower()
    if re.search(r"\b(not|n't|never|some|sample|partial|only|few|haven't|didn't)\b|n't\b", text):
        return "partial"
    return "complete" if re.search(r"\b(every|all) (the )?(cases?|frauds?|rows?)\b.*\b(labell?ed|known|found)\b|\bcomplete\b", text) else "partial"


def _entity_column(answer: Any, columns: list[str], keys: Any = ()) -> str | None:
    """The column an answer names as the entity: the column itself, or the one whose name shares a word with it
    ("the biker" finds biker_id); none for "No single entity". ``keys``: the columns unique on every row, never an entity
    (one row a group groups nothing: live, 2026-10-19, "Order (identified by order_id)")."""
    text = str(answer or "").strip()
    if not text or re.search(r"\bno (single )?entity\b", text, re.I):
        return None
    columns = [c for c in columns if c not in set(keys or ())]
    if text in columns:
        return text
    words = {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())}
    named = [c for c in columns if {w[:5] for w in re.findall(r"[a-z]{4,}", c.lower())} & words]
    return sorted(named, key=lambda c: (not re.search(r"(_id|_ref|_no)$", c.lower()), len(c)))[0] if named else None


def _budget_share(answer: Any, projects, project: dict[str, Any]) -> float | None:
    """The review budget as a share of rows: "0.5%", or "50 a day" over the days the table spans (its time column)."""
    if not answer or not project.get("data"):
        return None
    from dclab_core.assess import capacity_share

    from ..studio import data as studio_data

    import pandas as pd  # lazily: the draft store and the chat run without pandas

    span = None
    times = (project["data"].get("profile") or {}).get("time_candidates") or []
    if times:
        frame = studio_data.load_table(studio_data.data_path(projects, project))
        stamps = pd.to_datetime(frame[times[0]], errors="coerce").dropna()
        span = (stamps.max() - stamps.min()).total_seconds() / 86400 if len(stamps) > 1 else None
    share = capacity_share(str(answer), int(project["data"]["rows"]), span)
    return round(share, 6) if share else None


class BuildRefused(ValueError):
    """The draft cannot become a project yet; the message says what is missing, ``rule`` which check said so."""

    def __init__(self, message: str, rule: str):
        super().__init__(message)
        self.rule = rule


def build_blockers(drafts: DraftStore, draft_id: str, capture_card: bool = False) -> list[BuildRefused]:
    """Every check that refuses a build now, in order (21.2: the coordinator reads them; ``build_project`` raises the
    first): only known cases, a problem card not ready, a problem and data that disagree, a family not built yet."""
    draft = drafts.get(draft_id)
    out: list[BuildRefused] = []
    cases = (draft.get("analysis") or {}).get("cases_table") or {}
    columns = {c.get("name") for c in ((draft.get("analysis") or {}).get("profile") or {}).get("columns") or []}
    named = (draft.get("solution") or {}).get("target") or ((draft.get("understanding") or {}).get("target") if
                                                              (draft.get("understanding") or {}).get("target") in columns else None)
    active = next((a for a in draft.get("assets") or [] if a.get("id") == draft.get("active_asset")), None) or {}
    if active.get("kind") == "labels":  # the cases moved aside for a table that never became ready: they are not the table
        out.append(BuildRefused("The known cases are here but the table they label is not ready: add it again, and its cases "
                                "become the labels", "list of known cases"))
    elif cases and plans.label_asset(draft) is None and not named:  # the morning of 2026-10-13: the cases' file alone became a project
        out.append(BuildRefused("This draft holds only a list of known cases: add the table they belong to (with "
                                f"{', '.join(cases['keys'][:2])}), and its cases become the labels", "list of known cases"))
    from .card import card_of

    card = card_of(draft)
    if capture_card:
        from ..ledger import capture  # 19.7: the card's family and readiness, at the moment a build is asked for

        capture.problem_card(draft, card)
    has_data = any(a.get("status") == "ready" for a in draft.get("assets") or [])
    from dclab_core.coordinator import FAMILY_NOT_RUN

    from .. import kinds

    kind = kinds.get(card.family.value) if card.family.value in {k.key for k in kinds.all_kinds()} else None
    if kind is not None and not kind.runs_in_engine:  # 20.10: built anyway, it became a model of some column: another problem
        out.append(BuildRefused(f"{kind.title} is not run by the engine yet: a project would model one column, which answers another "
                                "question. dclab_core solves it as a library; or say the problem is another kind", FAMILY_NOT_RUN))
    if has_data and not card.ready:  # 20.1: a project is built from a ready problem card
        out.append(BuildRefused("Not yet: " + " ".join(card.blocking[:3]), "problem card not ready"))
    if not has_data and card.in_play:  # a plan-only draft carries its questions, but not one about what the problem is
        out.append(BuildRefused("Not yet: " + " ".join(b for b in card.blocking if "confirmed" in b), "problem card not ready"))
    if has_data:  # 20.4: the problem meets the data; a mismatch that would answer another problem waits for the person
        from .card import meeting

        met, verdict = meeting(draft, drafts, with_fit=True)
        if capture_card and verdict is not None:
            from ..ledger import capture  # 30.13: G2's verdict, at the moment a build is asked for

            capture.fit_verdict(draft, verdict, met, card)
            if draft.get("data_card"):  # the stored card carries the verdict it met the problem with (the project copies it)
                drafts.update(draft_id, lambda d: d["data_card"].__setitem__("fit", verdict.model_dump(mode="json")) if d.get("data_card") else None)
        blocking = [m.question for m in (met.mismatches if met is not None else []) if m.blocking]
        if blocking:
            out.append(BuildRefused("Not yet: " + " ".join(blocking[:2]), "problem and data disagree"))
    from . import map as problem_map

    waiting = problem_map.blocker(draft)  # 24.2: several parts that depend on each other are built from a map the person confirmed
    if waiting:
        out.append(BuildRefused(waiting, "problem map not confirmed"))
    return out  # 20.7: anomaly detection without labels is built as its own kind (never as a model of some column)


class BringRefused(ValueError):
    """Another draft's table cannot be brought here; ``status`` is the HTTP code the route answers with."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def bring_from_draft(drafts: DraftStore, draft_id: str, other_id: str) -> dict[str, Any]:
    """Copy another draft's ready table into this one (21.3), as a new asset to read; the other draft is left as it was.
    Refused (``BringRefused``) for this draft itself, an unknown draft, one with no table ready, a table already here,
    or one the pipeline would not read with these cases. The caller runs the new asset's pipeline."""
    if not other_id or other_id == draft_id:
        raise BringRefused("Name another draft of this workspace", 422)
    try:
        other = drafts.get(other_id)
    except KeyError:
        raise BringRefused("No such draft in this workspace", 404) from None
    asset = next((a for a in other.get("assets") or [] if a.get("id") == other.get("active_asset") and a.get("status") == "ready"
                  and a.get("kind") != "labels" and a.get("clean_file")), None)
    if asset is None:
        raise BringRefused("That draft has no table ready to bring", 409)
    here = drafts.get(draft_id)
    if any((a.get("source") or {}).get("draft_id") == other_id for a in here.get("assets") or []):
        raise BringRefused("That table is already here", 409)
    source = drafts.data_dir(other_id) / asset["clean_file"]
    mine = next((a for a in here.get("assets") or [] if a.get("id") == here.get("active_asset") and a.get("status") == "ready"
                 and a.get("clean_file")), None)
    if mine is not None:  # the pipeline's own rules: what it would not read as labels is not brought over the cases
        import pandas as pd

        from ..studio.labels import joinable

        cases = pd.read_parquet(drafts.data_dir(draft_id) / mine["clean_file"])
        if not joinable(cases, source):
            raise BringRefused("That table would not be read with these cases: they are more than half its rows, or have no column of their own", 409)
    name = f"from-{other_id}-{asset['id']}.parquet"  # never a name of this draft's own files (clean.parquet, labels_clean.parquet)
    shutil.copyfile(source, drafts.data_dir(draft_id) / name)
    return pipeline.new_asset(drafts, draft_id, "draft", asset.get("name") or name, name,
                              source={"kind": "draft", "draft_id": other_id, "asset": asset.get("id")})


def _family_solution(projects, project: dict[str, Any], u: dict[str, Any], family: Any) -> dict[str, Any] | None:
    """S9: the solution of a kind that reads no outcome (segmentation, ranking, streams, entity tables) when the card's
    family means it and the table shows every field it needs; None otherwise (the Solution page then shows the kind
    suggested, with what the person must give)."""
    from ..kinds import get as kind_of
    from ..kinds.propose import NO_OUTCOME, for_family, said_of
    from ..studio import data as studio_data
    from ..studio.solution import Solution

    from dclab_core.conversation import named_columns

    frame = studio_data.load_table(studio_data.data_path(projects, project))
    named = named_columns(str(u.get("target") or ""), [str(c) for c in frame.columns])  # the outcome said in words, when it names
    # one column: never among the columns that form the segments (the review of S9)
    fp = for_family(family, frame, named[0] if len(named) == 1 else None, said_of(u), list(project.get("tables") or {}))
    if fp is None or fp.kind not in NO_OUTCOME or not fp.complete:
        return None
    moment = str(u.get("prediction_moment") or "When the rows are read, using what is known then")
    stated = {"target": None, "task": kind_of(fp.kind).base_task, "kind": fp.kind, "kind_fields": fp.fields,
              "prediction_moment": moment if len(moment) >= 12 else moment + " (as the person said)"}
    if fp.time_column:
        stated["time_column"] = fp.time_column
    try:
        return Solution(**stated).model_dump()
    except ValueError:  # the kind's own check refused what the table shows: nothing is built in its name
        return None


def _anomaly_solution(projects, project: dict[str, Any], u: dict[str, Any]) -> dict[str, Any]:
    """The solution of an anomaly project (20.7): no target; the entity the person named, the table's day column, the
    key of a row (a column unique on every row, named as an id) and the review budget they stated."""
    import pandas as pd

    from dclab_core import anomaly

    from ..studio import data as studio_data
    from ..studio.solution import Solution

    frame = studio_data.load_table(studio_data.data_path(projects, project))
    columns = list(frame.columns)
    entity = _entity_column(u.get("entity"), columns, [c for c in columns if frame[c].nunique() == len(frame)])
    time = None
    for c in columns:
        days = anomaly._days(frame, c)
        if days is not None and days.nunique() >= 3:
            time = c
            break
    # the key a person names a row by: an id column nearly unique (an order with two drop-offs repeats), before a reference
    named = [c for c in columns if c != entity and re.search(r"(^id$|_id$|_ref$)", str(c), re.I)]
    share = {c: frame[c].nunique() / max(len(frame), 1) for c in named}
    ids = sorted((c for c in named if share[c] >= 0.95 and re.search(r"(^id$|_id$)", str(c), re.I)), key=lambda c: -share[c])
    refs = sorted((c for c in named if share[c] >= 0.95), key=lambda c: -share[c])
    key = (ids or refs or [None])[0]
    budget = project.get("suggestion", {}).get("alert_budget") if isinstance(project.get("suggestion"), dict) else None
    moment = str(u.get("prediction_moment") or "When the rows are reviewed after they happen; nothing is labelled yet.")
    return Solution(target=None, task="binary", prediction_moment=moment if len(moment) >= 12 else moment + " (nothing is labelled yet)",
                    labels="none", kind="anomaly", kind_fields={"entity_column": entity, "time_column": time, "key_column": key,
                                                                "budget": budget}).model_dump()


def _decision_said(u: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """34.4: the decision Home heard, as a Solution ``act`` decision, and where it was heard: ``costs`` (the person's own
    answer to the question that asks for the amounts: the one source a build adds to the solution) or ``action`` (the
    answer on what is done, which also invites counts and capacities: kept as heard, never added). ``(None, None)``
    when ``dclab_core.decide.read_spec`` reads nothing plainly."""
    from dclab_core.decide import read_spec

    for source in ("costs", "action"):
        said = str(u.get(source) or "").strip()
        spec = read_spec(said) if said else None
        if spec is not None:
            numbers = {k: getattr(spec, k) for k in ("value_per_case", "cost_per_action", "cost_false_positive", "cost_false_negative")
                       if getattr(spec, k)}
            return {"action": "act", "what": spec.action, **numbers, "notes": spec.notes[:1000]}, source
    return None, None


def proposal_decision(understanding: dict[str, Any], task: Any) -> dict[str, Any] | None:
    """34.4: the amounts Home heard, for the wizard's decision fields, with where they were heard; None for an outcome that
    is not yes/no (an act decision reads a yes/no outcome) or when nothing was read plainly."""
    stated, heard_in = _decision_said(understanding)
    return {**stated, "heard_in": heard_in} if stated and task == "binary" else None


def declined(body: dict[str, Any], actor: str) -> bool:
    """34.4: a person who saved the solution with the decision explicitly empty (the wizard's box shown and unticked) said
    no to a decision; a caller that never sent the field said nothing."""
    return actor == "human" and "decision" in body and body.get("decision") is None


def heard_to_add(draft: dict[str, Any], stated: dict[str, Any] | None, heard_in: str | None) -> bool:
    """34.4: the build adds the amounts heard as the answer to the amounts question, unless the person declined them."""
    return bool(stated) and heard_in == "costs" and not draft.get("decision_declined")


def _add_decision(projects: Any, pid: str, stated: dict[str, Any]) -> None:
    """34.4: the decision read from the person's answer to the amounts question, added to the solution they saved, as
    DCLab's own move (the actor "agent", through the validator, audited and noted as such), only where the solution
    takes it (a yes/no outcome the engine itself decides on)."""
    from .. import audit
    from ..studio import graph as studio_graph
    from ..studio import memory as studio_memory
    from ..studio.solution import Solution

    project = projects.get(pid)
    before = project.get("solution") or {}
    if before.get("decision") or before.get("task") != "binary":
        return
    try:
        Solution(**{**before, "decision": stated})
    except ValueError as exc:  # never forced onto a solution it does not fit
        projects.log(pid, "decision_unread", {"why": str(exc)[:300]})
        return
    verdict = studio_graph.check(project, "set_solution", "agent", target=before.get("target"))
    studio_graph.log(projects, pid, verdict, project, outcome="done: the decision read from the amounts answer" if verdict.allowed else None)
    if not verdict.allowed:
        return
    project = projects.get(pid)
    after = {**before, "decision": stated}
    project["solution"] = after
    studio_memory.solution_saved(project, before, after, "agent")
    projects.save(project)
    audit.solution(projects, project, after, "agent")
    projects.log(pid, "decision_added", {"decision": stated, "by": "rule:read_spec", "from": "the answer to the amounts question"})


def build_project(drafts: DraftStore, projects, draft_id: str) -> dict[str, Any]:
    """Create the project from the draft: its name and goal, the cleaned table, and what the chat established. Refused
    while the draft holds only a list of known cases (every row a case: nothing to tell them from)."""
    from ..studio import data as studio_data

    refused = build_blockers(drafts, draft_id, capture_card=True)
    if refused:  # the first check that refuses says what is missing
        raise refused[0]
    from .card import card_of

    draft = drafts.get(draft_id)
    card = card_of(draft)
    u = draft.get("understanding") or {}
    name = (u.get("target") or draft["problem"])[:60].strip().rstrip(".") or "New project"
    project = projects.create(name[:1].upper() + name[1:], "general", draft["problem"])
    from ..consent import inherit

    project = inherit(project, projects)  # decision 6: a workspace whose projects inherit its consent
    pid = project["id"]
    asset = next((a for a in draft["assets"] if a["id"] == draft.get("active_asset") and a.get("status") == "ready"), None)
    if asset is not None:
        source = drafts.data_dir(draft_id) / asset.get("clean_file", "clean.parquet")
        filename = Path(asset["name"]).stem[:40] or "data"
        filename = studio_data.safe_name(filename + ".parquet")
        shutil.copyfile(source, projects.data_dir(pid) / filename)
        studio_data.attach_data(projects, pid, filename, source={"kind": "draft", "draft_id": draft_id, "asset": asset["id"],
                                                                 "asset_kind": asset.get("kind"), "synthetic": bool(asset.get("synthetic"))})
    labels = plans.label_asset(draft) if asset is not None else None
    if labels is not None:  # 15.6: the draft's label file comes with the table, its key checked again by attach_labels
        coverage = _coverage(u.get("labels"))
        shutil.copyfile(drafts.data_dir(draft_id) / labels["clean_file"], projects.data_dir(pid) / "labels.parquet")
        try:
            studio_data.attach_labels(projects, pid, "labels.parquet", target="is_case", labels=coverage)
        except studio_data.DataError as exc:
            projects.log(pid, "labels_refused", {"reason": str(exc)[:300]})
    project = projects.get(pid)
    if asset is not None and project.get("data"):
        project["data"]["synthetic"] = bool(asset.get("synthetic"))
        suggestion = {**dict(asset.get("suggestion") or {}), **dict(project.get("suggestion") or {})}
        keys = {c.get("name") for c in (project["data"].get("profile") or {}).get("columns") or [] if c.get("id_like")}
        entity = _entity_column(u.get("entity"), project["data"]["columns"], keys)
        if entity:
            suggestion["group_column"] = entity
        elif u.get("entity") and _entity_column(u.get("entity"), project["data"]["columns"]):  # it named the row's own key
            projects.log(pid, "entity_is_row_key", {"answer": str(u["entity"])[:200],
                                                    "why": "the entity named is unique on every row: it groups nothing; set the group column on the Solution page"})
        budget = _budget_share(u.get("budget"), projects, project)
        if budget:
            suggestion["alert_budget"] = budget
        elif u.get("budget"):  # said, but not in a form read as a share ("our two analysts check some each morning"): never assumed over it
            projects.log(pid, "budget_unread", {"answer": str(u["budget"])[:200],
                                                "why": "the review budget said could not be read as a share of rows: set it on the Solution page"})
        elif not suggestion.get("alert_budget"):
            from .. import kinds as problem_kinds

            pack_key = (draft.get("pack") or {}).get("key")
            assumed = next((k.default_alert_budget for k in problem_kinds.all_kinds() if pack_key in k.packs and k.default_alert_budget), None)
            if assumed:  # 20.10 v2: no budget said (the questions ran out first): an assumed one, said and changeable on the Solution page
                suggestion["alert_budget"] = assumed
                project["assumed"] = {**(project.get("assumed") or {}), "alert_budget": assumed}  # kept beside the suggestion: what DCLab assumed, not what was said
                projects.log(pid, "budget_assumed", {"alert_budget": assumed,
                                                     "why": "no review budget was said; recall is read at this share of rows until one is set"})
        target = u.get("target")
        if target and target in project["data"]["columns"]:
            suggestion["target"] = target
        from . import exits  # H8: an analysis made a prediction carries what it showed (no exposure: as before)

        carried = exits.conversion(draft, target if target in project["data"]["columns"] else None)
        if carried:
            project["exposure"] = carried
            projects.log(pid, "exposure_carried", {k: carried[k] for k in ("answers", "related_to_target") if k in carried}
                         | {"holdout": carried.get("holdout_after") or "seen"})
        if u.get("prediction_moment"):
            suggestion.setdefault("prediction_moment", u["prediction_moment"])
        if (u.get("assumed") or {}).get("prediction_moment"):  # S8 B3: the person did not know; kept beside the suggestion, as the budget is
            project["assumed"] = {**(project.get("assumed") or {}), "prediction_moment": u["assumed"]["prediction_moment"]}
        project["suggestion"] = suggestion or None
    if draft.get("settings"):
        st = draft["settings"] = {**draft["settings"], "split": split_of(draft)}  # the copy kept with the project says what runs
        project["settings"] = {**project.get("settings", {}), "quick": st["quick"], "max_rows": st["max_rows"], "folds": st.get("folds", 3)}
        project["budget"] = st["budget"]
    project["pack"] = (draft.get("pack") or {}).get("key")  # the engine reads the pack's defaults from here (15.6)
    project["draft"] = {"id": draft_id, "problem": draft["problem"], "pack": draft.get("pack"), "understanding": u, "settings": draft.get("settings"),
                        "card": card.model_dump(mode="json"),  # 20.1: the problem as understood, its open questions with it
                        "workflow": draft.get("workflow"), "cleaning_log": draft.get("cleaning_log"),
                        "synthetic": bool(asset and asset.get("synthetic"))}
    from . import map as draft_map

    plan = draft_map.project_plan(draft)  # 24.5: the confirmed map of a problem with several parts goes with the project, whose programme runs it
    if plan:
        project["programme_plan"] = plan
    stated, heard_in = _decision_said(u)  # 34.4: "a call costs 5; a lost customer costs 300", read into a decision, or None
    if stated:
        project["suggestion"] = {**(project.get("suggestion") or {}), "decision": {**stated, "heard_in": heard_in}}
        projects.log(pid, "decision_read", {"decision": stated, "heard_in": heard_in})
    built_solution = draft.get("solution")
    built_here = not built_solution  # DCLab's own solution below (anomaly, a kind that reads no outcome): never the person's choice
    if not built_solution and card.family.value == "anomaly" and labels is None and project.get("data"):  # 20.7: no outcome
        built_solution = _anomaly_solution(projects, project, u)  # saved below like the wizard's, through the same check
    if not built_solution and project.get("data") and u.get("target") not in (project["data"].get("columns") or []):  # S9: no outcome
        # column (an answer in words, "there is no outcome, we want the types", names none): a kind that reads none, from the card
        built_solution = _family_solution(projects, project, u, card.family.value)
    projects.save(project)
    projects.log(pid, "built_from_draft", {"draft": draft_id, "rows": (project.get("data") or {}).get("rows")})
    if built_solution and project.get("data"):
        from ..studio import graph as studio_graph

        project = projects.get(pid)
        verdict = studio_graph.check(project, "set_solution", "human", target=built_solution["target"])  # same check as the project page
        studio_graph.log(projects, pid, verdict, project, outcome="done: solution from the draft" if verdict.allowed else None)
        if verdict.allowed:
            from ..studio import memory as studio_memory

            project = projects.get(pid)
            project["solution"] = built_solution
            proposed = draft.get("proposal") or {}
            if proposed.get("target") == built_solution.get("target"):  # 30.11: the run names the modifiers its proposal found (the review)
                project["proposal"] = proposed
            saved_by = "agent" if built_here else (draft.get("solution_by") or "human")  # 25.13: "agent" when DCLab accepted the audit's
            # proposal on "build it", or built the solution itself from the card (the review of S9: it was recorded as the person's)
            studio_memory.solution_saved(project, None, built_solution, saved_by)  # A5.2: the person saved it in the wizard
            projects.save(project)
            from .. import audit

            audit.solution(projects, project, built_solution, saved_by, built=True)
            if heard_to_add(draft, stated, heard_in):
                _add_decision(projects, pid, stated)

    # A3: idempotently bind this draft to a durable problem identity inside the project.
    problem_id = None
    try:
        from ..accounts.principal import current as current_principal
        from ..memory import scope as memory_scope

        who = current_principal()
        ws = memory_scope.workspace_of(projects)  # the one workspace id the memory routes and Home use too
        by = str(getattr(who, "user_id", None) or "owner")
        prob = memory_scope.ensure_default_problem(projects, pid, workspace_id=ws, by=by, name=name, draft_id=draft_id)
        problem_id = prob["problem_id"]
    except Exception:  # noqa: BLE001 - build still succeeds even if problem binding is unavailable
        problem_id = None

    def done(d):
        d["status"], d["project_id"] = "built", pid
        if problem_id:
            d["problem_id"] = problem_id
    drafts.update(draft_id, done)
    drafts.emit(draft_id, "status", {"built": True, "project_id": pid, **({"problem_id": problem_id} if problem_id else {})})
    return projects.get(pid)
