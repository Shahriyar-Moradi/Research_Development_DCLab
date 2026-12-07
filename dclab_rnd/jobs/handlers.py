"""The kinds of job (package 10.3): stage runs, draft data pipelines, synthetic data, intern turns, and (20.8) a
pipeline step rerun from its record, (24.5) a programme, (25.6) a twin run of a project: the current system and Claude
on the same problem in two lanes, and (29.7) the students' loop of a workspace.

``env`` is the app's ``Services`` (``agentic/services.py``): the stores, the model gateway and the draft work, the same
in the server and in ``python -m dclab_rnd.worker``. A payload holds ids and plain values only, so any worker can run it.
"""

from __future__ import annotations

from typing import Any

from .store import now
from .worker import TEXT, checkpoint, current, handler, progress


# ---------------------------------------------------------------------- stage runs: one project, one or more stages in order

def _stage_run(s: Any, payload: dict[str, Any]) -> None:
    from ..studio import engine as studio_engine

    pid, stages, reuse = payload["project_id"], list(payload["stages"]), payload.get("reuse_reason")
    try:
        for n, stage in enumerate(stages, 1):
            checkpoint()  # between stages only: a stage that started finishes, so its record is the deterministic one
            progress(stage=stage, step=n, of=len(stages))
            studio_engine.execute(s.projects, pid, stage, reuse_reason=reuse if stage == "final" else None)
    finally:
        control = current()
        if control is None or control.owned():  # a job taken over (even during its last stage) belongs to the worker that took it
            _stage_tidy(s, payload, None)


def _stage_tidy(s: Any, payload: dict[str, Any], reason: str | None) -> None:
    """Stages still "queued" go back to "pending"; a stage left "running" (its worker died) is failed; nothing runs."""
    p = s.projects.get(payload["project_id"])
    changed = False
    for stage in payload["stages"]:
        st = p["stages"].get(stage) or {}
        if st.get("status") == "queued":
            p["stages"][stage] = {"status": "pending"}
            changed = True
        elif st.get("status") == "running" and reason is not None:
            p["stages"][stage] = {**st, "status": "failed", "error": TEXT.get(reason, "The run ended before this stage finished"), "finished": now()}
            changed = True
    if p.get("running") is not None:
        p["running"] = None
        changed = True
    if changed:
        s.projects.save(p)


def _stage_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    _stage_tidy(s, payload, reason)


# ---------------------------------------------------------------------- the draft pipeline: one asset

def _pipeline_run(s: Any, payload: dict[str, Any]) -> None:
    s.draft_work.process(payload["draft_id"], payload["asset_id"])


def _pipeline_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    from ..draft import pipeline

    did, aid = payload["draft_id"], payload["asset_id"]
    asset = next((a for a in s.drafts.get(did).get("assets") or [] if a["id"] == aid), None)
    if asset is None or asset.get("status") in ("ready", "failed"):
        return
    text = TEXT.get(reason, "The data pipeline ended before the table was ready")
    pipeline.set_asset(s.drafts, did, aid, status="failed", error=text)
    s.drafts.emit(did, "pipeline", {"asset": aid, "step": "failed", "text": text})


# ---------------------------------------------------------------------- synthetic data: design, generate, then the pipeline

def _synthetic_run(s: Any, payload: dict[str, Any]) -> None:
    s.draft_work.simulate(payload["draft_id"], payload.get("prompt") or "", int(payload.get("rows") or 5000), payload.get("template"),
                          actor="agent" if payload.get("by") == "agent" else "human", proposal=payload.get("proposal") or None)


def _synthetic_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    text = TEXT.get(reason, f"The synthetic data could not be generated: {job.get('error') or 'the job failed'}")
    s.drafts.emit(payload["draft_id"], "pipeline", {"step": "failed", "text": text, "synthetic": True})


# ---------------------------------------------------------------------- intern turns: the first run, or a follow-up message

def _plan_first(s: Any, session_id: str) -> None:
    """H5 (the owner, 2026-11-16): before the stages of a project run as a job, its plan is made and what it catches is
    applied (``tasks.path``). Here, in the job, the model may plan with room (minutes: never in a web request), when the
    workspace's switch allows model plans and the project is not private. Nothing is changed once a stage has run, and
    a plan that cannot be made never stops the stages."""
    try:
        from ..tasks import path as task_path

        project_id = (s.intern_sessions.get(session_id) or {}).get("project_id")
        if not project_id:
            return
        project = s.projects.get(project_id)
        if task_path.began(project) or not project.get("solution"):
            return
        use_model = False
        try:
            from ..extensions import optional

            team_settings = optional("orchestra.settings")
            use_model = bool(team_settings is not None and team_settings.settings(s.store.home).get("admit_proposals")
                             and not (project.get("settings") or {}).get("private") and s.gateway.available("task_decomposer"))
        except Exception:  # noqa: BLE001 - no switch to read: the rules plan
            use_model = False
        if use_model:  # with no model the rules' plan was made at the build, in the request
            result = task_path.plan_project(s.projects, project_id, gateway=s.gateway, use_model=True)
            if result.get("status") == "planned" and result.get("routed_to") == "model":
                # the build message was written from the rules' plan: the chat is told what the model's plan changed
                project = s.projects.get(project_id)
                draft_id = (project.get("draft") or {}).get("id")
                work = getattr(s, "draft_work", None)
                text = task_path.says_update(project)
                if draft_id and work is not None and text:
                    work.agent(draft_id).say(draft_id, text)
    except Exception:  # noqa: BLE001
        pass
    checkpoint()  # a person's Stop between the plan and the first stage is obeyed


def _intern_run(s: Any, payload: dict[str, Any]) -> None:
    agent = s.intern()
    if payload.get("action") == "message":
        agent.message(payload["session_id"], payload.get("text") or "", again=True)
    else:
        if payload.get("plan_first"):  # Home's build only: a session a person starts on their own project is never planned for them
            _plan_first(s, payload["session_id"])
        agent.run(payload["session_id"])


def _intern_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    session = s.intern_sessions.get(payload["session_id"])
    if session.get("status") not in ("queued", "running"):
        return
    if reason == "stopped":
        session.update(status="stopped", final=session.get("final") or TEXT["stopped"] + ".")
    else:
        session.update(status="failed", error=TEXT.get(reason) or job.get("error") or "The turn ended before it finished")
    s.intern_sessions.save(session)


# ---------------------------------------------------------------------- a pipeline step rerun from its record (20.8)

def _rerun_run(s: Any, payload: dict[str, Any]) -> None:
    from .. import audit
    from ..studio import pipeline

    pid, step = payload["project_id"], payload["step"]
    checkpoint()
    result = pipeline.rerun(s.projects, pid, step)
    control = current()
    keep = {k: result.get(k) for k in ("replayed", "same_numbers", "same_value", "same_choice", "same", "numbers_compared", "compared_with_runs",
                                        "run", "original_run", "metric", "original", "rerun", "why", "differ", "changed_numbers", "same_steps",
                                        "first_step_difference", "steps_compared")}
    s.projects.log(pid, "pipeline_rerun", {"job": control.job["id"] if control else None, "step": step, **{k: v for k, v in keep.items() if v is not None}})
    if step == "stage:final" and result.get("replayed"):  # the holdout read again in a scratch copy: said in the audit trail
        audit.record_for(s.projects, "replay", "human", project={"id": pid}, move="replay_final", status="allowed", run=result.get("run"),
                         original_run=result.get("original_run"))


def _rerun_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    s.projects.log(payload["project_id"], "pipeline_rerun", {"job": job["id"], "step": payload["step"], "replayed": False,
                                                             "why": [TEXT.get(reason, "The rerun ended before it finished")]})


# ---------------------------------------------------------------------- a programme: the leaves, the composition, the holdout once (24.5)

def _programme_run(s: Any, payload: dict[str, Any]) -> None:
    from ..studio import programme

    from ..draft import map as draft_map

    checkpoint()
    advisor = draft_map.advisor_for(s.gateway, draft_id=((s.projects.get(payload["project_id"]).get("draft") or {}).get("id")))  # None unless the roles passed their measurement and are on
    programme.run(s.projects, payload["project_id"], payload.get("actor") or "human", payload.get("reuse_reason"), advisor=advisor)


def _programme_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    p = s.projects.get(payload["project_id"])
    if p.get("running") == "programme":  # the worker died or was stopped mid-run: the project is free again
        p["running"] = None
        s.projects.save(p)
    s.projects.log(payload["project_id"], "programme_run", {"job": job["id"], "state": "not_finished", "why": TEXT.get(reason, "The programme ended before it finished")})


# ---------------------------------------------------------------------- a twin run of a project: the system and Claude side by side (25.6)

def _twin_run(s: Any, payload: dict[str, Any]) -> None:
    from ..extensions import optional

    twin, twin_home = optional("twin"), optional("twin.home")  # registered only when the edition has the twin lane

    settings = twin_home.settings(s.store.home)
    if not settings["on"]:
        raise RuntimeError("Claude beside the system is off in this workspace (the owner's switch)")
    checkpoint()
    progress(stage="twin", step=1, of=1)
    manifest = twin.run(f"project:{payload['project_id']}", home=s.store.home, source_home=s.store.home, blind=bool(payload.get("blind", True)),
                        cap_eur=float(payload.get("cap_eur") or settings["session_eur"]), max_requests=int(payload.get("max_requests") or 80),
                        run_id=payload["run_id"], log=lambda *a: None)
    s.projects.log(payload["project_id"], "twin_run", {"run": payload["run_id"], "lanes": {k: v.get("status") for k, v in (manifest.get("lanes") or {}).items()},
                                                       "differences": manifest.get("differences"), "spent_eur": (manifest.get("model_usage") or {}).get("eur")})


def _twin_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    s.projects.log(payload["project_id"], "twin_run", {"run": payload.get("run_id"), "state": "not_finished",
                                                       "why": TEXT.get(reason) or job.get("error") or "The twin run ended before it finished"})


def _students_run(s: Any, payload: dict[str, Any]) -> None:
    """29.7: the students' loop on this workspace: sets, the students whose homework grew, demotion, the register."""
    from pathlib import Path

    from ..extensions import optional

    optional("students_loop").run(Path(s.store.home), s.ledger, s.gateway.routing, s.audit)  # registered only in the full edition


def _collect_run(s: Any, payload: dict[str, Any]) -> None:
    """The collector (S2 of the 100-students plan): new real tables, the students in shadow on them, Claude's capped
    silver opinion, a run record. Stop works between tables."""
    from ..extensions import optional

    optional("collector").run(checkpoint=checkpoint)


def _collect_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    from ..extensions import optional

    optional("collector").failed(reason=reason)  # a failure waits an hour; a person's Stop waits a night


def _students_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    from pathlib import Path

    from ..extensions import optional

    optional("students_loop").failed(Path(s.store.home))  # the next run waits an hour


STORE_RUN_SECONDS = 3 * 3600  # a whole run of a large workspace takes about twenty minutes; three hours means it is stuck


def _store_run(s: Any, payload: dict[str, Any]) -> None:
    """32.2: one run of the store's conductor (the keepers, then the later tiers), under the hood. It runs in a process of
    its own at a lower priority: in the worker's own interpreter its twenty minutes of Python would slow every stage run
    and intern turn the worker runs beside it (2026-10-20: a models stage crawled while a store run held the worker)."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    from ..settings import ROOT

    command = [sys.executable, "-m", "dclab_rnd.store", "run", "--agent-runs", str(Path(s.store.home))]
    done = subprocess.run(command, cwd=ROOT, env=dict(os.environ), capture_output=True, text=True, timeout=STORE_RUN_SECONDS,
                          preexec_fn=(lambda: os.nice(10)) if hasattr(os, "nice") else None)
    try:
        json.loads(done.stdout[done.stdout.index("{"):])  # the run's record: a run whose keepers partly failed still ran
    except ValueError:
        raise RuntimeError(f"the store's run ended without its record (exit {done.returncode}): {done.stderr.strip()[-500:]}") from None


def _store_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    """Nothing to put back (the store is append-only); the failure recorded, so the next run waits its hour."""
    from ..extensions import optional

    optional("store.conductor").failed(why=reason)  # registered only in the full edition


# ---------------------------------------------------------------------- improving a finished model, on the training folds only

def _improve_run(s: Any, payload: dict[str, Any]) -> None:
    from ..studio import improve

    pid = payload["project_id"]
    checkpoint()
    p = s.projects.update(pid, running="improve")  # one field: a cell the chat writes alongside is never saved over
    draft_id = (p.get("draft") or {}).get("id")
    try:
        record = improve.run(s.projects, pid)
    except ValueError as exc:  # a project that cannot be improved here: said in its chat and on the project (the Models page reads it), not a failed job
        s.projects.log(pid, "improve_run", {"state": "refused", "why": str(exc)})
        if draft_id:
            s.draft_work.agent(draft_id).say(draft_id, str(exc))
        return
    finally:
        if s.projects.get(pid).get("running") == "improve":
            s.projects.update(pid, running=None)
    if draft_id:
        tried, clear = len(record["candidates"]), sum(1 for c in record["candidates"] if c["clears"])
        best = next((c for c in record["candidates"] if c["id"] == record["best"]), None)
        text = (f"I tried {tried} ways to improve the model, on the training folds only. "
                + (f"{clear} cleared the margin; the best is {best['label']}, {record['metric']} {best['mean']:.4f} against {record['current']['mean']:.4f} "
                   f"({best['folds_better']} of {record['folds']} folds better). Adopt it to use it in the next final run." if best else
                   (f"{clear} cleared the margin, but none can be adopted as it is: " + _not_adoptable(record) if clear else
                    "None beat the current model by more than the noise of the folds, so the honest answer is that this model is about as good as these ways can make it: "
                    "more cases, a new column known at the prediction moment, or a cleaner label would be the next step.")))
        s.draft_work.agent(draft_id).say(draft_id, text, kind="improvement_report", report={"project": pid, **{k: record[k] for k in ("metric", "higher_is_better", "folds", "current", "aspects", "best", "skipped", "note", "adopted")},
                                                                                             "candidates": [{k: c[k] for k in ("id", "aspect", "label", "mean", "gain", "folds_better", "clears", "adoptable", "why")} for c in record["candidates"]]})


def _not_adoptable(record: dict[str, Any]) -> str:
    """Where a way that cleared but is not adoptable here can be used, said truthfully: another family is chosen on the Models page;
    other features and a blend have no place to be adopted yet."""
    cleared = [c for c in record["candidates"] if c["clears"] and not c["adoptable"]]
    current = record["current"]["family"]
    family = any(c["family"] != current and c["id"] != "blend" for c in cleared)
    other = any(c["family"] == current or c["id"] == "blend" for c in cleared)
    parts = (["another model family can be chosen on the Models page (Choose a different model; the final stage then tunes it again, so the way's "
              "own settings are not carried over)"] if family else []) \
        + (["other features or a blend cannot be adopted yet"] if other else [])
    return "; ".join(parts) + ". Every run is kept on the Models page, under Improvements, and its ways are in the models table."


def _improve_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    p = s.projects.get(payload["project_id"])
    if p.get("running") == "improve":  # the worker died or was stopped mid-run: the project is free again
        p["running"] = None
        s.projects.save(p)
    s.projects.log(payload["project_id"], "improve_run", {"job": job["id"], "state": "not_finished", "why": TEXT.get(reason, "The improvement ended before it finished")})


# ---------------------------------------------------------------------- would more rows help: the learning curve on the training folds (34.13)

def _data_value_run(s: Any, payload: dict[str, Any]) -> None:
    from ..studio import data_value

    pid = payload["project_id"]
    checkpoint()
    s.projects.update(pid, running="data_value")  # one field: a cell the chat writes alongside is never saved over
    try:
        data_value.measure(s.projects, pid, actor=payload.get("actor") or "human")
    finally:
        if s.projects.get(pid).get("running") == "data_value":
            s.projects.update(pid, running=None)


def _data_value_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    p = s.projects.get(payload["project_id"])
    if p.get("running") == "data_value":  # the worker died or was stopped mid-run: the project is free again
        s.projects.update(payload["project_id"], running=None)
    s.projects.log(payload["project_id"], "data_value", {"job": job["id"], "answer": None, "why": TEXT.get(reason, "The measurement ended before it finished")})


def _retrain_run(s: Any, payload: dict[str, Any]) -> None:
    from dclab_core.retrain import RetrainPolicy

    from ..studio import retrain

    pid = payload["project_id"]
    checkpoint()
    s.projects.update(pid, running="retrain")
    try:
        policy = RetrainPolicy(**(payload.get("policy") or {}))
        retrain.run(s.projects, pid, payload["newer"], policy=policy, actor=payload.get("actor") or "human",
                    lesson_store=getattr(s, "lesson_store", None), live_report=payload.get("live_report"))
    finally:
        if s.projects.get(pid).get("running") == "retrain":
            s.projects.update(pid, running=None)


def _retrain_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    p = s.projects.get(payload["project_id"])
    if p.get("running") == "retrain":  # the worker died or was stopped mid-run: the project is free again
        s.projects.update(payload["project_id"], running=None)
    s.projects.log(payload["project_id"], "retrain_compared", {"job": job["id"], "promoted": None,
                                                                "why": TEXT.get(reason, "The comparison ended before it finished")})


def _collect_next_run(s: Any, payload: dict[str, Any]) -> None:
    from ..studio import collect

    pid = payload["project_id"]
    checkpoint()
    s.projects.update(pid, running="collect_next")
    try:
        collect.measure(s.projects, pid, actor=payload.get("actor") or "human")
    finally:
        if s.projects.get(pid).get("running") == "collect_next":
            s.projects.update(pid, running=None)


def _collect_next_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    p = s.projects.get(payload["project_id"])
    if p.get("running") == "collect_next":
        s.projects.update(payload["project_id"], running=None)
    s.projects.log(payload["project_id"], "collect_next", {"job": job["id"], "missing": None, "why": TEXT.get(reason, "The weighing ended before it finished")})


# ---------------------------------------------------------------------- W4: what travels between team agents, one outbox row

def _team_delivery_run(s: Any, payload: dict[str, Any]) -> None:
    from ..teamspace import delivery

    delivery.run(s, payload)


def _team_delivery_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    from ..teamspace import delivery

    delivery.settle(s, payload, reason, job)


# ---------------------------------------------------------------------- few-shot prediction: the GLiNER table model on an uploaded table (2026-12-07)

def _fewshot_run(s: Any, payload: dict[str, Any]) -> None:
    from ..fewshot import service

    home, run_id = s.store.home, payload["run_id"]
    try:
        service.execute(home, run_id, checkpoint=checkpoint, progress=progress)
    except Exception as exc:  # the reason a person reads on the page; a stop is settled by the worker
        service.settle(home, run_id, "failed", str(exc))
        raise


def _fewshot_settle(s: Any, payload: dict[str, Any], reason: str, job: dict[str, Any]) -> None:
    from ..fewshot import service

    service.settle(s.store.home, payload["run_id"], reason, TEXT.get(reason, "The run ended before it finished"))


def register() -> None:
    handler("stage", _stage_run, _stage_settle)
    handler("pipeline", _pipeline_run, _pipeline_settle)
    handler("synthetic", _synthetic_run, _synthetic_settle)
    handler("intern", _intern_run, _intern_settle)
    handler("rerun", _rerun_run, _rerun_settle)
    handler("programme", _programme_run, _programme_settle)
    handler("improve", _improve_run, _improve_settle)
    handler("data_value", _data_value_run, _data_value_settle)
    handler("retrain", _retrain_run, _retrain_settle)  # 34.11
    handler("collect_next", _collect_next_run, _collect_next_settle)  # 34.14
    handler("team_delivery", _team_delivery_run, _team_delivery_settle)  # W4: keyed by the outbox row's id
    handler("fewshot", _fewshot_run, _fewshot_settle)  # one at a time for the server: a GPU training
    from ..extensions import available

    if available("twin"):  # the closed parts' jobs exist only in the full edition
        handler("twin", _twin_run, _twin_settle)
    if available("students_loop"):
        handler("students", _students_run, _students_settle)
    if available("collector"):
        handler("collect", _collect_run, _collect_settle)
    if available("store"):
        handler("store", _store_run, _store_settle)


register()
