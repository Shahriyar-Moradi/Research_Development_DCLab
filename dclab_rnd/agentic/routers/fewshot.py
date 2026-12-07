"""Few-shot prediction over HTTP (the few-shot section, 2026-12-07): upload a table, name a column, get predictions.

    GET    /api/fewshot/status                     whether this server can run the model, and which model
    PUT    /api/fewshot/runs?filename=             a table of any kind the product reads -> a run with its columns
    POST   /api/fewshot/runs/{id}/start            {target, yes_value?, k, seed?}: the question checked, then a job
    GET    /api/fewshot/runs                       this workspace's runs, newest first
    GET    /api/fewshot/runs/{id}                  the run, its question, scores and first predictions
    GET    /api/fewshot/runs/{id}/predictions.csv  every answered row with the table's columns
    DELETE /api/fewshot/runs/{id}

One run at a time in a workspace (the job key is the same for all its runs) and one model in training on the machine
(a lock the job waits for): the model trains on the GPU. The table stays in the workspace folder; nothing of it is
sent anywhere or used for training.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Optional

from fastapi import Depends, HTTPException, Request, Response

from dclab_core import fewshot as core

from ...fewshot import service
from ...settings import UPLOAD_MAX_BYTES
from ..api_models import OCTET, Doc, Router, download
from ..services import Services, charge_upload, services

router = Router()


class FewshotStart(Doc):
    target: str
    yes_value: Optional[str] = None
    k: int = 50
    seed: int = 0


def _missing() -> HTTPException:
    return HTTPException(404, "Run not found")


def _status(s: Services, run_id: str) -> str:
    """The run's status, after settling one left "running" with no job behind it (a start that never reached the queue,
    a server that died): otherwise nothing could start, stop or delete it again."""
    home = s.store.home
    d = service.folder(home, run_id)
    run = service.record(d)
    if run.status == "running" and s.job_store.active("fewshot", "fewshot") is None:
        service.settle(home, run_id, "failed", "The run ended without a result. Start it again.")
        run = service.record(d)
    return run.status


@router.get("/api/fewshot/status", response_model=Doc)
async def fewshot_status():
    return service.status()


@router.get("/api/fewshot/runs", response_model=list[Doc])
async def fewshot_runs(s: Services = Depends(services)):
    return await asyncio.to_thread(service.runs, s.store.home)


@router.put("/api/fewshot/runs", response_model=Doc, openapi_extra=OCTET)
async def fewshot_upload(request: Request, filename: str, s: Services = Depends(services)):
    """The body is the file (CSV, TSV, Excel, Parquet, JSON, JSON Lines). Answers with the run and each column's summary."""
    body = await request.body()
    if not body:
        raise HTTPException(422, "The file is empty")
    if len(body) > UPLOAD_MAX_BYTES:
        raise HTTPException(413, "Files up to 200 MB")
    await asyncio.to_thread(charge_upload, len(body))  # the day's allowance (package 10.6)
    try:
        run = await asyncio.to_thread(service.create, s.store.home, filename, body)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    from ... import audit

    audit.record(s.audit, "data_import", "human", move="fewshot_upload", status="allowed", source={"kind": "fewshot"},
                 filename=run["meta"]["filename"], sha256=hashlib.sha256(body).hexdigest(),
                 bytes=len(body), rows=run["rows"], columns=run["columns"])
    return run


@router.get("/api/fewshot/runs/{run_id}", response_model=Doc)
async def fewshot_run(run_id: str, s: Services = Depends(services)):
    try:
        return await asyncio.to_thread(service.view, s.store.home, run_id)
    except KeyError:
        raise _missing() from None


@router.post("/api/fewshot/runs/{run_id}/start", response_model=Doc)
async def fewshot_start(run_id: str, payload: FewshotStart, s: Services = Depends(services)):
    """Check the question (a refusal says why, with values to pick), choose the rows, then queue the run as a job."""
    if not service.status()["available"]:
        raise HTTPException(503, service.status()["why"])
    if payload.k not in core.K_CHOICES:
        raise HTTPException(422, f"k is one of {', '.join(map(str, core.K_CHOICES))}")
    home = s.store.home
    try:
        before = _status(s, run_id)
    except KeyError:
        raise _missing() from None
    if before == "running":
        raise HTTPException(409, "This run is already running")
    if s.job_store.active("fewshot", "fewshot") is not None:
        raise HTTPException(409, "Another few-shot run is in progress in this workspace (one at a time); wait for it, or stop it")
    s.job_room()  # the job limit, before the last result is cleared for a run that could not be queued
    try:
        chosen = await asyncio.to_thread(service.frame_and_choose, home, run_id, payload.target, payload.yes_value, payload.k, payload.seed)
    except core.FramingError as e:
        raise HTTPException(422, {"message": str(e), "options": e.options}) from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    try:
        job = s.submit("fewshot", "fewshot", {"run_id": run_id})
    except HTTPException as refused:
        service.settle(home, run_id, "failed", f"The run could not be queued: {refused.detail}")
        raise
    except Exception:  # the queue itself failed: never leave the run "running" with no job
        service.settle(home, run_id, "failed", "The run could not be queued. Start it again.")
        raise
    service.note_job(home, run_id, job["id"])
    return {**(await asyncio.to_thread(service.view, home, run_id)), "chosen": chosen}


@router.get("/api/fewshot/runs/{run_id}/predictions.csv", response_class=Response, responses=download("text/csv"))
async def fewshot_predictions(run_id: str, s: Services = Depends(services)):
    try:
        body = await asyncio.to_thread(service.predictions_csv, s.store.home, run_id)
    except KeyError:
        raise HTTPException(404, "This run has no predictions yet") from None
    return Response(body, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="predictions_{run_id}.csv"'})


@router.delete("/api/fewshot/runs/{run_id}", response_model=Doc)
async def fewshot_delete(run_id: str, s: Services = Depends(services)):
    try:
        if _status(s, run_id) == "running":
            raise HTTPException(409, "Stop the run before deleting it")
        await asyncio.to_thread(service.delete, s.store.home, run_id)
    except KeyError:
        raise _missing() from None
    from ... import audit

    audit.record(s.audit, "deletion", "human", move="delete_fewshot_run", status="allowed", run={"id": run_id})  # its tombstone
    return {"deleted": run_id}
