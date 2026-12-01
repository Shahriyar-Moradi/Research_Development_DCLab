"""A trained version sits its model type's frozen exam, with the expected answers never leaving this Mac (Training Round 1).

Three steps, so the sealed answers stay where the store is:

1. ``questions`` (this Mac, when the bundle is made): every item of the type's pinned exam (``store.exams``) as the
   examinee is shown it (``exams.question``: never the expected answer), one JSON line per item, with the exam's hash.
2. ``answer`` (the M1 Max, after training): each question asked of the tuned model through the gateway's ``exam_sit``
   purpose, served only by the tuned tier on that machine (a local endpoint, never a paid tier); the run's home is
   ``agent_runs/live_tests/<run>/`` so every exchange is kept whole with its thinking (CLAUDE.md rules 9 and 10); one
   answer line per item, the reply's JSON object or None.
3. ``score`` (this Mac): ``exams.sit`` scores the answers against the sealed rows and keeps the ``ExamResult`` with the
   version; ``exams.accept`` then applies the no-forgetting gate against the version accepted before it. Round 1's first
   examinee is the **base model untuned**, so the tuned version is compared with where it started.

    python -m dclab_rnd.training exam-questions --type m4_workflow_llm --out FILE
    python -m dclab_rnd.training exam-answer --questions FILE --out FILE --version NAME [--limit N]
    python -m dclab_rnd.training exam-score --type m4_workflow_llm --answers FILE --version NAME
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

PURPOSE = "exam_sit"


def write_questions(model_type: str, out: Path, layout: Any = None) -> dict[str, Any]:
    from ..store import exams
    from ..store.layout import Layout

    layout = layout or Layout()
    exam = exams.load(layout, model_type)
    if exam is None:
        raise ValueError(f"{model_type} has no drawn exam (python -m dclab_rnd.store.exams status)")
    out.parent.mkdir(parents=True, exist_ok=True)
    qs = exams.questions(layout, exam)
    with out.open("w", encoding="utf-8") as fh:
        for q in qs:
            fh.write(json.dumps(q, ensure_ascii=False, default=str) + "\n")
    return {"model_type": model_type, "exam": exam.version, "hash": exam.hash, "items": len(qs), "file": str(out)}


def _first_object(text: str) -> Optional[dict[str, Any]]:
    """The reply's first JSON object, read after its thinking is removed (a server that returns ``<think>...</think>`` in
    the content must not have an object written while thinking scored as the answer); a reply cut inside its thinking
    has no answer."""
    text = re.sub(r"(?s)<think>.*?</think>", "", text)
    if "<think>" in text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    doc = json.loads(text[start:i + 1])
                    return doc if isinstance(doc, dict) else None
                except ValueError:
                    break
        start = text.find("{", start + 1)
    return None


def tuned_client(gateway: Any) -> Any:
    """The ``exam_sit`` client, served by the tuned tier on this machine only (refused otherwise: never a paid tier)."""
    from types import SimpleNamespace

    from ..models import settings

    info = settings.tier(settings.TUNED)
    if not (info.get("base_url") and info.get("model")):
        raise SystemExit("the tuned tier is not set (DCLAB_TIER_TUNED_BASE_URL and DCLAB_TIER_TUNED_MODEL): serve the trained model first")
    if not settings.is_local(info.get("base_url") or ""):
        raise SystemExit(f"the tuned tier is not on this machine ({info.get('base_url')}): run the exam where the model is served")
    current = settings.public(settings.TUNED)
    doc = {"purposes": {PURPOSE: {"serve": settings.TUNED, "serve_model": current["model"], "serve_endpoint": current["endpoint"]}}}
    gateway.routing = SimpleNamespace(get=lambda: doc)
    if gateway.route(PURPOSE)[0] != settings.TUNED:
        raise SystemExit("exam_sit would be served by another tier: refused")
    return gateway.client(PURPOSE)


def answer(questions: Path, out: Path, ask: Callable[[dict[str, Any]], Optional[dict[str, Any]]], limit: Optional[int] = None) -> dict[str, Any]:
    """Every question asked once; each answer written as soon as it comes (an interrupted run resumes after the last)."""
    from .. import prompts

    done = {json.loads(line)["item"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()} if out.exists() else set()
    system = prompts.text(PURPOSE)
    counts = {"asked": 0, "answered": 0, "no_answer": 0, "errors": 0, "skipped_done": len(done)}
    out.parent.mkdir(parents=True, exist_ok=True)
    with questions.open(encoding="utf-8") as src, out.open("a", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            q = json.loads(line)
            if q["item"] in done:
                continue
            if limit is not None and counts["asked"] >= limit:
                break
            counts["asked"] += 1
            try:
                got = ask({"system": system, "question": q})
            except Exception as exc:  # noqa: BLE001 - an error is no answer, counted (the exam scores it as unanswered)
                counts["errors"] += 1
                got = None
                dst.write(json.dumps({"item": q["item"], "answer": None, "error": f"{type(exc).__name__}: {exc}"[:300]}) + "\n")
                continue
            counts["answered" if got is not None else "no_answer"] += 1
            dst.write(json.dumps({"item": q["item"], "answer": got}, ensure_ascii=False, default=str) + "\n")
            dst.flush()
    return counts


def gateway_asker(gateway: Any, max_tokens: int = 4096) -> Callable[[dict[str, Any]], Optional[dict[str, Any]]]:
    client = tuned_client(gateway)

    def ask(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        q = {k: v for k, v in payload["question"].items() if k != "item"}
        reply = client.complete([{"role": "system", "content": payload["system"]},
                                 {"role": "user", "content": json.dumps(q, ensure_ascii=False, default=str)}], None, max_tokens=max_tokens)
        return _first_object(reply.get("content") or "")

    return ask


def score(model_type: str, answers: Path, version: str, model: Optional[str] = None, layout: Any = None) -> dict[str, Any]:
    from ..store import exams
    from ..store.layout import Layout

    layout = layout or Layout()
    exam = exams.load(layout, model_type)
    if exam is None:
        raise ValueError(f"{model_type} has no drawn exam")
    given = {}
    for line in answers.read_text(encoding="utf-8").splitlines():
        if line.strip():
            doc = json.loads(line)
            given[doc["item"]] = doc.get("answer")
    result = exams.sit(layout, exam, given, version, model)
    doc = json.loads(result.model_dump_json())
    return {"model_type": model_type, "version": version, "exam_hash": exam.hash, "answered": sum(v is not None for v in given.values()),
            "items": len(exam.items()), "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sections": {k: v for k, v in (doc.get("sections") or {}).items()} if isinstance(doc.get("sections"), dict) else doc.get("sections")}


__all__ = ["write_questions", "answer", "gateway_asker", "tuned_client", "score", "PURPOSE"]
