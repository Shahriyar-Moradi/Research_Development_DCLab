"""The solution without data written in parts at the same time (2026-12-08, an experiment behind a switch).

One architect request wrote the whole answer: 55 seconds of the owner's 71-second turn. Here:

    OUTLINE    one short request fixes what every part must share: the need, the decision, one row, the chosen option,
               the label, the column names, the kind, the language
    PARTS      three requests at the same time, each writing its own headings under that outline:
               (the problem, what needs care, options, business solution) · (data to record, model) · (plan, what only
               real data can settle, questions for you). The second is not sent when the need is a business answer.
    CHECK      code's checks on the whole answer, as for one request; a failed check sends back only the parts it is
               about (once), never the whole answer

Every request goes through the same gateway purpose (``no_data_architect``), so each keeps its exchange and its thinking
as one request did. The system prompt is the architect's own for every request (the same rules, and one cached prefix);
what differs is said in the person's message. Off by default: ``DCLAB_NO_DATA_PARALLEL=1`` turns it on until a
comparison with the single request on the same people decides (the owner's rule: keep the winner).
"""

from __future__ import annotations

import contextvars
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Mapping, Optional, Sequence

from dclab_rnd import prompts

from . import architect, checks, economics

SWITCH = "DCLAB_NO_DATA_PARALLEL"
GROUPS: tuple[tuple[str, ...], ...] = (("The problem", "What needs care", "Options", "Business solution"), ("Data to record", "Model"),
                                       ("Plan", "What only real data can settle", "Questions for you"))
OUTLINE = re.compile(r"^#{1,4}\s*Outline\s*$", re.M | re.I)
# the checks each part answers for; a check about numbers, sums, an upload or made data belongs to the parts whose own
# text fails it
OWNS = {"data table": 1, "an outcome and an input": 1, "inputs known in time": 1, "label after the decision": 1, "model": 1,
        "no model unasked": 1, "plan": 2, "questions before made-up data": 2}


def enabled() -> bool:
    return str(os.environ.get(SWITCH, "")).strip().lower() in ("1", "true", "yes", "on")


def _said(out: Any) -> str:
    return str((out or {}).get("content") or "").strip()


def headings_for(need: str, group: Sequence[str]) -> list[str]:
    """The headings one part writes for this need ("Data to record" only when data is asked, "Model" only when a model is)."""
    keep = []
    for h in group:
        if h == "Data to record" and need not in checks.WITH_DATA:
            continue
        if h == "Model" and need not in checks.WITH_MODEL:
            continue
        keep.append(h)
    return keep


def outline_of(text: str) -> tuple[Optional[str], str]:
    """The need and the outline below its heading; (None, "") when the reply is not an outline."""
    need = checks.need_of(text)
    found = OUTLINE.search(str(text or ""))
    if found:
        body = str(text)[found.end():].strip()
    else:  # HAB-072: 3 of 16 outlines came without their heading, the lines right under the need: read so, not wasted
        body = checks.without_need_line(text)
        body = body if re.search(r"^\W*decision\s*:", body, re.I | re.M) else ""
    return (need, body) if need and body else (None, "")


def own(text: str, headings: Sequence[str]) -> dict[str, str]:
    """A part's reply cut to its own headings: another heading it wrote, or the need line, is not kept."""
    parts = checks.sections(text)
    return {h: parts[h] for h in headings if parts.get(h)}


def assemble(need: str, written: Mapping[str, str]) -> str:
    """The whole answer in the architect's order: the need line, then every heading written so far."""
    return "\n\n".join([f"Need: {need}", *(f"## {h}\n{written[h]}" for h in checks.HEADINGS if written.get(h))])


def _messages(words: str, sums: Sequence[Mapping[str, str]], note: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": prompts.text(architect.PROMPT)}, {"role": "user", "content": architect.opening(words, sums) + "\n\n" + note}]


def _step(live: Any, text: str) -> None:
    say = getattr(live, "step", None)
    if say is not None:
        say(text)


def _settle(live: Any, need: str, written: Mapping[str, str]) -> None:
    if live is not None and hasattr(live, "settle"):
        live.settle(assemble(need, written))


def _at_once(jobs: dict[int, Callable[[], str]], on_done: Callable[[int, str], None]) -> list[BaseException]:
    """Each job in its own thread, with a copy of this context (the turn's ids reach every record of its requests);
    ``on_done`` runs here, in the caller's thread, as each one ends. Returns the errors, whole: a caller that must see
    a failure (a test arm whose run reached its cap) raises the first."""
    errors: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        running = {pool.submit(contextvars.copy_context().run, job): key for key, job in jobs.items()}
        for future in as_completed(running):
            try:
                text = future.result()
            except Exception as error:  # noqa: BLE001 - a part that fails is missing; the checks say so and it is asked again
                errors.append(error)
                text = ""
            on_done(running[future], text)
    return errors


class Written:
    """What the parallel writing produced: the answer, each part's request (kept for its one repair), the clients used."""

    def __init__(self, need: str, outline: str, words: str, sums: Sequence[Mapping[str, str]]) -> None:
        self.need, self.outline, self.words, self.sums = need, outline, words, list(sums)
        self.parts: dict[int, dict[str, Any]] = {}
        self.clients: list[Any] = []
        self.failures: list[BaseException] = []  # every part request that failed, in the writing and in the repair

    @property
    def errors(self) -> list[str]:
        return [type(e).__name__ for e in self.failures]

    def written(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for i in sorted(self.parts):
            out.update(self.parts[i]["text"])
        return out

    def text(self) -> str:
        return assemble(self.need, self.written())


def write(client: Any, words: str, sums: Sequence[Mapping[str, str]] = (), live: Any = None,
          new_client: Optional[Callable[[], Any]] = None) -> Optional[Written]:
    """The outline, then the parts at once. None when the outline could not be read (the caller then asks one request
    for the whole answer, as before). ``new_client`` gives each part its own client of the same purpose."""
    groups = [(i, g) for i, g in enumerate(GROUPS)]
    own_clients: dict[int, Any] = {}
    if new_client is not None:  # each part its own client, made before anything is sent: none shares a client across threads
        own_clients = {i: new_client() for i, _ in groups}
        if any(c is None for c in own_clients.values()):
            return None
    _step(live, "agreeing the outline")
    reply = _said(client.complete(_messages(words, sums, prompts.text("no_data_skeleton")), None, max_tokens=architect.MAX_TOKENS))
    need, outline = outline_of(reply)
    if need is None:
        return None
    done = Written(need, outline, words, sums)
    jobs: dict[int, Callable[[], str]] = {}
    for i, group in groups:
        headings = headings_for(need, group)
        part_client = own_clients.get(i) or client
        if part_client is not client:
            done.clients.append(part_client)  # every client made is counted, a part not sent costs nothing
        if not headings:
            continue
        messages = _messages(words, sums, prompts.text("no_data_section", headings="\n".join(f"## {h}" for h in headings), outline=outline))
        done.parts[i] = {"headings": headings, "messages": messages, "client": part_client, "text": {}, "raw": ""}
        jobs[i] = (lambda c=part_client, m=messages: _said(c.complete(m, None, max_tokens=architect.MAX_TOKENS)))
    _step(live, f"writing {len(jobs)} parts at once")

    def landed(i: int, text: str) -> None:
        done.parts[i]["raw"], done.parts[i]["text"] = text, own(text, done.parts[i]["headings"])
        _settle(live, need, done.written())
        _step(live, f"{sum(1 for p in done.parts.values() if p['raw'] or p['text'])} of {len(jobs)} parts written")

    done.failures += _at_once(jobs, landed)
    return done


def owners(done: Written, failed: Sequence[Mapping[str, Any]], sources: Sequence[str]) -> dict[int, list[str]]:
    """Which parts each failed check is about, with its detail: by the check, by a missing heading, or by the part
    whose own text fails it (a number nobody gave, a wrong sum, an upload asked, data said to be made)."""
    out: dict[int, list[str]] = {}

    def add(i: int, detail: str) -> None:
        if i in done.parts and detail and detail not in out.setdefault(i, []):
            out[i].append(detail)

    for check in failed:
        name, detail = str(check.get("check")), str(check.get("detail") or "")
        if name in OWNS:
            add(OWNS[name], detail)
        elif name == "parts":
            for i, part in done.parts.items():
                if any(h in detail for h in part["headings"]):
                    add(i, detail)
        elif name in ("sums", "numbers", "no upload asked", "no data made"):
            for i, part in done.parts.items():
                text = "\n\n".join(part["text"].values())
                fails = {"sums": lambda t: economics.verify(t, sources)["wrong"], "numbers": lambda t: economics.unsaid(t, sources),
                         "no upload asked": checks.asks_upload, "no data made": checks.says_made}[name](text)
                if fails:
                    add(i, detail)
    return {i: d for i, d in out.items() if d}


def repair(done: Written, failed: Sequence[Mapping[str, Any]], sources: Sequence[str], live: Any = None) -> str:
    """The parts that failed a check written again, at once, each told only its own checks: once, never more. A part
    whose rewrite is empty keeps its draft. Returns the whole answer."""
    todo = owners(done, failed, sources)
    if not todo:
        return done.text()
    _step(live, f"fixing {len(todo)} part{'s' if len(todo) > 1 else ''} the checks found")
    jobs: dict[int, Callable[[], str]] = {}
    for i, details in todo.items():
        part = done.parts[i]
        draft = "\n\n".join(f"## {h}\n{b}" for h, b in part["text"].items()) or part["raw"]
        note = ("[DCLab's checks, not the person] Your part above does not pass these checks:\n" + "\n".join(f"- {d}" for d in details)
                + "\nWrite your part again, with the same headings, so that every check passes. Change nothing else.")
        messages = [*part["messages"], {"role": "assistant", "content": draft}, {"role": "user", "content": note}]
        jobs[i] = (lambda c=part["client"], m=messages: _said(c.complete(m, None, max_tokens=architect.MAX_TOKENS)))

    def landed(i: int, text: str) -> None:
        again = own(text, done.parts[i]["headings"])
        if again:  # merged: a rewrite of one heading never takes the part's other headings away (the review)
            done.parts[i]["text"] = {h: {**done.parts[i]["text"], **again}[h] for h in done.parts[i]["headings"]
                                     if h in again or h in done.parts[i]["text"]}
        _settle(live, done.need, done.written())

    done.failures += _at_once(jobs, landed)
    return done.text()
