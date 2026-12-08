"""How long a Home turn takes, read from the records (2026-12-08): no stopwatch, no model.

A turn is everything between a person's message and the status that says the agent stopped thinking. Its parts come
from three records that already exist:

- the draft's events (the person's message, each step the page was told, each streamed piece, each message and card);
- the session's record (``model.request``: the purpose, the seconds, the tokens);
- the kept exchanges (``timing``: when a request began and, streamed, how long before its first word).

    python -m dclab_rnd.experience.speed                  the latest turns of the latest drafts
    python -m dclab_rnd.experience.speed --draft ID       one draft
    python -m dclab_rnd.experience.speed --json

Numbers only: never a message's text, a prompt or a table value.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional


def _at(value: Any) -> Optional[datetime]:
    try:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _gap(start: Optional[datetime], end: Optional[datetime]) -> Optional[float]:
    return round((end - start).total_seconds(), 2) if start and end else None


def turns(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """A draft's events as turns: when the person wrote, when the first word and the first card reached the page, when
    the turn ended, and the steps the page was told on the way. A turn nobody ended (the server stopped) has no end."""
    out: list[dict[str, Any]] = []
    turn: Optional[dict[str, Any]] = None
    for event in events:
        kind, data, at = event.get("kind"), event.get("data") or {}, _at(event.get("at"))
        if kind == "chat" and data.get("role") == "user":
            turn = {"start": at, "first_word": None, "first_card": None, "end": None, "steps": [], "streamed": False, "messages": 0}
            out.append(turn)
            continue
        if kind == "status" and data.get("thinking") and (turn is None or turn["end"] is not None):
            # a turn the person did not type (the table arrived, a chip was pressed): it starts at its first status
            turn = {"start": _at(data.get("since")) or at, "first_word": None, "first_card": None, "end": None, "steps": [],
                    "streamed": False, "messages": 0}
            out.append(turn)
        if turn is None or turn["end"] is not None:
            continue
        if kind == "status":
            if data.get("thinking") is False:
                turn["end"] = at
            elif data.get("step"):
                turn["steps"].append({"at": at, "step": str(data["step"])})
        elif kind == "token" and not data.get("drop") and data.get("delta"):
            turn["streamed"] = True
            turn["first_word"] = turn["first_word"] or at
        elif kind == "chat" and data.get("role") == "agent":
            turn["messages"] += 1
            if data.get("kind") in (None, "text"):
                turn["first_word"] = turn["first_word"] or at
            else:
                turn["first_card"] = turn["first_card"] or at
    return out


def calls(requests: Iterable[dict[str, Any]], timings: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The model requests of a draft, each with when it began. ``requests`` are the record's ``model.request`` events as
    dicts (``at`` is when the request ended); ``timings`` the kept exchanges' timing by request id, where there is one."""
    out = []
    for r in requests:
        end, seconds = _at(r.get("at")), float(r.get("seconds") or 0.0)
        timing = timings.get(str(r.get("model_request"))) or {}
        start = _at(timing.get("started_at")) or (end - timedelta(seconds=seconds) if end else None)
        out.append({"purpose": r.get("purpose"), "model": r.get("model"), "start": start, "end": end, "seconds": round(seconds, 2),
                    "output_tokens": r.get("output_tokens"), "cache_read_tokens": r.get("cache_read_tokens"),
                    "first_token_s": timing.get("first_token_s"), "streamed": bool(timing.get("streamed")), "outcome": r.get("outcome")})
    return sorted(out, key=lambda c: c["start"] or datetime.min.replace(tzinfo=timezone.utc))


def measure(turn: dict[str, Any], model_calls: list[dict[str, Any]], until: Optional[datetime] = None) -> dict[str, Any]:
    """One turn's numbers. Seconds in a model are the union of its calls' spans, so two calls at once count once. A turn
    nobody ended (the server stopped) holds the calls up to ``until``, the next turn's start, never every later one."""
    start, end = turn["start"], turn["end"]
    slack = timedelta(seconds=1.5)  # a draft event's time is whole seconds
    last = end + slack if end is not None else until
    mine = [c for c in model_calls if c["start"] and start and c["start"] >= start - slack and (last is None or c["start"] < last)]
    spans = sorted((c["start"], c["end"] or c["start"]) for c in mine)
    busy, cursor = 0.0, None
    for a, b in spans:
        a = max(a, cursor) if cursor else a
        if b > a:
            busy += (b - a).total_seconds()
        cursor = max(cursor, b) if cursor else b
    total = _gap(start, end)
    return {"at": start.isoformat(timespec="seconds") if start else None, "total_s": total,
            "first_word_s": _gap(start, turn["first_word"]), "first_card_s": _gap(start, turn["first_card"]),
            "streamed": turn["streamed"], "model_s": round(busy, 2), "other_s": round(max(0.0, total - busy), 2) if total is not None else None,
            "calls": [{k: c[k] for k in ("purpose", "seconds", "output_tokens", "first_token_s", "cache_read_tokens", "streamed", "outcome")} for c in mine],
            # the step as code wrote it: a heading the model wrote ("writing: …") is words, and this report is numbers
            "steps": [s["step"].split(" · writing:")[0] for s in turn["steps"]]}


def _timings(home: Path, days: Iterable[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for day in sorted(set(days)):
        path = home / "model_exchanges" / day[:4] / day[5:7] / f"{day[8:10]}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if '"timing"' not in line:
                    continue
                try:
                    doc = json.loads(line)
                except ValueError:
                    continue
                if doc.get("timing") and doc.get("model_request"):
                    found[str(doc["model_request"])] = doc["timing"]
    return found


def report(draft_id: str, events: list[dict[str, Any]], requests: list[dict[str, Any]], timings: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    model_calls = calls(requests, timings)
    found = turns(events)
    return [{"draft": draft_id, **measure(t, model_calls, until=found[i + 1]["start"] if i + 1 < len(found) else None)}
            for i, t in enumerate(found)]


def _line(row: dict[str, Any]) -> str:
    show = lambda v: "   -  " if v is None else f"{v:6.1f}"  # noqa: E731
    made = " → ".join(f"{c['purpose']} {c['seconds']:.1f}s"
                      + (f" (first word {c['first_token_s']:.1f}s)" if c.get("first_token_s") is not None else "")
                      + (f" [{c['output_tokens']} out]" if c.get("output_tokens") else "") for c in row["calls"])
    return (f"{row['draft'][:12]:<12} {str(row['at'] or '')[:19]:<19} total {show(row['total_s'])}  first word {show(row['first_word_s'])}  "
            f"card {show(row['first_card_s'])}  model {show(row['model_s'])}  other {show(row['other_s'])}  "
            f"{'streamed' if row['streamed'] else 'whole   '}  {made}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dclab_rnd.experience.speed", description=__doc__.splitlines()[0])
    parser.add_argument("--draft", help="one draft's turns (default: the latest drafts)")
    parser.add_argument("--drafts", type=int, default=5, help="how many of the latest drafts")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    from ..settings import Settings
    from ..storage import db, open_stores
    from . import open_log

    home = Path(Settings.load().agent_home)
    drafts = open_stores(home)[1]
    log = open_log(home, db.workspace_for(home) if db.database_url(required=False) else None)
    ids = [args.draft] if args.draft else [d["id"] for d in drafts.list(args.drafts)]
    rows: list[dict[str, Any]] = []
    for draft_id in ids:
        events = drafts.events(draft_id)
        requests = [{"at": e.at, "model_request": e.ids.model_request, **e.payload} for e in log.read(conversation=draft_id, kinds=["model.request"])]
        days = {str(e.get("at"))[:10] for e in events} | {str(r["at"])[:10] for r in requests}
        rows += report(draft_id, events, requests, _timings(home, days))
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
        return 0
    for row in rows:
        print(_line(row))
    if not rows:
        print("no Home turns in the record")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
