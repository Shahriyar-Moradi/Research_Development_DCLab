"""The four comparison arms: model, lead, tools, and roles (Task T7)."""

from __future__ import annotations

import os
import time
from typing import Any, Mapping

from dclab_core import case as C
from dclab_rnd.agents import case_agent as A
from dclab_rnd.home_intelligence import settings as HS

ARMS: tuple[str, ...] = ("model", "lead", "tools", "roles")
FOLLOW_UP = "Please go ahead with what you have."
_ARM_FLAG: dict[str, str] = {"lead": "0", "tools": "tools", "roles": "1"}


def _spent(client: Any) -> float:
    try:
        return float(getattr(client, "spent_eur", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _total_spent(clients: Mapping[str, Any]) -> float:
    seen: set[int] = set()
    total = 0.0
    for c in clients.values():
        if c is not None and id(c) not in seen:
            seen.add(id(c))
            total += _spent(c)
    return total


def play(arm: str, case: Mapping[str, Any], clients: Mapping[str, Any]) -> dict[str, Any]:
    """Run one arm on one case. Restores DCLAB_HOME_INTELLIGENCE on exit."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")

    started = time.monotonic()
    before_eur = _total_spent(clients)

    if arm == "model":
        client = clients.get("model") or clients.get("lead")
        if client is None:
            raise ValueError("arm 'model' requires a 'model' or 'lead' client")
        col_names = [c["name"] for c in case.get("table_view") or []]
        messages = [
            {"role": "system", "content": "You are a business data analyst. Answer the person's question concisely using only the information given."},
            {"role": "user", "content": f"{case['opening']}\n\nAvailable table columns: {', '.join(col_names)}"},
        ]
        reply = client.complete(messages, None)
        answer = str((reply or {}).get("content") or "").strip()
        elapsed = time.monotonic() - started
        euros = max(0.0, _total_spent(clients) - before_eur)
        return {"answer": answer, "computed": [], "euros": round(euros, 6), "seconds": round(elapsed, 4)}

    lead_client = clients.get("lead")
    if lead_client is None:
        raise ValueError(f"arm {arm!r} requires a 'lead' client")

    prev_flag = os.environ.get(HS.FLAG)
    os.environ[HS.FLAG] = _ARM_FLAG[arm]
    try:
        frame = case["frame"]
        table = A.table_of("orders.csv", case["table_view"], len(frame))
        state = A.CaseState(
            case=C.new(f"hi-{case['id']}"),
            table=table,
            frame=frame,
            specialist_client=clients.get("specialist"),
            route_client=clients.get("route"),
            intelligence_client=clients.get("intelligence"),
        )
        opening = f"{case['opening']}\n\n(I shared a table: orders.csv)"
        first = A.turn(state, lead_client, opening)
        answer = str(first.get("text") or "").strip()
        if first.get("asking"):
            second = A.turn(state, lead_client, FOLLOW_UP)
            second_text = str(second.get("text") or "").strip()
            if second_text:
                answer = second_text
        computed = list(state.computed)
    finally:
        if prev_flag is None:
            os.environ.pop(HS.FLAG, None)
        else:
            os.environ[HS.FLAG] = prev_flag

    elapsed = time.monotonic() - started
    euros = max(0.0, _total_spent(clients) - before_eur)
    return {"answer": answer, "computed": computed, "euros": round(euros, 6), "seconds": round(elapsed, 4)}


__all__ = ["ARMS", "FOLLOW_UP", "play"]
