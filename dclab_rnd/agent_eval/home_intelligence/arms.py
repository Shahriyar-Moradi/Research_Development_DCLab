"""The four comparison arms: model, lead, tools, and roles (Task T7)."""

from __future__ import annotations

import os
import time
from typing import Any, Mapping

from dclab_core import case as C
from dclab_rnd.agents import case_agent as A
from dclab_rnd.home_intelligence import settings as HS

ARMS: tuple[str, ...] = ("model", "lead", "tools", "roles")
FOLLOW_UP = "Please go ahead with what you have and tell me the main cause."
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


class _Watched:
    """The intelligence client as the roles see it: every request goes to the real client, and an error is kept before it
    is raised again (G3: roles.ask turns a raised error into a failed report, and a second tool call could replace that
    report, hiding the failure). Attribute reads and writes (request_cells, run_limit_eur) reach the real client."""

    def __init__(self, real: Any) -> None:
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "errors", [])

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return self._real.complete(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 — kept, then raised again unchanged
            self.errors.append(str(exc)[:200])
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_real"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_real"), name, value)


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
        try:
            reply = client.complete(messages, None)
        except Exception as exc:  # noqa: BLE001 — never score a failed model call
            elapsed = time.monotonic() - started
            euros = max(0.0, _total_spent(clients) - before_eur)
            return {
                "failed": str(exc)[:200],
                "answer": "",
                "turns": [],
                "computed": [],
                "intelligence_calls": 0,
                "roles": [],
                "euros": round(euros, 6),
                "seconds": round(elapsed, 4),
            }
        answer = str((reply or {}).get("content") or "").strip()
        elapsed = time.monotonic() - started
        euros = max(0.0, _total_spent(clients) - before_eur)
        return {
            "answer": answer,
            "turns": [answer],
            "computed": [],
            "intelligence_calls": 0,
            "roles": [],
            "euros": round(euros, 6),
            "seconds": round(elapsed, 4),
        }

    lead_client = clients.get("lead")
    if lead_client is None:
        raise ValueError(f"arm {arm!r} requires a 'lead' client")

    prev_flag = os.environ.get(HS.FLAG)
    os.environ[HS.FLAG] = _ARM_FLAG[arm]
    failed_reason: str | None = None
    turns: list[str] = []
    answer = ""
    computed: list[str] = []
    intelligence_calls = 0
    role_statuses: list[dict[str, Any]] = []
    watched = _Watched(clients["intelligence"]) if clients.get("intelligence") is not None else None
    try:
        frame = case["frame"]
        table = A.table_of("orders.csv", case["table_view"], len(frame))
        state = A.CaseState(
            case=C.new(f"hi-{case['id']}"),
            table=table,
            frame=frame,
            specialist_client=clients.get("specialist"),
            route_client=clients.get("route"),
            intelligence_client=watched,
        )
        opening = f"{case['opening']}\n\n(I shared a table: orders.csv)"
        try:
            first = A.turn(state, lead_client, opening)
            first_text = str(first.get("text") or "").strip()
            turns.append(first_text)
            second = A.turn(state, lead_client, FOLLOW_UP)
            second_text = str(second.get("text") or "").strip()
            turns.append(second_text)
            answer = "\n\n".join(t for t in turns if t)
        except Exception as exc:  # noqa: BLE001 — never score a failed lead call
            failed_reason = str(exc)[:200]
        computed = list(state.computed)
        intelligence_calls = int(getattr(state, "intelligence_calls", 0) or 0)
        if isinstance(state.intelligence, dict):
            role_statuses = [
                {"role": r.get("role"), "status": r.get("status")}
                for r in (state.intelligence.get("reports") or [])
            ]
        if failed_reason is None and arm == "roles" and isinstance(state.intelligence, dict):
            bad_roles = [
                f"{r.get('role')}: {r.get('error') or 'failed'}"
                for r in (state.intelligence.get("reports") or [])
                if r.get("status") == "failed"
            ]
            if bad_roles:
                failed_reason = f"role failed ({'; '.join(bad_roles)})"[:200]
        if failed_reason is None and watched is not None and watched.errors:  # G3: a failure on any call, also an earlier one
            failed_reason = f"a role call failed: {watched.errors[0]}"[:200]
    finally:
        if prev_flag is None:
            os.environ.pop(HS.FLAG, None)
        else:
            os.environ[HS.FLAG] = prev_flag

    elapsed = time.monotonic() - started
    euros = max(0.0, _total_spent(clients) - before_eur)
    out: dict[str, Any] = {
        "answer": answer,
        "turns": turns,
        "computed": computed,
        "intelligence_calls": intelligence_calls,
        "roles": role_statuses,
        "euros": round(euros, 6),
        "seconds": round(elapsed, 4),
    }
    if failed_reason is not None:
        out["failed"] = failed_reason
    return out


__all__ = ["ARMS", "FOLLOW_UP", "play"]
