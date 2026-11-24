"""Independent specialist role calls for Home intelligence (task T4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dclab_core import intelligence as I

from .. import prompts
from ..agents.person_json import first_json
from . import settings as HS

ROLES: dict[str, str] = {
    "framing": (
        "State the real question behind the person's words. Give 2 to 4 competing explanations. "
        "For each, say what would prove it wrong. Say what is unknown."
    ),
    "business": (
        "Describe how this business makes money as a small KPI tree. Say which definitions must be "
        "confirmed (for example net or gross revenue). Name constraints that matter."
    ),
    "analyst": (
        "Read the evidence items. Say which explanation the numbers support and which they reject. "
        "Every fact must cite the evidence ids it comes from. Association is not cause: say so."
    ),
}
ROLE_ORDER: tuple[str, ...] = ("framing", "business", "analyst")


def _evidence_lines(evidence: Sequence[Any]) -> str:
    lines: list[str] = []
    for item in evidence:
        if isinstance(item, I.Evidence):
            lines.append(f"{item.id}: {item.text}")
        elif isinstance(item, Mapping) and item.get("id"):
            lines.append(f"{item['id']}: {item.get('text', '')}")
    return "\n".join(lines)


def ask(
    client: Any,
    role: str,
    question: str,
    case_text: str,
    table_text: str,
    evidence: Sequence[Any],
) -> dict[str, Any]:
    """Ask one specialist role; only ``analyst`` sees computed evidence texts."""
    if role not in ROLES:
        return {"role": role, "error": f"unknown role {role!r}"}
    if client is None:
        return {"role": role, "error": "no model client available"}

    brief = ROLES[role]
    parts = [
        f"You are DCLab's {role} specialist. {brief}",
        f"The lead agent asks: {question}",
        str(case_text or ""),
        str(table_text or ""),
    ]
    if role == "analyst":
        ev_block = _evidence_lines(evidence)
        if ev_block:
            parts.append("Computed evidence:\n" + ev_block)
    user = "\n\n".join(p for p in parts if p)
    messages = [
        {"role": "system", "content": prompts.text(HS.PROMPT)},
        {"role": "user", "content": user},
    ]
    try:
        out = client.complete(messages, None, max_tokens=HS.ROLE_TOKENS)
    except Exception as exc:  # noqa: BLE001 — role failure must not break other roles
        return {"role": role, "error": str(exc)[:200]}

    decoded = first_json(str((out or {}).get("content") or ""))
    findings, problems = I.parse(decoded)
    return {"role": role, "findings": findings, "problems": problems}
