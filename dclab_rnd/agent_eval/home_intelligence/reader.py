"""Read an arm's final answer into one of the fixed cause labels (Task T7)."""

from __future__ import annotations

import json
import re
from typing import Any

from dclab_core.replicas import orders_decline as OD

LABELS: tuple[str, ...] = tuple(OD.CAUSES) + ("cannot_tell", "other")

LABEL_MEANINGS: dict[str, str] = {
    "order_value": "Revenue fell mainly because average order value / basket size dropped while buyers stayed roughly flat.",
    "repeat_purchases": "Revenue fell mainly because repeat purchase rate / orders per buyer or returning-cohort retention dropped.",
    "stockouts": "Revenue fell mainly because out-of-stock / stockout rate rose sharply, concentrated in a category.",
    "margin": "Profit / margin fell mainly because unit cost rose while revenue stayed roughly flat.",
    "seasonal_only": "The drop matches the normal seasonal dip seen in the same period a year ago.",
    "no_change": "There is no meaningful drop; revenue and KPIs are essentially flat.",
    "data_gap": "The apparent drop is an artifact of missing or unrecorded recent dates / incomplete data coverage.",
    "cannot_tell": "The answer concludes the cause cannot be determined from the available information.",
    "other": "The answer points to a different cause or gives no clear main cause.",
}

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _prompt(answer: str) -> list[dict[str, str]]:
    legend = "\n".join(f"- {k}: {LABEL_MEANINGS[k]}" for k in LABELS)
    system = (
        "Classify the main cause stated in the analyst's answer into exactly one label from the list below.\n"
        'Return only one JSON object of the form {"main_cause": "<label>"} and nothing else.\n\n'
        f"Labels:\n{legend}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Answer to classify:\n{answer}"},
    ]


def _extract_label(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return "other"
    m = _FENCE_RE.search(raw)
    if m:
        raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
    except Exception:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            return "other"
        try:
            obj = json.loads(raw[start : end + 1])
        except Exception:
            return "other"
    if not isinstance(obj, dict):
        return "other"
    val = obj.get("main_cause")
    return val if isinstance(val, str) and val in LABELS else "other"


class ReaderFailed(RuntimeError):
    """Raised when the reader's model request itself fails (never scored as 'other')."""


def read(client: Any, answer: str) -> str:
    """One model call mapping an answer to one label in LABELS. Raises ReaderFailed on call error; invalid reply gives 'other'."""
    try:
        reply = client.complete(_prompt(str(answer or "")), None)
    except Exception as exc:  # noqa: BLE001 — surface transport/provider failures so the run stops
        raise ReaderFailed(str(exc)[:200]) from exc
    content = str((reply or {}).get("content") or "") if isinstance(reply, dict) else ""
    return _extract_label(content)


__all__ = ["LABELS", "LABEL_MEANINGS", "ReaderFailed", "read"]
