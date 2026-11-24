"""Runner that computes deterministic KPI evidence and optionally asks the three roles (task T4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dclab_core import intelligence as I
from dclab_core import kpi_analysis as K

from .. import cited
from . import roles as R


def _compute_evidence(frame: Any, columns: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if frame is None or not isinstance(columns, Mapping):
        return []
    date_col = columns.get("date_column")
    value_col = columns.get("value_column")
    if not date_col or not value_col:
        return []
    frame_cols = set(getattr(frame, "columns", ()))
    if date_col not in frame_cols or value_col not in frame_cols:
        return []
    kwargs: dict[str, Any] = {
        "date_column": str(date_col),
        "value_column": str(value_col),
        "customer_column": columns.get("customer_column"),
        "by_columns": tuple(columns.get("by_columns") or ()),
        "flag_columns": tuple(columns.get("flag_columns") or ()),
        "cost_column": columns.get("cost_column"),
    }
    if columns.get("days") is not None:
        kwargs["days"] = int(columns["days"])
    return K.run_all(frame, **kwargs)


def run(
    question: str,
    *,
    mode: str,
    frame: Any,
    columns: Mapping[str, Any] | None,
    client: Any,
    case_text: str,
    table_text: str,
    said: Sequence[str],
) -> dict[str, Any]:
    """Compute evidence and (in ``roles`` mode) run framing, business, and analyst with claim validation."""
    raw_evidence = _compute_evidence(frame, columns)
    evidence_models = [
        I.Evidence(id=str(e["id"]), name=str(e["name"]), text=str(e["text"]))
        for e in raw_evidence
    ]

    reports: list[I.RoleReport] = []
    dropped_all: list[dict[str, Any]] = []

    if mode == "roles":
        for role in R.ROLE_ORDER:
            if role == "analyst" and not evidence_models:
                reports.append(I.RoleReport(role=role, status="skipped", findings=[], error="no evidence computed"))
                continue
            out = R.ask(client, role, question, case_text, table_text, evidence_models)
            if "error" in out:
                reports.append(I.RoleReport(role=role, status="failed", findings=[], error=str(out["error"])[:600]))
                continue
            kept, dropped = I.validate(out.get("findings") or [], evidence_models, said, cited.unsaid)
            reports.append(I.RoleReport(role=role, status="ok", findings=kept))
            for item in dropped:
                dropped_all.append({"role": role, **item})

    result_mode = "roles" if mode == "roles" else "tools"
    result = I.IntelligenceResult(
        question=str(question)[:2000],
        mode=result_mode,
        evidence=evidence_models,
        reports=reports,
        dropped=dropped_all,
    )
    return result.model_dump()
