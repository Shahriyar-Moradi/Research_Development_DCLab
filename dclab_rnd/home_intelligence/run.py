"""Runner that computes deterministic KPI evidence and optionally asks the three roles (task T4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dclab_core import intelligence as I
from dclab_core import kpi_analysis as K

from .. import cited
from . import roles as R


def compute(frame: Any, columns: Mapping[str, Any] | None) -> list[dict[str, Any]]:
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


_compute_evidence = compute


def _unsaid(text: str, sources: list[str]) -> list[str]:
    spoken = set().union(*(cited.words_of(s) for s in sources)) if sources else set()
    allowed = set().union(*(cited.numbers(s, source=True) for s in sources)) if sources else set()
    extra = list(cited.unsaid(text, sources)) + sorted(cited.number_words(text) - spoken)
    plain = cited.IDS.sub(" ", cited.CITE.sub(" ", cited.normalise(text)))
    for m in cited.COUNT_WORD.finditer(plain):
        for tok in sorted(cited.numbers(m.group(0))):
            if tok.isdigit() and int(tok) <= 10:
                continue
            if tok not in allowed and tok not in extra:
                extra.append(tok)
    return extra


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
    raw_evidence: list[dict[str, Any]] | None = None,
    names_seen: bool = False,
    names: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute evidence and (in ``roles`` mode) run framing, business, and analyst with claim validation."""
    raw = list(raw_evidence) if raw_evidence is not None else compute(frame, columns)
    evidence_models = [
        I.Evidence(id=str(e["id"]), name=str(e["name"]), text=str(e["text"]))
        for e in raw
    ]

    reports: list[I.RoleReport] = []
    dropped_all: list[dict[str, Any]] = []
    has_names = any(str(e.get("name", "")).startswith("by_segment") for e in raw)

    if mode == "roles":
        for role in R.ROLE_ORDER:
            if role == "analyst" and not evidence_models:
                reports.append(I.RoleReport(role=role, status="skipped", findings=[], error="no evidence computed"))
                continue
            # G2: a request that holds group names is marked as holding cells, so its record is redacted; names seen on an
            # earlier call reach every role through the case's words, not only the analyst through the evidence
            text = " ".join([str(question), str(case_text or ""), str(table_text or "")])
            low = text.lower()
            named = names_seen or any(n and str(n).lower() in low for n in (names or ()))  # "sports" and "Sports" alike
            try:
                client.request_cells = bool(named) if role != "analyst" else bool(named or has_names)
            except AttributeError:
                pass
            out = R.ask(client, role, question, case_text, table_text, evidence_models)
            if "error" in out:
                reports.append(I.RoleReport(role=role, status="failed", findings=[], error=str(out["error"])[:600]))
                continue
            kept, dropped = I.validate(out.get("findings") or [], evidence_models, said, _unsaid)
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
