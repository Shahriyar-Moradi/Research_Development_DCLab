"""Contracts and deterministic claim-checking rules for Home intelligence (task T3).

Every role finding is parsed, stripped of unknown evidence ids, checked against computed
evidence and the person's own words via an injected ``unsaid`` checker (dropping any finding
with an ungrounded number), and downgraded from ``fact`` to ``hypothesis`` if it cites no
valid evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from pydantic import Field, JsonValue

from dclab_core.contracts import CONTRACTS, Contract, Versioned, _version

FINDING_TYPES: tuple[str, ...] = ("fact", "hypothesis", "inference", "unknown")
FindingType = Literal["fact", "hypothesis", "inference", "unknown"]
RoleStatus = Literal["ok", "failed", "skipped"]
IntelligenceMode = Literal["tools", "roles"]
MAX_FINDINGS = 6
_DIGEST_PRIORITY = {"fact": 0, "hypothesis": 1, "inference": 2, "unknown": 3}


class Evidence(Contract):
    id: str = Field(max_length=40)
    name: str = Field(max_length=200)
    text: str = Field(max_length=2000)


class Finding(Contract):
    type: FindingType
    text: str = Field(max_length=600)
    evidence: list[str] = Field(default_factory=list)
    downgraded: bool = False


class RoleReport(Contract):
    role: str = Field(max_length=80)
    status: RoleStatus
    findings: list[Finding] = Field(default_factory=list)
    error: str = Field(default="", max_length=600)


class IntelligenceResult(Versioned):
    schema_version: Literal["dclab_core.intelligence_result.v1"] = _version("intelligence_result")
    question: str = Field(max_length=2000)
    mode: IntelligenceMode
    evidence: list[Evidence] = Field(default_factory=list)
    reports: list[RoleReport] = Field(default_factory=list)
    dropped: list[dict[str, JsonValue]] = Field(default_factory=list)


CONTRACTS["intelligence_result"] = IntelligenceResult


def parse(value: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse decoded model JSON ``{"findings": [{"type", "text", "evidence"}]}`` (at most ``MAX_FINDINGS``)."""
    if not isinstance(value, Mapping):
        return [], ["reply is not a JSON object"]
    raw = value.get("findings")
    if not isinstance(raw, list):
        return [], ["reply has no findings list"]

    kept: list[dict[str, Any]] = []
    problems: list[str] = []
    if len(raw) > MAX_FINDINGS:
        problems.append(f"truncated findings from {len(raw)} to {MAX_FINDINGS}")

    for idx, item in enumerate(raw):
        if len(kept) >= MAX_FINDINGS:
            break
        if not isinstance(item, Mapping):
            problems.append(f"finding {idx} is not an object")
            continue
        ftype = str(item.get("type") or "").strip().lower()
        if ftype not in FINDING_TYPES:
            problems.append(f"finding {idx} has invalid type {ftype!r}")
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            problems.append(f"finding {idx} has empty text")
            continue
        if len(text) > 600:
            text = text[:600].rstrip()
        ev_raw = item.get("evidence")
        if ev_raw is None:
            ev_ids: list[str] = []
        elif isinstance(ev_raw, list):
            ev_ids = [str(e).strip() for e in ev_raw if isinstance(e, str) and e.strip()]
        else:
            problems.append(f"finding {idx} has non-list evidence")
            ev_ids = []
        kept.append({"type": ftype, "text": text, "evidence": ev_ids})
    return kept, problems


def validate(
    findings: Sequence[Any],
    evidence: Sequence[Any],
    said: Sequence[str],
    unsaid: Callable[[str, list[str]], Sequence[str]],
) -> tuple[list[Finding], list[dict[str, Any]]]:
    """Check role findings against computed evidence and the person's own words.

    Rule 1: drop unknown evidence ids.
    Rule 2: drop findings with any number not in ``said`` or the cited evidence texts.
    Rule 3: downgrade any ``fact`` without valid evidence ids to ``hypothesis`` (``downgraded=True``).
    """
    ev_by_id: dict[str, str] = {}
    for item in evidence:
        if isinstance(item, Evidence):
            ev_by_id[item.id] = item.text
        elif isinstance(item, Mapping) and item.get("id"):
            ev_by_id[str(item["id"])] = str(item.get("text") or "")

    said_list = [str(s) for s in said if s]
    kept: list[Finding] = []
    dropped: list[dict[str, Any]] = []

    for item in findings:
        if isinstance(item, Finding):
            ftype = item.type
            text = item.text
            raw_ids = list(item.evidence)
            downgraded = item.downgraded
        elif isinstance(item, Mapping):
            ftype = str(item.get("type") or "").strip().lower()
            text = str(item.get("text") or "").strip()[:600]
            raw_ids = [str(e).strip() for e in (item.get("evidence") or []) if isinstance(e, str) and e.strip()]
            downgraded = bool(item.get("downgraded", False))
        else:
            continue
        if ftype not in FINDING_TYPES or not text:
            continue

        # Rule 1: keep only existing evidence ids (deduplicated, preserving order)
        valid_ids: list[str] = []
        for eid in raw_ids:
            if eid in ev_by_id and eid not in valid_ids:
                valid_ids.append(eid)

        # Rule 2: every number must appear in the person's words or the cited evidence texts
        sources = said_list + [ev_by_id[eid] for eid in valid_ids]
        extra = [str(n) for n in unsaid(text, sources)]
        if extra:
            dropped.append({"text": text, "reason": "number_not_in_evidence", "numbers": extra})
            continue

        # Rule 3: a fact with no valid evidence is downgraded to a hypothesis
        if ftype == "fact" and not valid_ids:
            ftype = "hypothesis"
            downgraded = True

        kept.append(Finding(type=ftype, text=text, evidence=valid_ids, downgraded=downgraded))

    return kept, dropped


def digest(result: IntelligenceResult | Mapping[str, Any], limit: int = 4) -> list[Finding]:
    """Return at most ``limit`` findings for the case file: facts first, then hypotheses; skip downgraded when others suffice."""
    if limit <= 0:
        return []
    model = result if isinstance(result, IntelligenceResult) else IntelligenceResult.model_validate(result)
    all_findings: list[tuple[int, int, int, Finding]] = []
    idx = 0
    for report in model.reports:
        if report.status != "ok":
            continue
        for f in report.findings:
            all_findings.append((1 if f.downgraded else 0, _DIGEST_PRIORITY.get(f.type, 9), idx, f))
            idx += 1
    all_findings.sort(key=lambda row: (row[0], row[1], row[2]))
    return [row[3] for row in all_findings[:limit]]


__all__ = [
    "FINDING_TYPES",
    "MAX_FINDINGS",
    "Evidence",
    "Finding",
    "RoleReport",
    "IntelligenceResult",
    "parse",
    "validate",
    "digest",
]
