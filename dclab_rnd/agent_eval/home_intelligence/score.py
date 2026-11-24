"""Deterministic scoring, summaries, and paired bootstrap for Home Intelligence (Task T7)."""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

from dclab_core import kpi_analysis as KA
from dclab_core.replicas import orders_decline as OD
from dclab_rnd import cited

BOOTSTRAP_DRAWS = 2000


def score(case: Mapping[str, Any], played: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Score one played case against its known cause and evidence numbers."""
    cause = str(case["cause"])
    answer = str(played.get("answer") or "")
    sources: list[str] = [str(case.get("opening") or "")]
    sources.extend(str(c) for c in (played.get("computed") or []))
    frame = case.get("frame")
    columns = case.get("columns") or {}
    if frame is not None and columns.get("date_column") and columns.get("value_column"):
        ev = KA.run_all(
            frame,
            date_column=columns["date_column"],
            value_column=columns["value_column"],
            customer_column=columns.get("customer_column"),
            by_columns=tuple(columns.get("by_columns") or ()),
            flag_columns=tuple(columns.get("flag_columns") or ()),
            cost_column=columns.get("cost_column"),
        )
        sources.extend(str(item.get("text") or "") for item in ev)

    invented = len(cited.unsaid(answer, sources))
    return {
        "case": str(case["id"]),
        "cause": cause,
        "label": str(label),
        "correct": bool(label == cause),
        "false_cause": bool(label in OD.CAUSES and label != cause),
        "invented": int(invented),
        "euros": float(played.get("euros") or 0.0),
        "seconds": float(played.get("seconds") or 0.0),
    }


def paired_lower_bound(
    rows: Sequence[Mapping[str, Any]],
    arm_x: str,
    arm_y: str,
    seed: int = 0,
    draws: int = BOOTSTRAP_DRAWS,
) -> float:
    """5th percentile of a 2,000-draw paired bootstrap over cases of correct(arm_x) - correct(arm_y)."""
    x_by_case = {str(r["case"]): (1.0 if r.get("correct") else 0.0) for r in rows if r.get("arm") == arm_x}
    y_by_case = {str(r["case"]): (1.0 if r.get("correct") else 0.0) for r in rows if r.get("arm") == arm_y}
    common = sorted(set(x_by_case) & set(y_by_case))
    if not common:
        return 0.0
    diffs = [x_by_case[cid] - y_by_case[cid] for cid in common]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    idx = int(0.05 * draws)
    return round(float(means[min(idx, draws - 1)]), 6)


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-arm rates, means, invented counts, and paired lower bounds."""
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        arm_name = str(r.get("arm") or "")
        by_arm.setdefault(arm_name, []).append(r)

    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name, arm_rows in sorted(by_arm.items()):
        n = len(arm_rows)
        correct_count = sum(1 for r in arm_rows if r.get("correct"))
        correct_rate = correct_count / n if n else 0.0
        false_cause_rate = sum(1 for r in arm_rows if r.get("false_cause")) / n if n else 0.0
        invented_total = sum(int(r.get("invented") or 0) for r in arm_rows)
        mean_euros = sum(float(r.get("euros") or 0.0) for r in arm_rows) / n if n else 0.0
        mean_seconds = sum(float(r.get("seconds") or 0.0) for r in arm_rows) / n if n else 0.0
        arms_out[arm_name] = {
            "n": n,
            "correct_count": int(correct_count),
            "correct_rate": round(correct_rate, 6),
            "false_cause_rate": round(false_cause_rate, 6),
            "invented_total": invented_total,
            "mean_euros": round(mean_euros, 6),
            "mean_seconds": round(mean_seconds, 4),
        }

    paired = {
        "roles_minus_tools": paired_lower_bound(rows, "roles", "tools", seed=0),
        "roles_minus_lead": paired_lower_bound(rows, "roles", "lead", seed=0),
        "tools_minus_lead": paired_lower_bound(rows, "tools", "lead", seed=0),
    }
    return {"arms": arms_out, "paired": paired}


__all__ = ["BOOTSTRAP_DRAWS", "score", "paired_lower_bound", "summary"]
