"""Pinned decision gate for the Home Intelligence comparison (Task T7)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional

HERE = Path(__file__).resolve().parent
PIN = HERE / "gate_v1.sha256"
CODE_FILES: tuple[str, ...] = ("cases.py", "arms.py", "reader.py", "score.py", "gate.py", "__init__.py")

TERMS: dict[str, Any] = {
    "name": "home_intelligence_gate_v2",
    "cases_per_arm": 28,
    "keep_roles_if": {
        "extra_correct_cases_over_tools_at_least": 3,
        "extra_correct_cases_over_lead_at_least": 3,
        "paired_lower_bound_over_tools_above": 0.0,
        "paired_lower_bound_over_lead_above": 0.0,
        "invented_in_roles": 0,
        "false_cause_roles_not_above_tools": True,
        "mean_seconds_roles_at_most": 240,
        "mean_euros_roles_at_most": 0.06,
    },
    "keep_tools_if": {
        "extra_correct_cases_over_lead_at_least": 3,
        "paired_lower_bound_over_lead_above": 0.0,
        "invented_in_tools": 0,
    },
    "tie": "the simpler way wins: lead before tools before roles",
}


def _digest(path: Path) -> Optional[str]:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def fingerprint() -> str:
    payload = {
        "terms": TERMS,
        "code_sha256": {name: _digest(HERE / name) for name in CODE_FILES},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def pin(replace: bool = False, pin_path: Optional[Path] = None) -> tuple[bool, str]:
    target = Path(pin_path) if pin_path is not None else PIN
    if target.exists() and not replace:
        return False, "gate is already pinned (pass replace=True to update before any run)"
    fp = fingerprint()
    target.write_text(fp + "\n", encoding="utf-8")
    return True, fp


def pinned(pin_path: Optional[Path] = None) -> Optional[str]:
    target = Path(pin_path) if pin_path is not None else PIN
    if not target.exists():
        return "the gate is not pinned (python -m dclab_rnd.agent_eval.home_intelligence pin)"
    if target.read_text(encoding="utf-8").strip() != fingerprint():
        return "the gate's terms or code changed after it was pinned"
    return None


def judge(summary_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Apply TERMS to a summary produced by score.summary(). Ties keep the simpler way."""
    arm_map = summary_doc.get("arms") or {}
    paired = summary_doc.get("paired") or {}

    need = int(TERMS["cases_per_arm"])
    missing_or_short = [
        f"{a}={int((arm_map.get(a) or {}).get('n') or 0)}/{need}"
        for a in ("lead", "tools", "roles")
        if int((arm_map.get(a) or {}).get("n") or 0) != need
    ]
    if missing_or_short:
        return {
            "gate": TERMS["name"],
            "winner": "incomplete",
            "why": f"each of lead, tools and roles needs exactly {need} scored cases ({', '.join(missing_or_short)})",
        }

    lead = arm_map["lead"]
    tools = arm_map["tools"]
    roles = arm_map["roles"]

    lead_c = int(lead["correct_count"])
    tools_c = int(tools["correct_count"])
    roles_c = int(roles["correct_count"])

    r_rules = TERMS["keep_roles_if"]
    t_rules = TERMS["keep_tools_if"]

    roles_checks = {
        "extra_over_tools": (roles_c - tools_c) >= int(r_rules["extra_correct_cases_over_tools_at_least"]),
        "extra_over_lead": (roles_c - lead_c) >= int(r_rules["extra_correct_cases_over_lead_at_least"]),
        "paired_lower_bound_over_tools": float(paired.get("roles_minus_tools", 0.0)) > r_rules["paired_lower_bound_over_tools_above"],
        "paired_lower_bound_over_lead": float(paired.get("roles_minus_lead", 0.0)) > r_rules["paired_lower_bound_over_lead_above"],
        "invented_zero": int(roles.get("invented_total", 1)) == r_rules["invented_in_roles"],
        "false_cause_not_above_tools": float(roles.get("false_cause_rate", 1.0)) <= float(tools.get("false_cause_rate", 0.0)),
        "mean_seconds": float(roles.get("mean_seconds", 1e9)) <= r_rules["mean_seconds_roles_at_most"],
        "mean_euros": float(roles.get("mean_euros", 1e9)) <= r_rules["mean_euros_roles_at_most"],
    }

    tools_checks = {
        "extra_over_lead": (tools_c - lead_c) >= int(t_rules["extra_correct_cases_over_lead_at_least"]),
        "paired_lower_bound_over_lead": float(paired.get("tools_minus_lead", 0.0)) > t_rules["paired_lower_bound_over_lead_above"],
        "invented_zero": int(tools.get("invented_total", 1)) == t_rules["invented_in_tools"],
    }

    if all(roles_checks.values()):
        winner = "roles"
    elif all(tools_checks.values()):
        winner = "tools"
    else:
        winner = "lead"

    return {
        "gate": TERMS["name"],
        "winner": winner,
        "roles_checks": roles_checks,
        "tools_checks": tools_checks,
        "tie_rule": TERMS["tie"],
    }


__all__ = ["CODE_FILES", "PIN", "TERMS", "fingerprint", "pin", "pinned", "judge"]
