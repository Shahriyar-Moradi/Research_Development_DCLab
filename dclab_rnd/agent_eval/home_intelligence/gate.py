"""Pinned decision gate for the Home Intelligence comparison (Task T7)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # G1: the repository (HERE is dclab_rnd/agent_eval/home_intelligence); parents[3] was the folder above it
LIVE_TESTS = ROOT / "agent_runs" / "live_tests"
PIN = HERE / "gate_v1.sha256"


def _code_files() -> tuple[Path, ...]:
    local = [HERE / name for name in ("cases.py", "arms.py", "reader.py", "score.py", "gate.py", "__init__.py")]
    product = [
        ROOT / "dclab_core" / "replicas" / "orders_decline.py",
        ROOT / "dclab_core" / "kpi_analysis.py",
        ROOT / "dclab_core" / "change.py",  # by_segment calls it
        ROOT / "dclab_core" / "intelligence.py",
        ROOT / "dclab_rnd" / "cited.py",
        *sorted((ROOT / "dclab_rnd" / "home_intelligence").glob("*.py")),
        ROOT / "dclab_rnd" / "prompts" / "case_intelligence.md",
    ]
    return tuple(local + product)


CODE_FILES: tuple[str, ...] = tuple(p.relative_to(ROOT).as_posix() for p in _code_files())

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


def _digest(path: Path) -> str:
    """The file's SHA-256. A missing file is an error, never None: a pin over files that do not exist pins nothing (G1)."""
    if not path.is_file():
        raise FileNotFoundError(f"the gate covers {path}, which does not exist")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint() -> str:
    payload = {
        "terms": TERMS,
        "code_sha256": {p.relative_to(ROOT).as_posix(): _digest(p) for p in _code_files()},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _has_scored_run(live_tests_dir: Path) -> bool:
    if not live_tests_dir.exists():
        return False
    return any((folder / "scores.jsonl").exists() for folder in live_tests_dir.glob("*-home-intelligence-dev"))


def pin(
    replace: bool = False,
    pin_path: Optional[Path] = None,
    live_tests_dir: Optional[Path] = None,
) -> tuple[bool, str]:
    target = Path(pin_path) if pin_path is not None else PIN
    runs_root = Path(live_tests_dir) if live_tests_dir is not None else LIVE_TESTS
    if target.exists() and not replace:
        return False, "gate is already pinned (pass replace=True to update before any run)"
    if _has_scored_run(runs_root):  # G1: also without replace, when the pin file is missing after a scored run
        return False, "a home-intelligence-dev run already has scores.jsonl: change TERMS['name'] to a new version instead"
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
        if int((arm_map.get(a) or {}).get("n") or 0) != need or int((arm_map.get(a) or {}).get("rows") or 0) != need
    ]
    if missing_or_short:
        return {
            "gate": TERMS["name"],
            "winner": "incomplete",
            "why": f"each of lead, tools and roles needs exactly {need} distinct scored cases, each once ({', '.join(missing_or_short)})",
        }
    ids = {a: tuple((arm_map.get(a) or {}).get("case_ids") or ()) for a in ("lead", "tools", "roles")}
    if len(set(ids.values())) != 1:  # G6: the arms must be compared on the same cases
        return {"gate": TERMS["name"], "winner": "incomplete", "why": "lead, tools and roles were not scored on the same case ids"}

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
