"""``training_gate_v2``: ``training_gate_v1`` with its sealed reads judged by ``decision_gate_v2`` (decision models v2,
step 1; ``docs/guides/DECISION_MODELS_V2_PLAN.md``), pinned 2026-12-09 before any run.

The sections and their numbers are v1's; only the sealed gate of the classifier, routing and decision-LLM sections
changes, to the gate that judges the model-when-sure, rule-otherwise answer with calibration, option order and
injected names. v1 and its pin stay as they were: a verdict names its version. A pass lets a model shadow only;
serving is the owner's audited switch.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from dclab_rnd.training import gate as v1

VERSION = "training_gate_v2"
THRESHOLDS: dict[str, Any] = copy.deepcopy(v1.THRESHOLDS)
for _section in ("classifier", "routing", "decision_llm"):
    THRESHOLDS[_section]["sealed_gate"] = "decision_gate_v2"
PIN = Path(__file__).with_name("gate_v2.sha256")


def fingerprint() -> str:
    return hashlib.sha256(json.dumps(THRESHOLDS, sort_keys=True).encode()).hexdigest()


def pinned() -> bool:
    return PIN.is_file() and PIN.read_text(encoding="utf-8").strip() == fingerprint()


def judge(section: str, measured: dict[str, Any]) -> dict[str, Any]:
    """As ``training_gate_v1``'s judge, under v2's thresholds; a missing measurement fails its criterion."""
    if not pinned():
        raise ValueError(f"{VERSION}'s thresholds moved from their pin: a new gate needs a new version")
    return v1._judge(section, measured, THRESHOLDS, VERSION)


__all__ = ["VERSION", "THRESHOLDS", "fingerprint", "pinned", "judge", "PIN"]
