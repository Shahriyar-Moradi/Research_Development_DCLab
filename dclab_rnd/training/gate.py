"""``training_gate_v1``: what a round-1 model must show before it may shadow, fixed before any training run (2026-12-01).

Every threshold is here and pinned (``gate_v1.sha256``: the SHA-256 of ``THRESHOLDS`` as sorted JSON; ``tests/
test_training_round1.py`` fails when they move). A threshold never moves after a result is seen: a new gate is a new version.
Passing lets a model **shadow** beside what serves today (``models.tuned shadow``); serving stays the owner's audited
switch after the shadow agrees on real requests. A verdict is evidence about one version on these sets, never a
statement that a model is ready for production.

Sections:

- ``classifier`` (m1, m3, m2, m6): its dev score above the rule's (the lower end of a 95% interval of the paired
  difference, drawn by group, above ``margin_lower_min``); then the point's sealed set once by ``decision_gate_v1``
  (unchanged: ``dclab_core.decision_gate``); the frozen exam by ``no_forgetting_v1`` against the version before.
- ``routing`` (GLiNER2 on m7_routing): macro recall on dev at least today's router's plus the margin, no routing point
  worse than the router by more than ``point_drop_max``, and its sealed set once by ``decision_gate_v1``.
- ``decision_llm``: as ``classifier`` on dev against the rule (``decision_model_compare``), then ``decision_gate_v1`` on
  round 1's fresh sealed set (``decision_gate_run --set round1 --answerer tuned``).
- ``llm`` (m4, m5): the base model sits the frozen exam first; the tuned version's mean over the exam at least the base's,
  no section forgotten (``no_forgetting_v1`` against the base), the general sections (tool calls, code, Persian,
  refusals) not forgotten, no more than ``unanswered_max`` of the items unanswered, and the harness suite and the dev
  journeys passing with the tuned tier serving (their own gates).
- ``ablation``: every model is trained twice, with and without the commercial models' rows. The version **without** them
  is the one that shadows unless the version with them is better by an interval whose lower end is above 0 on the
  section's main measure (so a provider's rows are kept only where they measurably help).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

VERSION = "training_gate_v1"
THRESHOLDS: dict[str, Any] = {
    "classifier": {"margin_lower_min": 0.0, "sealed_gate": "decision_gate_v1", "exam_gate": "no_forgetting_v1", "draws": 2000, "seed": 0},
    "routing": {"macro_recall_margin_min": 0.0, "point_drop_max": 0.05, "sealed_gate": "decision_gate_v1", "draws": 2000, "seed": 0},
    "decision_llm": {"margin_lower_min": 0.0, "sealed_gate": "decision_gate_v1", "draws": 2000, "seed": 0},
    "llm": {"exam_mean_gain_min": 0.0, "exam_gate": "no_forgetting_v1", "general_sections": ["tool_calling", "code", "persian", "refusals"],
            "unanswered_max": 0.05, "harness_eval": "its own gate passes", "journeys_dev": "its own gate passes"},
    "ablation": {"keep_providers_if": "the with-providers version is better on the main measure by a 95% interval whose lower end is above 0"},
}
PIN = Path(__file__).with_name("gate_v1.sha256")


def fingerprint() -> str:
    return hashlib.sha256(json.dumps(THRESHOLDS, sort_keys=True).encode()).hexdigest()


def pinned() -> bool:
    return PIN.is_file() and PIN.read_text(encoding="utf-8").strip() == fingerprint()


def paired_lower(model: list[float], baseline: list[float], groups: list[Any], draws: int = 2000, seed: int = 0) -> Optional[float]:
    """The 2.5th percentile of the group-bootstrapped mean of (model - baseline), item by item (None with no items)."""
    import numpy as np

    if not model or len(model) != len(baseline) or len(model) != len(groups):
        return None
    diff = np.array(model, dtype=float) - np.array(baseline, dtype=float)
    ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    g = np.array([ids[x] for x in groups])
    by = [diff[g == i] for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        pick = rng.integers(0, len(by), len(by))
        parts = np.concatenate([by[i] for i in pick])
        means.append(parts.mean())
    return float(np.percentile(means, 2.5))


def _criterion(name: str, value: Any, ok: bool, bound: Any) -> dict[str, Any]:
    return {"criterion": name, "value": value, "bound": bound, "pass": bool(ok)}


def judge(section: str, measured: dict[str, Any]) -> dict[str, Any]:
    """One version's verdict in one section, from its measurements (each named in the section's docstring above).
    A measurement that is missing fails its criterion: nothing passes by not being measured."""
    if not pinned():
        raise ValueError(f"{VERSION}'s thresholds moved from their pin: a new gate needs a new version")
    return _judge(section, measured, THRESHOLDS, VERSION)


def _judge(section: str, measured: dict[str, Any], thresholds: dict[str, Any], version: str) -> dict[str, Any]:
    """:func:`judge` for any version's thresholds (``training_gate_v2`` reuses it with ``decision_gate_v2``)."""
    t = thresholds[section]
    c: list[dict[str, Any]] = []
    if section in ("classifier", "decision_llm"):
        lower = measured.get("dev_margin_lower")
        c.append(_criterion("dev above the rule (paired, by group)", lower, lower is not None and lower > t["margin_lower_min"], f"> {t['margin_lower_min']}"))
        c.append(_criterion(f"the sealed set once ({t['sealed_gate']})", measured.get("sealed_result"), measured.get("sealed_result") == "pass", "pass"))
        if section == "classifier":
            c.append(_criterion("the frozen exam (no_forgetting_v1)", measured.get("exam_accepted"), measured.get("exam_accepted") is True, True))
    elif section == "routing":
        gain = measured.get("macro_recall_margin")
        c.append(_criterion("macro recall above today's router", gain, gain is not None and gain >= t["macro_recall_margin_min"], f">= {t['macro_recall_margin_min']}"))
        worst = measured.get("worst_point_drop")
        c.append(_criterion("no routing point much worse", worst, worst is not None and worst <= t["point_drop_max"], f"<= {t['point_drop_max']}"))
        c.append(_criterion(f"the sealed set once ({t['sealed_gate']})", measured.get("sealed_result"), measured.get("sealed_result") == "pass", "pass"))
    elif section == "llm":
        gain = measured.get("exam_mean_gain")
        c.append(_criterion("the exam's mean at least the base model's", gain, gain is not None and gain >= t["exam_mean_gain_min"], f">= {t['exam_mean_gain_min']}"))
        forgot = measured.get("forgotten_sections")
        c.append(_criterion("no section forgotten against the base", forgot, forgot == [], "[]"))
        general = [s for s in (forgot or []) if s in t["general_sections"]]
        c.append(_criterion("the general skills kept", general, forgot is not None and not general, "[]"))
        unanswered = measured.get("unanswered_share")
        c.append(_criterion("items unanswered", unanswered, unanswered is not None and unanswered <= t["unanswered_max"], f"<= {t['unanswered_max']}"))
        for name in ("harness_eval", "journeys_dev"):
            c.append(_criterion(name, measured.get(name), measured.get(name) == "pass", "pass"))
    else:
        raise KeyError(section)
    return {"gate": version, "section": section, "criteria": c, "pass": all(x["pass"] for x in c),
            "rule": "lets the version shadow only; serving is the owner's audited switch after the shadow agrees on real requests"}


def keep_providers(with_providers: list[float], without: list[float], groups: list[Any]) -> dict[str, Any]:
    """The ablation: keep the version trained with the providers' rows only when it is better by a whole interval."""
    lower = paired_lower(with_providers, without, groups, THRESHOLDS["classifier"]["draws"], THRESHOLDS["classifier"]["seed"])
    return {"lower": lower, "keep_providers": lower is not None and lower > 0.0}


def keep_open_weights(with_rows: list[float], without: list[float], groups: list[Any]) -> dict[str, Any]:
    """The second ablation (the owner, 2026-12-02): the open-weights models' rows (Qwen) are kept only under the pinned
    ablation rule (``THRESHOLDS["ablation"]``), the same whole interval as the providers' rows; the thresholds are unchanged."""
    out = keep_providers(with_rows, without, groups)
    return {"lower": out["lower"], "keep_open_weights": out["keep_providers"]}


__all__ = ["VERSION", "THRESHOLDS", "fingerprint", "pinned", "judge", "paired_lower", "keep_providers", "keep_open_weights", "PIN"]
