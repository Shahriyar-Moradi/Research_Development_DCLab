"""Every training row's source and rights (lean D1 of the training-data factory; Training Round 1, 2026-12-01).

``rights_of(row)`` names a stored row's source and returns its :class:`dclab_core.rights.SourceRights`:

- a provider's model wrote part of it (``store.writers.writer_of``: Claude, GPT, an unknown frontier model, a Claude Code
  session's written people) → ``commercial_model``; used to train only while ``provider_outputs.may_train()`` (the owner's
  rights review of 2026-11-30), at the owner's silver weight;
- an OpenRouter Qwen model answered (``openrouter:`` answerer) → ``open_weights_model`` under the owner's yes of
  2026-11-11, with its licence check still open (``owner_decisions.json`` ``openrouter_qwen.licence_check``);
- a person's label (``person``, ``blind``, a routing ``real`` label) → ``human_labelled``;
- a tester's workspace → ``customer`` (its own consent);
- a planted truth or a code run (``benchmark``, the code check) → ``synthetic``;
- anything else running code made (rules, measured outcomes, bands) → ``first_party``.

A row whose own consent is not ``train`` is ``excluded``. The lake's gold rows are classed by their origin
(``dclab_core.lake``): its ``EVAL_ONLY`` origins stay ``evaluate`` there by the lake's own contract.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Mapping, Optional

from dclab_core.rights import SourceRights

from ..store import provider_outputs as P
from ..store import writers

TESTER_PREFIXES = ("tester__", "testers__", "tester-")
LICENCE = {
    "first_party": "DCLab proprietary (made by DCLab's own code)",
    "synthetic": "DCLab proprietary (invented by DCLab's code; no real row)",
    "human_labelled": "DCLab workspace consent (consent.json: train)",
    "customer": "the workspace owner's consent to train (consent.json and the project's settings.consent)",
    "public": "per dataset (the licence in the lake's OpenML manifest)",
}
LAKE_ORIGIN = {  # dclab_core.lake origins -> source class
    "construction": "synthetic", "replica": "synthetic", "verified_synthetic": "synthetic", "factory_rule": "first_party",
    "rule_prod": "first_party", "measured_outcome": "first_party", "research_record": "first_party", "human_exposed": "human_labelled",
    "human_blind": "human_labelled", "public_catalog": "public", "teacher_claude": "commercial_model", "dev_record": "commercial_model",
}


def _qwen_answerer(row: Mapping[str, Any]) -> Optional[str]:
    """The OpenRouter Qwen answerer named on a row (a chat example's check, a trajectory's problem, a routing label), if any."""
    check = row.get("check") if isinstance(row.get("check"), dict) else {}
    problem = row.get("problem") if isinstance(row.get("problem"), dict) else {}
    for value in (check.get("answerer"), problem.get("answerer"), row.get("answerer"), row.get("label_by")):
        text = str(value or "")
        if "openrouter:" in text:
            return text[text.index("openrouter:"):]
    if check.get("model") and P.openrouter_qwen(check.get("model"), check.get("provider"), check.get("source_class")):
        return f"openrouter:{check['model']}"
    return None


@lru_cache(maxsize=None)
def _commercial(writer: str, reviewed: bool, weight: float) -> SourceRights:
    kind = writer.split(":", 1)[0]
    return SourceRights(
        source=f"provider:{kind}" if writer != writers.CLAUDE_CODE else "provider:claude_code",
        source_class="commercial_model",
        licence="the provider's commercial terms (Anthropic for Claude); the owner's rights review of 2026-11-30" if reviewed
        else "the provider's commercial terms; held until the owner's rights review",
        use="train" if reviewed else "restricted",
        weight=weight,
        reason="a provider's model wrote part of the row (store.writers.writer_of)",
        open_check=("Anthropic's terms restrict training models that compete with its services; the owner recorded the review, "
                    "round 1 reports every model with and without these rows") if reviewed else None,
    )


@lru_cache(maxsize=None)
def _qwen(weight: float, status: str) -> SourceRights:
    """The owner's yes of 2026-11-11 holds once its own licence check is closed; while ``licence_check.status`` starts
    with "open" (or nothing is recorded) the rows are kept and prepared but restricted, as that decision itself says."""
    still_open = not status or status.strip().lower().startswith("open")
    return SourceRights(source="openrouter_qwen", source_class="open_weights_model",
                        licence="Qwen Community License 1.0 (weights) / Alibaba Cloud and OpenRouter terms (hosted)",
                        use="restricted" if still_open else "train", weight=weight,
                        reason="the owner's yes of 2026-11-11 (owner_decisions.json openrouter_qwen), after its licence check",
                        open_check=status or "the licence check is not recorded")


@lru_cache(maxsize=None)
def _plain(source_class: str, source: str, use: str = "train") -> SourceRights:
    return SourceRights(source=source, source_class=source_class, licence=LICENCE.get(source_class, "unknown"),
                        use=use, weight=1.0, reason=f"{source} (classed by inventory.rights_of)")


def _qwen_status() -> str:
    try:
        doc = json.loads(P.DECISIONS.read_text(encoding="utf-8"))[P.OPENROUTER_QWEN]
        return str((doc.get("licence_check") or {}).get("status") or doc.get("check_before_use") or "")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "the licence check is not recorded"


def rights_of(row: Mapping[str, Any]) -> SourceRights:
    """The row's source and rights (see the module's docstring). Reads only the row and the owner's decisions."""
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    if prov.get("consent") not in (None, "train"):
        return _plain("first_party", f"consent:{prov.get('consent')}", use="excluded")
    writer = writers.writer_of(dict(row))
    if writer:
        return _commercial(writer, P.may_train(), P.weight())  # cached by (writer, the flag, the weight): a flipped flag is a new key
    if _qwen_answerer(row):
        return _qwen(P.weight(decision=P.OPENROUTER_QWEN, default=1.0), _qwen_status())
    workspace = str(prov.get("workspace") or "")
    if workspace.startswith(TESTER_PREFIXES):
        return _plain("customer", "tester_workspace")
    source = str(row.get("label_source") or "")
    if source in ("person", "blind", "real"):
        return _plain("human_labelled", f"label:{source}")
    if source == "benchmark" or workspace == "code_check" or str(prov.get("source") or "").startswith(("decisions/generated", "benchgen")):
        return _plain("synthetic", "planted_or_code_run")
    return _plain("first_party", "dclab_code_and_rules")


def rights_of_origin(origin: str) -> SourceRights:
    """A lake gold row's rights by its origin (its EVAL_ONLY origins are evaluation only by the lake's own contract)."""
    from dclab_core import lake as L

    klass = LAKE_ORIGIN.get(origin)
    if klass is None:
        return SourceRights(source=f"lake:{origin}", source_class="first_party", licence="unknown", use="excluded",
                            reason="an origin the inventory does not know")
    if origin in L.EVAL_ONLY:
        return SourceRights(source=f"lake:{origin}", source_class=klass, licence="the provider's commercial terms",
                            use="evaluate", weight=P.weight(), reason="the lake keeps Claude's answers and the build history for evaluation")
    use = "train" if origin in L.TRAINABLE else "excluded"
    return SourceRights(source=f"lake:{origin}", source_class=klass, licence=LICENCE.get(klass, "unknown"),
                        use=use, reason=f"the lake's origin {origin}")


__all__ = ["rights_of", "rights_of_origin", "LICENCE", "LAKE_ORIGIN"]
