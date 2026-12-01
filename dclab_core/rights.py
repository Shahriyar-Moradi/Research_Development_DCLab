"""Where a training row comes from, and what it may be used for (lean D1 of the training-data factory, 2026-12-01).

Before a model trains, every row must say its **source class** (who or what made it), its **licence** (the terms it
comes under), its **allowed use** (train, evaluate only, restricted, excluded) and its **weight**. A row with an unknown
class or licence is never trained on.

* :data:`SourceClass`: ``synthetic`` (invented by code: planted tables, self-play), ``first_party`` (DCLab's own rules
  and measured outcomes), ``public`` (a public table under its own licence), ``customer`` (a company's data, under its
  consent), ``human_labelled`` (a person's choice or label), ``commercial_model`` (a hosted provider's model wrote it:
  Claude, GPT, an unknown frontier model), ``open_weights_model`` (an open-weights model wrote it, wherever it ran).
* :class:`SourceRights` (v1): one source's class, licence, use and weight, with the reason and, when a check is still
  owed, what is open. :func:`trainable` is the one test an export asks.

The host decides a row's class (it knows its stores); this module only holds the contract and its rules.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, model_validator

from dclab_core.contracts import CONTRACTS, Versioned, _version

SourceClass = Literal["synthetic", "first_party", "public", "customer", "human_labelled", "commercial_model", "open_weights_model"]
Use = Literal["train", "evaluate", "restricted", "excluded"]
SOURCE_CLASSES: tuple[str, ...] = ("synthetic", "first_party", "public", "customer", "human_labelled", "commercial_model",
                                   "open_weights_model")
UNKNOWN_LICENCE = "unknown"


class SourceRights(Versioned):
    schema_version: Literal["dclab_core.source_rights.v1"] = _version("source_rights")
    source: str = Field(min_length=1, max_length=200, description="the source's name: a writer, an origin or a set")
    source_class: SourceClass
    licence: str = Field(min_length=1, max_length=200, description="an SPDX id, a named licence or terms, or 'unknown'")
    use: Use
    weight: float = Field(default=1.0, ge=0.0, le=1.0, description="the example weight a trainer gives these rows")
    reason: str = Field(default="", max_length=600)
    open_check: Optional[str] = Field(default=None, max_length=600, description="a check still owed before a fine-tune relies on it")

    @model_validator(mode="after")
    def _unknown_never_trains(self) -> "SourceRights":
        if self.use == "train" and self.licence.strip().lower() == UNKNOWN_LICENCE:
            raise ValueError("a source with an unknown licence cannot be used to train")
        if self.use == "train" and self.weight == 0.0:
            raise ValueError("a source used to train needs a weight above 0")
        return self


def trainable(rights: SourceRights) -> bool:
    """Whether a training export may take rows of this source (an open check is reported, not refused)."""
    return rights.use == "train" and rights.licence.strip().lower() != UNKNOWN_LICENCE and rights.weight > 0.0


CONTRACTS["source_rights"] = SourceRights


__all__ = ["SourceClass", "Use", "SOURCE_CLASSES", "UNKNOWN_LICENCE", "SourceRights", "trainable"]
