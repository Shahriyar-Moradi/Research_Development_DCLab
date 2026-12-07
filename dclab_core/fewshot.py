"""Few-shot prediction on a table (the few-shot section, 2026-12-07): the rules around the model, never the model.

A person uploads a table, names the column to predict and how many labelled rows the model may learn from (k). The
host tunes the DCLab GLiNER table model on those k rows and asks it about the others. This module holds what must not
depend on a model:

* :func:`frame_question`: the column becomes a yes/no question. Two values are used as they are (1/0, true/false and
  yes/no become "yes"/"no", in any case and mixed); with more values the person names one (``yes_value``) and the question is "is it X?"; a
  number column with more values becomes "above the middle value?" (its median). Refused, with the reason: a column
  with one value, a column whose every value is different (an identifier: text, or whole numbers that run or are named
  like one), too few rows of either answer, or a text
  column with more than two values and no ``yes_value`` (the reason lists its most common values to choose from).
* :func:`choose_rows`: the k rows the model learns from, drawn only among rows with an answer, with both answers among
  them; the other answered rows are the check rows (up to ``CHECK_ROWS``) a score is computed on; rows without an
  answer are the ones to predict.
* :class:`FewshotRun` (v1): the record of one run: counts, settings, the model, the scores and the seconds. Names and
  numbers only: never a cell value, so it can travel with the run's events.

Pure: pandas and numpy in, plain values and a contract out.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from dclab_core.contracts import CONTRACTS, Versioned, _version

YES = frozenset({"1", "1.0", "true", "yes", "y", "t"})
NO = frozenset({"0", "0.0", "false", "no", "n", "f"})
K_CHOICES: tuple[int, ...] = (10, 20, 50, 100, 200)
CHECK_ROWS = 500          # answered rows kept aside to score on, at most
MAX_ROWS = 20_000         # rows read from an upload, at most (a random sample above it)
MAX_COLUMNS = 40          # the model reads about 512 tokens: about 40 columns of a row
MIN_EACH = 2              # rows of each answer a table needs at least

Kind = Literal["two_values", "one_value", "above_middle"]


class FramingError(ValueError):
    """The column cannot be a yes/no question; ``options`` are values a person may pick as ``yes_value``."""

    def __init__(self, message: str, options: Optional[list[str]] = None):
        super().__init__(message)
        self.options = options or []


class Framing(BaseModel):
    """How a column became a yes/no question. ``positive`` is the answer the model's probability is about."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Kind
    column: str
    task: str                      # the question as the model reads it: the column's name in words, "is X", "above N"
    positive: str
    negative: str
    yes_value: Optional[str] = None
    threshold: Optional[float] = None
    why: str

    @property
    def labels(self) -> list[str]:
        return [self.positive, self.negative]


def _words(name: object) -> str:
    return str(name).replace("_", " ").replace("-", " ").strip()


def _short(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.3g}"


def frame_question(column: pd.Series, yes_value: Optional[str] = None) -> Framing:
    """The column as a yes/no question; :class:`FramingError` with the reason (and values to pick) when it cannot be one."""
    name = str(column.name)
    known = column[column.notna()]
    text = known.astype(str).str.strip()
    text = text[text != ""]
    if text.empty:
        raise FramingError(f"'{name}' has no values.")
    distinct = text.unique()
    low = {v.lower() for v in distinct}
    yes_no = low <= (YES | NO)                                        # yes/Yes/1/true ... are one answer, however they are written
    if len(distinct) == 1 or (yes_no and not (low & YES and low & NO)):
        raise FramingError(f"'{name}' has only one value ({distinct[0]!r}); there is nothing to predict.")
    if yes_no:
        framing = Framing(kind="two_values", column=name, task=_words(name), positive="yes", negative="no",
                          why=f"{name} has two values, read as yes and no.")
    elif yes_value not in (None, ""):
        want = str(yes_value).strip()
        if not (text == want).any():
            raise FramingError(f"No row has {name} = {want!r}.", options=_common(text))
        framing = Framing(kind="one_value", column=name, task=f"{_words(name)} is {want}", positive="yes", negative="no",
                          yes_value=want, why=f"{name} has {len(distinct)} values; the question is whether it is {want!r}.")
    elif len(distinct) == 2:
        counts = text.value_counts()
        framing = Framing(kind="two_values", column=name, task=_words(name), positive=str(counts.idxmin()),
                          negative=str(counts.idxmax()), why=f"{name} has two values; the rarer one is the answer scored.")
    elif pd.api.types.is_numeric_dtype(known) and not pd.api.types.is_bool_dtype(known):
        if _identifier(name, known):
            raise FramingError(f"Every row has its own whole number in '{name}'; it looks like an identifier, not something to predict.")
        middle = float(np.median(known.astype(float)))
        framing = Framing(kind="above_middle", column=name, task=f"{_words(name)} above {_short(middle)}", positive="yes",
                          negative="no", threshold=middle,
                          why=f"{name} is a number with {len(distinct)} values; the question is whether it is above its middle value, {_short(middle)}.")
    else:
        if len(distinct) == len(text) and len(text) > 20:
            raise FramingError(f"Every row has its own value of '{name}'; it looks like an identifier, not something to predict.")
        raise FramingError(f"'{name}' has {len(distinct)} values. Pick the one to find (the question becomes \"is it ...?\").",
                           options=_common(text))
    counts = answers(column, framing).value_counts()
    for label in framing.labels:
        if int(counts.get(label, 0)) < MIN_EACH:
            raise FramingError(f"Only {int(counts.get(label, 0))} row(s) answer {label!r} to \"{framing.task}?\"; "
                               f"at least {MIN_EACH} of each answer are needed.", options=_common(text))
    return framing


ID_WORDS = frozenset({"id", "ids", "uuid", "guid", "key", "index", "idx", "no", "number", "num", "code"})


def _identifier(name: str, known: pd.Series) -> bool:
    """A number column that names rows: whole numbers, every one different, and either a run of them (1001, 1002, ...)
    or a name that says so (customer_id, order no). A measured amount whose values all differ is not one."""
    values = pd.to_numeric(known, errors="coerce").dropna().astype(float)
    if len(values) <= 20 or values.nunique() != len(values) or not (values == values.round()).all():
        return False
    dense = (values.max() - values.min() + 1) <= 2 * len(values)
    words = set(_words(name).lower().split())
    return bool(dense or words & ID_WORDS or name.lower().endswith("id"))


def _common(text: pd.Series, n: int = 12) -> list[str]:
    return [str(v) for v in text.value_counts().index[:n]]


def answers(column: pd.Series, framing: Framing) -> pd.Series:
    """Each row's answer as one of ``framing.labels``, or missing where the row has no value (a row to predict)."""
    out = pd.Series([None] * len(column), index=column.index, dtype="object")
    known = column.notna() & (column.astype(str).str.strip() != "")
    if framing.kind == "above_middle":
        values = pd.to_numeric(column[known], errors="coerce")
        ok = values.notna()
        out.loc[values[ok].index] = np.where(values[ok] > framing.threshold, "yes", "no")
        return out
    text = column[known].astype(str).str.strip()
    if framing.kind == "one_value":
        out.loc[text.index] = np.where(text == framing.yes_value, "yes", "no")
    elif framing.positive == "yes" and framing.negative == "no":   # yes/no words in any case; another word has no answer
        low = text.str.lower()
        out.loc[low[low.isin(YES)].index] = "yes"
        out.loc[low[low.isin(NO)].index] = "no"
    else:
        out.loc[text.index] = text.to_numpy()
    return out


class Rows(BaseModel):
    """Row positions (0-based, in the table as read): learn from ``fit``, score on ``check``, predict ``unknown``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fit: list[int]
    check: list[int]
    unknown: list[int]


def choose_rows(answer: pd.Series, k: int, seed: int = 0, check_rows: int = CHECK_ROWS) -> Rows:
    """k labelled rows with both answers among them (only rows with an answer); then the check rows and the rows to predict."""
    if k not in K_CHOICES:
        raise ValueError(f"k is one of {K_CHOICES}")
    values = answer.reset_index(drop=True)
    has = values.notna().to_numpy()
    labelled = np.flatnonzero(has)
    unknown = np.flatnonzero(~has)
    if len(labelled) < k + 1:
        raise FramingError(f"The table has {len(labelled)} rows with an answer; learning from {k} needs at least {k + 1}. Pick a smaller number.")
    order = labelled[np.random.default_rng(seed).permutation(len(labelled))]
    fit, rest = list(order[:k]), list(order[k:])
    for want in values.dropna().unique():
        if not (values.iloc[fit] == want).any():
            j = next((i for i in rest if values.iloc[i] == want), None)
            if j is None:
                continue
            rest.remove(j)
            others = [n for n, i in enumerate(fit) if (values.iloc[fit] == values.iloc[i]).sum() > 1]
            at = others[0] if others else 0
            rest.insert(0, fit[at])                                   # the row it replaces is a check row again, not lost
            fit[at] = j
    return Rows(fit=sorted(int(i) for i in fit), check=sorted(int(i) for i in rest[:check_rows]), unknown=[int(i) for i in unknown])


class FewshotRun(Versioned):
    """One few-shot run: what was asked, of which model, and how it did. Counts and names only, never a cell value."""

    schema_version: Literal["dclab_core.fewshot_run.v1"] = _version("fewshot_run")
    run_id: str = Field(min_length=1, max_length=80)
    status: Literal["ready", "running", "done", "failed", "stopped"]
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)
    columns_read: int = Field(ge=0, description="columns given to the model (at most MAX_COLUMNS)")
    kind: Optional[Kind] = None
    k: Optional[int] = None
    seed: int = 0
    labelled_rows: int = Field(default=0, ge=0, description="rows with an answer")
    check_rows: int = Field(default=0, ge=0)
    unknown_rows: int = Field(default=0, ge=0)
    model: str = Field(default="", max_length=300)
    device: str = Field(default="", max_length=40)
    settings: dict[str, float] = Field(default_factory=dict)
    scores: dict[str, float] = Field(default_factory=dict, description="roc_auc and pr_auc of the model and of the random forest on the check rows")
    seconds: dict[str, float] = Field(default_factory=dict)
    error: Optional[str] = Field(default=None, max_length=600)


CONTRACTS["fewshot_run"] = FewshotRun


__all__ = ["YES", "NO", "K_CHOICES", "CHECK_ROWS", "MAX_ROWS", "MAX_COLUMNS", "FramingError", "Framing", "frame_question",
           "answers", "Rows", "choose_rows", "FewshotRun"]
