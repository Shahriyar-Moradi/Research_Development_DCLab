"""big1 (plan of 2026-12-06): hints counted from the k labelled rows, written into each row's text.

Stage 2 writes "Age: 34 (very high)". The models that beat us see the labelled rows while they predict; GLiNER sees one
row. A hint puts what the k labelled rows say about a value beside it: "Age: 34 (very high, yes 7 of 9)" = of the 9
labelled rows whose Age is very high, 7 were yes. A header gives the base rate: "labelled rows: yes 14 of 50".

Rules (each has a check in `check`):
  * bands for numbers come from the same unlabelled rows as stage 2's (no label read);
  * counts come only from rows 1..k and their labels; a labelled row's own answer is left out of its own hints;
  * columns are written strongest hint first, so the 512-token cap drops the weakest (stage 2 drops the last ones);
  * with hints off the text is stage 2's, byte for byte.

    python hints.py check [k]            # the rules on the 55 selection tables (CPU, writes nothing)
    python hints.py selection k          # texts_hk<k>.parquet beside texts.parquet (rows 1..k leave-one-out)
    python hints.py rule k               # the counting rule alone (the hints added up): mean ROC-AUC on the check rows
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp as E  # noqa: E402
import stage2 as T  # noqa: E402
import text_styles as TS  # noqa: E402

S = T.S
PRIOR = 1.0             # pseudo-rows at the base rate: a value seen once does not look certain


def missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (not isinstance(v, str) and bool(pd.isna(v)))


def key(c: str, v: Any, bands: dict[str, Any]) -> str:
    """What two rows must share in column c to count as "the same value": the band word for a banded number, else the
    value as it is written."""
    if missing(v):
        return "unknown"
    if c in bands:
        return S.band_word(float(v), bands[c])
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return S.short(float(v))
    return str(v)


def keys(X: pd.DataFrame, bands: dict[str, Any]) -> list[dict[str, str]]:
    cols = list(X.columns)
    return [{c: key(c, v, bands) for c, v in zip(cols, row)} for row in X.itertuples(index=False, name=None)]


class Counts:
    """For every column and value: how many of the k labelled rows have it, and how many of those are yes."""

    def __init__(self, K: list[dict[str, str]], y: np.ndarray):
        self.n, self.yes = len(K), int(np.sum(y))
        self.by: dict[str, dict[str, list[int]]] = {}
        for row, label in zip(K, y):
            for c, v in row.items():
                cell = self.by.setdefault(c, {}).setdefault(v, [0, 0])
                cell[0] += int(label)
                cell[1] += 1

    def of(self, c: str, v: str, own: tuple[str, int] | None = None) -> tuple[int, int]:
        """(yes, rows) among the labelled rows with value v in column c; `own` = (the row's own value, its label)
        takes a labelled row out of its own count."""
        a, b = self.by.get(c, {}).get(v, (0, 0))
        if own is not None and own[0] == v:
            a, b = a - own[1], b - 1
        return a, b

    def base(self, own_label: int | None = None) -> tuple[int, int]:
        return (self.yes, self.n) if own_label is None else (self.yes - own_label, self.n - 1)


def strength(a: int, b: int, base: tuple[int, int]) -> float:
    """How far a value's yes share (shrunk to the base rate) is from the base rate, in log-odds."""
    p0 = (base[0] + 0.5) / (base[1] + 1.0)
    p = (a + PRIOR * p0) / (b + PRIOR)
    return math.log(p / (1 - p)) - math.log(p0 / (1 - p0))


def to_text(row: pd.Series, bands: dict[str, Any], row_keys: dict[str, str], counts: Counts, own_label: int | None = None) -> str:
    """Stage 2's row with a hint in each part, strongest hint first, after a header with the base rate."""
    base = counts.base(own_label)
    parts = []
    for n, (c, v) in enumerate(row.items()):
        name = str(c).replace("_", " ").replace("-", " ")
        k = row_keys[c]
        a, b = counts.of(c, k, None if own_label is None else (k, own_label))
        hint = f"yes {a} of {b}" if b > 0 else ""
        if missing(v):
            text = "unknown" + (f" ({hint})" if hint else "")
        elif c in bands:
            text = f"{S.short(float(v))} ({k}{', ' + hint if hint else ''})"
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            text = S.short(float(v)) + (f" ({hint})" if hint else "")
        else:
            text = f"{v}" + (f" ({hint})" if hint else "")
        parts.append((-abs(strength(a, b, base)) if b > 0 else 0.0, n, f"{name}: {text}"))
    parts.sort()
    return f"labelled rows: yes {base[0]} of {base[1]}; " + "; ".join(p for _s, _n, p in parts)


def render(X: pd.DataFrame, bands: dict[str, Any], y: np.ndarray, k: int) -> list[str]:
    """Texts of X's rows in order: rows 1..k are the labelled rows (y their labels; each leaves itself out), every
    later row reads the counts of all k. Labels after row k are never looked at."""
    K = keys(X, bands)
    counts = Counts(K[:k], np.asarray(y[:k], dtype=int))
    return [to_text(X.iloc[i], bands, K[i], counts, int(y[i]) if i < k else None) for i in range(len(X))]


def rule_scores(X: pd.DataFrame, bands: dict[str, Any], y: np.ndarray, k: int) -> np.ndarray:
    """The counting rule alone: the hints of a row added up (naive Bayes). For the plan's check (0.734 at k = 50)."""
    K = keys(X, bands)
    counts = Counts(K[:k], np.asarray(y[:k], dtype=int))
    base = counts.base()
    return np.array([sum(strength(*counts.of(c, v), base) for c, v in row.items() if counts.of(c, v)[1] > 0) for row in K])


# ------------------------------------------------------------------ the 55 selection tables
def _table(t: str, d: Path, by_id: dict[str, Any], tests: set[str]) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray, list[str]]:
    """(the stored rows as a frame in stored order, stage 2's bands, pool labels, stored texts), by replaying the draws."""
    X, rows, fit_on = TS._replay(t, by_id[t], t in tests)
    bands = S.fit_bands(fit_on)
    stored = pd.read_parquet(d / "texts.parquet")["text"].tolist()
    if TS.texts(X, rows, bands, "q5") != stored:
        raise SystemExit(f"replay differs on {t}: stop")
    y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()
    return X.iloc[[int(i) for i in rows]], bands, y, stored


def selection(k: int, write: bool = True) -> None:
    by_id = {T.table_id(e): e for e in T.candidates()}
    tests = set(json.loads((T.RUN / "manifest.json").read_text())["test_tables"])
    capped = 0
    for n, (t, d, info) in enumerate(E.tables("selection")):
        if E.window(k, info) is None:
            continue
        Xs, bands, y, stored = _table(t, d, by_id, tests)
        ylab = np.zeros(len(Xs), dtype=int)
        ylab[:k] = y[:k]                                             # only rows 1..k carry a label into the texts
        texts = render(Xs, bands, ylab, k)
        capped += sum(T.cap_text(x) != x for x in texts[:info["pool"]])
        if write:
            pd.DataFrame({"text": texts}).to_parquet(d / f"texts_hk{k}.parquet")
        print(f"{n + 1}/55 {t}: {len(texts)} rows{', written' if write else ''} | {texts[k][:150]}", flush=True)
    print(f"k={k}: {capped} pool rows are cut by the 512-token cap")


def check(k: int = 50) -> None:
    """The rules, on every selection table; stops at the first failure."""
    by_id = {T.table_id(e): e for e in T.candidates()}
    tests = set(json.loads((T.RUN / "manifest.json").read_text())["test_tables"])
    for n, (t, d, info) in enumerate(E.tables("selection")):
        if E.window(k, info) is None:
            continue
        Xs, bands, y, stored = _table(t, d, by_id, tests)            # rule 4 (hints off = stage 2's text) is in _table
        ylab = np.zeros(len(Xs), dtype=int)
        ylab[:k] = y[:k]
        a = render(Xs, bands, ylab, k)
        flip = ylab.copy()
        flip[0] = 1 - flip[0]                                        # rule 2: a labelled row's own label is not in its text
        b = render(Xs, bands, flip, k)
        assert a[0] == b[0], f"{t}: row 1's text changes with its own label"
        assert any(x != z for x, z in zip(a[1:], b[1:])), f"{t}: flipping a labelled row changes no other text"
        late = ylab.copy()
        late[k:] = 1                                                 # rule 3: labels after row k change nothing
        assert render(Xs, bands, late, k) == a, f"{t}: a label after row {k} changes a text"
        for i in (0, k):                                             # the parts are stage 2's parts, each with a hint or none
            plain = {p.split(": ", 1)[0] for p in stored[i].split("; ")}
            got = {p.split(": ", 1)[0] for p in a[i].split("; ")[1:]}
            assert plain == got, f"{t}: row {i + 1} lost or gained a column"
        print(f"{n + 1}/55 {t}: ok", flush=True)
    print("hints: all rules hold")


def rule(k: int = 50) -> None:
    from sklearn.metrics import roc_auc_score
    by_id = {T.table_id(e): e for e in T.candidates()}
    tests = set(json.loads((T.RUN / "manifest.json").read_text())["test_tables"])
    out = []
    for t, d, info in E.tables("selection"):
        w = E.window(k, info)
        if w is None:
            continue
        Xs, bands, y, _stored = _table(t, d, by_id, tests)
        s, e = w
        if len(set(y[s:e])) < 2:
            continue
        p = rule_scores(Xs.iloc[:e], bands, y, k)[s:e]
        out.append(roc_auc_score(y[s:e], p) if p.std() > 0 else 0.5)
    print(f"counting rule, k={k}: mean ROC-AUC {np.mean(out):.4f} on {len(out)} tables")


if __name__ == "__main__":
    cmd = sys.argv[1]
    kk = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    if cmd == "check":
        check(kk)
    elif cmd == "selection":
        selection(kk)
    elif cmd == "rule":
        rule(kk)
    else:
        raise SystemExit(f"unknown command {cmd}")
