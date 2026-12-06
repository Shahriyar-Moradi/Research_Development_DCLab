"""C5 of the sprint (EXPERIMENTS.md): another way to write a row's numbers, on exactly the same rows.

Stage 2 writes a numeric column with more than 5 values as its value and a quintile word, "Area: 73018 (low)". Day 1
found GLiNER loses to trees mostly on easy, mostly numeric tables, where a sharp cut on one number decides the label.
Style "d10" writes the decile instead, "Area: 73018 (3 of 10)": twice as fine, and in small numbers the encoder can
order. Everything else (columns, order, unknowns, caps) stays as stage 2 writes it.

    python text_styles.py check            # replays the row draws and proves they give today's texts, byte for byte
    python text_styles.py selection d10    # texts_d10.parquet beside texts.parquet in each of the 55 selection tables
    python text_styles.py superset d10     # exp/sprint_data/superset_d10.parquet: the superset's rows in style d10

The selection texts are rebuilt by replaying the original draws (stage2.py's test pools, exp.build_extra's tables)
and every rebuilt row is first written in stage 2's own style and compared with the stored text; a single difference
stops the run. No label is read to write a text; band edges are fit on the same rows as stage 2's.
"""

from __future__ import annotations

import hashlib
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
import sprint_data as SD  # noqa: E402
import stage2 as T  # noqa: E402

S = T.S


def fit_bands(train: pd.DataFrame, style: str) -> dict[str, Any]:
    """Band edges per numeric column with more than 5 values, from the given rows only: quintiles (q5, stage 2's) or
    deciles (d10)."""
    if style == "q5":
        return S.fit_bands(train)
    if style != "d10":
        raise ValueError(style)
    bands: dict[str, Any] = {}
    for c in train.columns:
        s = train[c]
        if S.numeric(s) and s.nunique(dropna=True) > 5:
            bands[c] = [float(e) for e in np.unique(np.nanquantile(s.astype(float), np.arange(1, 10) / 10))]
    return bands


def to_text(row: pd.Series, bands: dict[str, Any], style: str) -> str:
    if style == "q5":
        return S.to_text(row, bands)
    parts = []
    for c, v in row.items():
        name = str(c).replace("_", " ").replace("-", " ")
        if v is None or (isinstance(v, float) and math.isnan(v)) or (not isinstance(v, str) and pd.isna(v)):
            parts.append(f"{name}: unknown")
        elif c in bands:
            edges = bands[c]
            i = int(np.searchsorted(edges, float(v), side="right"))     # 0 .. len(edges); fewer edges when values repeat
            parts.append(f"{name}: {S.short(float(v))} ({i + 1} of {len(edges) + 1})")
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            parts.append(f"{name}: {S.short(float(v))}")
        else:
            parts.append(f"{name}: {v}")
    return "; ".join(parts)


def texts(X: pd.DataFrame, rows: np.ndarray, bands: dict[str, Any], style: str) -> list[str]:
    return [to_text(X.iloc[int(i)], bands, style) for i in rows]


def _replay(t: str, e: dict[str, Any], test_pool: bool) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """(table, the stored rows in order, the rows the bands were fit on), by the original code's own draws."""
    X, y = T.load_table(e)
    words = T.label_words(y)
    counts = y.map(words).value_counts()
    pos = str(counts.idxmin())
    yb = (y.map(words) == pos).astype(int).to_numpy()
    r = np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
    if test_pool:                                                    # stage2.py, the test tables' pools
        for _ in range(100):
            idx = r.permutation(len(X))
            test, pool = idx[:T.TEST_ROWS], idx[T.TEST_ROWS:T.TEST_ROWS + max(T.KS)]
            if 2 <= yb[pool[:50]].sum() <= 48 and 0 < yb[test].sum() < len(test):
                break
        return X, np.concatenate([pool, test]), X.drop(index=test)
    for _ in range(100):                                             # exp.build_extra, the other selection tables
        idx = r.permutation(len(X))[:E.POOL]
        if 2 <= yb[idx[:E.FIT]].sum() <= E.FIT - 2 and 0 < yb[idx[E.FIT:]].sum() < E.POOL - E.FIT:
            break
    return X, idx, X.drop(index=idx[E.FIT:])


def selection(style: str, write: bool = True) -> None:
    by_id = {T.table_id(e): e for e in T.candidates()}
    tests = set(json.loads((T.RUN / "manifest.json").read_text())["test_tables"])
    for n, (t, d, _info) in enumerate(E.tables("selection")):
        X, rows, fit_on = _replay(t, by_id[t], t in tests)
        stored = pd.read_parquet(d / "texts.parquet")["text"].tolist()
        again = texts(X, rows, S.fit_bands(fit_on), "q5")
        if again != stored:
            bad = next(i for i, (a, b) in enumerate(zip(again, stored)) if a != b) if len(again) == len(stored) else -1
            raise SystemExit(f"replay differs on {t} (row {bad}, {len(again)} vs {len(stored)} rows): stop")
        if write and style != "q5":
            pd.DataFrame({"text": texts(X, rows, fit_bands(fit_on, style), style)}).to_parquet(d / f"texts_{style}.parquet")
        print(f"{n + 1}/55 {t}: {len(rows)} rows replayed exactly" + (f", {style} written" if write and style != "q5" else ""), flush=True)


def _super_one(t: str, e: dict[str, Any], style: str) -> list[dict[str, Any]] | str:
    """sprint_data._one with another style: the same rows, in the same order, the bands fit on the same rows."""
    try:
        X, y = T.load_table(e)
        if X.shape[1] == 0 or len(X) < 50:
            return "no features or too few rows"
        words = T.label_words(y)
        labels = sorted(set(words.values()))
        idx = np.random.default_rng(SD._seed(t)).permutation(len(X))[:SD.PER]
        yw = y.map(words)
        minority = str(yw.value_counts().idxmin())
        return [{"table": t, "row": int(i), "order": n, "text": T.cap_text(text), "task": T.task_name(e), "labels": json.dumps(labels),
                 "true": str(yw.iloc[int(i)]), "minority": minority, "columns": X.shape[1]}
                for n, (i, text) in enumerate(zip(idx, texts(X, idx, fit_bands(X, style), style)))]
    except Exception as ex:  # noqa: BLE001
        return f"{type(ex).__name__}: {str(ex)[:120]}"


def superset(style: str, jobs: int = 6) -> None:
    from joblib import Parallel, delayed
    base = pd.read_parquet(SD.SUPER)
    by_id = {T.table_id(e): e for e in T.candidates()}
    order = list(dict.fromkeys(base["table"]))                      # the superset's own table order
    got = Parallel(n_jobs=jobs, verbose=5)(delayed(_super_one)(t, by_id[t], style) for t in order)
    df = pd.DataFrame([r for g in got if isinstance(g, list) for r in g])
    same = ["table", "row", "order", "true"]
    if len(df) != len(base) or not (df[same].reset_index(drop=True) == base[same].reset_index(drop=True)).all().all():
        raise SystemExit(f"rows differ from the superset ({len(df)} vs {len(base)}): stop")
    out = SD.OUT / f"superset_{style}.parquet"
    df.to_parquet(out)
    print(json.dumps({"style": style, "rows": len(df), "tables": int(df["table"].nunique()),
                      "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "first": df["text"].iloc[0][:160]}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        selection("q5", write=False)
    elif cmd == "selection":
        selection(sys.argv[2])
    elif cmd == "superset":
        superset(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
