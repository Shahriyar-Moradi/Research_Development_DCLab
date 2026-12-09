"""big1 (plan of 2026-12-06 evening): training rows as episodes, so GLiNER learns to use the hints of `hints.py`.

An episode is what happens on a new table at tuning time, replayed on a training table:
  1. the table's rows in a seeded order; bands fit on the whole table (training tables only, as stage 2 does);
  2. k labelled rows (k drawn from KS), their hints counted from those k rows, each leaving itself out;
  3. q query rows after them, their hints counted from all k;
  4. the training lines: every query row, and `own` of the labelled rows (both kinds of text the model meets later).
Every line's label is the row's own label; no query label is in any text.

Tasks ("kind"):
  target  the table's own yes/no target (binary tables; positive = the minority label, as stage 2)
  class   "is it <class>?" for one class of a table with 3-20 classes (one-vs-rest)
  column  "<column> is <band or value>?" about another column of the table, which is then left out of the row
          (TabDPT's way to get many tasks from real tables); never a column with fewer than 5 % or more than 95 % yes

    python episodes.py build NAME          # a set from sprint_sets.json's spec {"episodes": {...}}; writes sets/NAME.jsonl
    python episodes.py peek NAME 3         # the first lines of a built set

Only training tables (split.json "train", kept.json) and the audited extra tables are read; never a selection, dev or
test table; tables with a non-commercial or GPL licence are left out (the product is commercial).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hints as H  # noqa: E402
import sprint_data as SD  # noqa: E402
import stage2 as T  # noqa: E402

KS = (10, 20, 50, 100, 200)
NONFREE = re.compile(r"(\bnc\b|non.?commercial|gpl|sharealike|\bsa\b)", re.I)


def free(entry: dict[str, Any]) -> bool:
    return not NONFREE.search(str(entry.get("licence", "")))


def training_tables(extra: bool) -> list[tuple[str, dict[str, Any], str]]:
    """(table, entry, origin) for every table an episode may come from."""
    sp = json.loads((T.RUN / "split.json").read_text())
    kept = json.loads((T.RUN / "kept.json").read_text())
    by_id = {T.table_id(e): e for e in T.candidates()}
    out = [(t, by_id[t], "train") for t in sp["train"] if t in kept and t in by_id]
    if extra:
        ex = SD.extra_entries()
        audit = pd.read_csv(SD.OUT / "extra_audit.csv")
        ok = set(audit.loc[audit["keep"].astype(bool), "table"])
        seen = {t for t, _e, _o in out}
        for kind, entries in ex.items():
            for e in entries:
                t = T.table_id(e)
                if t in ok and t not in seen:
                    out.append((t, e, f"extra:{kind}"))
                    seen.add(t)
    unseen = set(sp.get("unseen", [])) | set(json.loads((T.RUN / "manifest.json").read_text())["test_tables"])
    out = [x for x in out if x[0] not in unseen]
    return [x for x in out if free(x[1])]


def wide_keep(X: pd.DataFrame, y: pd.Series) -> list[str]:
    from sklearn.ensemble import RandomForestClassifier
    n = min(len(X), 4000)
    import exp as E
    codes = E._codes(X.iloc[:n]).fillna(-1)
    rf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1).fit(codes, y.iloc[:n].astype(str))
    return list(pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).index[:T.MAX_FEATURES])


def _tasks(X: pd.DataFrame, y: pd.Series, kinds: list[str], bands: dict[str, Any], rng: np.random.Generator, entry: dict[str, Any]):
    """(task text, labels, yes/no array, the frame the rows show, positive, kind) for each task of a table (kind tag 2026-12-09, D3; draws unchanged)."""
    words = T.label_words(y)
    yw = y.map(words)
    vals = yw.value_counts()
    if "target" in kinds and len(vals) == 2:
        pos = str(vals.idxmin())
        yield T.task_name(entry), sorted(set(words.values())), (yw == pos).to_numpy().astype(int), X, pos, "target"
    if "class" in kinds and 3 <= len(vals) <= 20:
        for c in rng.permutation(vals.index.to_numpy())[:2]:
            share = float((yw == c).mean())
            if 0.05 <= share <= 0.95:
                yield f"{T.task_name(entry)} is {c}", ["yes", "no"], (yw == c).to_numpy().astype(int), X, "yes", "class"
    if "column" in kinds and X.shape[1] >= 3:
        for c in rng.permutation(np.array(X.columns, dtype=object))[:2]:
            keys = pd.Series([H.key(c, v, bands) for v in X[c]])
            top = keys[keys != "unknown"].value_counts()
            if top.empty:
                continue
            v = str(top.index[0]) if c not in bands else str(rng.choice(top.index.to_numpy()))
            yes = (keys == v).to_numpy().astype(int)
            if 0.05 <= yes.mean() <= 0.95:
                name = str(c).replace("_", " ").replace("-", " ")
                yield f"{name} is {v}", ["yes", "no"], yes, X.drop(columns=[c]), "yes", "column"


def _episodes(t: str, entry: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, Any]] | str:
    try:
        X, y = T.load_table(entry)
        if X.shape[1] == 0 or len(X) < 60:
            return "no features or too few rows"
        if X.shape[1] > T.MAX_FEATURES:                                    # a wide extra table: its 40 most useful columns,
            X = X[wide_keep(X, y)]                                         # as sprint_data.extra chose them (a forest, own rows)
        rng = np.random.default_rng(int(hashlib.sha256(f"episodes:{spec.get('seed', 0)}:{t}".encode()).hexdigest()[:8], 16))
        bands = T.S.fit_bands(X)
        q, own, per = spec.get("query", 16), spec.get("own", 4), spec.get("per_task", 2)
        out = []
        for task, labels, yes, Xt, pos, kind in _tasks(X, y, spec["kinds"], bands, rng, entry):
            neg = next((w for w in labels if w != pos), "no")
            bt = {c: b for c, b in bands.items() if c in Xt.columns}
            for e in range(min(per, max(1, len(Xt) // 10))):           # a small table gives fewer episodes
                k = int(rng.choice([k for k in spec.get("ks", KS) if k + q <= len(Xt)] or [10]))
                idx = rng.permutation(len(Xt))[:k + q]
                Xe, ye = Xt.iloc[idx], yes[idx]
                if not 1 <= ye[:k].sum() <= k - 1:
                    continue
                if spec.get("shuffle"):                                    # C6: a new column order each episode, some dropped
                    cols = [c for c in rng.permutation(np.array(Xe.columns, dtype=object)) if rng.random() >= spec["shuffle"]]
                    Xe = Xe[cols or list(Xe.columns[:1])]
                if spec.get("format", "hint") == "hint":
                    lab = np.zeros(len(Xe), dtype=int)
                    lab[:k] = ye[:k]
                    texts = H.render(Xe, bt, lab, k)
                else:
                    texts = [T.S.to_text(Xe.iloc[i], bt) for i in range(len(Xe))]
                rows = list(range(k, k + q)) + list(rng.permutation(k)[:own])
                for i in rows:
                    out.append({"table": t, "kind": kind, "task": task, "labels": json.dumps(labels), "k": k, "query": bool(i >= k),
                                "text": T.cap_text(texts[i]), "true": pos if ye[i] else neg})
        return out or "no task"
    except Exception as ex:  # noqa: BLE001
        return f"{type(ex).__name__}: {str(ex)[:120]}"


def build(name: str, jobs: int = 6) -> Path:
    from joblib import Parallel, delayed
    spec = json.loads(SD.SPECS.read_text())["sets"][name]["episodes"]
    todo = training_tables(spec.get("extra", False))
    got = Parallel(n_jobs=jobs, verbose=5)(delayed(_episodes)(t, e, spec) for t, e, _o in todo)
    rows, skipped = [], {}
    for (t, _e, _o), g in zip(todo, got):
        if isinstance(g, str):
            skipped[t] = g
        else:
            rows.extend(g)
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(spec.get("seed", 0))
    df = df.iloc[rng.permutation(len(df))].head(spec["rows"])
    SD.SETS.mkdir(parents=True, exist_ok=True)
    f = SD.SETS / f"{name}.jsonl"
    with f.open("w") as fh:
        for r in df.itertuples():
            fh.write(T.line(r.text, r.task, json.loads(r.labels), r.true) + "\n")
    man = {"name": name, "spec": spec, "rows": len(df), "tables": int(df["table"].nunique()), "tasks": int(df[["table", "task"]].drop_duplicates().shape[0]),
           "query_share": round(float(df["query"].mean()), 3), "k_counts": {int(k): int(n) for k, n in df["k"].value_counts().sort_index().items()},
           "tables_offered": len(todo), "skipped": skipped, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
           "tables_list": sorted(df["table"].unique().tolist()), "made": T.now()}
    (SD.SETS / f"{name}.json").write_text(json.dumps(man, indent=1))
    print({k: v for k, v in man.items() if k not in ("tables_list", "skipped")}, f"skipped {len(skipped)}")
    return f


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "peek":
        for line in (SD.SETS / f"{sys.argv[2]}.jsonl").read_text().splitlines()[:int(sys.argv[3]) if len(sys.argv) > 3 else 3]:
            print(line[:400])
    else:
        raise SystemExit(f"unknown command {sys.argv[1]}")
