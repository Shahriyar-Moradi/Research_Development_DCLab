"""Day 2's training sets (sprint plan of 2026-12-06): one superset of training rows that keeps each row's table, then
small training files cut from it, one change at a time, each with its own manifest.

Stage 2's `train.jsonl` was shuffled with a generator shared with other steps, so a row's table can't be recovered from
it. The superset rebuilds the rows from the same 622 training tables with stage 2's own text code (`stage1.to_text`
with bands cut on the table's rows, no label read for the bands), up to 400 rows a table, seeded by the table's id.

    .venv-train/bin/python .../stage2/sprint_data.py superset [--jobs 6]
    .venv-train/bin/python .../stage2/sprint_data.py make NAME          # a spec in sprint_sets.json -> sets/NAME.jsonl
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage2 as T  # noqa: E402

OUT = T.RUN / "exp" / "sprint_data"
SUPER = OUT / "superset.parquet"
SETS = OUT / "sets"
SPECS = HERE / "sprint_sets.json"
PER = 400


def _seed(t: str) -> int:
    return int(hashlib.sha256(f"sprint:{t}".encode()).hexdigest()[:8], 16)


def _one(t: str, e: dict[str, Any]) -> list[dict[str, Any]] | str:
    try:
        X, y = T.load_table(e)
        if X.shape[1] == 0 or len(X) < 50:
            return "no features or too few rows"
        words = T.label_words(y)
        labels = sorted(set(words.values()))
        idx = np.random.default_rng(_seed(t)).permutation(len(X))[:PER]
        bands = T.S.fit_bands(X)
        yw = y.map(words)
        minority = str(yw.value_counts().idxmin())
        return [{"table": t, "row": int(i), "order": n, "text": T.cap_text(text), "task": T.task_name(e), "labels": json.dumps(labels),
                 "true": str(yw.iloc[int(i)]), "minority": minority, "columns": X.shape[1]}
                for n, (i, text) in enumerate(zip(idx, T.texts_for(X, idx, bands)))]
    except Exception as ex:  # noqa: BLE001
        return f"{type(ex).__name__}: {str(ex)[:120]}"


def superset(jobs: int = 6) -> None:
    from joblib import Parallel, delayed
    sp = json.loads((T.RUN / "split.json").read_text())
    kept = json.loads((T.RUN / "kept.json").read_text())
    by_id = {T.table_id(e): e for e in T.candidates()}
    todo = [t for t in sp["train"] if t in kept]
    got = Parallel(n_jobs=jobs, verbose=5)(delayed(_one)(t, by_id[t]) for t in todo)
    rows, skipped = [], {}
    for t, g in zip(todo, got):
        if isinstance(g, str):
            skipped[t] = g
        else:
            rows.extend(g)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(SUPER)
    doc = {"made": T.now(), "tables": int(df["table"].nunique()), "rows": len(df), "per_table_max": PER, "skipped": skipped,
           "sha256": hashlib.sha256(SUPER.read_bytes()).hexdigest()}
    (OUT / "superset.json").write_text(json.dumps(doc, indent=1))
    print({k: v for k, v in doc.items() if k != "skipped"}, f"skipped {len(skipped)}")


def make(name: str) -> Path:
    """A training file from a spec: {"rows": N, "tables": n or null, "per_table": m or null, "drop": [audit flags],
    "balance": bool, "seed": s}. With `tables` and `per_table`, n tables (seeded) with m rows each (their first m in the
    table's own seeded order); with neither, N rows drawn at random from every table's first 159 rows (stage 2's mix)."""
    spec = json.loads(SPECS.read_text())["sets"][name]
    df = pd.read_parquet(SUPER)
    if spec.get("drop"):
        audit = pd.read_csv(T.RUN / "exp" / "data_audit.csv").set_index("table")
        bad = set(audit.index[audit[spec["drop"]].fillna(False).astype(bool).any(axis=1)])
        df = df[~df["table"].isin(bad)]
    rng = np.random.default_rng(spec.get("seed", 0))
    if spec.get("tables") and spec.get("per_table"):
        deep = df.groupby("table")["order"].max() + 1 >= spec["per_table"]
        pool = sorted(deep.index[deep])
        pick = set(rng.choice(pool, size=min(spec["tables"], len(pool)), replace=False))
        df = df[df["table"].isin(pick) & (df["order"] < spec["per_table"])]
    else:
        df = df[df["order"] < spec.get("per_table_cap", 159)]
    if spec.get("balance"):                                            # as many minority as majority rows in each table
        parts = []
        for t, g in df.groupby("table"):
            pos, neg = g[g["true"] == g["minority"]], g[g["true"] != g["minority"]]
            m = min(len(pos), len(neg))
            parts.append(pd.concat([pos.head(m), neg.head(m)]) if m else g)
        df = pd.concat(parts)
    df = df.iloc[rng.permutation(len(df))].head(spec["rows"])
    SETS.mkdir(parents=True, exist_ok=True)
    f = SETS / f"{name}.jsonl"
    with f.open("w") as fh:
        for r in df.itertuples():
            fh.write(T.line(r.text, r.task, json.loads(r.labels), r.true) + "\n")
    man = {"name": name, "spec": spec, "rows": len(df), "tables": int(df["table"].nunique()),
           "rows_per_table_mean": round(len(df) / max(1, df["table"].nunique()), 1), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
           "tables_list": sorted(df["table"].unique().tolist()), "made": T.now()}
    (SETS / f"{name}.json").write_text(json.dumps(man, indent=1))
    print({k: v for k, v in man.items() if k != "tables_list"})
    return f


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "superset":
        superset(int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6)
    elif cmd == "make":
        make(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
