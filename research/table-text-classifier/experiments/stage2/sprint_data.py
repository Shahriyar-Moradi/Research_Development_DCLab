"""Day 2's training sets (sprint plan of 2026-12-06): one superset of training rows that keeps each row's table, then
small training files cut from it, one change at a time, each with its own manifest.

Stage 2's `train.jsonl` was shuffled with a generator shared with other steps, so a row's table can't be recovered from
it (but see `cross_clean`, 2026-12-09: replaying that generator does recover it). The superset rebuilds the rows from the same 622 training tables with stage 2's own text code (`stage1.to_text`
with bands cut on the table's rows, no label read for the bands), up to 400 rows a table, seeded by the table's id.

    .venv-train/bin/python .../stage2/sprint_data.py superset [--jobs 6]
    .venv-train/bin/python .../stage2/sprint_data.py make NAME          # a spec in sprint_sets.json -> sets/NAME.jsonl
    .venv-train/bin/python .../stage2/sprint_data.py cross-clean        # D1: cross's own rows minus the non-free tables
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
    "balance": bool, "extra": "with" | "only", "seed": s}. With `tables` and `per_table`, n tables (seeded) with m rows each (their first m in the
    table's own seeded order); with neither, N rows drawn at random from every table's first 159 rows (stage 2's mix)."""
    spec = json.loads(SPECS.read_text())["sets"][name]
    if spec.get("built_by"):                                           # sets written by their own script (card_arms.py, numeracy.py), never here
        raise SystemExit(f"{name} is built by {spec['built_by']}")
    df = pd.read_parquet(OUT / f"superset_{spec['style']}.parquet" if spec.get("style") else SUPER)   # style: text_styles.py
    if spec.get("extra"):                                              # "with": stage 2's tables plus the audited extra ones; "only": the extra ones alone
        ex = pd.read_parquet(OUT / "superset_extra.parquet")
        df = ex if spec["extra"] == "only" else pd.concat([df, ex], ignore_index=True)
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
    if spec.get("shuffle"):                                            # C6: each row's "column: value" parts in a new order, some dropped
        sh = np.random.default_rng(spec["shuffle"].get("seed", 0))
        drop = spec["shuffle"].get("drop", 0.0)

        def mix(text: str) -> str:
            parts = text.split("; ")
            parts = [parts[i] for i in sh.permutation(len(parts))]
            kept = [x for x in parts if sh.random() >= drop]
            return "; ".join(kept or parts[:1])
        df = df.assign(text=[mix(x) for x in df["text"]])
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


# ------------------------------------------------------------------ more tables already on disk (the owner, 2026-12-06)
EXTRA = OUT / "superset_extra.parquet"
LABELISH = __import__("re").compile(r"(target|label|class|outcome|result|status|diagnos|churn|default|fraud|surviv|approv|"
                                    r"attrition|response|exit|purchas|convert|^y$|^is_|^has_|^will_|disease|risk|spam|success|"
                                    r"accept|cancel|loan|claim|readmit|death|stroke|diabet|heart|cancer|leav|left|quality)", __import__("re").I)


def extra_entries() -> dict[str, list[dict[str, Any]]]:
    """Tables the index marks usable that stage 2's filters left out, and never an unseen or test copy: 'wide' (a
    named target, more than 40 columns) and 'last' (the target guessed as the last column, kept only when its name
    reads like an outcome; the guess is otherwise too often a plain column)."""
    rows = json.loads(T.INDEX.read_text())["rows"]
    sp = json.loads((T.RUN / "split.json").read_text())
    known = set(sp["train"]) | set(sp["unseen"]) | set(sp.get("test_tables", []))
    out: dict[str, list[dict[str, Any]]] = {"wide": [], "last": []}
    for r in rows:
        if not r.get("usable") or r.get("test_copy") or T.table_id(r) in known:
            continue
        if r.get("target_from") in ("source", "named") and r["columns"] - 1 > T.MAX_FEATURES:
            out["wide"].append(r)
        elif r.get("target_from") == "last_column" and LABELISH.search(str(r.get("target", ""))):
            out["last"].append(r)
    return out


def _extra_one(kind: str, e: dict[str, Any], unseen_cols: dict[str, set[str]]) -> dict[str, Any]:
    """One extra table: its 40 most useful columns when it is wide (a forest's importance on its own rows, which are
    training rows), the audit's checks, and up to 400 rows of text."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    t = T.table_id(e)
    try:
        X, y = T.load_table(e)
        if X.shape[1] == 0 or len(X) < 50:
            return {"table": t, "kind": kind, "note": "no features or too few rows"}
        words = T.label_words(y)
        yw = y.map(words)
        counts = yw.value_counts()
        if len(counts) < 2 or counts.iloc[-1] < 6:
            return {"table": t, "kind": kind, "note": "one class or a class under 6 rows"}
        b = (yw == counts.index[0]).to_numpy().astype(int)
        S = np.random.default_rng(0).choice(len(X), min(3000, len(X)), replace=False)
        codes = pd.DataFrame({c: (pd.to_numeric(X[c], errors="coerce") if pd.to_numeric(X[c], errors="coerce").notna().mean() >= 0.95
                                  else pd.Series(pd.factorize(X[c].astype(str))[0], index=X.index).astype(float)) for c in X.columns})
        codes = codes.fillna(-1)
        if X.shape[1] > T.MAX_FEATURES:
            rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(codes.iloc[S], b[S])
            keep = list(pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).index[:T.MAX_FEATURES])
            X, codes = X[keep], codes[keep]
        p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=0), codes.iloc[S], b[S],
                              cv=StratifiedKFold(3, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        singles = [max(a, 1 - a) for a in (roc_auc_score(b[S], codes.iloc[S][c]) for c in codes.columns if codes.iloc[S][c].nunique() > 1)]
        cols = {T.I.norm(c) for c in X.columns}
        overlap = max((len(cols & u) / len(cols | u) for u in unseen_cols.values() if cols | u), default=0.0)
        idx = np.random.default_rng(_seed(t)).permutation(len(X))[:PER]
        bands = T.S.fit_bands(X)
        labels = sorted(set(words.values()))
        minority = str(counts.idxmin())
        rows = [{"table": t, "row": int(i), "order": n, "text": T.cap_text(text), "task": T.task_name(e), "labels": json.dumps(labels),
                 "true": str(yw.iloc[int(i)]), "minority": minority, "columns": X.shape[1]}
                for n, (i, text) in enumerate(zip(idx, T.texts_for(X, idx, bands)))]
        return {"table": t, "kind": kind, "licence": e.get("licence"), "target": e.get("target"), "classes": int(len(counts)),
                "features_kept": X.shape[1], "learnable_auc": float(roc_auc_score(b[S], p)), "best_single_auc": float(max(singles, default=0.5)),
                "max_col_overlap_unseen": float(overlap), "rows": rows, "note": ""}
    except Exception as ex:  # noqa: BLE001
        return {"table": t, "kind": kind, "note": f"failed: {type(ex).__name__}: {str(ex)[:120]}"}


def extra(jobs: int = 4) -> None:
    """Audit and text the extra tables: kept when learnable (AUC >= 0.55), no one-column shortcut (< 0.95), and column
    overlap with every unseen table under 0.5 (stricter than stage 2's group split, since these were never grouped)."""
    from joblib import Parallel, delayed
    sp = json.loads((T.RUN / "split.json").read_text())
    by_id = {T.table_id(e): e for e in T.candidates()}
    unseen_cols = {t: {T.I.norm(c) for c in T.I.read(T.folder(by_id[t]) / by_id[t]["file"], nrows=5).columns if c != by_id[t]["target"]}
                   for t in sp["unseen"] if t in by_id}
    todo = [(k, e) for k, es in extra_entries().items() for e in es]
    got = Parallel(n_jobs=jobs, verbose=5)(delayed(_extra_one)(k, e, unseen_cols) for k, e in todo)
    audit = pd.DataFrame([{k: v for k, v in g.items() if k != "rows"} for g in got])
    audit["keep"] = ((audit.get("note", "") == "") & (audit["learnable_auc"] >= 0.55) & (audit["best_single_auc"] < 0.95)
                     & (audit["max_col_overlap_unseen"] < 0.5))
    audit.to_csv(OUT / "extra_audit.csv", index=False)
    rows = [r for g in got if g.get("rows") for r in g["rows"] if g["table"] in set(audit.loc[audit["keep"], "table"])]
    pd.DataFrame(rows).to_parquet(EXTRA)
    s = {"made": T.now(), "candidates": len(todo), "by_kind": audit["kind"].value_counts().to_dict(),
         "kept": int(audit["keep"].sum()), "kept_by_kind": audit.loc[audit["keep"], "kind"].value_counts().to_dict(),
         "failed_or_skipped": int((audit["note"].astype(str) != "").sum()), "rows": len(rows),
         "sha256": hashlib.sha256(EXTRA.read_bytes()).hexdigest()}
    (OUT / "superset_extra.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


def line_tables() -> list[str]:
    """The table of every line of stage 2's train.jsonl (and train_fit.jsonl, its first lines in the same order), by
    replaying `stage2.build`'s generator: one permutation per kept table in split order, then the final shuffle. Checked:
    every table's row count is kept.json's, and each line's column names are its table's (only cells holding "; " differ)."""
    sp = json.loads((T.RUN / "split.json").read_text())
    by_id = {T.table_id(e): e for e in T.candidates()}
    kept = json.loads((T.RUN / "kept.json").read_text())
    per = int(np.clip(T.TRAIN_ROWS // max(1, len(sp["train"])), T.PER_TABLE_MIN, T.PER_TABLE_MAX))
    rng = np.random.default_rng(T.SEED)
    owner: list[str] = []
    for t in sp["train"]:
        try:
            X, y = T.load_table(by_id[t])
            if X.shape[1] == 0 or len(X) < 50:
                raise ValueError("no features or too few rows")
            T.label_words(y)
        except Exception:  # noqa: BLE001
            if t in kept:
                raise RuntimeError(f"{t} failed here but was kept by build: the replay would be wrong")
            continue
        rng.permutation(len(X))
        if t not in kept:
            raise RuntimeError(f"{t} loaded here but build skipped it: the replay would be wrong")
        owner += [t] * min(per, len(X))
    if len(owner) != sum(v["rows"] for v in kept.values()):
        raise RuntimeError("row counts differ from kept.json")
    order = rng.permutation(len(owner))
    return [owner[i] for i in order]


def cross_clean() -> Path:
    """D1 (2026-12-09): the cross model's own training rows (train_fit.jsonl, the file it read), same order, with every
    row of a table whose licence is non-commercial, GPL or share-alike removed (the owner, 2026-12-08)."""
    import episodes as EP
    by_id = {T.table_id(e): e for e in T.candidates()}
    tables = line_tables()
    lines = (T.RUN / "train_fit.jsonl").read_text().splitlines()
    if len(lines) != len(tables):
        raise RuntimeError(f"{len(lines)} lines, {len(tables)} tables")
    keep = [EP.free(by_id[t]) for t in tables]
    SETS.mkdir(parents=True, exist_ok=True)
    f = SETS / "d1_clean.jsonl"
    f.write_text("".join(l + "\n" for l, k in zip(lines, keep) if k))
    out = sorted({t for t, k in zip(tables, keep) if not k})
    man = {"name": "d1_clean", "from": "stage 2 train_fit.jsonl (the cross model's rows), order kept", "rows": sum(keep),
           "rows_removed": len(keep) - sum(keep), "tables": len({t for t, k in zip(tables, keep) if k}), "tables_removed": out,
           "rule": "episodes.free: licence not matching nc / non-commercial / gpl / sharealike / sa",
           "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "made": T.now()}
    (SETS / "d1_clean.json").write_text(json.dumps(man, indent=1))
    print({k: v for k, v in man.items() if k != "tables_removed"}, len(out), "tables removed")
    return f


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "superset":
        superset(int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6)
    elif cmd == "extra":
        extra(int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4)
    elif cmd == "make":
        make(sys.argv[2])
    elif cmd == "cross-clean":
        cross_clean()
    else:
        raise SystemExit(f"unknown command {cmd}")
