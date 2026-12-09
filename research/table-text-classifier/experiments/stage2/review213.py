"""Track L1 (owner 2026-12-09: "start the review of the 213 tables"): the usable tables stage 2 left out because their
target was guessed as the last column and its name did not read like an outcome (sprint_data.LABELISH). Builds a review
list without any model: the guessed target, its values and counts, the other columns' names, licence and size. Free
licences only (episodes.free); never a test copy, unseen or known table (sprint_data.extra_entries' own filters).

    review213.py list      # writes ../collect/review213/candidates.csv and .md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import episodes as EP  # noqa: E402
import sprint_data as SD  # noqa: E402
import stage2 as T  # noqa: E402

OUT = HERE.parent / "collect" / "review213"


def candidates() -> list[dict]:
    rows = json.loads(T.INDEX.read_text())["rows"]
    sp = json.loads((T.RUN / "split.json").read_text())
    known = set(sp["train"]) | set(sp["unseen"]) | set(sp.get("test_tables", []))
    return [r for r in rows if r.get("usable") and not r.get("test_copy") and T.table_id(r) not in known
            and r.get("target_from") == "last_column" and not SD.LABELISH.search(str(r.get("target", "")))]


def describe(e: dict) -> dict:
    t = T.table_id(e)
    d = {"table": t, "licence": e.get("licence"), "free": EP.free(e), "title": str(e.get("title") or e.get("name") or "")[:80],
         "target": e.get("target"), "rows": e.get("rows"), "columns": e.get("columns")}
    try:
        X, y = T.load_table(e)
        vc = y.astype(str).value_counts()
        d.update({"n_values": int(len(vc)), "values": "; ".join(f"{k} ({v})" for k, v in vc.head(6).items()),
                  "minority_share": round(float(vc.iloc[-1] / vc.sum()), 3) if len(vc) > 1 else 0.0,
                  "numeric_target": bool(pd.to_numeric(y, errors="coerce").notna().mean() > 0.95),
                  "other_columns": ", ".join(map(str, list(X.columns)[:14])) + (" …" if X.shape[1] > 14 else "")})
    except Exception as ex:  # noqa: BLE001
        d["error"] = f"{type(ex).__name__}: {str(ex)[:100]}"
    return d




def audit(jobs: int = 4) -> None:
    """The accepted tables (decisions.csv: accept, or accept_retarget with its corrected target) through sprint_data's
    own audit (learnable >= 0.55, no single column >= 0.95, column overlap with every one of the 111 unseen tables < 0.5),
    then their text rows to ../collect/review213/extra_l1.parquet. Training rows only."""
    import hashlib
    from joblib import Parallel, delayed
    dec = pd.read_csv(OUT / "decisions.csv").fillna("")
    keep = dec[dec["decision"].isin(["accept", "accept_retarget"])].set_index("table")
    by = {T.table_id(e): e for e in candidates()}
    todo = []
    for t, r in keep.iterrows():
        e = dict(by[t])
        if r["new_target"]:
            cols = T.I.read(T.folder(e) / e["file"], nrows=5).columns
            if r["new_target"] not in cols:
                print(t, "has no column", r["new_target"]); continue
            e["target"] = r["new_target"]
        todo.append(("l1", e))
    sp = json.loads((T.RUN / "split.json").read_text())
    allc = {T.table_id(e): e for e in T.candidates()}
    unseen_cols = {t: {T.I.norm(c) for c in T.I.read(T.folder(allc[t]) / allc[t]["file"], nrows=5).columns if c != allc[t]["target"]}
                   for t in sp["unseen"] if t in allc}
    got = Parallel(n_jobs=jobs, verbose=2)(delayed(SD._extra_one)(k, e, unseen_cols) for k, e in todo)
    a = pd.DataFrame([{k: v for k, v in g.items() if k != "rows"} for g in got])
    a["keep"] = ((a["note"].astype(str) == "") & (a["learnable_auc"] >= 0.55) & (a["best_single_auc"] < 0.95)
                 & (a["max_col_overlap_unseen"] < 0.5))
    a.to_csv(OUT / "audit.csv", index=False)
    rows = [r for g in got if g.get("rows") for r in g["rows"] if g["table"] in set(a.loc[a["keep"], "table"])]
    f = OUT / "extra_l1.parquet"
    pd.DataFrame(rows).to_parquet(f)
    s = {"made": T.now(), "audited": len(todo), "kept": int(a["keep"].sum()), "rows": len(rows),
         "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    (OUT / "extra_l1.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["list"]:
        OUT.mkdir(parents=True, exist_ok=True)
        c = candidates()
        df = pd.DataFrame([describe(e) for e in c])
        df.to_csv(OUT / "candidates.csv", index=False)
        print(len(c), "candidates;", int(df["free"].sum()), "free;", int(df.get("error", pd.Series(dtype=str)).notna().sum()), "unreadable")
    elif sys.argv[1:2] == ["audit"]:
        audit()
    else:
        print(__doc__)
