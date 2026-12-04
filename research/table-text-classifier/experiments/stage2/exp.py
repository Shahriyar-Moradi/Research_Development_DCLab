"""Stage 2b: experiments to improve the tuned cross GLiNER (plan of 2026-12-04, `EXPERIMENTS.md`).

    .venv/bin/python .../stage2/exp.py audit [--jobs N] [--limit N]   # phase 0: one card per training table (CPU, no model)

Every experiment changes one thing against stage 2's recipe and is judged on pool rows of unseen tables, never a test
row. This file grows one command per phase; the audit comes first because the data limits everything after it.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage2 as T  # noqa: E402

EXP = T.RUN / "exp"
SAMPLE = 3000          # rows a table at most for the audit's checks (seeded)


def frame(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Numbers as numbers (95 % parse, as the tree baselines read them), the rest as ordinal codes."""
    X = X.copy()
    num = [c for c in X.columns if pd.to_numeric(X[c], errors="coerce").notna().mean() >= 0.95 and X[c].notna().any()]
    cat = [c for c in X.columns if c not in num]
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing").map(str).astype("category").cat.codes
    return X, num, cat


def single_auc(x: pd.Series, b: np.ndarray, is_cat: bool, folds: np.ndarray) -> float:
    """How well one column alone separates b: a number by its rank; a category by its out-of-fold positive rate."""
    from sklearn.metrics import roc_auc_score
    if not is_cat:
        v = x.fillna(x.median()).to_numpy()
        a = roc_auc_score(b, v)
        return float(max(a, 1 - a))
    p = np.zeros(len(b))
    for f in np.unique(folds):
        tr = folds != f
        rate = pd.Series(b[tr]).groupby(x.to_numpy()[tr]).mean()
        p[~tr] = x[~tr].map(rate).fillna(b[tr].mean()).to_numpy()
    return float(roc_auc_score(b, p))


def card(t: str, entry: dict[str, Any], unseen_cols: dict[str, set[str]]) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    X, y = T.load_table(entry)
    rows_read = len(X)
    if len(X) > SAMPLE:
        keep = np.random.default_rng(0).choice(len(X), SAMPLE, replace=False)
        X, y = X.iloc[keep].reset_index(drop=True), y.iloc[keep].reset_index(drop=True)
    words = T.label_words(y)
    yw = y.map(words)
    counts = yw.value_counts()
    out: dict[str, Any] = {"table": t, "source": entry["source"], "name": entry.get("name"), "licence": entry.get("licence"),
                           "rows_read": rows_read, "features": X.shape[1], "classes": int(len(counts)),
                           "majority_share": float(counts.iloc[0] / len(yw)), "task": T.task_name(entry)}
    F, num, cat = frame(X)
    out["numeric_share"] = len(num) / max(1, X.shape[1])
    bands = T.S.fit_bands(X)
    out["row_words"] = float(np.mean([len(T.S.to_text(X.iloc[i], bands).split()) for i in range(min(50, len(X)))]))
    cols = {T.I.norm(c) for c in X.columns}
    out["max_col_overlap_unseen"] = max((len(cols & u) / len(cols | u) for u in unseen_cols.values() if cols | u), default=0.0)
    if len(counts) < 2 or counts.iloc[-1] < 6:
        out["learnable_auc"] = out["best_single_auc"] = np.nan
        out["note"] = "one class" if len(counts) < 2 else "a class with under 6 rows"
        return out
    # the majority word against the rest: exact for yes/no tables, a screen for the others
    b = (yw == counts.index[0]).to_numpy().astype(int)
    folds = np.zeros(len(b), int)
    for k, (_, te) in enumerate(StratifiedKFold(3, shuffle=True, random_state=0).split(F, b)):
        folds[te] = k
    small = [F.columns.get_loc(c) for c in cat if F[c].nunique() <= 254]     # boosting's limit; wider ones stay codes
    m = HistGradientBoostingClassifier(max_iter=200, random_state=0, categorical_features=small or None)
    p = cross_val_predict(m, F, b, cv=StratifiedKFold(3, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    out["learnable_auc"] = float(roc_auc_score(b, p))
    singles = {c: single_auc(F[c] if c in num else X[c].astype(str), b, c in cat, folds) for c in X.columns}
    best = max(singles, key=singles.get)
    out["best_single_auc"], out["best_single_column"] = singles[best], str(best)
    out["note"] = ""
    return out


def audit(jobs: int, limit: int = 0) -> None:
    from joblib import Parallel, delayed
    sp = json.loads((T.RUN / "split.json").read_text())
    kept = json.loads((T.RUN / "kept.json").read_text())
    by_id = {T.table_id(e): e for e in T.candidates()}
    unseen_cols = {}
    for t in sp["unseen"]:
        e = by_id[t]
        unseen_cols[t] = {T.I.norm(c) for c in T.I.read(T.folder(e) / e["file"], nrows=5).columns if c != e["target"]}

    def one(t: str) -> dict[str, Any]:
        try:
            return card(t, by_id[t], unseen_cols)
        except Exception as ex:  # noqa: BLE001
            return {"table": t, "note": f"failed: {type(ex).__name__}: {str(ex)[:100]}"}
    todo = sorted(kept)[:limit] if limit else sorted(kept)
    cards = Parallel(n_jobs=jobs, verbose=5)(delayed(one)(t) for t in todo)
    df = pd.DataFrame(cards)
    df["train_rows"] = df["table"].map(lambda t: kept[t]["rows"])
    if limit:
        print(df.T.to_string())
        return
    df["shortcut"] = df["best_single_auc"] >= 0.95
    df["unlearnable"] = df["learnable_auc"] < 0.55
    EXP.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXP / "data_audit.csv", index=False)
    s = {"tables": len(df), "rows": int(df["train_rows"].sum()),
         "one_class": int((df["classes"] == 1).sum()), "binary": int((df["classes"] == 2).sum()),
         "three_or_more_classes": int((df["classes"] >= 3).sum()),
         "rows_in_3plus_class_tables": int(df.loc[df["classes"] >= 3, "train_rows"].sum()),
         "failed": int(df["note"].astype(str).str.startswith("failed").sum()),
         "unlearnable_auc_under_0.55": int(df["unlearnable"].sum()), "shortcut_single_auc_0.95": int(df["shortcut"].sum()),
         "learnable_auc_median": float(df["learnable_auc"].median()), "best_single_auc_median": float(df["best_single_auc"].median()),
         "max_col_overlap_unseen_max": float(df["max_col_overlap_unseen"].max()),
         "by_source": df["source"].value_counts().to_dict()}
    (EXP / "data_audit_summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps(s, indent=1, default=str))


def decisions(y: np.ndarray, d: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, precision_score,
                                 recall_score)
    return {"accuracy": accuracy_score(y, d), "balanced_accuracy": balanced_accuracy_score(y, d),
            "precision": precision_score(y, d, zero_division=0), "recall": recall_score(y, d, zero_division=0),
            "f1": f1_score(y, d, zero_division=0), "mcc": matthews_corrcoef(y, d)}


def rules() -> None:
    """Phase A on pool rows: A0 'yes' at P >= 0.5; A1 'yes' for the top share of check rows equal to the yes share of
    the 50 learning rows (their labels only; the check rows' scores, never their labels, set the cut)."""
    import benchmark as B
    out = []
    for t in json.loads((T.RUN / "manifest.json").read_text())["test_tables"]:
        d = T.RUN / "tests" / t.replace("/", "__")
        info = json.loads((d / "info.json").read_text())
        yall = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()
        y, q = yall[B.FIT:min(B.CHECK, info["pool"])], float(yall[:B.FIT].mean())
        src = T.RUN / "pool_check" / t.replace("/", "__")
        files = {f.stem.replace("_50", ""): f for f in src.glob("*.json")
                 if not f.stem.startswith(("cross_task", "cross_meaning", "base_task", "base_meaning"))}
        if not {"cross_tuned", "base_tuned"} <= set(files):
            continue
        for arm, f in files.items():
            p = np.array(json.loads(f.read_text()))
            cut = np.quantile(p, 1 - q)
            for rule, dd in (("A0", (p >= 0.5).astype(int)), ("A1", (p >= cut).astype(int))):
                out.append({"table": t, "model": arm, "rule": rule, **decisions(y, dd)})
    df = pd.DataFrame(out)
    EXP.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXP / "phaseA_pool_per_table.csv", index=False)
    n = df["table"].nunique()
    wide = df.groupby(["model", "rule"])[["accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc"]].mean()
    print(f"phase A on pool rows, {n} tables (mean over tables)\n")
    print(wide.unstack("rule").swaplevel(axis=1).sort_index(axis=1).round(3).rename(index=B.NAMES).to_string())
    a0 = df[df.rule == "A0"].pivot(index="table", columns="model", values="f1")
    a1 = df[df.rule == "A1"].pivot(index="table", columns="model", values="f1")
    r = np.random.default_rng(0)
    print("\nF1 gain A1 - A0 per model (95 % by resampling tables), tables better:")
    for m in a0.columns:
        g = (a1[m] - a0[m]).to_numpy()
        bs = [g[r.integers(0, len(g), len(g))].mean() for _ in range(2000)]
        print(f"  {B.NAMES.get(m, m):28s} {g.mean():+.3f} ({np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f})"
              f"  better on {(g > 0).sum()}/{len(g)}")


# ------------------------------------------------------------------ selection and dev tables (never a test row)
POOL, FIT, CHECK = 250, 50, 250
EXTRA = EXP / "tables"
RECIPES = HERE / "recipes"


def build_extra() -> None:
    """The unseen yes/no tables outside the test set (rows >= 300, minority >= 5 %): 250 rows each, written like a test
    table's pool; the first 24 by SHA-256 of the id go to selection, the rest to dev."""
    import hashlib
    sp = json.loads((T.RUN / "split.json").read_text())
    by_id = {T.table_id(e): e for e in T.candidates()}
    tests = set(sp["test_tables"])
    cands = [t for t in sp["unseen"] if t not in tests and by_id[t]["task"] == "binary" and by_id[t]["rows"] >= 300
             and (by_id[t].get("minority_share") or 0) >= 0.05]
    cands.sort(key=lambda t: hashlib.sha256(f"stage2b:{t}".encode()).hexdigest())
    made = {"selection": [], "dev": [], "skipped": {}}
    for i, t in enumerate(cands):
        e = by_id[t]
        try:
            X, y = T.load_table(e)
            words = T.label_words(y)
            counts = y.map(words).value_counts()
            if len(counts) != 2:
                raise ValueError(f"{len(counts)} classes after reading")
            pos = str(counts.idxmin())
            labels = sorted(set(words.values()))
            yb = (y.map(words) == pos).astype(int).to_numpy()
            r = np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
            for _ in range(100):                                    # both classes in rows 1-50 (2 each) and in the check rows
                idx = r.permutation(len(X))[:POOL]
                if 2 <= yb[idx[:FIT]].sum() <= FIT - 2 and 0 < yb[idx[FIT:]].sum() < POOL - FIT:
                    break
            bands = T.S.fit_bands(X.drop(index=idx[FIT:]))         # cut without the check rows and without labels
            d = EXTRA / t.replace("/", "__")
            d.mkdir(parents=True, exist_ok=True)
            X.iloc[idx].reset_index(drop=True).astype(object).where(lambda f: f.notna(), None).to_parquet(d / "features.parquet")
            pd.DataFrame({"text": T.texts_for(X, idx, bands)}).to_parquet(d / "texts.parquet")
            pd.DataFrame({"y": yb[idx]}).to_parquet(d / "pool_y.parquet")
            role = "selection" if len(made["selection"]) < 24 else "dev"
            info = {"table": t, "name": e.get("name"), "licence": e.get("licence"), "task": T.task_name(e), "labels": labels,
                    "positive": pos, "pool": POOL, "features": X.shape[1], "rows_read": len(X), "role": role,
                    "pool_positive_share_50": float(yb[idx[:FIT]].mean())}
            (d / "info.json").write_text(json.dumps(info, indent=1, default=str))
            made[role].append(t)
        except Exception as ex:  # noqa: BLE001
            made["skipped"][t] = f"{type(ex).__name__}: {str(ex)[:100]}"
        print(f"extra {i + 1}/{len(cands)} {t}", flush=True)
    (EXP / "tables.json").write_text(json.dumps({"made": T.now(), **made}, indent=1))
    print({k: len(v) for k, v in made.items()})


def tables(role: str = "selection") -> list[tuple[str, Path, dict[str, Any]]]:
    """(table, folder, info) in a fixed order: the 31 test tables' pools first, then the extra tables of `role`."""
    out = []
    if role == "selection":
        for t in json.loads((T.RUN / "manifest.json").read_text())["test_tables"]:
            d = T.RUN / "tests" / t.replace("/", "__")
            out.append((t, d, json.loads((d / "info.json").read_text())))
    for t in json.loads((EXP / "tables.json").read_text())[role]:
        d = EXTRA / t.replace("/", "__")
        out.append((t, d, json.loads((d / "info.json").read_text())))
    return out


def check_rows(d: Path, info: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Labels and capped texts of rows 1..end of the pool, end = min(250, pool): never a test row."""
    end = min(CHECK, info["pool"])
    y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[:end]
    texts = [T.cap_text(x) for x in pd.read_parquet(d / "texts.parquet")["text"].tolist()[:end]]
    return y, texts


# ------------------------------------------------------------------ phase B: tuning recipes, one table a process (L19)
def recipe(rid: str) -> dict[str, Any]:
    return json.loads((RECIPES / f"{rid}.json").read_text())


def tune_one(rid: str, n: int, role: str = "selection") -> None:
    """Tune the start model on rows 1-50 of table n with the recipe's settings; save P(yes) for rows 51..end."""
    import shutil
    import time
    rc = recipe(rid)
    t, d, info = tables(role)[n]
    out = EXP / "runs" / rid / role / f"{t.replace('/', '__')}.json"
    if out.exists():
        return
    y, texts = check_rows(d, info)
    task = info["task"]
    if rc.get("task") == "meaning":
        mean = T_MEANINGS().get(t)
        task = mean["task"] if mean else task
    named = {**info, "task": task}
    words = {1: info["positive"], 0: next(w for w in info["labels"] if w != info["positive"])}
    start = T.merged() if rc.get("start", "cross") == "cross" else T.S.gliner_base()
    settings = {**T.TUNE, **rc.get("tune", {})}
    dev = T.device() if os.environ.get("TTC_DEVICE") != "cpu" else "cpu"
    preds = []
    for seed in rc.get("seeds", [settings.get("seed", 42)]):
        work = EXP / "_work" / rid / t.replace("/", "__") / str(seed)
        work.mkdir(parents=True, exist_ok=True)
        tune = work / "tune.jsonl"
        tune.write_text("".join(T.line(texts[i], task, info["labels"], words[int(y[i])]) + "\n" for i in range(FIT)))
        t0 = time.monotonic()
        T.fit(start, tune, work / "lora", {**settings, "seed": seed})
        m = T.load(start, T.adapter_of(work / "lora"), dev)
        preds.append(T.gliner_p(m, named, texts[FIT:]))
        del m
        shutil.rmtree(work, ignore_errors=True)
        print(f"{rid} {role} {n} {t} seed {seed}: {time.monotonic() - t0:.0f} s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"p": [float(x) for x in np.mean(preds, axis=0)], "recipe": rc, "settings": settings,
                               "device": dev, "made": T.now()}))


def T_MEANINGS() -> dict[str, Any]:
    return json.loads((HERE / "label_meanings.json").read_text())["tables"]


def scores(rid: str, role: str = "selection") -> pd.DataFrame:
    """Every metric per table for a recipe's saved predictions (benchmark.metrics), plus A1's decisions."""
    import benchmark as B
    rows = []
    for t, d, info in tables(role):
        f = EXP / "runs" / rid / role / f"{t.replace('/', '__')}.json"
        if not f.exists():
            continue
        y, _ = check_rows(d, info)
        p = np.array(json.loads(f.read_text())["p"])
        yc = y[FIT:]
        cut = np.quantile(p, 1 - y[:FIT].mean())
        rows.append({"table": t, **B.metrics(yc, p), **{f"a1_{k}": v for k, v in decisions(yc, (p >= cut).astype(int)).items()}})
    return pd.DataFrame(rows).set_index("table")


def compare(a: str, b: str, metric: str = "roc_auc", floor: float = 0.0) -> None:
    """The keep rule for recipe b against recipe a on the tables both have: gain >= max(0.01, 2 x floor), better on
    more than half, the 2.5th percentile of the gain above 0."""
    A, Bs = scores(a), scores(b)
    common = A.index.intersection(Bs.index)
    g = (Bs.loc[common, metric] - A.loc[common, metric]).to_numpy()
    r = np.random.default_rng(0)
    bs = [g[r.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    need = max(0.01, 2 * floor)
    keep = g.mean() >= need and (g > 0).sum() > len(g) / 2 and lo > 0
    print(f"{b} vs {a} on {len(g)} tables, {metric}: {A.loc[common, metric].mean():.3f} -> {Bs.loc[common, metric].mean():.3f}"
          f"  gain {g.mean():+.4f} (95 % {lo:+.4f} to {hi:+.4f}), better on {(g > 0).sum()}/{len(g)}; need >= {need:.4f}"
          f"  -> {'KEEP' if keep else 'drop'}")
    cols = ["roc_auc", "pr_auc", "log_loss", "ece", "a1_f1", "a1_recall", "a1_precision", "a1_accuracy"]
    print(pd.DataFrame({a: A.loc[common, cols].mean(), b: Bs.loc[common, cols].mean()}).round(3).T.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "audit":
        arg = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d  # noqa: E731
        audit(arg("--jobs", 6), arg("--limit", 0))
    elif cmd == "rules":
        rules()
    elif cmd == "build-extra":
        build_extra()
    elif cmd == "tune":                                             # exp.py tune RECIPE N [role]: one table, one process
        tune_one(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "selection")
    elif cmd == "count":
        print(len(tables(sys.argv[2] if len(sys.argv) > 2 else "selection")))
    elif cmd == "compare":                                          # exp.py compare A B [metric] [noise floor]
        compare(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "roc_auc",
                float(sys.argv[5]) if len(sys.argv) > 5 else 0.0)
    else:
        raise SystemExit(f"unknown command {cmd}")
