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


def check_rows(d: Path, info: dict[str, Any], end: int | None = None, style: str | None = None) -> tuple[np.ndarray, list[str]]:
    """Labels and capped texts of rows 1..end of the pool, end = min(250, pool) unless asked: never a test row. `style`
    reads texts_<style>.parquet (text_styles.py: the same rows, numbers written another way)."""
    end = min(CHECK if end is None else end, info["pool"])
    y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[:end]
    texts = [T.cap_text(x) for x in pd.read_parquet(d / (f"texts_{style}.parquet" if style else "texts.parquet"))["text"].tolist()[:end]]
    return y, texts


# ------------------------------------------------------------------ sizes (the sprint of 2026-12-06): k labelled rows
KS = (10, 50, 100, 200)
BIG = 200           # k = 100 and 200 learn from rows 1..k and are checked on rows 201..450, so both share check rows


def k_of(rid: str) -> int:
    """A run's k: 'B1e6@k10' learned from 10 rows; a name without '@k' is a k = 50 run (Phase B's)."""
    return int(rid.rsplit("@k", 1)[1]) if "@k" in rid else FIT


def base_of(rid: str) -> str:
    return rid.rsplit("@k", 1)[0]


def window(k: int, info: dict[str, Any]) -> tuple[int, int] | None:
    """(first check row, end) for k labelled rows, or None when the pool is too small. Rows 1..k are learned from;
    the check rows start after them, so a check row is never a fit row, and every row is a pool row (never a test row)."""
    if k <= FIT:
        start, end = FIT, min(CHECK, info["pool"])
    else:
        start, end = BIG, BIG + CHECK
        if info["pool"] < end:
            return None
    assert k <= start < end <= info["pool"], (k, start, end, info["pool"])
    return start, end


# ------------------------------------------------------------------ phase B: tuning recipes, one table a process (L19)
def recipe(rid: str) -> dict[str, Any]:
    return json.loads((RECIPES / f"{rid}.json").read_text())


def tune_one(rid: str, n: int, role: str = "selection") -> None:
    """Tune the start model on rows 1..k of table n with the recipe's settings; save P(yes) for its check rows.
    `rid` is a recipe id, with '@k10' (or 100, 200) for another size; without it k = 50 and rows 51..250 (Phase B)."""
    import shutil
    import time
    k = k_of(rid)
    rc = recipe(base_of(rid))
    t, d, info = tables(role)[n]
    out = EXP / "runs" / rid / role / f"{t.replace('/', '__')}.json"
    w = window(k, info)
    if out.exists() or w is None:
        return
    start_row, end = w
    y, texts = check_rows(d, info, end, rc.get("text"))
    task = info["task"]
    if rc.get("task") == "meaning":
        mean = T_MEANINGS().get(t)
        task = mean["task"] if mean else task
    labels, positive = list(info["labels"]), info["positive"]
    if rc.get("arm"):                                               # Experiment X (card_arms.py): the arm's task and label texts
        arm = json.loads((d / f"arm_{rc['arm']}.json").read_text())
        task, labels, positive = arm["task"], [arm["labels"][w] for w in labels], arm["labels"][positive]
    named = {**info, "task": task, "labels": labels, "positive": positive}
    words = {1: positive, 0: next(w for w in labels if w != positive)}
    start = start_model(rc)
    settings = {**T.TUNE, **rc.get("tune", {})}
    dev = T.device() if os.environ.get("TTC_DEVICE") != "cpu" else "cpu"
    preds = []
    for seed in rc.get("seeds", [settings.get("seed", 42)]):
        work = EXP / "_work" / rid / t.replace("/", "__") / str(seed)
        work.mkdir(parents=True, exist_ok=True)
        tune = work / "tune.jsonl"
        tune.write_text("".join(T.line(texts[i], task, labels, words[int(y[i])]) + "\n" for i in range(k)))
        t0 = time.monotonic()
        T.fit(start, tune, work / "lora", {**settings, "seed": seed})
        m = T.load(start, T.adapter_of(work / "lora"), dev)
        preds.append(T.gliner_p(m, named, texts[start_row:end]))
        del m
        shutil.rmtree(work, ignore_errors=True)
        print(f"{rid} {role} {n} {t} seed {seed}: {time.monotonic() - t0:.0f} s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"p": [float(x) for x in np.mean(preds, axis=0)], "recipe": rc, "settings": settings,
                               "k": k, "rows": [start_row, end], "device": dev, "made": T.now()}))


# ------------------------------------------------------------------ small retrains (Day 2): a pre-trained model from a sprint set
SMALL = EXP / "small"


def start_model(rc: dict[str, Any]) -> str:
    """The model a recipe tunes from: 'cross' (stage 2's), 'base' (GLiNER2.5-Decide), or 'small:NAME' (a small retrain
    described by recipes/NAME.json's "pretrain", trained here the first time it is asked for)."""
    st = rc.get("start", "cross")
    if st == "cross":
        return T.merged()
    if st == "base":
        return T.S.gliner_base()
    if st.startswith("small:"):
        return small_retrain(st.split(":", 1)[1])
    if st.startswith("colab:"):
        return colab_model(st.split(":", 1)[1])
    raise ValueError(f"unknown start {st}")


def colab_model(name: str) -> str:
    """A whole model trained on Colab and brought home: 'BUNDLE/COPY' -> exp/colab/BUNDLE/out_full/COPY (e.g.
    big0/whole_best). Refused unless its weights match the SHA-256 written on Colab (SHA256SUMS) and the trainer's
    skipped-batch search there found nothing (ledger L35). The hash is checked once; a marker keeps size and time."""
    import hashlib
    bundle, copy = name.split("/", 1)
    root = EXP / "colab" / bundle / "out_full"
    path = root / copy
    weights = path / "model.safetensors"
    if not weights.exists():
        raise FileNotFoundError(f"{weights}: not brought home yet")
    if (root / "failed_batches_found.txt").read_text().strip():
        raise RuntimeError(f"{name}: the trainer skipped batches on Colab; refused")
    want = {ln.split()[1].lstrip("./"): ln.split()[0] for ln in (root / "SHA256SUMS").read_text().splitlines() if ln.strip()}
    mark = path / ".verified.json"
    st = weights.stat()
    seen = json.loads(mark.read_text()) if mark.exists() else {}
    if seen.get("size") != st.st_size or seen.get("mtime") != st.st_mtime:
        h = hashlib.sha256()
        with weights.open("rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != want.get(f"{copy}/model.safetensors"):
            raise RuntimeError(f"{weights}: SHA-256 differs from Colab's SHA256SUMS; refused")
        mark.write_text(json.dumps({"size": st.st_size, "mtime": st.st_mtime, "sha256": h.hexdigest(), "checked": T.now()}))
    return str(path)


def small_retrain(name: str) -> str:
    """Pre-train GLiNER2.5-Decide on a sprint set (sprint_sets.json) with stage 2's settings changed only as the recipe
    says; return a whole model to tune from (LoRA merged in; a fully fine-tuned model as it is). Kept with its settings,
    data manifest and time in small/NAME/run.json."""
    import time
    import sprint_data as SD
    spec = recipe(name)["pretrain"]
    out = SMALL / name
    model = out / "cross_merged"
    if (model / "config.json").exists():
        return str(model)
    if (out / "FAILED").exists():                                   # one failure is enough: the other tables don't retry it
        raise RuntimeError(f"small retrain {name} failed before: {(out / 'FAILED').read_text()[:300]}")
    data = SD.SETS / f"{spec['set']}.jsonl"
    if not data.exists():
        SD.make(spec["set"])
    settings = {**T.PRE, **spec.get("settings", {}), "seed": spec.get("seed", 42)}
    t0 = time.monotonic()
    try:
        result = T.fit(T.S.gliner_base(), data, out / "cross", settings)
    except Exception as ex:
        out.mkdir(parents=True, exist_ok=True)
        (out / "FAILED").write_text(f"{type(ex).__name__}: {ex}")
        raise
    seconds = round(time.monotonic() - t0, 1)
    if settings.get("use_lora", True):
        m = T.load(T.S.gliner_base(), T.adapter_of(out / "cross"), "cpu")
        m.save_pretrained(str(model))
    else:
        import shutil
        shutil.copytree(next(out / "cross" / n for n in ("final", "best") if (out / "cross" / n).exists()), model)
    base = Path(T.S.gliner_base())
    for f in base.iterdir():                                        # the processor's files, as stage2.merged does
        if f.is_file() and not (model / f.name).exists():
            (model / f.name).write_bytes(f.read_bytes())
    (out / "run.json").write_text(json.dumps({"name": name, "settings": settings, "set": spec["set"],
                                              "set_manifest": json.loads((SD.SETS / f"{spec['set']}.json").read_text()) | {"tables_list": "..."},
                                              "seconds": seconds, "result": json.loads(json.dumps(result, default=str)), "made": T.now()}, indent=1))
    return str(model)



def pick_tune(candidates: tuple[str, ...] = ("B1e6", "BC1", "BC2", "B1e10", "B1e15", "BC3"), floor: float = 0.0011) -> str:
    """The tuning every small retrain uses, by a rule fixed before Day 1's scores (2026-12-06): among the candidates
    that pass the keep rule against B1e6 on k = 50, the one with the highest mean ROC-AUC; else B1e6. Written into
    every recipes/S_*.json that has not run yet. B1e15 added 2026-12-06 03:55, before its run; BC3 10:35, before its run."""
    best, best_auc = "B1e6", float(scores("B1e6")["roc_auc"].mean())
    ref = scores("B1e6")
    for c in candidates[1:]:
        if not (EXP / "runs" / c / "selection").exists():
            continue
        S = scores(c)
        common = S.index.intersection(ref.index)
        if len(common) < 50:                                        # an unfinished run is not judged
            continue
        g = (S.loc[common, "roc_auc"] - ref.loc[common, "roc_auc"]).to_numpy()
        rng = np.random.default_rng(0)
        lo = np.percentile([g[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)], 2.5)
        if g.mean() >= max(0.01, 2 * floor) and (g > 0).sum() > len(g) / 2 and lo > 0 and S["roc_auc"].mean() > best_auc:
            best, best_auc = c, float(S["roc_auc"].mean())
    tune = recipe(best)["tune"]
    for f in sorted(RECIPES.glob("S_*.json")):
        rc = json.loads(f.read_text())
        if (EXP / "runs" / rc["id"]).exists():
            continue
        rc["tune"], rc["note"] = tune, f"tune = {best}'s, chosen by exp.pick_tune ({T.now()})"
        f.write_text(json.dumps(rc, indent=1))
    print(f"tuning for the small retrains: {best} ({best_auc:.4f}) {tune}")
    return best

def T_MEANINGS() -> dict[str, Any]:
    return json.loads((HERE / "label_meanings.json").read_text())["tables"]


def scores(rid: str, role: str = "selection") -> pd.DataFrame:
    """Every metric per table for a recipe's saved predictions (benchmark.metrics), plus A1's decisions."""
    import benchmark as B
    k = k_of(rid)
    rows = []
    for t, d, info in tables(role):
        f = EXP / "runs" / rid / role / f"{t.replace('/', '__')}.json"
        w = window(k, info)
        if not f.exists() or w is None:
            continue
        start, end = w
        y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[:end]
        p = np.array(json.loads(f.read_text())["p"])
        yc = y[start:end]
        if len(p) != len(yc):
            raise ValueError(f"{rid} {t}: {len(p)} predictions for {len(yc)} check rows")
        if len(set(yc)) < 2:                                        # a check window with one class has no AUC
            continue
        cut = np.quantile(p, 1 - y[:k].mean())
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


# ------------------------------------------------------------------ the sprint (plan of 2026-12-06): baselines, hybrid, traits, register
SPRINT = HERE / "sprint_runs.json"          # the pre-registered runs: id, track, change, reference (written before each run)


def _put(rid: str, t: str, p: np.ndarray, role: str = "selection", **extra: Any) -> None:
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all():
        raise FloatingPointError(f"{rid} {t}: a prediction is not finite")
    f = EXP / "runs" / rid / role / f"{t.replace('/', '__')}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"p": [float(x) for x in p], "k": k_of(rid), **extra, "made": T.now()}))


def _labelled(role: str = "selection"):
    """Every (table, k) a size can be measured on: the table, its features and labels up to the window's end, k, window."""
    for t, d, info in tables(role):
        F = pd.read_parquet(d / "features.parquet").iloc[:info["pool"]]
        yall = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()
        for k in KS:
            w = window(k, info)
            if w is not None:
                yield t, d, info, F, yall[:w[1]], k, w


def baselines(role: str = "selection") -> None:
    """Boosting, logistic regression and random forest (stage 2's own `trees_fit_predict`) at every k. Rows 1..k
    teach; the window's check rows are predicted. With one class in rows 1..k a model can't be fit: a constant 0.5,
    which scores AUC 0.5, as it would for a person holding only one kind of label."""
    for t, d, info, F, y, k, (s, e) in _labelled(role):
        done = all((EXP / "runs" / f"{a}@k{k}" / role / f"{t.replace('/', '__')}.json").exists() for a in ("random_forest", "logistic", "boosting"))
        if done:
            continue
        if len(set(y[:k])) < 2:
            got = {a: np.full(e - s, 0.5) for a in ("random_forest", "logistic", "boosting")}
        else:
            got = T.trees_fit_predict(F.iloc[:k], y[:k], F.iloc[s:e])
        for a, p in got.items():
            _put(f"{a}@k{k}", t, p, role, one_class=len(set(y[:k])) < 2)
        print(f"baselines k={k} {t}", flush=True)


def tabicl_runs(role: str = "selection") -> None:
    """TabICLv2 at every k, in `.venv-tabicl` (its own environment), the same rows as `baselines`."""
    from tabicl import TabICLClassifier
    for t, d, info, F, y, k, (s, e) in _labelled(role):
        if (EXP / "runs" / f"tabicl@k{k}" / role / f"{t.replace('/', '__')}.json").exists():
            continue
        if len(set(y[:k])) < 2:
            p = np.full(e - s, 0.5)
        else:
            clf = TabICLClassifier(random_state=0, device=os.environ.get("TABICL_DEVICE", "cpu")).fit(F.iloc[:k], y[:k])
            p = clf.predict_proba(F.iloc[s:e])[:, list(clf.classes_).index(1)]
        _put(f"tabicl@k{k}", t, p, role, one_class=len(set(y[:k])) < 2)
        print(f"tabicl k={k} {t}", flush=True)


TABPFN_V2 = ("Prior-Labs/TabPFN-v2-clf", "275f19d2add9c2c0de38f9ebaded3856599fa2e7",
             "tabpfn-v2-classifier-finetuned-gn2p4bpt-xp6f0iqb.ckpt")   # Prior Labs License 1.1 (Apache 2.0 + attribution)


def tabpfn_runs(role: str = "selection") -> None:
    """TabPFN v2 at every k, the same rows as `baselines` (run with .venv, which has tabpfn 8.5). An evaluation baseline
    only: its licence asks a model trained on its outputs to carry its name, so its outputs never train ours."""
    from huggingface_hub import hf_hub_download
    from tabpfn import TabPFNClassifier
    ck = hf_hub_download(TABPFN_V2[0], TABPFN_V2[2], revision=TABPFN_V2[1])
    for t, d, info, F, y, k, (s, e) in _labelled(role):
        if (EXP / "runs" / f"tabpfn@k{k}" / role / f"{t.replace('/', '__')}.json").exists():
            continue
        if len(set(y[:k])) < 2:
            p = np.full(e - s, 0.5)
        else:
            X = _codes(pd.concat([F.iloc[:k], F.iloc[s:e]]))
            clf = TabPFNClassifier(device=os.environ.get("TABPFN_DEVICE", "cpu"), model_path=ck, random_state=0)
            clf.fit(X.iloc[:k].to_numpy(), y[:k])
            p = clf.predict_proba(X.iloc[k:].to_numpy())[:, list(clf.classes_).index(1)]
        _put(f"tabpfn@k{k}", t, p, role, one_class=len(set(y[:k])) < 2, model="TabPFN v2 " + TABPFN_V2[1][:8])
        print(f"tabpfn k={k} {t}", flush=True)


ZS = "_zeroshot_cross"                       # the pre model's untuned P(yes) on every pool row up to 450: the text prior


def zeroshot_prior(role: str = "selection") -> None:
    """The cross GLiNER with no tuning on rows 1..min(450, pool) of every table: no label is read. The hybrid uses it
    as the text model's prior on both the k rows and the check rows."""
    dev = T.device() if os.environ.get("TTC_DEVICE") != "cpu" else "cpu"
    m = None
    for t, d, info in tables(role):
        f = EXP / "runs" / ZS / role / f"{t.replace('/', '__')}.json"
        if f.exists():
            continue
        m = m or T.load(T.merged(), dev=dev)
        end = min(info["pool"], BIG + CHECK)
        texts = [T.cap_text(x) for x in pd.read_parquet(d / "texts.parquet")["text"].tolist()[:end]]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"p": [float(x) for x in T.gliner_p(m, info, texts)], "rows": [0, end], "device": dev, "made": T.now()}))
        print(f"zero-shot prior {t}: {end} rows", flush=True)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _codes(F: pd.DataFrame) -> pd.DataFrame:
    """Numbers stay numbers, everything else an integer code (missing = -1): the matrix XGBoost reads."""
    out = pd.DataFrame(index=F.index)
    for c in F.columns:
        x = pd.to_numeric(F[c], errors="coerce")
        out[str(c)] = x if x.notna().mean() >= 0.95 and x.notna().any() else pd.Series(pd.factorize(F[c].astype(str))[0], index=F.index).astype(float)
    return out


def _folds(y: np.ndarray) -> int:
    return int(min(5, np.bincount(y.astype(int)).min()))


def hyb_pfn(gliner: str = "B1e10", w: float = 0.2, role: str = "selection") -> None:
    """Track H's candidate (pre-registered 2026-12-06 10:45, weight fixed then): (1 - w) x TabPFN's rank + w x the tuned
    GLiNER's rank on the check rows, as `hyb_pfn@kN` (all tables) and `hyb_pfnmix@kN` (the blend only on tables under
    80 % numeric columns, TabPFN alone elsewhere; the share is read from the features, no label). No new model, no
    label: both inputs are saved predictions on the same check rows."""
    from scipy.stats import rankdata
    traits = pd.read_csv(HERE / "TRAITS.csv").set_index("table")["numeric_share"]
    for k in KS:
        g_rid = gliner if k == 50 else f"{gliner}@k{k}"
        for t, d, info in tables(role):
            fa, fb = (EXP / "runs" / r / role / f"{t.replace('/', '__')}.json" for r in (f"tabpfn@k{k}", g_rid))
            if not (fa.exists() and fb.exists()):
                continue
            a, b = (np.array(json.loads(f.read_text())["p"]) for f in (fa, fb))
            blend = (1 - w) * rankdata(a) / len(a) + w * rankdata(b) / len(b)
            _put(f"hyb_pfn@k{k}", t, blend, role, gliner=g_rid, w=w)
            _put(f"hyb_pfnmix@k{k}", t, blend if traits.get(t, 1.0) < 0.8 else a, role, gliner=g_rid, w=w, mixed=bool(traits.get(t, 1.0) < 0.8))
        print(f"hyb_pfn k={k}: {g_rid}", flush=True)


def hybrid(gliner: str = "B1e6", role: str = "selection") -> None:
    """Track H: the text model combined with trees, three ways, every rule fixed before any score is seen.

    - hyb_rank:  the equal-weight sum of ranks of the tuned GLiNER (`gliner`, at the same k) and the random forest;
    - hyb_stack: a logistic regression on [random forest's out-of-fold P, the zero-shot logit], fit on rows 1..k;
    - hyb_boost: XGBoost whose starting point is s x the centred zero-shot logit, s in (0, 0.25, 0.5, 1, 2) chosen by
      cross-validation inside rows 1..k (a tie goes to the smaller s; s = 0 is plain XGBoost, saved as xgb@k).
    With one class in rows 1..k, every hybrid falls back to the zero-shot prior alone (the only thing that can rank)."""
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from scipy.stats import rankdata
    grid = (0.0, 0.25, 0.5, 1.0, 2.0)
    params = {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1, "subsample": 1.0, "random_state": 0, "n_jobs": 4,
              "tree_method": "hist", "verbosity": 0}
    for t, d, info, F, y, k, (s, e) in _labelled(role):
        name = t.replace("/", "__")
        zf = EXP / "runs" / ZS / role / f"{name}.json"
        if not zf.exists() or all((EXP / "runs" / f"{h}@k{k}" / role / f"{name}.json").exists() for h in ("hyb_stack", "hyb_boost", "xgb")):
            continue
        z = _logit(json.loads(zf.read_text())["p"])
        zk, zc = z[:k] - z[:k].mean(), z[s:e] - z[:k].mean()           # centred on the k rows only
        rf = EXP / "runs" / f"random_forest@k{k}" / role / f"{name}.json"
        rf_c = np.array(json.loads(rf.read_text())["p"])
        if len(set(y[:k])) < 2 or _folds(y[:k]) < 2:
            for h in ("hyb_stack", "hyb_boost"):
                _put(f"{h}@k{k}", t, zc, role, fallback="zero-shot prior")
            _put(f"xgb@k{k}", t, np.full(e - s, 0.5), role, one_class=True)
            continue
        cv = StratifiedKFold(_folds(y[:k]), shuffle=True, random_state=0)
        oof = np.zeros(k)
        for tr, va in cv.split(np.zeros(k), y[:k]):
            if len(set(y[:k][tr])) < 2:
                oof[va] = y[:k][tr].mean()
                continue
            oof[va] = T.trees_fit_predict(F.iloc[:k].iloc[tr], y[:k][tr], F.iloc[:k].iloc[va])["random_forest"]
        lr = LogisticRegression(max_iter=1000).fit(np.c_[_logit(oof), zk], y[:k])
        _put(f"hyb_stack@k{k}", t, lr.predict_proba(np.c_[_logit(rf_c), zc])[:, 1], role, coef=[float(c) for c in lr.coef_[0]])
        X = _codes(pd.concat([F.iloc[:k], F.iloc[s:e]]))
        Xk, Xc = X.iloc[:k].to_numpy(), X.iloc[k:].to_numpy()
        cvs = {}
        for sc in grid:
            got = []
            for tr, va in cv.split(np.zeros(k), y[:k]):
                if len(set(y[:k][tr])) < 2 or len(set(y[:k][va])) < 2:
                    continue
                m = xgb.XGBClassifier(**params).fit(Xk[tr], y[:k][tr], base_margin=sc * zk[tr])
                got.append(roc_auc_score(y[:k][va], m.predict_proba(Xk[va], base_margin=sc * zk[va])[:, 1]))
            cvs[sc] = float(np.mean(got)) if got else 0.5
        best = max(grid, key=lambda sc: (round(cvs[sc], 6), -sc))
        for rid, sc in ((f"hyb_boost@k{k}", best), (f"xgb@k{k}", 0.0)):
            m = xgb.XGBClassifier(**params).fit(Xk, y[:k], base_margin=sc * zk)
            _put(rid, t, m.predict_proba(Xc, base_margin=sc * zc)[:, 1], role, scale=sc, cv=cvs)
        print(f"hybrid k={k} {t}: s={best}", flush=True)
    for t, d, info, F, y, k, (s, e) in _labelled(role):                  # the rank mix needs a tuned GLiNER run at this k
        name = t.replace("/", "__")
        g = EXP / "runs" / (gliner if k == FIT else f"{gliner}@k{k}") / role / f"{name}.json"
        rf = EXP / "runs" / f"random_forest@k{k}" / role / f"{name}.json"
        if g.exists() and rf.exists():
            pg, pr = np.array(json.loads(g.read_text())["p"]), np.array(json.loads(rf.read_text())["p"])
            _put(f"hyb_rank@k{k}", t, (rankdata(pg) + rankdata(pr)) / (2 * len(pg)), role, gliner=gliner)


_CODE = __import__("re").compile(r"^(v|x|f|a|att|attr|col|column|feature|feat|var|c|q)[_ ]?\d+$", __import__("re").I)


def traits(role: str = "selection") -> pd.DataFrame:
    """One line a table: what kind of table it is, for reading where a change helps (no model; labels of pool rows
    only, never a test row). `rf_auc_k50` is read from the baseline run once it exists."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for t, d, info in tables(role):
        F = pd.read_parquet(d / "features.parquet").iloc[:info["pool"]]
        end = min(CHECK, info["pool"])
        y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[:end]
        texts = pd.read_parquet(d / "texts.parquet")["text"].tolist()[:end]
        num = [c for c in F.columns if pd.to_numeric(F[c], errors="coerce").notna().mean() >= 0.95 and F[c].notna().any()]
        text_cols = [c for c in F.columns if c not in num and F[c].astype(str).str.len().mean() > 20]
        singles = []
        for c in F.columns:
            x = pd.to_numeric(F[c].iloc[:end], errors="coerce") if c in num else pd.Series(pd.factorize(F[c].iloc[:end].astype(str))[0])
            x = x.fillna(x.median() if x.notna().any() else 0).to_numpy()
            if len(set(x)) > 1:
                a = roc_auc_score(y, x)
                singles.append(max(a, 1 - a))
        rows.append({"table": t, "source": t.split("/")[0], "pool": info["pool"], "features": F.shape[1],
                     "numeric_share": round(len(num) / max(F.shape[1], 1), 3), "text_columns": len(text_cols),
                     "coded_names_share": round(np.mean([bool(_CODE.match(str(c).strip())) for c in F.columns]), 3),
                     "row_words": round(float(np.mean([len(x.split()) for x in texts])), 1),
                     "positive_share": round(float(y[:FIT].mean()), 3), "best_single_auc": round(max(singles), 3) if singles else None,
                     "has_card": (EXP / "cards" / f"{t.replace('/', '__')}.json").exists()})
    df = pd.DataFrame(rows).set_index("table")
    rf = scores("random_forest@k50", role) if (EXP / "runs" / "random_forest@k50").exists() else None
    if rf is not None:
        df["rf_auc_k50"] = rf["roc_auc"].round(3)
    df.to_csv(HERE / "TRAITS.csv")
    print(f"{len(df)} tables -> {HERE / 'TRAITS.csv'}")
    return df


def register(role: str = "selection") -> None:
    """REGISTER.csv (a line a run) and WHERE_IT_HELPS.csv (a line a run and table) from `sprint_runs.json` and the saved
    predictions: written by code, never by hand. A run is judged against its reference on the tables both have, at
    its own k, with the keep rule (gain >= max(0.01, 2 x noise), better on more than half, bootstrap 2.5 % above 0)."""
    reg = json.loads(SPRINT.read_text())
    noise = reg.get("noise", 0.0)
    tr = pd.read_csv(HERE / "TRAITS.csv").set_index("table") if (HERE / "TRAITS.csv").exists() else None
    lines, where = [], []
    for r in reg["runs"]:
        rid, ref = r["id"], r.get("ref")
        if not (EXP / "runs" / rid / role).exists():
            lines.append({**{k: r.get(k) for k in ("id", "track", "change", "ref", "date")}, "k": k_of(rid), "tables": 0, "verdict": "dropped" if r.get("dropped") else "not run", "lesson": r.get("dropped", "")})
            continue
        S = scores(rid, role)
        line = {**{k: r.get(k) for k in ("id", "track", "change", "ref", "date")}, "k": k_of(rid), "tables": len(S),
                **{m: round(float(S[m].mean()), 4) for m in ("roc_auc", "pr_auc", "a1_f1", "a1_accuracy")},
                "recipe_sha": __import__("hashlib").sha256(json.dumps(recipe(base_of(rid)), sort_keys=True).encode()).hexdigest()[:12] if (RECIPES / f"{base_of(rid)}.json").exists() else ""}
        if ref and (EXP / "runs" / ref / role).exists():
            R = scores(ref, role)
            common = S.index.intersection(R.index)
            g = (S.loc[common, "roc_auc"] - R.loc[common, "roc_auc"])
            rng = np.random.default_rng(0)
            bs = [g.to_numpy()[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
            keep = g.mean() >= max(0.01, 2 * noise) and (g > 0).sum() > len(g) / 2 and lo > 0
            line.update({"ref_roc_auc": round(float(R.loc[common, "roc_auc"].mean()), 4), "gain": round(float(g.mean()), 4),
                         "gain_lo": round(float(lo), 4), "gain_hi": round(float(hi), 4), "better_on": f"{int((g > 0).sum())}/{len(g)}",
                         "verdict": "KEEP" if keep else "drop"})
            for tb, v in g.items():
                where.append({"id": rid, "ref": ref, "k": k_of(rid), "table": tb, "gain": round(float(v), 4),
                              "roc_auc": round(float(S.loc[tb, "roc_auc"]), 4), **(tr.loc[tb].to_dict() if tr is not None and tb in tr.index else {})})
        line["lesson"] = r.get("lesson", "")
        lines.append(line)
    pd.DataFrame(lines).to_csv(HERE / "REGISTER.csv", index=False)
    pd.DataFrame(where).to_csv(HERE / "WHERE_IT_HELPS.csv", index=False)
    print(pd.DataFrame(lines)[[c for c in ("id", "k", "tables", "roc_auc", "ref_roc_auc", "gain", "gain_lo", "better_on", "verdict") if c in pd.DataFrame(lines)]].to_string(index=False))


def check_runs(role: str = "selection") -> None:
    """Every saved prediction file: finite, the right length for its window, and not constant (one-class fits excepted)."""
    bad = known = 0
    for run in sorted((EXP / "runs").iterdir()):
        if not (run / role).is_dir() or run.name.startswith("_"):
            continue
        k = k_of(run.name)
        for t, d, info in tables(role):
            f = run / role / f"{t.replace('/', '__')}.json"
            w = window(k, info)
            if not f.exists() or w is None:
                continue
            doc = json.loads(f.read_text())
            p = np.array(doc["p"])
            why = ("not finite" if not np.isfinite(p).all() else f"{len(p)} rows, window {w[1] - w[0]}" if len(p) != w[1] - w[0]
                   else "constant" if np.ptp(p) == 0 and not doc.get("one_class") and not doc.get("fallback") else "")
            if why == "constant" and base_of(run.name) == "boosting" and k < 20:
                known += 1                                       # HistGradientBoosting needs 20 rows a leaf: under 20 rows it cannot split
                continue
            if why:
                bad += 1
                print(f"BAD {run.name} {t}: {why}")
    print(f"checked; {bad} bad files; {known} constant boosting files under 20 rows (expected: it cannot split, AUC 0.5)")


# ------------------------------------------------------------------ F0: full fine-tuning on the Mac (the owner, 2026-12-06)
def f0(rows: int = 1600, batch: int = 8, checkpointing: bool = False) -> dict[str, Any]:
    """Full fine-tuning smoke test: find its bugs and costs on the Mac before a paid GPU. Every weight learns (LoRA off:
    the encoder at encoder_lr 1e-5, the heads at task_lr 1e-4), fp32, `rows` training rows drawn with seed 0 from the
    stage 2 training set (no unseen table). Then: the saved copy reloads twice with the same predictions; a table's LoRA
    tunes on top of it; nothing is NaN or constant. Memory and swap are sampled every 2 s. Writes `F0/f0.json`."""
    import subprocess
    import threading
    import time

    import torch
    out = EXP / "F0" / f"rows{rows}_b{batch}{'_ckpt' if checkpointing else ''}"
    out.mkdir(parents=True, exist_ok=True)
    lines = open(T.RUN / "train_fit.jsonl").read().splitlines()
    pick = np.random.default_rng(0).choice(len(lines), size=min(rows, len(lines)), replace=False)
    (out / "train.jsonl").write_text("".join(lines[i] + "\n" for i in sorted(pick)))
    peak = {"mps_gb": 0.0, "swap_gb": 0.0}
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                peak["mps_gb"] = max(peak["mps_gb"], torch.mps.driver_allocated_memory() / 2**30)
                s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
                used = float(s.split("used = ")[1].split("M")[0]) / 1024
                peak["swap_gb"] = max(peak["swap_gb"], used)
            except Exception:  # noqa: BLE001 - a sample missed is not a failure
                pass
            stop.wait(2)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    settings = {**T.PRE, "use_lora": False, "batch_size": batch, "num_epochs": 1, "seed": 42, "save_total_limit": 1}
    if checkpointing:
        settings["gradient_checkpointing"] = True
    dev = T.device()
    report: dict[str, Any] = {"rows": len(pick), "settings": settings, "device": dev, "made": T.now()}
    t0 = time.monotonic()
    try:
        result = T.fit(T.S.gliner_base(), out / "train.jsonl", out / "model", settings)
        report["train_seconds"] = round(time.monotonic() - t0, 1)
        report["steps"] = int(np.ceil(len(pick) / batch))
        report["seconds_per_step"] = round(report["train_seconds"] / report["steps"], 3)
        report["result"] = json.loads(json.dumps(result, default=str))
    except Exception as ex:  # noqa: BLE001 - the failure is the finding: keep it
        report["error"] = f"{type(ex).__name__}: {str(ex)[:2000]}"
    finally:
        stop.set()
        th.join()
        report["peak_mps_gb"], report["peak_swap_gb"] = round(peak["mps_gb"], 2), round(peak["swap_gb"], 2)
    if "error" not in report:
        saved = next((out / "model" / n for n in ("final", "best") if (out / "model" / n).exists()), None)
        report["saved"] = str(saved)
        report["saved_gb"] = round(sum(f.stat().st_size for f in saved.rglob("*") if f.is_file()) / 2**30, 2) if saved else None
        t, d, info = tables("dev")[0]
        y, texts = check_rows(d, info)
        try:
            a = T.gliner_p(T.load(str(saved), dev=dev), info, texts[FIT:])
            b = T.gliner_p(T.load(str(saved), dev=dev), info, texts[FIT:])
            from sklearn.metrics import roc_auc_score
            report["reload_same"] = bool(np.allclose(a, b, atol=1e-5))
            report["finite_not_constant"] = bool(np.isfinite(a).all() and np.ptp(a) > 0)
            report["dev_table"], report["dev_zero_shot_auc"] = t, round(float(roc_auc_score(y[FIT:], a)), 4)
            words = {1: info["positive"], 0: next(w for w in info["labels"] if w != info["positive"])}
            tune = out / "tune.jsonl"
            tune.write_text("".join(T.line(texts[i], info["task"], info["labels"], words[int(y[i])]) + "\n" for i in range(FIT)))
            T.fit(str(saved), tune, out / "lora", T.TUNE)
            c = T.gliner_p(T.load(str(saved), T.adapter_of(out / "lora"), dev), info, texts[FIT:])
            report["lora_on_full_ok"] = bool(np.isfinite(c).all() and np.ptp(c) > 0)
            report["dev_tuned_auc"] = round(float(roc_auc_score(y[FIT:], c)), 4)
        except Exception as ex:  # noqa: BLE001
            report["after_error"] = f"{type(ex).__name__}: {str(ex)[:2000]}"
    (out / "f0.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k not in ("settings", "result")}, indent=1, default=str))
    return report


# ------------------------------------------------------------------ Day 4: the bundle Colab trains from (colab_train.py)
COLAB = EXP / "colab"


def colab_day2(name: str, recipes: list[str], tune_from: str = "B1e10", local: bool = False) -> Path:
    """Day 2 on Colab (the owner's approval, 2026-12-06 11:05): the recipes' training sets, rows 1..min(250, pool) of the
    55 selection tables under every text style (texts capped as check_rows caps them, labels, task and label words, the
    arms' task and label texts) and colab_day2.py. Pool rows only: no test row. Tuning: `tune_from`'s, for every recipe."""
    import hashlib
    import shutil
    b = COLAB / name
    (b / "sets").mkdir(parents=True, exist_ok=True)
    rcs = []
    for rid in recipes:
        rc = recipe(rid)
        rcs.append({"id": rid, "pretrain": rc["pretrain"], "text": rc.get("text"), "arm": rc.get("arm"), "what": rc.get("what")})
        src = EXP / "sprint_data" / "sets" / f"{rc['pretrain']['set']}.jsonl"
        if not (b / "sets" / src.name).exists():
            shutil.copy2(src, b / "sets" / src.name)
    with (b / "tables.jsonl").open("w") as fh:
        for t, d, info in tables("selection"):
            end = min(CHECK, info["pool"])
            y, q5 = check_rows(d, info, end)
            styles = {"q5": q5}
            for st in ("d10", "X0", "X2"):
                if (d / f"texts_{st}.parquet").exists():
                    styles[st] = check_rows(d, info, end, st)[1]
            arms = {a: json.loads((d / f"arm_{a}.json").read_text()) for a in ("X0", "X2") if (d / f"arm_{a}.json").exists()}
            labels = info["labels"] if isinstance(info["labels"], list) else json.loads(str(info["labels"]).replace("'", '"'))
            fh.write(json.dumps({"table": t, "task": info["task"], "labels": labels, "positive": info["positive"],
                                 "y": [int(v) for v in y], "styles": styles, "arms": arms}, ensure_ascii=False) + "\n")
    lock = json.loads((T.S.BUNDLE / "bases.lock.json").read_text())["fastino/GLiNER2.5-Decide"]
    rc = {"name": name, "recipes": rcs, "pre": T.PRE, "tune": {**T.TUNE, **recipe(tune_from)["tune"]}, "tune_from": tune_from,
          "base": {"repo": "fastino/GLiNER2.5-Decide", "revision": lock["revision"], **({"path": lock["path"]} if local else {})},
          "made": T.now()}
    (b / "recipe.json").write_text(json.dumps(rc, indent=1))
    shutil.copy2(HERE / "colab_day2.py", b / "colab_day2.py")
    files = ["tables.jsonl", "recipe.json", "colab_day2.py"] + [f"sets/{p.name}" for p in sorted((b / "sets").glob("*.jsonl"))]
    man = {"name": name, "made": T.now(), "recipes": recipes, "tables": 55,
           "sha256": {f: hashlib.sha256((b / f).read_bytes()).hexdigest() for f in files},
           "holds": "training rows of training tables, and rows 1-250 (pool rows) of the 55 selection tables with their labels "
                    "(the owner's approval, 2026-12-06); no test row"}
    (b / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "sha256"}, indent=1))
    return b


def colab_bundle(name: str, train_set: str, method: str, settings: dict[str, Any], rows: int = 0, local: bool = False, parts: int = 0) -> Path:
    """A folder to upload: training rows only (a sprint set or a file under sprint_data/sets), stage 2's dev rows (seen
    training tables), the recipe, colab_train.py and a manifest of SHA-256s. `rows` > 0 keeps the first `rows` (tests).
    `local` adds the base model's path on this Mac, for a dry run here."""
    import hashlib
    b = COLAB / name
    b.mkdir(parents=True, exist_ok=True)
    lines = (EXP / "sprint_data" / "sets" / f"{train_set}.jsonl").read_text().splitlines()
    (b / "train.jsonl").write_text("\n".join(lines[:rows] if rows else lines) + "\n")
    dev = (T.RUN / "dev_fit.jsonl").read_text().splitlines()
    (b / "dev.jsonl").write_text("\n".join(dev[:max(8, rows // 4)] if rows else dev) + "\n")
    lock = json.loads((T.S.BUNDLE / "bases.lock.json").read_text())["fastino/GLiNER2.5-Decide"]
    rc = {"name": name, "method": method, "train_set": train_set, "settings": {**T.PRE, **settings},
          "base": {"repo": "fastino/GLiNER2.5-Decide", "revision": lock["revision"], **({"path": lock["path"]} if local else {})},
          "checks_per_epoch": 8, "made": T.now()}
    (b / "recipe.json").write_text(json.dumps(rc, indent=1))
    shutil_copy = __import__("shutil").copy2
    shutil_copy(HERE / "colab_train.py", b / "colab_train.py")
    files = ["train.jsonl", "dev.jsonl", "recipe.json", "colab_train.py"]
    if parts:                                                          # big1: the same rows cut in parts, one fresh process each
        train = (b / "train.jsonl").read_text().splitlines()
        size = -(-len(train) // parts)
        for i in range(parts):
            (b / f"train_part{i}.jsonl").write_text("\n".join(train[i * size:(i + 1) * size]) + "\n")
            files.append(f"train_part{i}.jsonl")
        shutil_copy(HERE / "colab_big1.sh", b / "colab_big1.sh")
        files.append("colab_big1.sh")
    man = {"name": name, "made": T.now(), "parts": parts, "rows": {"train": sum(1 for _ in open(b / "train.jsonl")), "dev": sum(1 for _ in open(b / "dev.jsonl"))},
           "sha256": {f: hashlib.sha256((b / f).read_bytes()).hexdigest() for f in files},
           "holds": "training rows of training tables only; no selection, dev or test table row"}
    (b / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "sha256"}, indent=1))
    return b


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
    elif cmd == "baselines":                                        # trees at every k (CPU; no PyTorch in this process)
        baselines()
    elif cmd == "tabicl":                                           # .venv-tabicl/bin/python exp.py tabicl
        tabicl_runs()
    elif cmd == "tabpfn":                                           # .venv/bin/python exp.py tabpfn
        tabpfn_runs()
    elif cmd == "zeroshot-prior":                                   # the text prior for the hybrid (GPU or TTC_DEVICE=cpu)
        zeroshot_prior()
    elif cmd == "hyb-pfn":                                          # exp.py hyb-pfn [tuned GLiNER recipe]
        hyb_pfn(sys.argv[2] if len(sys.argv) > 2 else "B1e10")
    elif cmd == "hybrid":                                           # exp.py hybrid [tuned GLiNER recipe]
        hybrid(sys.argv[2] if len(sys.argv) > 2 else "B1e6")
    elif cmd == "traits":
        traits()
    elif cmd == "register":
        register()
    elif cmd == "check-runs":
        check_runs()
    elif cmd == "pick-tune":
        pick_tune()
    elif cmd == "colab-day2":                                       # exp.py colab-day2 NAME R1,R2,... [--local]
        colab_day2(sys.argv[2], sys.argv[3].split(","), local="--local" in sys.argv)
    elif cmd == "colab-bundle":                                     # exp.py colab-bundle NAME SET METHOD '{"num_epochs": 1}' [--rows N] [--local]
        colab_bundle(sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5]),
                     int(sys.argv[sys.argv.index("--rows") + 1]) if "--rows" in sys.argv else 0, "--local" in sys.argv,
                     int(sys.argv[sys.argv.index("--parts") + 1]) if "--parts" in sys.argv else 0)
    elif cmd == "f0":                                               # exp.py f0 [rows] [batch] [--ckpt]
        f0(int(sys.argv[2]) if len(sys.argv) > 2 else 1600, int(sys.argv[3]) if len(sys.argv) > 3 else 8, "--ckpt" in sys.argv)
    elif cmd == "compare":                                          # exp.py compare A B [metric] [noise floor]
        compare(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "roc_auc",
                float(sys.argv[5]) if len(sys.argv) > 5 else 0.0)
    else:
        raise SystemExit(f"unknown command {cmd}")
