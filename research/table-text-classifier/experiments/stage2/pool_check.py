"""An early look at stage 2 on labelled pool rows only (never `test_y.parquet`), 2026-12-04.

Each arm learns from pool rows 1-50 (the k = 50 arms' rows) and is checked on pool rows 51-250 of the same test table.
Untrained GLiNER (base and cross) reads the check rows with no tuning; tuned GLiNER is left out (the GPU runs the chain).
It changes nothing in the run: the gate is judged by `stage2.py score` on the test rows.

    .venv-train/bin/python  .../pool_check.py trees     # boosting, logistic, random forest
    .venv-tabicl/bin/python .../pool_check.py tabicl
    .venv-train/bin/python  .../pool_check.py gliner    # base and cross, CPU
    .venv-train/bin/python  .../pool_check.py report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "training_records" / "training_bundle" / "round1" / "runs" / "table_text" / "stage2"
OUT = RUN / "pool_check"
FIT, CHECK = 50, 250


MEANINGS = json.loads((Path(__file__).resolve().parent / "label_meanings.json").read_text())


def gliner_described(model, mean: dict, info: dict, texts: list[str]) -> np.ndarray:
    """P(positive) with the plain task name and each label's meaning passed as GLiNER2 label descriptions."""
    out = model.batch_classify_text(texts, {mean["task"]: mean["labels"]}, batch_size=32, include_confidence=True)
    return np.array([o[mean["task"]]["confidence"] if o[mean["task"]]["label"] == info["positive"]
                     else 1.0 - o[mean["task"]]["confidence"] for o in out])


def tables():
    for t in json.loads((RUN / "manifest.json").read_text())["test_tables"]:
        d = RUN / "tests" / t.replace("/", "__")
        info = json.loads((d / "info.json").read_text())
        y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()
        end = min(CHECK, info["pool"])
        if end - FIT >= 20 and len(set(y[:FIT])) == 2 and len(set(y[FIT:end])) == 2:
            yield t, d, info, y, end


def put(t: str, arm: str, p) -> None:
    (OUT / t.replace("/", "__")).mkdir(parents=True, exist_ok=True)
    (OUT / t.replace("/", "__") / f"{arm}.json").write_text(json.dumps([float(x) for x in p]))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def main(part: str) -> None:
    if part in ("trees", "gliner", "meanings", "tuned"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import stage2 as T
    if part in ("gliner", "meanings"):
        models = {"base_zero": T.load(T.S.gliner_base(), dev="cpu"), "cross_zero": T.load(T.merged(), dev="cpu")}
    if part == "tabicl":
        from tabicl import TabICLClassifier
    for n, (t, d, info, y, end) in enumerate(tables()):
        if part == "tuned":                                         # one table a process: pool_check.py tuned N
            if n != int(sys.argv[2]):
                continue
            import shutil
            texts = [T.cap_text(x) for x in pd.read_parquet(d / "texts.parquet")["text"].tolist()[:end]]
            words = {1: info["positive"], 0: next(w for w in info["labels"] if w != info["positive"])}
            work = OUT / "_tuning" / t.replace("/", "__")
            work.mkdir(parents=True, exist_ok=True)
            tune = work / "tune_50.jsonl"                           # the same 50 rows and settings as the k = 50 arms
            tune.write_text("".join(T.line(texts[i], info["task"], info["labels"], words[int(y[i])]) + "\n" for i in range(FIT)))
            for arm, start in (("cross_tuned_50", T.merged()), ("base_tuned_50", T.S.gliner_base())):
                T.fit(start, tune, work / arm, T.TUNE)
                m = T.load(start, T.adapter_of(work / arm), "cpu")
                put(t, arm, T.gliner_p(m, info, texts[FIT:end]))
                del m
            shutil.rmtree(work, ignore_errors=True)
            print(f"tuned {n + 1} {t}", flush=True)
            return
        if part == "trees":
            F = pd.read_parquet(d / "features.parquet").iloc[:info["pool"]]
            for arm, p in T.trees_fit_predict(F.iloc[:FIT], y[:FIT], F.iloc[FIT:end]).items():
                put(t, arm, p)
        elif part == "tabicl":
            F = pd.read_parquet(d / "features.parquet").iloc[:info["pool"]]
            clf = TabICLClassifier(random_state=0).fit(F.iloc[:FIT], y[:FIT])
            put(t, "tabicl", clf.predict_proba(F.iloc[FIT:end])[:, list(clf.classes_).index(1)])
        elif part == "gliner":
            texts = [T.cap_text(x) for x in pd.read_parquet(d / "texts.parquet")["text"].tolist()[FIT:end]]
            for arm, m in models.items():
                put(t, arm, T.gliner_p(m, info, texts))
        elif part == "meanings":                                    # label_meanings.json: a plain task and each label's meaning
            mean = MEANINGS["tables"].get(t)
            if mean is None:
                continue
            texts = [T.cap_text(x) for x in pd.read_parquet(d / "texts.parquet")["text"].tolist()[FIT:end]]
            named = {**info, "task": mean["task"]}
            for name, m in models.items():
                put(t, name.replace("zero", "task"), T.gliner_p(m, named, texts))
                put(t, name.replace("zero", "meaning"), gliner_described(m, mean, info, texts))
        print(f"{part} {n + 1} {t}", flush=True)
    if part == "mix":
        # The mix rule, written 2026-12-04 17:25 after seeing 6 tables and before the other 25: the equal-weight sum of
        # two methods' ranks on the check rows (no weights, no tuning). Pool rows only; the test rows are not read.
        from scipy.stats import rankdata
        pairs = {"gliner+forest": ("cross_tuned_50", "random_forest"), "gliner+tabicl": ("cross_tuned_50", "tabicl"),
                 "tabicl+forest": ("tabicl", "random_forest")}
        rows = []
        for t, d, info, y, end in tables():
            o = OUT / t.replace("/", "__")
            if not (o / "base_tuned_50.json").exists():
                continue
            P = {f.stem: np.array(json.loads(f.read_text())) for f in o.glob("*.json")}
            r = {"table": t, **{a: auc(y[FIT:end], P[a]) for a in ("cross_tuned_50", "tabicl", "random_forest", "logistic", "boosting")}}
            for name, (a, b) in pairs.items():
                r[name] = auc(y[FIT:end], rankdata(P[a]) + rankdata(P[b]))
            rows.append(r)
        df = pd.DataFrame(rows).set_index("table")
        df.to_csv(OUT / "pool_check_mix.csv")
        r = np.random.default_rng(0)
        print(df.round(3).to_string())
        print(f"\n{len(df)} tables; mean AUC\n" + df.mean().round(3).to_string())
        for a, b in (("gliner+forest", "random_forest"), ("gliner+forest", "tabicl+forest"), ("cross_tuned_50", "random_forest")):
            dd = (df[a] - df[b]).to_numpy()
            bs = [dd[r.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
            print(f"{a} - {b}: {dd.mean():+.3f}, 95% {np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f}, better on {(dd > 0).sum()} of {len(dd)}")
    if part == "report":
        rows = []
        for t, d, info, y, end in tables():
            r = {"table": t}
            for f in sorted((OUT / t.replace("/", "__")).glob("*.json")):
                r[f.stem] = auc(y[FIT:end], np.array(json.loads(f.read_text())))
            rows.append(r)
        df = pd.DataFrame(rows).set_index("table")
        df.to_csv(OUT / "pool_check_auc.csv")
        print(df.round(3).to_string())
        print("\nmean AUC\n" + df.mean().round(3).to_string())
        print(f"\ntables {len(df)}; best arm per table:\n" + df.idxmax(axis=1).value_counts().to_string())
        known = df.loc[[t for t in df.index if t in MEANINGS["tables"]]].dropna(axis=1)
        if len(known.columns) > len(df.dropna(axis=1).columns):
            print(f"\nthe {len(known)} tables with label meanings: mean AUC, |AUC-0.5|, tables under 0.4")
            print(pd.DataFrame({"mean": known.mean(), "strength": (known - 0.5).abs().mean(),
                                "under_0.4": (known < 0.4).sum()}).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
