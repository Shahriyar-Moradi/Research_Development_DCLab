"""TTC-004: prediction speed of every model on the owner's two real tables (2026-12-03), and validation ROC-AUC.

    PY=training_records/training_bundle/round1/.venv-train/bin/python
    HF_HUB_OFFLINE=1 $PY research/table-text-classifier/experiments/stage1/speed.py

Models: logistic regression, sklearn HistGradientBoosting, XGBoost, LightGBM, random forest (all default settings),
and the trained GLiNER of TTC-003. Each is fitted on the table's training rows (80 %). Speed is timed on training rows
(the same work as on new rows); quality is ROC-AUC on the validation rows (10 %). The test rows are never read here
(they were scored once, by TTC-003). Two speeds: a batch of 1,000 rows (per row), and one row at a time (median of
many single calls), the case of a live request. Nothing else ran on the Mac while it timed.

    $PY speed.py trees     # the tree and linear models (one process)
    $PY speed.py gliner    # GLiNER (another process), then writes the result
Two processes because LightGBM/XGBoost and PyTorch in one process hung on this Mac (two OpenMP runtimes, 2026-12-04).
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1 as S  # noqa: E402

S.RUN = S.BUNDLE / "runs" / "table_text" / "real80"
OUT = Path(__file__).resolve().parent / "results" / "TTC-004_speed.json"
BATCH, SINGLE_TREES, SINGLE_GLINER = 1000, 300, 60


def frames(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    Xc = X.copy()
    for c in cats:
        Xc[c] = Xc[c].astype(object).where(Xc[c].notna(), "missing").map(str).astype("category")
    return Xc, cats


def models(cats: list[str]):
    from lightgbm import LGBMClassifier
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
    from xgboost import XGBClassifier

    def nums(X):
        return [c for c in X.columns if c not in cats]

    def onehot(X):
        return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cats),
                                  ("n", make_pipeline(SimpleImputer(), StandardScaler()), nums(X))])

    def ordinal(X):
        return ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
                                  ("n", SimpleImputer(), nums(X))])
    return {
        "logistic": lambda X: make_pipeline(onehot(X), LogisticRegression(max_iter=2000)),
        "gbm (sklearn HistGB)": lambda X: HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=S.SEED),
        "xgboost": lambda X: XGBClassifier(enable_categorical=True, tree_method="hist", random_state=S.SEED, n_jobs=-1),
        "lightgbm": lambda X: LGBMClassifier(random_state=S.SEED, verbose=-1),
        "random_forest": lambda X: make_pipeline(ordinal(X), RandomForestClassifier(n_estimators=300, random_state=S.SEED, n_jobs=-1)),
    }


def timed(fn, reps: int = 1) -> float:
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


PART = Path(__file__).resolve().parent / "results" / "_speed_trees.json"


def main(part: str) -> None:
    from sklearn.metrics import roc_auc_score
    doc = {"id": "TTC-004", "made": S.now(), "machine": "MacBookPro18,4 (M1 Max, 64 GB), CPU only", "batch_rows": BATCH,
           "threads": os.cpu_count(), "tables": {}}
    for name in json.loads((S.RUN / "manifest.json").read_text())["tables"]:
        info, X, ty, sp, texts = S.load(name)
        tr, va = np.array(sp["small_fit"]), np.array(sp["small_dev"])
        Xc, cats = frames(X)
        ytr, yva = ty.loc[tr].to_numpy(), ty.loc[va].to_numpy()
        batch = Xc.iloc[tr[:BATCH]]
        res = json.loads(PART.read_text())["tables"][name]["models"] if part == "gliner" else {}
        for label, make in (models(cats).items() if part == "trees" else []):
            m = make(Xc)
            fit_s = timed(lambda: m.fit(Xc.iloc[tr], ytr))
            auc = roc_auc_score(yva, m.predict_proba(Xc.iloc[va])[:, 1])
            m.predict_proba(batch)  # warm
            per_row_batch = timed(lambda: m.predict_proba(batch), 5) / BATCH
            singles = [timed(lambda i=i: m.predict_proba(Xc.iloc[[tr[i]]])) for i in range(SINGLE_TREES)]
            res[label] = {"fit_seconds": round(fit_s, 3), "validation_auc": round(float(auc), 4),
                          "ms_per_row_in_batch": round(per_row_batch * 1000, 4), "ms_one_row": round(statistics.median(singles) * 1000, 3)}
            print(name, label, res[label], flush=True)
        if part == "trees":
            doc["tables"][name] = {"train_rows": len(tr), "validation_rows": len(va), "columns": X.shape[1], "models": res}
            continue
        # GLiNER trained in TTC-003 (base + LoRA merged)
        from gliner2 import GLiNER2
        from peft import PeftModel
        best = S.RUN / name / "gliner_ft" / "best"
        model = PeftModel.from_pretrained(GLiNER2.from_pretrained(S.gliner_base()), str(best)).merge_and_unload()
        dev = json.loads((S.RUN / name / "gliner_ft_dev.json").read_text())
        auc = roc_auc_score(ty.loc[dev["rows"]].to_numpy(), dev["p"])
        rows = tr[:200].tolist()
        S.gliner_predict(model, info, texts, rows[:16])  # warm
        per_row_batch = timed(lambda: S.gliner_predict(model, info, texts, rows)) / len(rows)
        singles = [timed(lambda i=i: S.gliner_predict(model, info, texts, [rows[i]])) for i in range(SINGLE_GLINER)]
        run = json.loads((S.RUN / name / "gliner_ft_run.json").read_text())
        res["gliner (trained)"] = {"fit_seconds": run["seconds"], "validation_auc": round(float(auc), 4),
                                   "ms_per_row_in_batch": round(per_row_batch * 1000, 2), "ms_one_row": round(statistics.median(singles) * 1000, 1),
                                   "note": "batch of 200 rows in groups of 32; validation AUC on the rows that also chose its checkpoint"}
        print(name, "gliner", res["gliner (trained)"], flush=True)
        doc["tables"][name] = {"train_rows": len(tr), "validation_rows": len(va), "columns": X.shape[1], "models": res}
    if part == "trees":
        PART.write_text(json.dumps(doc, indent=1) + "\n")
        print(PART)
        return
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    PART.unlink()
    print(OUT)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(S.BUNDLE / "hf"))
    main(sys.argv[1])
