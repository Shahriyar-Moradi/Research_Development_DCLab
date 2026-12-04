"""Stage 2 benchmark: every model against every other on every common metric, per table and overall (2026-12-04).

    .venv/bin/python .../benchmark.py pool          # preview: pool rows 51-250, models fit on pool rows 1-50
    .venv/bin/python .../benchmark.py test [K]      # the 500 test rows, only after `stage2.py score` has run

`test` refuses while `results/TTC-005_stage2.json` is missing, so the test labels are first read by `score`, once; this
script only reports more measures of the same predictions and changes no model, no setting and the gate. Metrics:
ranking (ROC-AUC, PR-AUC), probability quality (log loss, Brier, ECE), and decisions at 0.5 (accuracy, balanced
accuracy, precision, recall, F1, MCC). Per metric: the mean over tables, a 95 % range by resampling tables, the mean
rank of each model, and how many tables it is best on.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, matthews_corrcoef, precision_score, recall_score, roc_auc_score)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUN = ROOT / "training_records" / "training_bundle" / "round1" / "runs" / "table_text" / "stage2"
SCORED = HERE / "results" / "TTC-005_stage2.json"
FIT, CHECK = 50, 250
HIGHER = {"roc_auc": True, "pr_auc": True, "log_loss": False, "brier": False, "ece": False, "accuracy": True,
          "balanced_accuracy": True, "precision": True, "recall": True, "f1": True, "mcc": True}
NAMES = {"cross_tuned": "GLiNER cross, tuned (ours)", "base_tuned": "GLiNER base, tuned", "cross_zero": "GLiNER cross, not tuned",
         "base_zero": "GLiNER base, not tuned", "tabicl": "TabICL", "random_forest": "Random forest", "logistic": "Logistic regression",
         "boosting": "Boosting"}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
    d = (p >= 0.5).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
            "brier": brier_score_loss(y, p), "ece": ece(y, p), "accuracy": accuracy_score(y, d),
            "balanced_accuracy": balanced_accuracy_score(y, d), "precision": precision_score(y, d, zero_division=0),
            "recall": recall_score(y, d, zero_division=0), "f1": f1_score(y, d, zero_division=0), "mcc": matthews_corrcoef(y, d)}


def rows(mode: str, k: int) -> list[dict]:
    out = []
    for t in json.loads((RUN / "manifest.json").read_text())["test_tables"]:
        d = RUN / "tests" / t.replace("/", "__")
        info = json.loads((d / "info.json").read_text())
        if mode == "pool":
            y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[FIT:min(CHECK, info["pool"])]
            src = RUN / "pool_check" / t.replace("/", "__")
            files = {f.stem.replace("_50", ""): f for f in src.glob("*.json") if not f.stem.startswith(("cross_task", "cross_meaning", "base_task", "base_meaning"))}
            get = lambda f: np.array(json.loads(f.read_text()))  # noqa: E731
        else:
            y = pd.read_parquet(d / "test_y.parquet")["y"].to_numpy()
            files = {f.stem[: -len(f"_{k}")]: f for f in (d / "pred").glob(f"*_{k}.json")}
            files.update({f.stem: f for f in (d / "pred").glob("*_zero.json")})
            get = lambda f: np.array(json.loads(f.read_text())["p"])  # noqa: E731
        if mode == "pool" and not {"cross_tuned", "base_tuned"} <= set(files):
            continue
        for arm, f in files.items():
            out.append({"table": t, "model": arm, "majority": float(max(y.mean(), 1 - y.mean())), **metrics(y, get(f))})
    return out


def summary(df: pd.DataFrame) -> pd.DataFrame:
    tables = sorted(set.intersection(*[set(g["table"]) for _, g in df.groupby("model")]))
    df = df[df["table"].isin(tables)]
    r = np.random.default_rng(0)
    out = []
    for m, hi in HIGHER.items():
        wide = df.pivot(index="table", columns="model", values=m)
        ranks = wide.rank(axis=1, ascending=not hi)
        best = (ranks == 1).sum()
        for arm in wide.columns:
            v = wide[arm].to_numpy()
            bs = [v[r.integers(0, len(v), len(v))].mean() for _ in range(2000)]
            out.append({"metric": m, "model": arm, "mean": v.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                        "mean_rank": ranks[arm].mean(), "best_on": int(best[arm]), "tables": len(v)})
    return pd.DataFrame(out)


def main() -> None:
    mode = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    if mode == "test" and not SCORED.exists():
        raise SystemExit("refused: `stage2.py score` has not run; the test labels are read first, once, by score")
    df = pd.DataFrame(rows(mode, k))
    s = summary(df)
    out = (RUN / "benchmark") if mode == "pool" else (HERE / "results")
    out.mkdir(parents=True, exist_ok=True)
    tag = "pool_k50" if mode == "pool" else f"test_k{k}"
    df.to_csv(out / f"benchmark_{tag}_per_table.csv", index=False)
    s.to_csv(out / f"benchmark_{tag}_summary.csv", index=False)
    n = int(s["tables"].iloc[0])
    print(f"benchmark {tag}: {n} tables, {df['model'].nunique()} models\n")
    wide = s.pivot(index="model", columns="metric", values="mean")[list(HIGHER)]
    wide = wide.sort_values("roc_auc", ascending=False).rename(index=NAMES)
    print(wide.round(3).to_string())
    print("\nmean rank (1 = best) and tables won, by ROC-AUC:")
    a = s[s.metric == "roc_auc"].sort_values("mean_rank")
    for _, x in a.iterrows():
        print(f"  {NAMES.get(x.model, x.model):28s} rank {x.mean_rank:.2f}  best on {x.best_on}/{n}  AUC {x['mean']:.3f} (95% {x.lo:.3f}-{x.hi:.3f})")


if __name__ == "__main__":
    main()
