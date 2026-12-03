"""TTC-003: the owner's two real tables, Telco churn and HyperAck, with all their training rows (2026-12-03).

The owner asked to train on these two real tables and keep 20 % for validation and testing. Each table is split 80 %
train, 10 % validation (GLiNER's dev set; never used to pick between arms), 10 % test (read once, by ``score``). Telco
has no time column: a stratified random split (seed 0). HyperAck's rows arrive over time: oldest 80 % train, the next
10 % validation, the latest 10 % test. GLiNER trains on the whole 80 % (no 5,000-row cap), with the settings of TTC-001.

    PY=training_records/training_bundle/round1/.venv-train/bin/python
    $PY research/table-text-classifier/experiments/stage1/real.py prepare|trees|gliner-zero|gliner-ft|qwen|score

The same arms as TTC-001 (``gbm_small`` is dropped: GLiNER sees every training row here). HyperAck forbids
``final_customer_fare`` and ``final_biker_fare`` (known only after the outcome); the timestamps are used for the
split, not as features (``time_bucket`` and ``weekday`` carry the time of day and week).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1 as S  # noqa: E402

S.RUN = S.BUNDLE / "runs" / "table_text" / "real80"
RESULT = "TTC-003_real80.json"


def tables() -> dict[str, dict[str, Any]]:
    tel = pd.read_csv(S.ROOT / "data" / "project" / "telco" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    tel["TotalCharges"] = pd.to_numeric(tel["TotalCharges"], errors="coerce")
    tel["SeniorCitizen"] = tel["SeniorCitizen"].map({1: "Yes", 0: "No"})
    hy = pd.read_csv(S.ROOT / "data" / "project" / "hyperack" / "hyper_ackt-dataset.csv")
    return {
        "telco_churn": {
            "frame": tel.drop(columns=["customerID", "Churn"]), "y": (tel["Churn"] == "Yes").astype(int), "order": None, "split": "random",
            "task": "customer leaves", "labels": ("leaves", "stays"), "noun": "customer",
            "question": "Will this customer leave this month?",
            "source": "data/project/telco/WA_Fn-UseC_-Telco-Customer-Churn.csv (sha256 88be4b93...358a)"},
        "hyperack": {
            "frame": hy.drop(columns=["created_date", "first_created_at", "final_customer_fare", "final_biker_fare", "hyper_ack"]),
            "y": hy["hyper_ack"].astype(int), "order": pd.to_datetime(hy["first_created_at"]), "split": "time",
            "task": "order is hyper acknowledged", "labels": ("acknowledged", "not acknowledged"), "noun": "delivery order",
            "question": "Will this delivery order be hyper acknowledged?",
            "source": "data/project/hyperack/hyper_ackt-dataset.csv (sha256 93783415...766b)"},
    }


def split3(t: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(t["frame"])
    if t["split"] == "time":
        order = np.argsort(t["order"].to_numpy(), kind="stable")
        a, b = int(round(n * 0.8)), int(round(n * 0.9))
        return order[:a], order[a:b], order[b:]
    from sklearn.model_selection import train_test_split
    idx = np.arange(n)
    tr, rest = train_test_split(idx, test_size=0.2, random_state=S.SEED, stratify=t["y"])
    va, te = train_test_split(rest, test_size=0.5, random_state=S.SEED, stratify=t["y"].iloc[rest])
    return np.sort(tr), np.sort(va), np.sort(te)


def prepare() -> None:
    S.RUN.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"made": S.now(), "seed": S.SEED, "split": "80 train / 10 validation / 10 test", "tables": {}}
    for name, t in tables().items():
        folder = S.RUN / name
        folder.mkdir(exist_ok=True)
        tr, va, te = split3(t)
        X, y = t["frame"].reset_index(drop=True), t["y"].reset_index(drop=True)
        bands = S.fit_bands(X.iloc[tr])
        texts = [S.to_text(X.iloc[i], bands) for i in range(len(X))]
        pos, neg = t["labels"]

        def jsonl(path: Path, idx: np.ndarray) -> None:
            with open(path, "w") as f:
                for i in idx:
                    f.write(json.dumps({"input": texts[i], "output": {"classifications": [
                        {"task": t["task"], "labels": [pos, neg], "true_label": [pos if y.iloc[i] == 1 else neg]}]}}) + "\n")
        jsonl(folder / "gliner_train.jsonl", tr)
        jsonl(folder / "gliner_dev.jsonl", va)
        # trees and GLiNER train on `train`; `small_fit` and `small_dev` keep stage1's names
        (folder / "split.json").write_text(json.dumps({"train": tr.tolist(), "holdout": te.tolist(), "small_fit": tr.tolist(), "small_dev": va.tolist()}))
        X.to_parquet(folder / "features.parquet")
        pd.DataFrame({"text": texts}).to_parquet(folder / "texts.parquet")
        both = np.concatenate([tr, va])
        pd.DataFrame({"y": y.iloc[both].to_numpy()}, index=both).to_parquet(folder / "train_y.parquet")
        pd.DataFrame({"y": y.iloc[te].to_numpy()}, index=te).to_parquet(folder / "holdout_y.parquet")  # read only by score
        (folder / "bands.json").write_text(json.dumps(bands, indent=1))
        info = {k: t[k] for k in ("split", "task", "labels", "noun", "question", "source")}
        info.update(rows=len(X), features=list(X.columns), train=len(tr), validation=len(va), holdout=len(te),
                    positive_rate_train=float(y.iloc[tr].mean()), example_text=texts[int(tr[0])],
                    sha256_features=hashlib.sha256(pd.util.hash_pandas_object(X, index=True).values.tobytes()).hexdigest())
        (folder / "info.json").write_text(json.dumps(info, indent=1, default=str))
        manifest["tables"][name] = {k: info[k] for k in ("rows", "train", "validation", "holdout", "positive_rate_train", "split")}
        print(name, json.dumps(manifest["tables"][name]), "\n  e.g.", info["example_text"][:260], flush=True)
    (S.RUN / "manifest.json").write_text(json.dumps(manifest, indent=1))


def trees() -> None:
    S.trees()
    for name in json.loads((S.RUN / "manifest.json").read_text())["tables"]:
        (S.RUN / name / "pred" / "gbm_small.json").unlink(missing_ok=True)  # the same rows as gbm here


def score() -> None:
    orig = S.RESULTS
    S.RESULTS = S.RUN / "_score_tmp"
    S.GATE = {**S.GATE, "tables_needed": 2, "of_tables": 2}
    S.score()
    doc = json.loads((S.RESULTS / "TTC-001_stage1.json").read_text())
    doc.update(id="TTC-003", title="The owner's two real tables, 80 / 10 / 10, GLiNER on every training row",
               note="HyperAck's earlier champion (ROC-AUC 0.9455, research/tabular-classification) used another split: not comparable.")
    out = orig / RESULT
    if out.exists():
        raise SystemExit(f"{out} exists: the test rows were already scored once")
    out.write_text(json.dumps(doc, indent=1) + "\n")
    (S.RESULTS / "TTC-001_stage1.json").unlink()


if __name__ == "__main__":
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(S.BUNDLE / "hf"))
    cmd = sys.argv[1]
    {"prepare": prepare, "trees": trees, "gliner-zero": S.gliner_zero, "gliner-ft": lambda: S.gliner_ft(None), "qwen": S.qwen,
     "score": score}[cmd]()
