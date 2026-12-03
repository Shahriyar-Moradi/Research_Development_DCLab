"""TTC-001, stage 1: can GLiNER, reading each row as text, classify as well as gradient boosting?

Run with the training environment (it has gliner2, mlx-lm, pandas and scikit-learn), from the repository root:

    PY=training_records/training_bundle/round1/.venv-train/bin/python
    $PY research/table-text-classifier/experiments/stage1/stage1.py prepare
    $PY research/table-text-classifier/experiments/stage1/stage1.py trees
    $PY research/table-text-classifier/experiments/stage1/stage1.py gliner-zero
    $PY research/table-text-classifier/experiments/stage1/stage1.py gliner-ft [--table NAME]
    $PY research/table-text-classifier/experiments/stage1/stage1.py qwen
    $PY research/table-text-classifier/experiments/stage1/stage1.py score      # reads the holdout labels, once

The contract, the arms and the gate (TTC_GATE_v1) are in the track's README, written before any score. Everything a run
makes (splits, texts, predictions, models, timings) is kept under RUN (not committed); the score is written to
``results/TTC-001_stage1.json``. Every arm writes only predictions; the holdout's labels sit in their own file that
only ``score`` reads.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
BUNDLE = ROOT / "training_records" / "training_bundle" / "round1"
RUN = BUNDLE / "runs" / "table_text" / "stage1"
RESULTS = HERE / "results"
SEED = 0
CAP = 5000            # rows GLiNER (and gbm_small) train on
DEV_SHARE = 0.10      # of those, GLiNER's own dev set
UNSURE = (0.35, 0.65)  # gliner_qwen: Qwen is asked when GLiNER's probability is in this band
SHOTS = 16
GATE = {"name": "TTC_GATE_v1", "auc_gap_at_most": 0.02, "tables_needed": 3, "of_tables": 4, "bootstrap": 2000}
SETTINGS_V1 = {"use_lora": True, "lora_r": 16, "num_epochs": 3, "batch_size": 8, "encoder_lr": 1e-5, "task_lr": 5e-4, "seed": 42}
# v2 (2026-12-03, chosen on validation rows, before any test row was read): with v1 the training loss jumped to ~11 and
# stayed there on all four tables (the model then gives 0.5 to every row; Telco died before its first check). A Telco
# probe at task_lr 1e-4 stayed alive (validation loss 6.6-6.8, validation AUC 0.855 after 450 steps). Two epochs, a
# check every half epoch, the best checkpoint on validation loss kept. v1's models and predictions are kept in *_v1.
SETTINGS = {**SETTINGS_V1, "num_epochs": 2, "task_lr": 1e-4}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ the four tables
def tables() -> dict[str, dict[str, Any]]:
    """Each table with its target as 0/1, the features known at the prediction moment, and how it is split."""
    from dclab_core.replicas import delivery_time, subscription_churn

    out: dict[str, dict[str, Any]] = {}
    sub = subscription_churn.generate(seed=0).subscribers
    out["subscription_churn"] = {
        "frame": sub.drop(columns=["subscriber_id", "final_refund_amount", "signup_time", "churned"]),
        "y": (sub["churned"] == "yes").astype(int), "order": pd.to_datetime(sub["signup_time"]), "split": "time",
        "task": "subscriber cancels", "labels": ("cancels", "stays"), "noun": "subscriber",
        "question": "Will this subscriber cancel before the next renewal?", "source": "invented (dclab_core.replicas.subscription_churn, seed 0)"}
    d = delivery_time.generate(seed=0).orders
    t = pd.to_datetime(d["order_time"])
    feats = d.drop(columns=["order_id", "order_time", "restaurant_id", "delivered_at", "courier_rating", "actual_minutes"]).copy()
    feats.insert(0, "order_hour", t.dt.hour)
    feats.insert(1, "weekday", t.dt.day_name())
    out["delivery_late"] = {
        "frame": feats, "y": (d["actual_minutes"] > 35).astype(int), "order": t, "split": "time",
        "task": "order arrives late", "labels": ("late", "on time"), "noun": "order",
        "question": "Will this order take more than 35 minutes to arrive?", "source": "invented (dclab_core.replicas.delivery_time, seed 0)"}
    tel = pd.read_csv(ROOT / "data" / "project" / "telco" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    tel["TotalCharges"] = pd.to_numeric(tel["TotalCharges"], errors="coerce")
    tel["SeniorCitizen"] = tel["SeniorCitizen"].map({1: "Yes", 0: "No"})
    out["telco_churn"] = {
        "frame": tel.drop(columns=["customerID", "Churn"]), "y": (tel["Churn"] == "Yes").astype(int), "order": None, "split": "random",
        "task": "customer leaves", "labels": ("leaves", "stays"), "noun": "customer",
        "question": "Will this customer leave this month?", "source": "data/project/telco (IBM sample, public)"}
    # the original UCI file (data/public holds a copy with its words replaced by numbers, useless as text)
    bank = pd.read_csv(ROOT / "data" / "downloads" / "tables" / "uci" / "bank_marketing" / "bank-full.csv", sep=";")
    out["bank_marketing"] = {
        "frame": bank.drop(columns=["duration", "y"]), "y": (bank["y"] == "yes").astype(int), "order": None, "split": "random",
        "task": "client subscribes", "labels": ("subscribes", "declines"), "noun": "client",
        "question": "Will this client subscribe to the term deposit after the call?",
        "source": "UCI 222 bank-full.csv (sha256 d1513ec6...ed32d), data/downloads/tables/uci/bank_marketing"}
    return out


def split(t: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    n = len(t["frame"])
    if t["split"] == "time":
        order = np.argsort(t["order"].to_numpy(), kind="stable")
        cut = int(round(n * 0.75))
        return order[:cut], order[cut:]
    from sklearn.model_selection import train_test_split
    return tuple(train_test_split(np.arange(n), test_size=0.25, random_state=SEED, stratify=t["y"]))  # type: ignore[return-value]


# ------------------------------------------------------------------ a row as text
def numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def fit_bands(train: pd.DataFrame) -> dict[str, Any]:
    """Quintile edges per numeric column with more than 5 values, from the training rows only."""
    bands: dict[str, Any] = {}
    for c in train.columns:
        s = train[c]
        if numeric(s) and s.nunique(dropna=True) > 5:
            edges = np.unique(np.nanquantile(s.astype(float), [0.2, 0.4, 0.6, 0.8]))
            bands[c] = [float(e) for e in edges]
    return bands


WORDS5 = ("very low", "low", "middle", "high", "very high")


def band_word(v: float, edges: list[float]) -> str:
    i = int(np.searchsorted(edges, v, side="right"))
    if len(edges) == 4:
        return WORDS5[i]
    return ("low", "middle", "high", "very high", "very high")[min(i, 4)] if len(edges) >= 2 else ("low", "high")[min(i, 1)]


def short(v: float) -> str:
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.3g}"


def to_text(row: pd.Series, bands: dict[str, Any]) -> str:
    parts = []
    for c, v in row.items():
        name = str(c).replace("_", " ").replace("-", " ")
        if v is None or (isinstance(v, float) and math.isnan(v)) or (not isinstance(v, str) and pd.isna(v)):
            parts.append(f"{name}: unknown")
        elif c in bands:
            parts.append(f"{name}: {short(float(v))} ({band_word(float(v), bands[c])})")
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            parts.append(f"{name}: {short(float(v))}")
        else:
            parts.append(f"{name}: {v}")
    return "; ".join(parts)


# ------------------------------------------------------------------ prepare
def prepare() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"made": now(), "seed": SEED, "cap": CAP, "dev_share": DEV_SHARE, "gate": GATE, "tables": {}}
    for name, t in tables().items():
        folder = RUN / name
        folder.mkdir(exist_ok=True)
        tr, ho = split(t)
        X, y = t["frame"].reset_index(drop=True), t["y"].reset_index(drop=True)
        rng = np.random.default_rng(SEED)
        small = np.sort(rng.choice(tr, size=min(CAP, len(tr)), replace=False))
        n_dev = int(round(len(small) * DEV_SHARE))
        dev = np.sort(rng.choice(small, size=n_dev, replace=False))
        fit = np.setdiff1d(small, dev)
        bands = fit_bands(X.iloc[tr])
        texts = [to_text(X.iloc[i], bands) for i in range(len(X))]
        pos, neg = t["labels"]
        lab = lambda i: pos if y.iloc[i] == 1 else neg  # noqa: E731

        def jsonl(path: Path, idx: np.ndarray) -> None:
            with open(path, "w") as f:
                for i in idx:
                    f.write(json.dumps({"input": texts[i], "output": {"classifications": [
                        {"task": t["task"], "labels": [pos, neg], "true_label": [lab(i)]}]}}) + "\n")
        jsonl(folder / "gliner_train.jsonl", fit)
        jsonl(folder / "gliner_dev.jsonl", dev)
        idx = {"train": tr.tolist(), "holdout": ho.tolist(), "small_fit": fit.tolist(), "small_dev": dev.tolist()}
        (folder / "split.json").write_text(json.dumps(idx))
        X.to_parquet(folder / "features.parquet")
        pd.DataFrame({"text": texts}).to_parquet(folder / "texts.parquet")
        pd.DataFrame({"y": y.iloc[tr].to_numpy()}, index=tr).to_parquet(folder / "train_y.parquet")
        pd.DataFrame({"y": y.iloc[ho].to_numpy()}, index=ho).to_parquet(folder / "holdout_y.parquet")  # read only by score
        (folder / "bands.json").write_text(json.dumps(bands, indent=1))
        info = {k: t[k] for k in ("split", "task", "labels", "noun", "question", "source")}
        info.update(rows=len(X), features=list(X.columns), train=len(tr), holdout=len(ho), small_fit=len(fit), small_dev=len(dev),
                    positive_rate_train=float(y.iloc[tr].mean()), example_text=texts[int(tr[0])],
                    text_chars_mean=float(np.mean([len(s) for s in texts])),
                    sha256_features=hashlib.sha256(pd.util.hash_pandas_object(X, index=True).values.tobytes()).hexdigest())
        (folder / "info.json").write_text(json.dumps(info, indent=1, default=str))
        manifest["tables"][name] = {k: info[k] for k in ("rows", "train", "holdout", "small_fit", "small_dev", "positive_rate_train", "split")}
        print(name, json.dumps(manifest["tables"][name]), "\n  e.g.", info["example_text"][:240], flush=True)
    (RUN / "manifest.json").write_text(json.dumps(manifest, indent=1))


def load(name: str) -> tuple[dict[str, Any], pd.DataFrame, pd.Series, dict[str, list[int]], list[str]]:
    folder = RUN / name
    info = json.loads((folder / "info.json").read_text())
    X = pd.read_parquet(folder / "features.parquet")
    ty = pd.read_parquet(folder / "train_y.parquet")["y"]
    sp = json.loads((folder / "split.json").read_text())
    texts = pd.read_parquet(folder / "texts.parquet")["text"].tolist()
    return info, X, ty, sp, texts


def save_pred(name: str, arm: str, holdout: list[int], p: np.ndarray, extra: dict[str, Any]) -> None:
    out = RUN / name / "pred"
    out.mkdir(exist_ok=True)
    doc = {"arm": arm, "table": name, "made": now(), "rows": holdout, "p": [float(v) for v in p], **extra}
    (out / f"{arm}.json").write_text(json.dumps(doc))
    print(f"{name} {arm}: {len(p)} predictions, {extra.get('seconds')} s", flush=True)


# ------------------------------------------------------------------ trees
def trees() -> None:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    for name in json.loads((RUN / "manifest.json").read_text())["tables"]:
        info, X, ty, sp, _ = load(name)
        cats = [c for c in X.columns if not numeric(X[c])]
        Xc = X.copy()
        for c in cats:
            Xc[c] = Xc[c].astype(object).where(Xc[c].notna(), "missing").map(str).astype("category")
        nums = [c for c in X.columns if c not in cats]
        tr, ho = sp["train"], sp["holdout"]
        small = sp["small_fit"]
        y_of = lambda idx: ty.loc[idx].to_numpy()  # noqa: E731
        for arm, rows in (("gbm", tr), ("gbm_small", small)):
            t0 = time.monotonic()
            m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=SEED).fit(Xc.iloc[rows], y_of(rows))
            save_pred(name, arm, ho, m.predict_proba(Xc.iloc[ho])[:, 1], {"seconds": round(time.monotonic() - t0, 2), "train_rows": len(rows)})
        t0 = time.monotonic()
        pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
                                 ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cats)])
        Xs = X.copy()
        for c in cats:
            Xs[c] = Xs[c].astype(object).where(Xs[c].notna(), "missing").map(str)
        m = make_pipeline(pre, LogisticRegression(max_iter=3000)).fit(Xs.iloc[tr], y_of(tr))
        save_pred(name, "logistic", ho, m.predict_proba(Xs.iloc[ho])[:, 1], {"seconds": round(time.monotonic() - t0, 2), "train_rows": len(tr)})


# ------------------------------------------------------------------ GLiNER
def gliner_base() -> str:
    lock = json.loads((BUNDLE / "bases.lock.json").read_text())
    return lock["fastino/GLiNER2.5-Decide"]["path"]


def gliner_predict(model: Any, info: dict[str, Any], texts: list[str], rows: list[int]) -> np.ndarray:
    pos, neg = info["labels"]
    out = model.batch_classify_text([texts[i] for i in rows], {info["task"]: [pos, neg]}, batch_size=32, include_confidence=True)
    p = []
    for o in out:
        r = o[info["task"]]
        p.append(r["confidence"] if r["label"] == pos else 1.0 - r["confidence"])
    return np.array(p)


def gliner_zero() -> None:
    from gliner2 import GLiNER2
    model = GLiNER2.from_pretrained(gliner_base())
    for name in json.loads((RUN / "manifest.json").read_text())["tables"]:
        info, _, _, sp, texts = load(name)
        t0 = time.monotonic()
        p = gliner_predict(model, info, texts, sp["holdout"])
        save_pred(name, "gliner_zero", sp["holdout"], p, {"seconds": round(time.monotonic() - t0, 2), "base": "fastino/GLiNER2.5-Decide"})


def gliner_ft(only: str | None) -> None:
    from gliner2 import GLiNER2
    from gliner2.training import train_gliner2
    for name in json.loads((RUN / "manifest.json").read_text())["tables"]:
        if only and name != only:
            continue
        folder = RUN / name
        out = folder / "gliner_ft"
        info, _, _, sp, texts = load(name)
        run_file = folder / "gliner_ft_run.json"
        if (out / "best" / "adapter_model.safetensors").exists() and run_file.exists():
            train_s = json.loads(run_file.read_text())["seconds"]      # trained already: only predict
        else:
            t0 = time.monotonic()
            result = train_gliner2(gliner_base(), [str(folder / "gliner_train.jsonl")], output_dir=str(out), eval_data=[str(folder / "gliner_dev.jsonl")],
                                   num_workers=0, pin_memory=False, eval_strategy="steps", report_to_wandb=False,
                                   eval_steps=max(1, math.ceil(len(sp["small_fit"]) / SETTINGS["batch_size"] / 2)), **SETTINGS)
            train_s = round(time.monotonic() - t0, 1)
            run_file.write_text(json.dumps({"settings": SETTINGS, "seconds": train_s, "result": result}, indent=1, default=str))
        best = next((p for p in (out / "best", out / "final") if p.exists()), out)
        from peft import PeftModel
        model = PeftModel.from_pretrained(GLiNER2.from_pretrained(gliner_base()), str(best)).merge_and_unload()  # base + trained LoRA
        t1 = time.monotonic()
        p = gliner_predict(model, info, texts, sp["holdout"])
        dev_p = gliner_predict(model, info, texts, sp["small_dev"])
        (folder / "gliner_ft_dev.json").write_text(json.dumps({"rows": sp["small_dev"], "p": dev_p.tolist()}))
        save_pred(name, "gliner_ft", sp["holdout"], p, {"seconds": round(time.monotonic() - t1, 2), "train_seconds": train_s,
                                                       "model_dir": str(best.relative_to(ROOT)), "settings": SETTINGS})


# ------------------------------------------------------------------ Qwen behind GLiNER
def qwen() -> None:
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from mlx_lm.models.cache import make_prompt_cache

    from dclab_rnd.training.option_scoring import answer_text
    lock = json.loads((BUNDLE / "bases.lock.json").read_text())
    path = lock["Qwen/Qwen3-4B-Instruct-2507"]["path"]
    net, tok = mlx_load(path)
    # float32 (16 GB, fits this 64 GB Mac): the cached and the whole scores then differ only by rounding. (The first
    # mismatch, 2026-12-03, was the cached start running into the row text, fixed below; float32 is kept as a margin.)
    net.set_dtype(mx.float32)

    def ids(enc: Any) -> list[int]:
        return [int(t) for t in (enc["input_ids"] if hasattr(enc, "keys") else enc)]

    for name in json.loads((RUN / "manifest.json").read_text())["tables"]:
        info, _, ty, sp, texts = load(name)
        ft = json.loads((RUN / name / "pred" / "gliner_ft.json").read_text())
        p = np.array(ft["p"])
        unsure = [k for k, v in enumerate(p) if UNSURE[0] <= v <= UNSURE[1]]
        pos, neg = info["labels"]
        rng = np.random.default_rng(SEED)
        fit = np.array(sp["small_fit"])
        yfit = ty.loc[fit].to_numpy()
        shots = list(rng.choice(fit[yfit == 1], SHOTS // 2, replace=False)) + list(rng.choice(fit[yfit == 0], SHOTS // 2, replace=False))
        rng.shuffle(shots)
        examples = "\n".join(f"- {texts[i]} -> {pos if ty.loc[i] == 1 else neg}" for i in shots)
        system = (f"You classify one {info['noun']} at a time. {info['question']} Answer only with JSON "
                  f'{{"answer": "{pos}"}} or {{"answer": "{neg}"}}.\nSolved examples from the same table:\n{examples}')
        options = [pos, neg]

        def seqs(text: str) -> list[list[int]]:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
            return [ids(tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer_text(o)}], tokenize=True)) for o in options]

        # The cached start is the system prompt and the chat frame only: measured on two placeholder rows that differ in
        # their first character. (Measured on two real rows it ran into their shared first value, 2026-12-03, and scored
        # every other row on the wrong start.) Each row is still checked against it below.
        a, b = seqs("A"), seqs("Z")
        prefix = 0
        while prefix < min(len(a[0]), len(b[0])) - 1 and a[0][prefix] == b[0][prefix]:
            prefix += 1
        base = a[0][:prefix]
        cache = make_prompt_cache(net)
        net(mx.array([a[0][:prefix]]), cache=cache)
        mx.eval([c.state for c in cache])

        def full(s: list[list[int]], shared: int) -> list[float]:
            out = []
            for q in s:
                lg = net(mx.array([q[:-1]]))[0, shared - 1:, :].astype(mx.float32)
                lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                out.append(float(mx.take_along_axis(lp, mx.array(q[shared:])[:, None], axis=-1).sum()))
            return out

        def fast(s: list[list[int]]) -> list[float]:
            shared = 0
            while all(len(q) > shared + 1 for q in s) and len({q[shared] for q in s}) == 1:
                shared += 1
            out = []
            for q in s:
                for c in cache:
                    c.trim(c.offset - prefix)
                last = net(mx.array([q[prefix:shared]]), cache=cache)[0, -1].astype(mx.float32)
                last = last - mx.logsumexp(last)
                tail = q[shared:]
                total = last[tail[0]]
                if len(tail) > 1:
                    lg = net(mx.array([tail[:-1]]), cache=cache)[0].astype(mx.float32)
                    lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                    total = total + mx.take_along_axis(lg, mx.array(tail[1:])[:, None], axis=-1).sum()
                out.append(float(total))
            return out, shared

        t0 = time.monotonic()
        asked, checks, uncached = {}, [], 0
        check_only = int(os.environ.get("TTC_QWEN_CHECK_ONLY", "0"))   # N > 0: compare N rows a table with the whole scores, save nothing
        for n_done, k in enumerate(unsure[:check_only] if check_only else unsure):
            s = seqs(texts[sp["holdout"][k]])
            if any(q[:prefix] != base for q in s):          # this row does not start like the cache: score it whole
                shared = 0
                while all(len(q) > shared + 1 for q in s) and len({q[shared] for q in s}) == 1:
                    shared += 1
                lp, uncached = full(s, shared), uncached + 1
            else:
                lp, shared = fast(s)
            if n_done < 3 or check_only:
                ref = full(s, shared)
                checks.append({"fast": lp, "full": ref})
                if max(abs(x - y) for x, y in zip(lp, ref)) > 0.25:
                    raise SystemExit(f"{name}: the cached scores {lp} differ from the whole ones {ref}")
            m = max(lp)
            e = np.exp(np.array(lp) - m)
            asked[k] = float(e[0] / e.sum())
            if n_done % 100 == 0:
                print(f"{name} qwen: {n_done}/{len(unsure)} rows, {round(time.monotonic() - t0)} s", flush=True)
        if check_only:
            print(name, json.dumps({"prefix": prefix, "uncached": uncached, "max_diff": max((max(abs(x - y) for x, y in zip(c["fast"], c["full"])) for c in checks), default=None)}), flush=True)
            continue
        q = p.copy()
        for k, v in asked.items():
            q[k] = v
        save_pred(name, "gliner_qwen", sp["holdout"], q, {
            "seconds": round(time.monotonic() - t0, 2), "asked_qwen": len(unsure), "band": UNSURE, "shots": [int(i) for i in shots],
            "base": "Qwen/Qwen3-4B-Instruct-2507 (not tuned)", "system_prompt": system, "checks": checks,
            "cached_prefix_tokens": prefix, "scored_without_cache": uncached,
            "qwen_p": {str(sp["holdout"][k]): v for k, v in asked.items()}})


# ------------------------------------------------------------------ score (reads the holdout once)
def score() -> None:
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
    stamp = now()
    rng = np.random.default_rng(SEED)
    doc: dict[str, Any] = {"id": "TTC-001", "title": "Stage 1: text arms against the trees", "scored": stamp, "gate": GATE,
                           "primary_metric": "roc_auc", "tables": {}}
    passes = 0
    for name in json.loads((RUN / "manifest.json").read_text())["tables"]:
        info = json.loads((RUN / name / "info.json").read_text())
        hy = pd.read_parquet(RUN / name / "holdout_y.parquet")["y"]
        preds = {f.stem: json.loads(f.read_text()) for f in sorted((RUN / name / "pred").glob("*.json"))}
        y = hy.loc[preds["gbm"]["rows"]].to_numpy()
        draws = [rng.integers(0, len(y), len(y)) for _ in range(GATE["bootstrap"])]
        draws = [d for d in draws if 0 < y[d].sum() < len(d)]
        base = np.array(preds["gbm"]["p"])
        arms = {}
        for arm, pr in preds.items():
            assert pr["rows"] == preds["gbm"]["rows"], f"{name} {arm}: holdout rows differ"
            p = np.clip(np.array(pr["p"]), 1e-6, 1 - 1e-6)
            row = {"roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
                   "accuracy": accuracy_score(y, p >= 0.5), "log_loss": log_loss(y, p), "seconds": pr.get("seconds"),
                   "train_seconds": pr.get("train_seconds"), "asked_qwen": pr.get("asked_qwen")}
            row["f1_at_0.5"] = f1_score(y, p >= 0.5, zero_division=0)
            if arm != "gbm":
                diffs = [roc_auc_score(y[d], p[d]) - roc_auc_score(y[d], base[d]) for d in draws]
                row["auc_minus_gbm"] = row["roc_auc"] - roc_auc_score(y, base)
                row["auc_minus_gbm_95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
            if arm.startswith("gliner") and "logistic" in preds:
                lg = np.array(preds["logistic"]["p"])
                diffs = [roc_auc_score(y[d], p[d]) - roc_auc_score(y[d], lg[d]) for d in draws]
                row["auc_minus_logistic_95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
            dev_file = RUN / name / "gliner_ft_dev.json"
            if arm == "gliner_ft" and dev_file.exists():
                # the cut-off is chosen on GLiNER's dev rows (training rows), then applied once to the holdout
                dv = json.loads(dev_file.read_text())
                dy = pd.read_parquet(RUN / name / "train_y.parquet")["y"].loc[dv["rows"]].to_numpy()
                dp = np.array(dv["p"])
                cut = max(np.unique(dp), key=lambda c: f1_score(dy, dp >= c, zero_division=0))
                row.update(dev_cutoff=float(cut), f1_at_dev_cutoff=f1_score(y, p >= cut, zero_division=0),
                           precision_at_dev_cutoff=precision_score(y, p >= cut, zero_division=0),
                           recall_at_dev_cutoff=recall_score(y, p >= cut, zero_division=0),
                           accuracy_at_dev_cutoff=accuracy_score(y, p >= cut))
            arms[arm] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        text_arms = [a for a in ("gliner_ft", "gliner_qwen") if a in arms]
        best = max(text_arms, key=lambda a: arms[a]["roc_auc"]) if text_arms else None
        ok = best is not None and arms[best]["auc_minus_gbm"] >= -GATE["auc_gap_at_most"]
        passes += ok
        doc["tables"][name] = {"rows": info["rows"], "holdout": len(y), "positive_rate_holdout": round(float(y.mean()), 4),
                               "source": info["source"], "split": info["split"], "best_text_arm": best, "close_to_gbm": ok, "arms": arms}
    doc["tables_close"] = passes
    doc["gate_passed"] = passes >= GATE["tables_needed"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "TTC-001_stage1.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the holdout was already scored once; write a new experiment instead")
    out.write_text(json.dumps(doc, indent=1) + "\n")
    (RUN / "scored.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({n: {a: v["roc_auc"] for a, v in t["arms"].items()} for n, t in doc["tables"].items()}, indent=1))
    print("gate passed:", doc["gate_passed"], f"({passes} of {len(doc['tables'])} tables close)")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(BUNDLE / "hf"))
    cmd = sys.argv[1]
    only = sys.argv[sys.argv.index("--table") + 1] if "--table" in sys.argv else None
    {"prepare": prepare, "trees": trees, "gliner-zero": gliner_zero, "gliner-ft": lambda: gliner_ft(only), "qwen": qwen, "score": score}[cmd]()
