"""S1 (2026-12-08): the reader + comparer probe. The question, the arms and the reading are in EXPERIMENTS.md
("S1: reader + comparer"), written before any run.

A GLiNER reads every row once, with no tuning, and gives two vectors a row:
  cls   the two label vectors its own answer head reads (2 x 1024, in the order of the table's labels)
  mean  the mean of the encoder's last layer over every token (1024)
A small comparer is then fit on rows 1..50's vectors and predicts rows 51..250: never a test row, no weight changed.

    s1_probe.py embed ENCODER [--role dev]  # base | cross | g2: vectors of rows 1..250 of the 55 selection (or 23 dev) tables
    s1_probe.py heads ENCODER      # logistic regression, nearest neighbours and class centres on them (CPU); saved runs
    s1_probe.py report             # every arm's ROC-AUC beside the references
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp as E  # noqa: E402
import stage2 as T  # noqa: E402

OUT = E.EXP / "s1"
ENCODERS = {"base": lambda: T.S.gliner_base(), "cross": lambda: T.merged(),
            "g2": lambda: E.colab_model("big1_plain/part2_final")}
FEATURES = ("cls", "mean", "both")
HEADS = ("logreg", "knn", "proto")


def rid(enc: str, feat: str, head: str) -> str:
    return f"S1_{enc}_{feat}_{head}"


def embed(enc: str, limit: int = 0, role: str = "selection") -> None:
    """One forward pass a row (batch 1, so a row's vectors can't be mixed with another's): the answer head's input and
    the encoder's mean, with the untuned P(yes) beside them as a check that the hooks saw the same rows."""
    import torch
    dev = T.device() if os.environ.get("TTC_DEVICE") != "cpu" else "cpu"
    if "~" in enc:                                                  # an average of a D run's copies: RUN~avg_all (d_score.py avg)
        run, name = enc.split("~", 1)
        m = T.load(str(E.EXP / "vast" / "d" / "mac_merged" / run / name), dev=dev)
    elif enc == "dec1b":                                            # GLiNER2.5-Decide-1B (rule "1B", 2026-12-09), pinned
        from huggingface_hub import snapshot_download
        m = T.load(snapshot_download("fastino/GLiNER2.5-Decide-1B", revision="da610f69e987dcba7f3df3085c1e47c3c8888d58"), dev=dev)
    elif "@" in enc:                                                  # a D adapter brought home from Vast: RUN@checkpoint-N | RUN@final
        run, copy = enc.split("@", 1)
        if run in ("E1", "E1b", "E2"):                                       # E runs are adapters on the 1B (rules 'E1', 'E2')
            from huggingface_hub import snapshot_download
            base = snapshot_download("fastino/GLiNER2.5-Decide-1B", revision="da610f69e987dcba7f3df3085c1e47c3c8888d58")
        else:
            base = T.S.gliner_base()
        m = T.load(base, E.EXP / "vast" / "d" / "out" / run / copy, dev=dev)
    else:
        m = T.load(ENCODERS[enc](), dev=dev)
    got: dict[str, list[np.ndarray]] = {"cls": [], "mean": [], "logit": []}

    def before_head(_mod: Any, args: tuple) -> None:
        got["cls"].append(args[0].detach().float().cpu().numpy().reshape(-1))

    def after_head(_mod: Any, _args: tuple, out: Any) -> None:
        got["logit"].append(out.detach().float().cpu().numpy().reshape(-1))

    def after_encoder(_mod: Any, _args: tuple, kwargs: dict, out: Any) -> None:
        h = out.last_hidden_state
        mask = kwargs["attention_mask"].unsqueeze(-1).to(h.dtype)
        got["mean"].extend(((h * mask).sum(1) / mask.sum(1)).detach().float().cpu().numpy())

    hooks = [m.classifier.register_forward_pre_hook(before_head), m.classifier.register_forward_hook(after_head),
             m.encoder.register_forward_hook(after_encoder, with_kwargs=True)]
    done = 0
    for t, d, info in E.tables(role):
        f = OUT / enc / f"{t.replace('/', '__')}.npz"
        if f.exists():
            continue
        if len(info["labels"]) != 2:
            raise ValueError(f"{t}: not a yes/no table")
        y, texts = E.check_rows(d, info)
        for k in got:
            got[k].clear()
        with torch.no_grad():                                       # (until 2026-12-09 a batch-32 pass made p first: slow on MPS, same answers)
            out = m.batch_classify_text(texts, {info["task"]: info["labels"]}, batch_size=1, include_confidence=True)
        p = np.array([o[info["task"]]["confidence"] if o[info["task"]]["label"] == info["positive"] else 1.0 - o[info["task"]]["confidence"] for o in out])
        n = len(texts)
        if not (len(got["cls"]) == len(got["mean"]) == len(got["logit"]) == n):
            raise RuntimeError(f"{t}: {len(got['cls'])} head calls and {len(got['mean'])} encoder rows for {n} rows")
        pos = info["labels"].index(info["positive"])
        logit = np.stack(got["logit"])
        # the hooks' own answer (which label's logit is larger) must be the answer the model returned, row by row
        mine = [info["labels"][int(np.argmax(z))] for z in logit]
        theirs = [o[info["task"]]["label"] for o in out]
        # an exact tie (the two logits within 1e-4: confidence 0.5) may go either way; it says nothing about the hooks
        # (2026-12-09: D3a checkpoint-986 gave ties on openml/930, logits 0.037099 against 0.037100)
        tie = np.abs(logit[:, 0] - logit[:, 1]) < 1e-4
        bad = sum(a != b and not tt for a, b, tt in zip(mine, theirs, tie))
        if bad:
            raise RuntimeError(f"{t}: the captured logits disagree with the model's labels on {bad} rows")
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, cls=np.stack(got["cls"]).astype(np.float32), mean=np.stack(got["mean"]).astype(np.float32),
                            margin=(logit[:, pos] - logit[:, 1 - pos]).astype(np.float32), p_batch32=p.astype(np.float32), y=y)
        print(f"embed {enc} {t}: {n} rows", flush=True)
        done += 1
        if limit and done >= limit:
            break
    for h in hooks:
        h.remove()


def _features(z: Any, feat: str) -> np.ndarray:
    return z["cls"] if feat == "cls" else z["mean"] if feat == "mean" else np.hstack([z["cls"], z["mean"]])


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def _predict(head: str, A: np.ndarray, y: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Scores for B's rows from A's labelled rows (higher = more 'yes'). Everything is fit on A only."""
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler
    if len(set(y)) < 2:
        return np.full(len(B), 0.5)
    sc = StandardScaler().fit(A)
    A, B = sc.transform(A), sc.transform(B)
    if head == "logreg":
        folds = int(min(5, np.bincount(y).min()))
        if folds >= 2:
            model = LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 1e-1, 1.0], cv=folds, scoring="neg_log_loss", max_iter=2000)
        else:
            model = LogisticRegression(C=1e-2, max_iter=2000)
        return model.fit(A, y).predict_proba(B)[:, 1]
    A, B = _unit(A), _unit(B)
    if head == "proto":                                             # closer to the 'yes' centre than to the 'no' centre
        c1, c0 = _unit(A[y == 1].mean(0, keepdims=True)), _unit(A[y == 0].mean(0, keepdims=True))
        return (B @ c1.T - B @ c0.T).ravel()
    sim = B @ A.T                                                   # knn: the 5 most similar labelled rows, weighted by similarity
    idx = np.argsort(-sim, axis=1)[:, :5]
    w = np.clip(np.take_along_axis(sim, idx, 1), 1e-6, None)
    return (w * y[idx]).sum(1) / w.sum(1)


def heads(enc: str, role: str = "selection") -> None:
    for t, d, info in E.tables(role):
        f = OUT / enc / f"{t.replace('/', '__')}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f}: run `embed {enc}` first")
        z = np.load(f)
        y = z["y"].astype(int)
        k = E.FIT
        E._put(f"S1_{enc}_zeroshot", t, z["margin"][k:], role, note="the encoder's own untuned answer: no label read")
        for feat in FEATURES:
            X = _features(z, feat)
            for head in HEADS:
                E._put(rid(enc, feat, head), t, _predict(head, X[:k], y[:k], X[k:]), role, encoder=enc, features=feat, head=head)
        print(f"heads {enc} {t}", flush=True)


def report() -> None:
    import pandas as pd
    refs = ["BC3", "random_forest@k50", "logistic@k50"]
    rows = []
    for r in refs + [f"S1_{e}_zeroshot" for e in ENCODERS] + [rid(e, f, h) for e in ENCODERS for f in FEATURES for h in HEADS]:
        if not (E.EXP / "runs" / r / "selection").exists():
            continue
        s = E.scores(r)
        rows.append({"run": r, "tables": len(s), "roc_auc": s["roc_auc"].mean(), "pr_auc": s["pr_auc"].mean()})
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    for e in ENCODERS:
        best = max((r for r in (rid(e, f, h) for f in FEATURES for h in HEADS) if (E.EXP / "runs" / r / "selection").exists()),
                   key=lambda r: E.scores(r)["roc_auc"].mean(), default=None)
        if best:
            E.compare("BC3", best)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["embed"]:
        embed(a[1], int(a[a.index("--limit") + 1]) if "--limit" in a else 0, a[a.index("--role") + 1] if "--role" in a else "selection")
    elif a[:1] == ["heads"]:
        heads(a[1])
    elif a[:1] == ["report"]:
        report()
    else:
        print(__doc__)
