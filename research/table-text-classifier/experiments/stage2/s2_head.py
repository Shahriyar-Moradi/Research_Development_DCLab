"""S2 (2026-12-09): a trained comparer on frozen base vectors. The question, arms and reading are in EXPERIMENTS.md
("S2"), written before any run.

    s2_head.py bundle                 # rows.parquet of the 809 clean training tables (first 200 rows) + s2_embed.py -> colab/S2
    s2_head.py choose                 # dev: H1 and H2 (three seeds averaged) against S1 base mean + logistic regression; the curve
    s2_head.py judge                  # selection, once: the arm chosen on dev against S1 base mean + logistic regression

Heads come home from Colab to exp/s2/heads/ (SHA-256 checked); dev and selection vectors are S1's (exp/s1/base/), made
on the Mac. Everything a head reads at prediction time comes from rows 1..50 of the table (k 50, as S1).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp as E  # noqa: E402
import stage2 as T  # noqa: E402

ROWS = 200
BUNDLE = E.COLAB / "S2"
import os
ENC = os.environ.get("S2_ENC", "base")                                    # S2b (2026-12-09): S2_ENC=dec1b S2_TAG=S2b
TAG = os.environ.get("S2_TAG", "S2")
HEADS = E.EXP / TAG.lower() / "heads"
CHOICE = E.EXP / TAG.lower() / "choice.json"
SEEDS = ("s0_all", "s1_all", "s2_all")
CURVE = {"t200": "s0_t200", "t400": "s0_t400", "all": "s0_all"}
REF = f"S1_{ENC}_mean_logreg"


def bundle() -> Path:
    import episodes as EP
    import sprint_data as SD
    tables = {t: o for t, _e, o in EP.training_tables(extra=True)}            # free licences, no selection/dev/test table
    df = pd.concat([pd.read_parquet(SD.SUPER), pd.read_parquet(SD.OUT / "superset_extra.parquet")], ignore_index=True)
    df = df[df["table"].isin(tables) & (df["order"] < ROWS)][["table", "order", "text", "task", "labels", "true"]]
    df = df.sort_values(["table", "order"]).reset_index(drop=True)
    BUNDLE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(BUNDLE / "rows.parquet", index=False)
    shutil.copy2(HERE / "s2_embed.py", BUNDLE / "s2_embed.py")
    for f in ("s2_colab.sh", "s2_train.py"):
        shutil.copy2(HERE / f, BUNDLE / f)
    files = ["rows.parquet", "s2_embed.py", "s2_colab.sh", "s2_train.py"]
    man = {"name": "S2", "made": T.now(), "rows": len(df), "tables": int(df["table"].nunique()),
           "origin": pd.Series(tables).loc[sorted(df["table"].unique())].str.split(":").str[0].value_counts().to_dict(),
           "sha256": {f: hashlib.sha256((BUNDLE / f).read_bytes()).hexdigest() for f in files},
           "holds": "training rows of clean (free-licence) training tables only; no selection, dev or test table row"}
    (BUNDLE / "manifest.json").write_text(json.dumps(man, indent=1))
    print({k: v for k, v in man.items() if k != "sha256"})
    return BUNDLE


def _heads() -> dict[str, dict]:
    import hashlib as _h
    import torch
    sums = dict(reversed(l.split("  ")) for l in (HEADS / "SHA256SUMS").read_text().splitlines())
    out = {}
    for f in sorted(HEADS.glob("*.pt")):
        if _h.sha256(f.read_bytes()).hexdigest() != sums.get(f.name):
            raise SystemExit(f"{f.name}: SHA-256 is not Colab's")
        out[f.stem] = torch.load(f, weights_only=False)
    return out


def _project(h: dict, X: "np.ndarray", mu: "np.ndarray") -> "np.ndarray":
    import numpy as np
    z = ((X - mu) / h["spread"].numpy()) @ h["W"].numpy().T
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)


def _arm(arm: str, hs: list[dict], X, y, k: int):
    """Scores for rows k.. of one table from rows ..k: H1 (centres, learned scale) or H2 (S1's logistic regression on the
    projected rows); the seeds' answers averaged."""
    import numpy as np
    import s1_probe as S1
    mu = X[:k].mean(0, keepdims=True)
    got = []
    for h in hs:
        z = _project(h, X, mu)
        if arm == "H1":
            c1 = z[:k][y[:k] == 1].mean(0); c0 = z[:k][y[:k] == 0].mean(0)
            c1, c0 = c1 / np.linalg.norm(c1), c0 / np.linalg.norm(c0)
            got.append(1 / (1 + np.exp(-(h["s"] * (z[k:] @ c1 - z[k:] @ c0) + h["b"]))))
        else:
            got.append(S1._predict("logreg", z[:k], y[:k], z[k:]))
    return np.mean(got, axis=0)


def _run(rid: str, role: str, arm: str, hs: list[dict]) -> float:
    import numpy as np
    import s1_probe as S1
    for t, _d, _info in E.tables(role):
        z = np.load(S1.OUT / ENC / f"{t.replace('/', '__')}.npz")
        E._put(rid, t, _arm(arm, hs, z["mean"], z["y"].astype(int), E.FIT), role, arm=arm, heads=[h.get("step") for h in hs])
    return float(E.scores(rid, role)["roc_auc"].mean())


def _ref(role: str) -> float:
    import numpy as np
    import s1_probe as S1
    if not all((E.EXP / "runs" / REF / role / f"{t.replace('/', '__')}.json").exists() for t, _d, _i in E.tables(role)):
        for t, _d, _info in E.tables(role):
            z = np.load(S1.OUT / ENC / f"{t.replace('/', '__')}.npz")
            y = z["y"].astype(int)
            E._put(REF, t, S1._predict("logreg", z["mean"][:E.FIT], y[:E.FIT], z["mean"][E.FIT:]), role, encoder=ENC, features="mean", head="logreg")
    return float(E.scores(REF, role)["roc_auc"].mean())


def choose() -> str:
    h = _heads()
    ref = _ref("dev")
    got = {arm: _run(f"{TAG}_{arm}", "dev", arm, [h[s] for s in SEEDS]) for arm in (("H1", "H2") if TAG == "S2" else ("H2",))}   # S2b: H2 fixed by its rule
    arm = max(got, key=got.get)
    curve = {n: _run(f"{TAG}_{arm}_{n}", "dev", arm, [h[r]]) for n, r in CURVE.items() if r in h}
    doc = {"dev": {f"S1 {ENC} mean + logreg": ref, **{f"{TAG}_{a}": v for a, v in got.items()}}, "chosen": arm, "curve_dev_seed0": curve, "made": T.now()}
    CHOICE.write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc, indent=1))
    return arm


def judge() -> None:
    import track1
    ch = json.loads(CHOICE.read_text())
    h = _heads()
    _ref("selection")
    _run(f"{TAG}_{ch['chosen']}", "selection", ch["chosen"], [h[s] for s in SEEDS])
    track1.compare("selection", REF, f"{TAG}_{ch['chosen']}")
    if TAG != "S2":
        track1.compare("selection", "S2_H2", f"{TAG}_{ch['chosen']}")
    for r in ("BC3", "random_forest@k50"):
        print(r, round(float(E.scores(r)["roc_auc"].mean()), 4))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["bundle"]:
        bundle()
    elif a[:1] == ["choose"]:
        choose()
    elif a[:1] == ["judge"]:
        judge()
    else:
        print(__doc__)
