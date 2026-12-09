"""S4 (2026-12-09; rule in EXPERIMENTS.md "S4", fixed before any score): the row's numbers beside the reader's vector.

    s4_numbers.py run READER ARM [--role dev]     # READER: an s1 encoder folder (base, D1@checkpoint-4233); ARM: full|pca16; --forest: S4f
Rows 1..50 teach, 51..250 are scored (the k = 50 window, as every S1 run). Everything is fit on rows 1..50 only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp as E  # noqa: E402
import s1_probe as S1  # noqa: E402


def numbers(F: pd.DataFrame, k: int) -> np.ndarray:
    """trees_fit_predict's one-hot matrix (categories one-hot, numbers imputed and scaled), fit on rows 1..k."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    F = F.copy()
    num = [c for c in F.columns if pd.to_numeric(F[c], errors="coerce").notna().mean() >= 0.95 and F[c].notna().any()]
    cat = [c for c in F.columns if c not in num]
    for c in num:
        F[c] = pd.to_numeric(F[c], errors="coerce")
    for c in cat:
        F[c] = F[c].astype(object).where(F[c].notna(), "missing").map(str)
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                            ("n", make_pipeline(SimpleImputer(), StandardScaler()), num)])
    ct.fit(F.iloc[:k])
    return np.asarray(ct.transform(F), dtype=np.float64)


def run(reader: str, arm: str, role: str, head: str = "logreg") -> str:
    from sklearn.decomposition import PCA
    rid = f"S4{'f' if head == 'forest' else ''}_{reader.replace('@', '-')}_{arm}"
    k = E.FIT
    for t, d, info in E.tables(role):
        z = np.load(S1.OUT / reader / f"{t.replace('/', '__')}.npz")
        y = z["y"].astype(int)
        n = len(y)
        F = pd.read_parquet(d / "features.parquet").iloc[:n]
        yy = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[:n].astype(int)
        if not np.array_equal(y, yy):
            raise RuntimeError(f"{t}: the vectors' labels differ from the pool's")
        V = z["mean"].astype(np.float64)
        if arm == "pca16":
            V = PCA(n_components=min(16, k - 1), random_state=0).fit(V[:k]).transform(V)
        X = np.hstack([numbers(F, k), V])
        if head == "forest":                                        # S4f: stage 2's own forest, the components as extra columns
            if len(set(y[:k])) < 2:
                p = np.full(n - k, 0.5)
            else:
                G = F.reset_index(drop=True).assign(**{f"_v{i}": V[:, i] for i in range(V.shape[1])})
                p = E.T.trees_fit_predict(G.iloc[:k], y[:k], G.iloc[k:])["random_forest"]
        else:
            p = S1._predict("logreg", X[:k], y[:k], X[k:])
        E._put(rid, t, p, role, reader=reader, arm=arm, head=head, rule="S4 (2026-12-09)")
    return rid


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        print(run(a[1], a[2], a[a.index("--role") + 1] if "--role" in a else "dev", "forest" if "--forest" in a else "logreg"))
    else:
        print(__doc__)
