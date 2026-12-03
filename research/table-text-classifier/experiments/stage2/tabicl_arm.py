"""TTC-005's tabular-foundation-model baseline: TabICLv2 on each unseen test table's k labelled rows (2026-12-04).

    training_records/training_bundle/round1/.venv-tabicl/bin/python research/table-text-classifier/experiments/stage2/tabicl_arm.py

Its own environment (tabicl 2.2.0, BSD 3-Clause; checkpoint tabicl-classifier-v2-20260212 from jingang/TabICL) so the
GLiNER training environment is not touched. It reads only what `stage2.py build` wrote (features and the pool's labels;
never `test_y.parquet`) and writes `pred/tabicl_<k>.json` beside the other arms. Added before any stage 2 model was
trained: published work (TabLLM 2023; "Typed Decision Models on Tabular Data" 2026) finds a tabular foundation model
is the method to beat at few labelled rows, so a pass against boosting alone would mislead.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "training_records" / "training_bundle" / "round1" / "runs" / "table_text" / "stage2"
KS = (50, 200, 1000)
SEED = 0


def main() -> None:
    from tabicl import TabICLClassifier
    sp = json.loads((RUN / "split.json").read_text())
    tests = json.loads((RUN / "manifest.json").read_text())["test_tables"]
    for n, t in enumerate(tests):
        d = RUN / "tests" / t.replace("/", "__")
        info = json.loads((d / "info.json").read_text())
        y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()
        F = pd.read_parquet(d / "features.parquet")
        pool, test = F.iloc[:info["pool"]], F.iloc[info["pool"]:]
        for k in KS:
            out = d / "pred" / f"tabicl_{k}.json"
            if out.exists() or k > len(y) or (k == 1000 and t not in sp["k1000_tables"]):
                continue
            t0 = time.monotonic()
            clf = TabICLClassifier(random_state=SEED)
            clf.fit(pool.iloc[:k], y[:k])
            p = clf.predict_proba(test)[:, list(clf.classes_).index(1)]
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps({"p": [float(x) for x in p], "seconds": round(time.monotonic() - t0, 2),
                                       "model": "TabICLv2 (tabicl 2.2.0, tabicl-classifier-v2-20260212)"}))
        print(f"tabicl {n + 1}/{len(tests)} {t}", flush=True)


if __name__ == "__main__":
    main()
