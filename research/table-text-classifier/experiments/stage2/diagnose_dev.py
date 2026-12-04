"""Stage 2 diagnosis on validation rows only (never a test row): does the cross model rank rows inside a table
better than the base model? The 990 validation rows are 10 unseen rows from each of 99 training tables, written in
table order. AUC is computed inside each binary table and pooled over the tables' pairs (a stratified AUC), so a
model that only knows each table's base rate scores 0.5.

    $PY .../stage2/diagnose_dev.py [--device cpu|mps]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2 as T  # noqa: E402


def stratified_auc(groups: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, int]:
    good = pairs = 0.0
    for y, p in groups:
        pos, neg = p[y == 1], p[y == 0]
        if len(pos) and len(neg):
            d = pos[:, None] - neg[None, :]
            good += (d > 0).sum() + 0.5 * (d == 0).sum()
            pairs += d.size
    return (good / pairs if pairs else float("nan")), int(pairs)


def main() -> None:
    dev = "mps" if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "mps" else "cpu"
    rows = [json.loads(x) for x in (T.RUN / "dev_fit.jsonl").read_text().splitlines() if x.strip()]
    tables = [rows[i:i + T.DEV_PER] for i in range(0, len(rows), T.DEV_PER)]
    binary = [t for t in tables if len(t[0]["output"]["classifications"][0]["labels"]) == 2]
    out = {"rows": len(rows), "tables": len(tables), "binary_tables": len(binary), "device": dev}
    for arm, start in (("base", T.S.gliner_base()), ("cross", T.merged())):
        model = T.load(start, dev=dev)
        groups, per = [], []
        for t in binary:
            c = t[0]["output"]["classifications"][0]
            info = {"task": c["task"], "labels": c["labels"], "positive": c["labels"][1]}
            p = T.gliner_p(model, info, [r["input"] for r in t])
            y = np.array([r["output"]["classifications"][0]["true_label"][0] == info["positive"] for r in t], int)
            groups.append((y, p))
            per.append({"task": c["task"], "spread": round(float(np.ptp(p)), 4)})
        auc, pairs = stratified_auc(groups)
        out[arm] = {"stratified_auc": round(auc, 4), "pairs": pairs,
                    "median_spread_in_table": round(float(np.median([x["spread"] for x in per])), 4),
                    "tables_spread_under_0.01": sum(x["spread"] < 0.01 for x in per)}
        print(arm, out[arm], flush=True)
        del model
    (T.RUN / "diagnose_dev.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
