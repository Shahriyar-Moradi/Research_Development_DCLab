"""TTC-002: index the collected tables for stage 2 (which ones can train a cross-table classifier).

    .venv/bin/python research/table-text-classifier/experiments/collect/index.py

For every table under ``data/downloads/tables/<source>/<key>/`` it reads the main data file and finds: the target (the
source's own mark on OpenML; on Hugging Face and Kaggle a column named like an outcome, else the last column when it has
2 to 20 values), the task (binary or multiclass), rows, columns and class balance. It marks:

* ``test_copy``: the column names match a table DCLab tests on (Telco, bank marketing, HyperAck, the invented churn and
  delivery tables) closely enough (Jaccard 0.6 or more) that it must never train a model tested there;
* ``duplicate_of``: same column names and row count as a table indexed before it (OpenML first, then Hugging Face, then
  Kaggle);
* ``usable``: a target was found, 2 to 20 classes, at least 200 rows, 2 to 300 features, no test copy, no duplicate.

Only column names, counts and class shares are written (``results/TTC-002_index.json``); never a cell value.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
TABLES = ROOT / "data" / "downloads" / "tables"
OUT = Path(__file__).resolve().parent / "results" / "TTC-002_index.json"
NAMED = ("target", "label", "class", "y", "churn", "churned", "exited", "outcome", "default", "fraud", "is_fraud", "survived",
         "diagnosis", "income", "response", "result", "status", "attrition", "approved", "loan_status", "converted",
         "cancelled", "canceled", "is_canceled", "readmitted", "stroke", "heartdisease", "heart_disease", "diabetes", "spam")


def norm(c: Any) -> str:
    return "".join(ch for ch in str(c).lower() if ch.isalnum())


TESTS = {
    "telco": {"customerid", "gender", "seniorcitizen", "partner", "dependents", "tenure", "phoneservice", "multiplelines",
              "internetservice", "onlinesecurity", "onlinebackup", "deviceprotection", "techsupport", "streamingtv",
              "streamingmovies", "contract", "paperlessbilling", "paymentmethod", "monthlycharges", "totalcharges", "churn"},
    "bank_marketing": {"age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact", "day", "month",
                       "duration", "campaign", "pdays", "previous", "poutcome", "y"},
    "hyperack": {"createddate", "delivereycategoryid", "weekday", "firstcreatedat", "timebucket", "totaldistance", "sumproduct",
                 "sourcelatitude", "sourcelongitude", "destinationlatitude", "destinationlongitude", "finalcustomerfare",
                 "finalbikerfare", "firstcustomerfare", "hyperack"},
    "subscription_churn": {"subscriberid", "signuptime", "plan", "monthlyfee", "tenuremonths", "supportcalls", "latepayments",
                           "finalrefundamount", "churned"},
    "delivery_time": {"orderid", "ordertime", "restaurantid", "distancekm", "couriersonline", "weather", "basketitems",
                      "ordervalue", "deliveredat", "courierrating", "actualminutes"},
}


# Copies whose columns were renamed (OpenML often stores V1, V2, ...): caught by the dataset's name, or by the test
# table's row count with a close column count.
NAME_WORDS = {"telco": ("telco", "wafnusec"), "bank_marketing": ("bankmarketing", "bankfull", "bankadditional"),
              "hyperack": ("hyperack",)}
SHAPES = {"telco": ({7043, 7032}, range(19, 23)), "bank_marketing": ({45211, 4521, 41188, 4119}, range(15, 23))}


def renamed_copy(meta: dict[str, Any], rows: int, columns: int) -> str | None:
    name = norm(f"{meta.get('name', '')} {meta.get('key', '')}")
    for test, words in NAME_WORDS.items():
        if any(w in name for w in words):
            return test
    for test, (counts, widths) in SHAPES.items():
        if rows in counts and columns in widths:
            return test
    return None


def main_file(folder: Path) -> Path | None:
    files = [f for f in folder.iterdir() if f.suffix.lower() in (".parquet", ".csv")]
    if not files:
        return None
    train = [f for f in files if "train" in f.name.lower()]
    return max(train or files, key=lambda f: f.stat().st_size)


def read(f: Path, columns: list[str] | None = None, nrows: int | None = None) -> pd.DataFrame:
    if f.suffix.lower() == ".parquet":
        return pd.read_parquet(f, columns=columns)
    for sep in (",", ";", "\t"):
        try:
            d = pd.read_csv(f, usecols=columns, nrows=nrows, sep=sep, low_memory=False, encoding_errors="replace")
            if d.shape[1] > 1 or columns:
                return d
        except Exception:  # noqa: BLE001
            continue
    return pd.read_csv(f, usecols=columns, nrows=nrows, low_memory=False, encoding_errors="replace")


def count_rows(f: Path) -> int:
    if f.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(f).metadata.num_rows
    with open(f, "rb") as h:
        return max(sum(1 for _ in h) - 1, 0)


def index_one(meta: dict[str, Any], folder: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {k: meta.get(k) for k in ("source", "key", "name", "url", "licence")}
    f = main_file(folder)
    if f is None:
        return {**entry, "usable": False, "why": "no data file"}
    entry["file"] = f.name
    head = read(f, nrows=2000)
    cols = list(head.columns)
    entry.update(columns=len(cols), rows=count_rows(f))
    target, how = None, None
    if meta.get("target") and str(meta["target"]).split(",")[0] in cols:
        target, how = str(meta["target"]).split(",")[0], "source"
    else:
        named = [c for c in cols if norm(c) in {norm(n) for n in NAMED}]
        if named:
            target, how = named[-1], "named"
        elif cols and 2 <= head[cols[-1]].nunique(dropna=True) <= 20:
            target, how = cols[-1], "last_column"
    entry.update(target=target, target_from=how)
    names = {norm(c) for c in cols}
    best = max(((t, len(names & s) / len(names | s)) for t, s in TESTS.items()), key=lambda x: x[1])
    entry["test_copy"] = best[0] if best[1] >= 0.6 else renamed_copy(meta, entry["rows"], len(cols))
    entry["signature"] = "|".join(sorted(names)) + f"#{entry['rows']}"
    if target is None:
        return {**entry, "usable": False, "why": "no target found"}
    y = read(f, columns=[target])[target]
    k = int(y.nunique(dropna=True))
    shares = y.value_counts(normalize=True, dropna=True)
    entry.update(classes=k, task="binary" if k == 2 else "multiclass" if 2 < k <= 20 else "not classification",
                 minority_share=round(float(shares.min()), 4) if k else None, target_missing=round(float(y.isna().mean()), 4))
    why = []
    if not 2 <= k <= 20:
        why.append(f"{k} classes")
    if entry["rows"] < 200:
        why.append("under 200 rows")
    if not 3 <= len(cols) <= 301:
        why.append(f"{len(cols) - 1} features")
    if entry["test_copy"]:
        why.append(f"copy of a test table ({entry['test_copy']})")
    entry.update(usable=not why, why="; ".join(why) or None)
    return entry


def main() -> None:
    rows, seen = [], {}
    metas = sorted(TABLES.glob("*/*/meta.json"), key=lambda p: (("openml", "uci", "hf", "kaggle").index(p.parts[-3]) if p.parts[-3] in ("openml", "uci", "hf", "kaggle") else 9, p.parent.name))
    for i, m in enumerate(metas):
        meta = json.loads(m.read_text())
        meta.setdefault("source", m.parts[-3])
        meta.setdefault("key", m.parent.name)
        try:
            e = index_one(meta, m.parent)
        except Exception as ex:  # noqa: BLE001
            e = {k: meta.get(k) for k in ("source", "key", "name")} | {"usable": False, "why": f"read error: {type(ex).__name__}"}
        sig = e.pop("signature", None)
        if sig and sig in seen:
            e.update(duplicate_of=seen[sig], usable=False, why=((e.get("why") or "") + "; duplicate").strip("; "))
        elif sig:
            seen[sig] = f"{e['source']}/{e['key']}"
        rows.append(e)
        if (i + 1) % 200 == 0:
            print(f"indexed {i + 1}/{len(metas)}", flush=True)
    usable = [r for r in rows if r.get("usable")]
    doc = {"id": "TTC-002", "tables": len(rows), "usable": len(usable),
           "usable_by_source": {s: sum(r["source"] == s for r in usable) for s in ("openml", "uci", "hf", "kaggle")},
           "usable_by_task": {t: sum(r.get("task") == t for r in usable) for t in ("binary", "multiclass")},
           "usable_rows": int(sum(r["rows"] for r in usable)),
           "test_copies": sum(1 for r in rows if r.get("test_copy")), "duplicates": sum(1 for r in rows if r.get("duplicate_of")),
           "targets_guessed": sum(1 for r in usable if r.get("target_from") in ("named", "last_column")), "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
