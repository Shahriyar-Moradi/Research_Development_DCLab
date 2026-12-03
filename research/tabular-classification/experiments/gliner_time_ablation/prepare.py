"""Run from the DCLab repository root. Uses byte-identical repository mirrors, on development rows only."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

OUT = Path(os.environ.get("DCLAB_GLINER_DATA", "data/downloads/gliner_attachment_pilot_v1"))
OUT.mkdir(parents=True, exist_ok=True)
TELCO = Path("data/project/telco/WA_Fn-UseC_-Telco-Customer-Churn.csv")
ORDERS = Path("data/project/hyperack/hyper_ackt-dataset.csv")
TIME_FIELDS = {"telco": {"tenure"}, "hyperack": {"created_hour_utc", "created_weekday_utc"}}


def measure(name, source, features, labels, classes, task, fit, dev):
    assert len(set(fit) & set(dev)) == 0

    def baseline(columns, variant):
        numeric = features[columns].select_dtypes(include="number").columns.tolist()
        categorical = sorted(set(columns) - set(numeric))
        encoder = ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore"), categorical),
                                     ("numeric", "passthrough", numeric)])
        train_matrix = encoder.fit_transform(features.loc[fit, columns])
        dev_matrix = encoder.transform(features.loc[dev, columns])
        model = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, n_jobs=2, random_state=42)
        model.fit(train_matrix, labels.loc[fit])
        scores = model.predict_proba(dev_matrix)[:, 1]
        (OUT / f"{name}_xgboost_{variant}.json").write_text(json.dumps(scores.tolist()))
        return {"auc": roc_auc_score(labels.loc[dev], scores), "ap": average_precision_score(labels.loc[dev], scores)}

    all_columns = list(features.columns)
    without_time = [column for column in all_columns if column not in TIME_FIELDS[name]]
    row_ids = {"fit": list(map(int, fit)), "dev": list(map(int, dev))}
    (OUT / f"{name}_split.json").write_text(json.dumps(row_ids))
    results = {"without_time": baseline(without_time, "without_time"),
               "with_time": baseline(all_columns, "with_time")}
    for part, rows in [("fit", fit), ("dev", dev)]:
        path = OUT / (name + "_" + part + ".jsonl")
        with path.open("w") as f:
            for idx, row in features.loc[rows].iterrows():
                text = "; ".join(f"{k}: {v if pd.notna(v) else 'unknown'}" for k, v in row.items())
                classification = {"task": task, "labels": classes, "true_label": [classes[int(labels.loc[idx])]]}
                f.write(json.dumps({"input": text, "output": {"classifications": [classification]}}) + "\n")
        with path.open() as f:
            assert sum(1 for line in f if json.loads(line)["input"]) == len(rows)
    return dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), fields=list(features.columns),
                fit_rows=len(fit), dev_rows=len(dev), dev_positives=int(labels.loc[dev].sum()),
                baseline=results,
                prevalence=labels.loc[dev].mean())


tel = pd.read_csv(TELCO)
tel["TotalCharges"] = pd.to_numeric(tel.TotalCharges, errors="coerce")
indices = np.arange(len(tel))
pool, reserved = train_test_split(indices, test_size=0.25, random_state=0, stratify=tel.Churn.eq("Yes"))
rng = np.random.default_rng(0)
small = np.sort(rng.choice(pool, size=min(5000, len(pool)), replace=False))
dev = np.sort(rng.choice(small, size=round(0.1 * len(small)), replace=False))
fit = np.setdiff1d(small, dev)
assert not (set(np.concatenate([fit, dev])) & set(reserved)) and tel.customerID.is_unique
summary = {"telco":measure("telco",TELCO,tel.drop(columns=["Churn","customerID"]),tel.Churn.eq("Yes").astype(int),
                          ["stays","leaves"],"customer leaves in the source snapshot",fit,dev)}
orders = pd.read_csv(ORDERS)
split_path = "research/tabular-classification/experiments/hyperack_exp/results/split_indices.npz"
with np.load(split_path) as split_file:
    pool = np.sort(split_file["train_ids"])
    assert not set(pool)&set(split_file["test_ids"])
dates = pd.to_datetime(orders.loc[pool,"created_date"],format="%m/%d/%Y")
cut = dates.sort_values().iloc[int(0.8*len(dates))]
fit, dev = dates.index[dates<cut], dates.index[dates>=cut]
fields = ["deliverey_category_id","total_distance","sum_product","first_customer_fare"]
x = orders[fields].copy()
x["deliverey_category_id"] = x["deliverey_category_id"].astype(str)
stamp = pd.to_datetime(orders.first_created_at,utc=True)
x["created_hour_utc"] = stamp.dt.hour
x["created_weekday_utc"] = stamp.dt.dayofweek
assert dates.loc[fit].max()<dates.loc[dev].min()
summary["hyperack"] = measure("hyperack",ORDERS,x,orders.hyper_ack,["not accepted","accepted"],
                              "order accepted before dispatch workflow completes",fit,dev)
summary["hyperack"]["dev_start_date"] = str(cut.date())
(OUT / "hyperack_dev_groups.json").write_text(json.dumps(
    dates.loc[dev].dt.strftime("%Y-%m-%d").tolist()
))
(OUT/"metrics.json").write_text(json.dumps(summary,indent=2))
print(json.dumps({k:{i:v for i,v in m.items() if i not in ("fields","source_sha256")} for k,m in summary.items()},indent=2))
