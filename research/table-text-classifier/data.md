# Data

| Table | Source | Licence | Rows | SHA-256 |
|---|---|---|---:|---|
| subscription_churn | invented: `dclab_core.replicas.subscription_churn.generate(seed=0)` | ours | 3,000 | features hash in the run's `info.json` |
| delivery_late | invented: `dclab_core.replicas.delivery_time.generate(seed=0)`, late = `actual_minutes` > 35 | ours | 8,000 | features hash in the run's `info.json` |
| telco_churn | `data/project/telco/WA_Fn-UseC_-Telco-Customer-Churn.csv` (IBM sample data) | IBM sample, public | 7,043 | features hash in the run's `info.json` |
| bank_marketing | UCI 222 `bank-full.csv`, fetched 2026-12-03 into `data/downloads/tables/uci/bank_marketing/` | CC BY 4.0 | 45,211 | `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d` |

`data/public/bank_marketing` holds the same table with its words replaced by numbers (job 11, month 1): useless as
text, so the original file is used.

Stage 2's tables (TTC-002) are listed with their source, licence and SHA-256 in
`experiments/collect/results/TTC-002_catalog.json`; the files are in `data/downloads/tables/` (not committed).
