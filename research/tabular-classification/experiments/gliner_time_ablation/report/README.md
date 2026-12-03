# GLiNER time-feature comparison

**4 December 2026 · Development results**

Both datasets were evaluated on fixed cases. The same underlying fields and fit rows went to GLiNER and XGBoost in each variant. Each GLiNER adapter started from the same pinned base and trained independently. Scores below are ROC-AUC and average precision, respectively. Higher is better. The study protocol, source constraints and commands are in the [experiment guide](../README.md).

## Telco churn

The added field is tenure in months. The development sample is retrospective and lacks a prediction date. The fit pool contains 4,500 rows. Development has 500 rows, including 122 positives.

| Input | GLiNER base | GLiNER with LoRA | XGBoost |
|---|---:|---:|---:|
| Without explicit time | 0.622 / 0.311 | 0.854 / 0.604 | 0.869 / 0.678 |
| With explicit time | 0.636 / 0.318 | 0.499 / 0.244 | 0.871 / 0.685 |

| Matched comparison | AUC change | Paired 95% interval |
|---|---:|---:|
| Add time to base GLiNER | +0.015 | [+0.005, +0.024] |
| Add time to tuned GLiNER | -0.355 | [-0.388, -0.318] |
| Fine-tune without time | +0.232 | [+0.177, +0.284] |
| Fine-tune with time | -0.138 | [-0.187, -0.088] |
| Tuned GLiNER relative to XGBoost without time | -0.015 | [-0.034, +0.003] |
| Tuned GLiNER relative to XGBoost with time | -0.373 | [-0.406, -0.335] |

Resampling unit is row. [Telco churn metrics](telco/metrics.json)

**Score collapse.** The tuned arm using explicit time features scored 500 of 500 cases within 0.000001 of 0.5. The frozen model retained ranking signal on the same inputs. This is evidence of a failed fit under the recorded recipe. The effect of the time feature across recipes and seeds remains unmeasured.

## HyperAck order acceptance

The added fields are creation hour and weekday in UTC. The target is acceptance. The CSV has no promised and actual arrival times. The fit pool contains 7,104 rows. Development has 1,781 rows, including 819 positives.

| Input | GLiNER base | GLiNER with LoRA | XGBoost |
|---|---:|---:|---:|
| Without explicit time | 0.875 / 0.904 | 0.916 / 0.921 | 0.919 / 0.928 |
| With explicit time | 0.879 / 0.905 | 0.501 / 0.461 | 0.914 / 0.924 |

| Matched comparison | AUC change | Paired 95% interval |
|---|---:|---:|
| Add time to base GLiNER | +0.004 | [-0.004, +0.014] |
| Add time to tuned GLiNER | -0.415 | [-0.427, -0.402] |
| Fine-tune without time | +0.041 | [+0.028, +0.055] |
| Fine-tune with time | -0.378 | [-0.394, -0.362] |
| Tuned GLiNER relative to XGBoost without time | -0.003 | [-0.009, +0.004] |
| Tuned GLiNER relative to XGBoost with time | -0.413 | [-0.426, -0.398] |

Resampling unit is source order creation date. [HyperAck order acceptance metrics](hyperack/metrics.json)

**Score collapse.** The tuned arm using explicit time features scored 1,781 of 1,781 cases within 0.000001 of 0.5. The frozen model retained ranking signal on the same inputs. This is evidence of a failed fit under the recorded recipe. The effect of the time feature across recipes and seeds remains unmeasured.

## What the experiment supports

Fine-tuning improved ranking for both datasets without explicit time features. HyperAck came within 0.003 AUC of XGBoost on the same rows. The paired interval includes zero, so the study establishes neither a difference nor formal equivalence. The two temporal adapters failed to rank cases with this recipe. The untuned scores with time still ranked cases, so the failure merits a training-stability check before drawing conclusions about the features.

## Reproducibility

These are development measurements from a single adapter seed per arm. The reserved benchmark cases were kept out of scoring. Intervals quantify variation across the evaluated cases. They do not measure variation across seeds. The scorecard contains only aggregates. Row records, fitted adapters, redacted model-call receipts and the verified archive stay in the local workspace.
