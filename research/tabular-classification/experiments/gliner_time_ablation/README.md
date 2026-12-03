# GLiNER2.5-Decide with and without time features

[Open the result tables and uncertainty intervals](report/README.md).

This development experiment tests an untuned GLiNER2.5-Decide checkpoint and separate LoRA adapters on two attached datasets. Each comparison uses the same rows and removes only the declared temporal inputs. The XGBoost baseline uses the same typed features and fit budget. There are no Qwen calls.

| Case | What the label measures | Without time | Added in the time variant |
|---|---|---|---|
| Telco | Churn in the source snapshot | Customer and service attributes plus charges | Reported tenure in months |
| HyperAck | Order acceptance | Category, distance, order size and first quoted fare | UTC creation hour and weekday |

Telco has no dated prediction cutoff and no verified forward window. Its totals and service attributes remain in both variants, so the experiment measures the incremental effect of the explicit tenure field. HyperAck retains a chronological fit/dev split within the existing development pool. The file has neither promised nor actual arrival times, so the outcome is dispatch acceptance. Post-outcome final customer and biker fares, precise coordinates and raw timestamps are excluded from both arms.

## Reproduce the measurement

Run from the repository root. The preparation environment needs pandas, scikit-learn and XGBoost. For GLiNER use the Round 1 training environment with GLiNER2 2.1.0, PEFT 0.21.2, Accelerate 1.15.0 and the locally pinned `fastino/GLiNER2.5-Decide` in the Round 1 base lock. The checkpoint revision is `9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90`. Confirm the bundle lock resolves to that snapshot locally. The two experiment inputs were byte-identical to the repository CSVs.

```bash
.venv/bin/python research/tabular-classification/experiments/gliner_time_ablation/prepare.py
PYTHONPATH=. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  training_records/training_bundle/round1/.venv-train/bin/python \
  research/tabular-classification/experiments/gliner_time_ablation/run.py MY_NEW_RUN --task telco
PYTHONPATH=. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 \
  training_records/training_bundle/round1/.venv-train/bin/python \
  research/tabular-classification/experiments/gliner_time_ablation/run.py MY_NEW_RUN --task hyperack --device mps
.venv/bin/python research/tabular-classification/experiments/gliner_time_ablation/summarize.py \
  MY_NEW_RUN --out data/downloads/gliner_attachment_pilot_v1/MY_NEW_RUN_summary
```

Use a new run name for new inputs or recipes. Run subsets using `--task telco|hyperack` and `--mode without_time|with_time`. For a small smoke, supply both `--fit-rows` and `--dev-rows` under a separate run name. The full runs use one epoch, batch eight, seed 42 and rank 16. Both Telco adapters trained on CPU. Both HyperAck adapters trained through the same opt-in Metal device override. Inference used CPU for every arm. The trainer drops a partial last batch, so the Telco fit pool has 4,500 rows and an epoch processes 4,496. HyperAck processes all 7,104 fit rows. Inference combines the separately saved PEFT adapter with the exact original base. The pinned binary single-label implementation normalizes the two option scores, so the positive score is recovered from the selected option and its score. No probability calibration was fitted.

To reproduce the Metal runs, pass `--task hyperack --device mps` and set `PYTORCH_ENABLE_MPS_FALLBACK=1` in a process with access to the Apple GPU. For the completed paired run, prepare once, run the Telco task with the default CPU device, and run HyperAck with the same run name and Metal. The first HyperAck CPU attempts were interrupted before any final checkpoint was published.

The training JSONL files, row indices, weights, prediction records and run logs stay in ignored local directories. The evaluation transport is in-process only. Gateway logs mark the inputs as real cells, so the exchange capture preserves redacted metadata. GLiNER returns a selected label and score. The experiment supplies no authored reasoning text. The result scorecard contains aggregate metrics only.

## Comparison and limits

The reports use ROC-AUC for ranking quality and average precision for the accepted/churned class. A higher average precision indicates that more of the cases ranked near the top are actual positives. Paired intervals compare the same cases and resample Telco customers or HyperAck order dates. These intervals quantify evaluation-sample variation. They do not estimate training-seed variation, additional cohorts or a different year.

Train and score on development data only. Exact text matches occur across separate source rows in two Telco cases under each feature treatment, in eight HyperAck cases without time, and in none of the HyperAck cases with time. These are counts of distinct matching inputs. They do not establish that the underlying entity is the same. Together with the lack of company metadata, they limit transfer claims. Telco reserves its existing holdout and HyperAck reserves the original benchmark test IDs. This experiment does not open either set for scoring. The final business decision needs a fresh time-valid holdout, calibrated scores where thresholds rely on probability, and a declared operational review budget.
