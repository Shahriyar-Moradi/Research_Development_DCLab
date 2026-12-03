# Can GLiNER predict churn or late delivery from a table?

**DCLab experiment design · 3 December 2026**

Start with the [GLiNER-first execution plan and discussion handoff](GLINER_FIRST_AND_TODAYS_RESEARCH_PLAN.md) for the two separate adapters.

Yes, these are valid classification tasks for a research trial. Give GLiNER2.5-Decide a short description of one entity at one prediction time, the question, and the available classes. Fine-tune on outcomes that actually happened. Keep the typed table as the source of truth. The hypothesis worth testing is whether meaningful column descriptions help a small model transfer to a new company with few labels. A model winning on familiar rows would answer a narrower question. Row-to-text classification already has research precedent. DCLab's contribution could be a measured transfer result with auditable time boundaries, comparable baselines and a useful cost per prediction. [GLiNER2.5-Decide model card](https://huggingface.co/fastino/GLiNER2.5-Decide) · [TabLLM study](https://proceedings.mlr.press/v206/hegselmann23a.html)

## 1. Define the outcome before collecting rows

| Task | One prediction | How to collect truth |
|---|---|---|
| Churn | At the start of a billing period, predict whether an active subscription will cancel within the next 30 days. Freeze the precise cancellation rule, timezone, grace period and eligibility. | Join cancellation events to each eligible snapshot. A cancellation within the horizon is positive. A negative needs complete observation through day 30. Mark immature or unobservable cases pending. |
| On-time delivery | At order acceptance, predict whether delivery will occur by the deadline promised at acceptance. Freeze the original promise and specify how cancellations are handled. | Join actual delivery to the original promise. On time means actual arrival at or before that promise. Track missing events and cancellations separately. The repository's synthetic 35-minute benchmark measures a fixed-duration threshold. Keep that label distinct from a promise-based service level. |

Collect the entity key, source system, snapshot time, availability time for each feature, label window, outcome time, source revision and rights. Entity keys support joining, grouping and auditing. Keep them outside model inputs. Derive usage, workload and support aggregates strictly from events available by the snapshot. If the business wants a rolling estimate after dispatch, define a separate prediction time, dataset and evaluation.

## 2. How to transform the table into context

Use a **deterministic renderer** for the first experiment. No generative teacher is needed to narrate each row. Store task context once in a versioned schema card and render only enough of it to interpret the row. The text needs three things: the prediction question with its horizon, the meanings and units of the observed fields, and their values at that moment. Provide the two legal labels through the classifier's label schema. Keep row order within a dataset irrelevant.

| Layer | Churn example | Delivery example |
|---|---|---|
| Task context | Will this active customer cancel within 30 days? | Will this order arrive after its original promised deadline? |
| Row observations | Tenure: 14 months. Plan: monthly. Support contacts in the previous 30 days: 3. Prior payment late: yes. | Promised window: 35 minutes. Distance at acceptance: 4.2 km. Open orders at acceptance: 12. Weather observation: missing. |
| Options | cancels / stays | late / on time |
| Evaluator-only evidence | Cancellation recorded 18 days after this snapshot. | Delivered 41 minutes after acceptance. |

These two rows are invented illustrations. The classifier sees the first three layers. On raw numeric columns keep value, unit and missingness explicit. Distinguish zero, unknown and inapplicable. Normalize units with a documented conversion and keep the original value in the source record. Try coarse bands as a separate rendering, learning boundaries on the training fold only. For long tables, measure tokenizer length, define a fixed field budget before evaluation and log excluded fields. Use training-only feature selection for any learned field subset and give the tree comparator the same subset in the matched experiment.

Avoid full-table dumps, neighboring customers, IDs, post-event notes, refunds, updated promises, actual durations and any prose whose author already knew the result. A domain description may define a field or class. A history summary is eligible only if computed from authorized past data. If an independently available free-text note is added, compare the incremental benefit separately and give the baseline equivalent access, for example through training-fold text features.

## 3. What a stored example looks like

This is a proposed internal record. Export only the fields intended for a particular learner.

```json
{
  "case_id": "invented-order-17",
  "task": "late_at_acceptance",
  "schema_version": "delivery-promise-v1",
  "cutoff": "2026-01-05T10:00:00Z",
  "features": {"promised_minutes": 35, "distance_km": 4.2, "open_orders": 12, "weather": null},
  "classes": ["on time", "late"],
  "label": {"value": "late", "source": "delivery_event", "observed_at": "2026-01-05T10:41:00Z"},
  "renderer_version": "named-values-v1",
  "partition": "collection_train"
}
```

Maintain a raw event table, an as-of feature table, a separate outcome table and a split manifest. Derive both the native XGBoost input and the GLiNER text from the same materialized feature record. Test that editing an outcome cannot change the rendered input. Store hashes linking each prediction to the input revision and checkpoint.

## 4. How to train and test it fairly

1. **Reproduce the four-table pilot.** Start with synthetic subscription churn and delivery, then Telco and bank marketing. Telco lacks a reliable prediction date and horizon. It supports a retrospective comparison. For prospective churn results obtain dated snapshots and subsequent cancellations. For public sources verify the specific training and distribution rights. The current collection script's license matcher includes noncommercial terms, so catalog inclusion alone cannot clear commercial training. [Telco contract](../../research/churn-prediction/README.md) · [Delivery fixture](../../dclab_core/replicas/delivery_time.py)
2. **Split before rendering or tuning.** For event data use earlier train periods, later validation, then a locked later test. Train labels must have matured by the validation prediction cutoff. Group duplicates, translations and derived snapshots appropriately. Report returning customers and unseen entities separately when both reflect the product use case. For cross-company transfer, hold out entire source companies and related tables.
3. **Train comparable arms.** Compare prevalence, logistic regression, actual XGBoost, existing sklearn histogram boosting, frozen GLiNER and per-task LoRA-tuned GLiNER. The current pilot's tree arm is sklearn histogram boosting. An experiment named XGBoost needs a real XGBoost run. Compare the exact same training rows and folds, then separately measure the full-data tree. Train the GLiNER classification target from the observed class. Use validation for early stopping and configuration selection. Log optimizer, effective batch size, seed, trainable layers, training time and memory.
4. **Measure the value of context.** Compare stable anonymous field IDs plus values, meaningful names plus values, names plus definitions and units, and numeric values versus train-fitted bands. Test new column aliases, shuffled field order, missing fields, long rows and values just either side of a threshold. Within each comparison keep task, examples, model and compute budget fixed. Use dev to select one text arm before the final holdout when making a new confirmatory claim.
5. **Score what the business needs.** Collect a score for the named positive class for every row. Check what the backend returns: winning-label confidence alone does not establish the other class probability. Use both class scores when supported, validate their direction and calibrate on development data separated from model selection. Report ROC-AUC, average precision, Brier score or log loss on valid probabilities, recall or precision at the operational review budget, throughput and uncertainty grouped by customer, time block or company as appropriate. Evaluate numerical ETA separately with a regression baseline and MAE in minutes. Late/on-time labels cannot assess ETA accuracy.
6. **Collect live evidence in shadow.** Freeze each model's prediction, score, cutoff and visible input hash before the result arrives. Join the actual event later. Keep missing truth pending, and track interventions that could change delivery or churn. Run model-backed arms through the governed live-test path. Repeated model votes and explanations remain predictions. Archive verified case receipts using the [live-test runbook](LOCAL_TEACHER_LIVE_TEST_AND_DISTILLATION_RUNBOOK.md).

## 5. Decide whether to invest in one model across tables

The existing stage-one plan uses a screening threshold within 0.02 ROC-AUC of histogram boosting on at least three of four tables. Passing that screen justifies a transfer experiment. It provides no evidence by itself about unseen companies or improvements over actual XGBoost. Keep the existing threshold and any new confirmatory comparisons separately identified.

For stage two, train on multiple permitted tables with task-specific class definitions. Cap each table's contribution and remove overlapping public copies. On fresh companies, compare 0, 32, 128 and 512 labelled rows per task, where class support allows, against XGBoost and logistic regression with the same available labels. Keep target-company test labels locked, stratify reported results by company and sample size, and attach paired uncertainty. If GLiNER helps on small tables while trees win with more labels, DCLab can select the model by the measured regime. If gains vanish under neutral field names, that identifies exactly where semantic context adds value.
