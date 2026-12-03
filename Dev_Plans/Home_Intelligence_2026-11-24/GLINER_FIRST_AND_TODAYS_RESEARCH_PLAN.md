# DCLab research handoff: GLiNER first, from tables to decisions

**Owner discussion and engineering plan · 3 December 2026**

Start with two independently trained GLiNER2.5-Decide adapters: one predicts subscription churn and one predicts late delivery. Each gets its own label definition, training data, calibration and decision about further use. The immediate deliverable is evidence that fine-tuning improves a real prediction at a useful operating point. The larger objective is a Home and Lead system that can collect checked work across business, data science, ML and physical science, then use it to teach DCLab models.

## What the owner asked for and what we recommend

The statements below summarize the discussion in English. They are paraphrases of the owner's intent.

| Owner's request or decision | Engineering recommendation | When to decide |
|---|---|---|
| Test both churn and delivery separately. Start with GLiNER. The question about runtime was about which model learns. | Start both adapters from the same pinned GLiNER checkpoint. Train each on the observed outcomes for its own task. Record actual training time and inference latency separately. | First experiment. No runtime estimate substitutes for a measurement. |
| Explore a small decision model that could replace XGBoost when it is sufficiently accurate. Explain how to give a table context. | Materialize one typed feature row per entity and prediction time. Render an equivalent text input and compare frozen GLiNER, fine-tuned GLiNER, logistic regression and actual XGBoost. | Decide independently per use case on future data and operational cost. |
| Understand the Qwen and Jev-style notebook and what “train with Qwen” means. | The linked notebook trains Qwen3.5-4B with a decision head and LoRA. A Qwen fallback at inference and teacher-to-GLiNER distillation are two further experiments. Each needs its own comparison. | Defer all three Qwen experiments until a specific GLiNER result motivates one. [Original notebook](https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_5_%284B%29-Decision.ipynb) |
| Collect useful live-test data repeatedly, including agent decisions, conversations, code, explanations, handoffs, errors and outcomes. Use local models and eligible OpenRouter teachers, including NVIDIA models. | Ground each label in a matured outcome, independent human judgment or executable check. Save the authorized trace with rights, split, snapshot and lineage. Each teacher prediction remains attributable to its model and run. | Begin with invented collection fixtures. Expand only when archived examples can be restored and verified. |
| Train a broader system from the ten targets, with specialist agents that collaborate through shared state, and eventually solve science and simulation tasks. | Collect related evidence once per original case. Pilot joint Lead/Solver training later. Keep independent judges, retrieval, numeric data and earlier-skill tests. | Separate research tracks with their own gates. A GLiNER outcome win does not promote a Lead or a scientific surrogate. |

## The first two prediction contracts

**Churn.** At an agreed billing snapshot, score an active subscription for cancellation in the following 30 days. Define cancellation, timezone, grace period, reactivation treatment and the unit of prediction with the business owner. Join subsequent cancellation events. A non-cancellation becomes a negative only after complete observation through day 30. Separate immature, lost-to-follow-up and ineligible records. Keep the feature cutoff and the label-availability timestamp. Select the first operational metric from the number of accounts the retention team can review. Churn risk measures likelihood. Incremental benefit from contacting a customer requires intervention evidence.

**Delivery.** At acceptance, score an order for delivery after the original promised time. Retain a versioned promise as it existed at that instant. Compare actual arrival with that promise, including equality as on time. Specify timezone, corrected scans, cancellations, missing completions and their reporting denominators. Freeze a tolerable false-alert rate or dispatcher review capacity before fitting. A numeric ETA is a separate regression problem with actual minutes and an error metric in minutes.

**Starting evidence.** The invented subscription fixture has a cancellation label and uses signup time for splitting. Audit when each feature became available before interpreting it as a business snapshot. The public Telco table has no reliable prediction timestamp or outcome horizon. The invented delivery fixture defines late as over 35 minutes and caps recorded times at 60 minutes. The fixed-threshold label supports a pipeline rehearsal. A real promise-based claim needs original order promises and subsequent delivery records. Keep fixture, retrospective and prospective results on separate scorecards. [Subscription fixture](../../dclab_core/replicas/subscription_churn.py) · [Delivery fixture](../../dclab_core/replicas/delivery_time.py) · [Telco research](../../research/churn-prediction/README.md)

## Data engineering and what the model sees

| Layer | Store | Acceptance check |
|---|---|---|
| Source events | Entity and source IDs, event and availability times, revisions, units, quality flags and permission record | The source can reconstruct the state as it was known at the cutoff. |
| Feature snapshot | One row per entity and cutoff, with field meanings, units, observation windows, missingness and artifact hash | An as-of join excludes future events, late corrections, post-cancellation refunds and post-delivery ratings. IDs remain available for joins and splits. |
| Outcome ledger | Label, maturity time, truth source, corrections and pending status | Recompute labels independently. Boundary fixtures cover day 30, delivery exactly at promise, cancellation and missing outcomes. |
| Split and schema manifests | Task, company, entity/time groups, split, authorized fields, label schema and renderer revision | Related examples share an appropriate partition. No future or immature labels enter training. All arms consume the same admissible rows. |
| Training examples | Rendered input plus task, options and observed answer | Input hash stays identical if a reviewer edits only the gold answer. No label, teacher identity, reviewer explanation or later event leaks into the row. |
| Predictions and results | Input hash, model and adapter revision, positive-class score, calibration revision, latency, decision and subsequent verdict | Replay a selected row from its snapshot. Join the outcome after prediction. Retain failed or missing predictions in coverage counts. |

**Transformation.** Keep values, their units and their time windows. Write unknown values explicitly. Define class semantics in the task schema. A deterministic template gives both model families the same underlying observations. Measure whether adding business descriptions helps by comparing stable anonymous fields, descriptive fields with raw values, and descriptive fields with values plus train-fitted bands. Log token truncation. A change in column order, rounding or the timezone must be reproducible.

Two invented training lines in the current pilot's GLiNER JSONL shape:

```jsonl
{"input":"Plan: monthly. Tenure: 14 months. Support contacts in prior 30 days: 3. Prior payment late: yes.","output":{"classifications":[{"task":"cancellation within 30 days","labels":["cancels","stays"],"true_label":["cancels"]}]}}
{"input":"Original promised window: 35 minutes. Distance at acceptance: 4.2 km. Open orders at acceptance: 12. Weather: unknown.","output":{"classifications":[{"task":"arrival after original promise","labels":["late","on time"],"true_label":["late"]}]}}
```

The first example assumes verified cancellation on day 18. The second assumes verified arrival at minute 41. Those facts live in the outcome ledger. During inference pass only the input and the task's label schema. Keep provenance in a sidecar keyed to the example so it survives export without entering the input.

## Execution packages

| Package | Owner and work | Deliverable and exit test |
|---|---|---|
| 1. Freeze contracts | Domain owner approves eligibility, cutoff, horizon, costs, primary metric and forbidden post-outcome fields. Data engineer inventories authorized input and truth sources. | Two signed-off task cards with inclusion, exclusions, timestamp examples and proposed minimum practical gain. Record open data gaps before reading scores. |
| 2. Prepare and partition | Data engineer builds separate snapshots, outcomes and renderer fixtures. Reserve later periods for selection, calibration and the locked final test. Train only on labels already matured at the next cutoff. For repeated entities distinguish returning-entity performance from transfer to new entities. | Two versioned dataset manifests, maturity counts, positive counts, entity counts and leakage assertions. A future event inserted into a test fixture cannot change an earlier snapshot. |
| 3. Establish baselines | Evaluation engineer scores prevalence, logistic regression, XGBoost and frozen GLiNER. Use identical rows, feature availability and business thresholds. Log the existing histogram booster separately if reused. | Baseline card per task. Verify label order, unseen categories, zero versus missing, units, duplicate joins and a deliberately permuted target on dev. |
| 4. Fit two adapters | ML engineer loads the pinned base independently for each task, records data hash and seed, and trains separate LoRA adapters. Start with the pilot settings below as a reproducible reference. Select settings and checkpoints on development data. | Two distinct adapter directories and run receipts. Reload each with its exact base. Reproduce a saved dev score and confirm that using the wrong adapter is detectable from its task manifest. |
| 5. Calibrate and test | Evaluator fixes thresholds, renderers and calibration before opening the final test. Compare paired predictions on the same cases, with intervals that respect company, entity and temporal grouping. | Churn and delivery each receive an independent verdict. Publish scores, class prevalence, failures, latency, memory and unit cost. An inconclusive interval remains inconclusive. |
| 6. Shadow prospectively | Product engineer records both GLiNER and current baseline scores without using them to change operations. Join matured labels later and record any independent interventions. | Separate shadow report per task, retention and replay checks, audit trail and rollback target. Serving remains a later owner decision. |

### Reusing the current pilot correctly

The local four-table prototype is under `research/table-text-classifier/experiments/stage1/stage1.py`. At inspection it was an untracked workspace file. The committed contracts and examples in this document remain usable in a fresh checkout. The pilot uses a local lock for `fastino/GLiNER2.5-Decide`, a capped pool of 5,000 rows per table, 10% of that pool for its internal dev, LoRA rank 16, three epochs, batch size 8, encoder learning rate 0.00001, task learning rate 0.0005 and seed 42. The production-shaped experiment needs a new versioned run directory and chronological dev/calibration periods. Record effective settings, training hours, throughput and memory on the actual machine. The first comparison does not require a Qwen model or hosted calls.

Before borrowing the prototype, check these differences:

- Its internal dev draw is random within the earlier training period. Its bands are fitted on the whole earlier partition. For this plan, fit bands, imputation and all learned transforms on fit rows alone. Use the same fit-row budget for the matched tree arm.
- Its tree baseline is sklearn histogram gradient boosting. Include an actual XGBoost run to answer the owner's question. Preserve existing four-table records and their pinned gate when creating the new two-task experiment.
- Its inference code reconstructs the positive score as one minus negative winning confidence. Verify the pinned backend's normalization against both class scores before using that conversion. If only an unnormalized score is exposed, validate it for ranking and fit a separate probabilistic calibration on independent earlier data.
- Its preparation and scoring entry points operate over multiple tables and share a stage directory. Isolate these two tasks and their receipts, and load only the intended data. A standalone CLI call without repository-required live capture cannot certify a collection run.

## How to read the two scorecards

For churn, report positive-class average precision and the number of future cancellations found among the top K eligible accounts, where K matches review capacity. For late delivery, report recall at a fixed tolerated false-alert rate or dispatch capacity. For both, include ROC-AUC, calibration plot, Brier score for valid probabilities, class-level errors, unanswered cases, cost per thousand predictions and latency. Fit the decision threshold on dev and carry it unchanged into final testing. Break out relevant customer cohorts or vendors and time periods with denominators.

Preregister the tolerable business-metric loss relative to XGBoost, the minimum benefit that would justify switching, and operating limits before comparing models. If GLiNER clears the chosen threshold and shadow results reproduce it, consider it for that one task. If the interval excludes a worthwhile benefit and trees are cheaper, keep the tree and publish the negative result. For mixed evidence, diagnose numerical precision, field context, censoring or drift on dev. The older four-table threshold cannot be used to claim these two operational models are ready.

## Where the rest of today's plan fits

1. **Ten DCLab targets.** M1 technical decisions, M2 workflow decisions, M3 ML decisions, M4 Lead, M5 Solver, M6 next step, M7 routing, M7 judges, M8 retrieval and the Decision LLM have separate supervision. The new churn and delivery adapters predict entity outcomes. A routing success does not label a churn event. [Ten implementation plans](model_plans/README.md) · [Portfolio roadmap](MODEL_TRAINING_ROADMAP_2026-12-03.md)
2. **Local and hosted teachers.** The shortlist includes Qwen, Inkling, Nemotron Lightning and Nano, Devstral Small 2, Ministral, Gemma 4, gpt-oss and Olmo. For a later teacher arm, select by verified examples per hour and training rights for the exact revision and endpoint. Larger visual Nemotron is a hosted candidate for charts. OpenRouter collection needs text-distillation enforcement and a recorded provider. [Model and license comparison](OPEN_WEIGHT_TEACHERS_MAC_AND_OPENROUTER.md) · [Live-test and distillation runbook](LOCAL_TEACHER_LIVE_TEST_AND_DISTILLATION_RUNBOOK.md)
3. **Multi-agent collection.** Home Lead delegates Business, Data, Analyst, Data Scientist, ML, Coding and Review assignments through dependencies. Capture who acted, which revision they read, evidence and alternatives, what failed, the user's corrections and a checked result. Keep one family ID across related examples. Preserve authorized source artifacts and tool receipts locally, transfer asynchronously to private object storage, and demonstrate restoration from S3, GCS or a qualified equivalent. [Collaboration](HOME_SPECIALIST_COLLABORATION.md) · [Episode collection](AGENTIC_EPISODE_COLLECTION_PLAN.md) · [Observer and archive](BACKGROUND_OBSERVER_AND_DECISION_ARCHIVE.md)
4. **A more comprehensive model.** The proposed first shared-language-model experiment combines Lead and Solver supervision. The December audit found 205 distinct exact train/validation payload overlaps within Lead and three within Solver. Resolve split lineage first. Add decision examples only if role-specific and frozen retention tests hold. This is a separate experiment from the two GLiNER adapters. [Multitask plan](MULTITASK_MODEL_CONSOLIDATION_PLAN.md)
5. **Science and simulation.** Extend the verified-agent approach to heat diffusion with an independent analytic reference, then to station measurements with real missingness. Keep raw observations, simulation arrays and agent trajectories distinguishable. The science roadmap describes numerical surrogate training, verified repairs and the separate role of general reasoning models such as K2. [Science roadmap](PHYSICAL_SCIENCE_AND_SIMULATION_ROADMAP.md)
6. **Later research choices.** If GLiNER performs well, evaluate transfer on entirely unseen companies at 0, 32, 128 and 512 labels where class support permits. If GLiNER consistently fails a specific decision, compare a separately trained Qwen decision head, a Qwen fallback or distillation one at a time. Preserve the distinction between improving the standalone student and paying for an additional model at inference. [Row-context design and comparison](TABULAR_OUTCOME_PREDICTION_WITH_GLINER.md)

**Immediate handoff:** approve the two outcome definitions, identify a source of real billing snapshots and original order promises, and build one reproducible positive, negative, boundary and pending example per task. Those eight examples test the label and feature pipelines before either adapter learns from them.

### First eight fixtures

The [eight invented boundary cases](GLINER_BOUNDARY_CASES.jsonl) are for pipeline checks only. All predictions are made at 09:00 UTC on 1 January 2026. Within each task, the four rows have identical visible inputs so that only the evaluator's evidence changes. Render from the task schema and features at cutoff. Keep the case ID, partition and evaluation block out of the model input. A null expected label means pending and supplies no supervised target.

| Task | Positive | Negative | Boundary | Pending |
|---|---|---|---|---|
| Churn | Cancellation on day 18 → cancels | Fully observed through day 30 without cancellation → stays | Cancellation at exactly 09:00 UTC on day 30 → cancels | Only ten days of complete observation → pending |
| Delivery | Arrived at minute 41 → late | Arrived at minute 29 → on time | Arrived exactly at the original 35-minute deadline → on time | Only 20 minutes observed and no delivery scan → pending |

For these fixtures, the churn window opens immediately after the snapshot and includes its day-30 endpoint. A subscription cancelled at or before the snapshot is ineligible. The observation watermark means the source confirms complete event coverage through that instant. Production use requires agreement on the effective cancellation event and evidence of feed completeness. Delivery uses the original promise and a confirmed arrival scan. A missing scan after the promise needs a separate missing-data or cancellation rule before it can be labelled.
