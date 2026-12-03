# Tables as text: GLiNER as a classifier

**Status:** active (stage 1)
**Owner:** the owner · **Started:** 2026-12-03

## Research question

Can a small text model (GLiNER2.5-Decide, about 0.5 B parameters; LoRA trains 1.6 % of them), fed each table row written as a short text and
fine-tuned with LoRA, classify rows (churn, late delivery, a yes to an offer) as well as gradient boosting? And does a
Qwen model behind it, asked only on the rows GLiNER is unsure of, close the gap?

The answer decides stage 2: training one GLiNER on many tables (OpenML, Hugging Face, Kaggle) so it reads a new
company's table with few rows. Stage 2 is worth its cost only if stage 1 shows the text route is close to the trees.

## Why it matters for DCLab

The owner's idea (2026-12-03): a decision model that is also a strong classifier. If the text route is close to
gradient boosting on one table, a model trained across many tables may beat it on a new table with few rows, and it
can say why in words. If it is far behind, the engine keeps gradient boosting and the decision models stay advisers.

## Prediction contract (written before any score)

| Item | Value |
|---|---|
| Unit of prediction | one row: a subscriber, an order, a customer, a call |
| Prediction moment | when the row is created (signup, order placed, contract known, before the call) |
| Target and window | subscription_churn: `churned`; delivery: late = `actual_minutes` above 35; Telco: `Churn`; bank_marketing: `y` |
| Allowed information | the columns known at the prediction moment, the same for every arm |
| Forbidden information | `final_refund_amount`, `subscriber_id`; `delivered_at`, `courier_rating`, `actual_minutes`, `order_id`; `customerID`; bank `duration` (known only after the call) |
| Primary metric | ROC-AUC on the holdout (ranking); also average precision, accuracy, log loss, seconds |

Bands and every other preparation step are fitted on the training rows only. The holdout is the latest 25 % of rows
for the two invented tables (they arrive over time) and a stratified random 25 % (seed 0) for the two real tables. It
is read once, by the scoring step, after every arm has written its predictions.

## Arms (stage 1)

| Arm | What it is |
|---|---|
| `logistic` | logistic regression on one-hot and scaled columns (the simple baseline) |
| `gbm` | sklearn HistGradientBoosting with default settings (the engine's family) |
| `gbm_5k` | the same, trained on the same at most 5,000 rows GLiNER is trained on |
| `gliner_zero` | GLiNER2.5-Decide as it is, asked the table's question on each row's text |
| `gliner_ft` | GLiNER2.5-Decide fine-tuned with LoRA on the table's training rows (at most 5,000), 10 % of them as its dev |
| `gliner_qwen` | `gliner_ft`, and on rows where its probability is between 0.35 and 0.65, Qwen3-4B-Instruct (not tuned) shown 16 training rows with their answers, reading the yes / no probability |

## Gate (pinned before any run: `TTC_GATE_v1`)

Stage 2 is worth building if the best text arm (`gliner_ft` or `gliner_qwen`) has a holdout ROC-AUC at most 0.02
below `gbm` on at least 3 of the 4 tables. Every difference is reported with a 95 % bootstrap interval (2,000 draws,
paired on holdout rows). A text arm that beats `gbm` is reported as such only when the interval is above 0.

**Added before any holdout was scored (2026-12-03, 12:20):** besides ROC-AUC, the score reports F1 at 0.5 for every
arm, each GLiNER arm's AUC difference against `logistic` with its interval, and for `gliner_ft` a cut-off chosen on
its own dev rows (best F1 there) applied once to the holdout: on the dev rows of two tables the tuned GLiNER ranked
well but never passed 0.5. The gate is unchanged.

**Two fixes before any holdout was scored (2026-12-03, 16:00 to 17:00):**

1. *GLiNER training collapsed with the first settings (v1: task_lr 5e-4, 3 epochs).* On all four tables the training
   loss jumped to about 11 and stayed there; the model then gives exactly 0.5 to every row. Delivery and bank kept a
   checkpoint from before the collapse; Telco died before its first check (validation AUC 0.50, said "leaves" for 99 %
   of rows). A probe on Telco's training rows at task_lr 1e-4 stayed alive (validation loss 6.6 to 6.8, validation AUC
   0.855 after 450 steps; 200 of those 500 validation rows also chose the checkpoint, so slightly optimistic). **v2:**
   task_lr 1e-4, 2 epochs, a check every half epoch, the best checkpoint on validation loss kept. Every table and both
   real tables were retrained with v2. v1's models and predictions are kept (`gliner_ft_v1/`, `pred_v1/`) and not scored.
2. *Qwen's cached start ran into the row text.* The shared start of the prompt was measured on the first two rows; when
   they began with the same value, the cache held that value and other rows were scored on a wrong start (the check on
   the first rows caught it: 0.9 and 2.0 nats apart). Now the start is measured on two placeholder rows, every row is
   checked against it, and the model runs in float32; cached and whole scores agree within 0.0005 on 8 rows of every
   table.

## Experiments

| ID | Question | Status | Result file |
|---|---|---|---|
| TTC-001 | Stage 1: text arms against the trees on 4 tables | done, gate passed (3 of 4) | `experiments/stage1/results/TTC-001_stage1.json` |
| TTC-003 | The owner's two real tables (Telco, HyperAck), 80 / 10 / 10, GLiNER on every training row | queued | `experiments/stage1/results/TTC-003_real80.json` |
| TTC-002 | Stage 2 data: classification tables from OpenML, Hugging Face, Kaggle | collected (40 GB cap) | `experiments/collect/results/TTC-002_catalog.json` |
| TTC-004 | Prediction speed and validation AUC: LightGBM, XGBoost, HistGB, logistic, random forest, GLiNER on Telco and HyperAck | done | `experiments/stage1/results/TTC-004_speed.json` |
| TTC-005 | Stage 2: one GLiNER across 628 tables, tested on 31 unseen tables at 50 / 200 / 1,000 rows | data built; training waits for the owner | `experiments/stage2/results/TTC-005_stage2.json` |

## Stage 2 (TTC-005): design and gate, pinned 2026-12-04 before any stage 2 model was trained

`TTC_GATE_v1` passed, the owner said go (2026-12-04), and asked to stop before the training starts: the split and the
training rows are built, nothing is trained yet. Code: `experiments/stage2/stage2.py` (`split | build | train |
evaluate trees|gliner | score`); run folder `training_records/training_bundle/round1/runs/table_text/stage2/`.

1. **Tables.** Of TTC-002's 1,306 usable tables, the 739 whose target the source marks (OpenML) or a column clearly
   names, with at most 40 features (the 567 with a guessed last-column target, and wider tables, are left out).
2. **Split by group.** Tables are grouped by their name without digits and by column names (Jaccard 0.6 or more,
   chained): 739 tables in 454 groups. Whole groups are held out (seed 0) until 15 %: 628 tables train, 111 are unseen.
3. **Test tables.** Unseen binary tables with at least 2,000 rows and a minority class of at least 5 % (42), one per
   group, no free-text table (a text column averaging more than 50 characters: 3 dropped): **31 test tables**; 1,000
   labelled rows on the first 12 in the seeded order. Each test table: 500 test rows, and a pool whose first 50, 200,
   1,000 rows are the labelled rows (nested; the first 50 hold both classes). Bands are cut on the table's non-test
   rows without labels. The positive class is the table's minority class.
4. **Training.** One LoRA on GLiNER2.5-Decide over about 100,000 rows (about 160 from each training table), one pass,
   stage 1's v2 settings (task_lr 1e-4), validation loss on 10 other rows from 100 training tables every eighth of the
   pass, the best copy kept. About 8 hours on the CPU.
5. **Arms, at each k:** `boosting`, `logistic`, `random_forest` (default settings, fitted on the k rows); `tabicl`
   (TabICLv2, a tabular foundation model, BSD licence, given the k rows as context; `stage2/tabicl_arm.py`, its own
   environment);
   `base_zero` and `cross_zero` (GLiNER untrained and the cross-table GLiNER, no rows of the table);
   `cross_tuned` (a new LoRA on the k rows on top of the cross-table GLiNER, 3 passes) and `base_tuned` (the same on
   the untrained GLiNER: the control that says whether the cross-table training is what helps).
6. **`TTC_GATE_v2`.** At k = 50: the mean ROC-AUC over the test tables of `cross_tuned` minus the best of boosting,
   logistic, random forest and TabICL (the one with the highest mean at k = 50) is above 0 with the 2.5th percentile of a
   2,000-draw bootstrap over tables above 0; and `cross_tuned` minus `base_tuned` has a mean above 0. k = 200 and
   k = 1,000 are reported, not gated, with accuracy beside the majority class's. The test labels are read once, by
   `score`, which refuses to run twice.

**What others found (searched 2026-12-04, before training; the owner asked whether anyone did this and whether it is right).**
Rows as text across many tables is an established idea with mixed evidence: TabLLM (2023) beat XGBoost only at very few
rows; UniPredict (2024, about 169 Kaggle tables) and TabuLa-8B (2024, Llama-3 8B on 4 million tables) claimed few-shot
wins; a 2026 re-evaluation ("The Illusion of Generalization") found near-zero lift over the majority class on binary
tasks and traced gains to format familiarity and contamination; TabSTAR (NeurIPS 2025, a small text encoder pretrained
across datasets, the closest design to this one) beat tuned boosting only on tables with text columns. For typed
decision models (Jev, Kev, Clef, the owner's "AnyJev" question), "Typed Decision Models on Tabular Data" (2026) tested
them zero-shot and with rows in context, never fine-tuned on rows: zero-shot Macro-F1 52 to 61 against 80 for trained
models, and from about 64 labelled rows TabPFN and trained models match or beat them. Nobody was found fine-tuning
GLiNER2.5-Decide on table rows. Consequences here: TabICL joined the gate's baselines, the majority lift is reported,
and the chance of a pass was put at 20 to 30 % before the run (622 training tables, mostly numeric test tables).

**Said before the run:** the bar is hard. Default trees at 50 rows are weak, but logistic regression and random forest
are not; stage 1 found GLiNER near logistic's level with thousands of rows. Prediction is 100 to 500 times slower than
LightGBM or XGBoost for one row (TTC-004), so even a pass makes GLiNER a small-data tool, not a replacement.

## Risks said before the run

- On tables of numbers, trees usually win; a text model loses detail when 14 and 18 months both read as "low".
- GLiNER reads at most a few hundred tokens: a wide table must be cut to its columns.
- GLiNER2 trains on the CPU on a Mac (no Apple GPU path), so training rows are capped at 5,000 a table.
- Telco and bank marketing are public: a base model may have seen them. Stage 2's tables must exclude every table it
  is tested on.

## Layout

```
README.md          ← this file: question, contract, experiment log, conclusions
INDEX.md           ← generated by `make research-index`
data.md            ← sources, licences, SHA-256 of every input file
experiments/       ← stage1/ (the four-table test), collect/ (stage 2's tables)
reports/           ← written reports
```

## Conclusions so far

Scored once on the test rows, 2026-12-03 23:20 (report: `reports/training/2026-12-03_round1_report_04.html`).

- **Trained GLiNER reaches about logistic regression's level** (ROC-AUC on Telco 0.842 and 0.847, HyperAck 0.914,
  delivery 0.728), and is **not better than gradient boosting** where the difference is clear: worse on bank marketing
  (−0.096, 95 % −0.108 to −0.084) and HyperAck (−0.016, −0.029 to −0.003); better only on the invented churn table, where
  default boosting is weak (+0.051), and barely on Telco 75/25 (+0.011, +0.000 to +0.022).
- `TTC_GATE_v1` passed with its minimum (3 of 4; 2 of 2 on the real tables). The boosting is untuned, and GLiNER's
  settings were changed once (on validation rows) after the collapse: the margin is thin.
- Untrained GLiNER is far behind (0.50 to 0.72). Qwen behind GLiNER lowered AUC on 5 of 6 tables: dropped unless trained.
- GLiNER's probabilities rank but are not honest (log loss worse than boosting on every table): calibrate before use.
- Training costs 14 to 113 minutes a table on the CPU against about 1 second for boosting.
- **Not for the product** on a single table. Stage 2 (one GLiNER across many tables, tested on unseen tables with 50,
  200 and 1,000 rows) is the open question; it waits for the owner's OK.
