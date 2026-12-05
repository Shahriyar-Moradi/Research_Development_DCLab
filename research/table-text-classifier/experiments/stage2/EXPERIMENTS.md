# Stage 2b experiments: improving the tuned cross GLiNER

Plan approved by the owner on 2026-12-04. Every experiment is written here **before** it runs: the question, the one
thing it changes, and the expected result. Its result is added below it afterwards. The runner is `exp.py`; outputs
go to `training_records/.../runs/table_text/stage2/exp/`.

## Fixed method (written before any run)

- **One change at a time** against stage 2's recipe (below), with the same seed and the same rows.
- **Noise first:** the baseline is run with seeds 42, 43 and 44. Their spread is the noise floor.
- **Selection set:** 55 unseen tables. **No test row is ever read.**
  - 31 are the test tables' pool rows: learn from rows 1–50, check on rows 51–250.
  - 24 are other unseen yes/no tables, built the same way: 250 rows, learn from rows 1–50, check on rows 51–250.
- **Dev set for choosing a copy or a stopping step:** the other 23 of those tables, never used to judge a run.
- **Amended 2026-12-04 20:10, before any run.** The plan assumed 11 spare eligible tables. Those 11 are 3 free-text
  tables and 8 near-copies of test tables. The split has 47 unseen yes/no tables outside the test set with at least
  300 rows and a minority of at least 5 %. They are assigned by the SHA-256 of their id: the first 24 to selection,
  the other 23 to dev (`exp.py build-extra`). A dev table may be a near-copy of a selection table; that risk is
  accepted for choosing copies only.
- **Metrics:** all 11 from `benchmark.py`, with 95 % ranges from resampling tables. Main metric: ROC-AUC.
  For phase A: F1 and accuracy.
- **Keep rule:** a change is kept only if **all** of these hold:
  - its gain is at least the larger of 0.01 and 2 × the seed spread;
  - it is better on more than half of the tables;
  - the 2.5th percentile of its gain is above 0.

  On a tie, the simpler recipe wins.
- **Confirmation, once:** the best recipe on fresh, never-used rows of the 31 tables, against all 7 other models.

## Stage 2's recipe (the baseline every change is measured against)

| Setting | Pre (622 tables) | Tune (50 rows) |
|---|---|---|
| Method | LoRA r 16, alpha 32, dropout 0, on all modules | same |
| Learning rate | task_lr 1e-4 (**encoder_lr is ignored with LoRA**, `gliner2/training/trainer.py:1367`) | 1e-4 |
| Epochs / batch / steps | 1 / 8 / ~12,360 | 3 / 8 / ~21 |
| Schedule, decay, clip | linear, warmup 10 %, weight decay 0.01, clip 1.0 | same |
| Order / best copy | grouped by length / lowest dev loss | final copy |
| Data | 98,898 rows, 159 per table, 622 tables; dev: 990 rows of **seen** tables | 50 pool rows |
| Text | `name: value (quintile word)`; task = target column name | same |

## Phase 0 — data audit (no model; CPU)

**Question:** what is in the training data, and how much of it can teach the model anything?

**Change:** none. Each of the 622 tables gets a card in `exp/data_audit.csv` with:

- classes and majority share;
- the share of numeric columns and the mean words per row;
- `learnable_auc`: boosting's 3-fold AUC on up to 3,000 rows, majority class against the rest;
- `best_single_auc`: the best AUC from one column alone (out of fold for categories);
- `max_col_overlap_unseen`: the largest column-name overlap with any unseen table.

**Already seen before the audit (from `kept.json` and `train_fit.jsonl`):**

- 2 tables have **one class** (318 rows that teach nothing).
- 172 tables have **3 or more classes**. Their rows are 27,030 of 98,898 (27 %), yet every test table is yes/no.

**Expected:**

- some tables are unlearnable (AUC < 0.55);
- some hold a shortcut (one column with AUC ≥ 0.95);
- no column overlap ≥ 0.6, because the split's grouping already merges such tables.

## Phase A — decision rule (no training)

| Id | Change (the same for all 8 models) | Expected |
|---|---|---|
| A0 | "yes" when P ≥ 0.5 (today) | reproduces the benchmark exactly |
| A1 | "yes" for the top share of rows equal to the yes share in the 50 rows | F1 and recall up, most for ours |
| A2 | Platt scaling fitted on the 50 rows, then 0.5 | log loss and ECE down |
| A3 | The cut-off with the best F1 on the 50 rows | F1 up, noisier |

## Phase B — tuning settings (the 622-table model unchanged)

| Id | Setting | Today | Tried |
|---|---|---|---|
| B1 | Tuning passes | 3 | 6, 10 |
| B2 | Tuning learning rate | 1e-4 | 2e-4, 3e-4 |
| B3 | Tuning batch | 8 | 4 |
| B4 | LoRA modules while tuning | all | classifier + span_rep |
| B5 | Task text | column name | plain-words task + label meanings |
| B6 | Tuning seeds | 1 | average of 3 |

## Phase C — data (small retrains: 5,000 rows, 3-seed baseline)

| Id | Change | Tried |
|---|---|---|
| C1 | Unlearnable tables | drop one-class tables and tables with `learnable_auc` < 0.55 |
| C2 | Shortcut tables | drop tables with `best_single_auc` ≥ 0.95 |
| C3 | Rows per table | half the tables with twice the rows; rows ∝ √(table size) |
| C4 | Yes/no balance | 50/50 inside each table |
| C5 | Number text | value + decile word; decile word only |
| C6 | Column order | shuffled + 10 % of columns dropped |
| C7 | Task text | "dataset: column" + label descriptions |
| C8 | ID-like and constant columns | dropped |
| C9 | More tables | new open OpenML tables (needs the owner's OK to download) |
| C10 | Yes/no tables only | train only on 2-class tables, as the tests are |

## Phase D — training settings and method

| Id | Setting | Today | Tried |
|---|---|---|---|
| D1 | LoRA learning rate | 1e-4 | 2e-4, 3e-4 |
| D2 | Effective batch | 8 | 32 (accumulation 4), learning rate × 2 |
| D3 | LoRA rank / alpha | 16 / 32 | 32 / 64, 64 / 128 |
| D4 | LoRA dropout | 0 | 0.1 |
| D5 | Schedule | linear, 10 % warmup | cosine, 5 % warmup |
| D6 | Passes / order | 1, by length | 2–3, shuffled |
| D7 | Best copy | dev loss | AUC on the unseen-table dev set |
| D8 | QLoRA (Colab) | — | 4-bit NF4 base + LoRA r 64, bf16 |
| D9 | Full fine-tuning (Colab) | — | all weights, encoder_lr 1e-5, task_lr 1e-4, bf16 |

## Experiment X — context cards (written 2026-12-05, before any X result; the owner's idea)

**Question:** does a plain-words card for each table help the tuned model rank unseen tables better than column names
do, and do names help at all over coded columns?

**The card** (`cards.py`, version `card_v1`). It holds:

- the outcome question;
- what one row is;
- each label's meaning;
- each column's meaning and unit.

How it is made:

- Drafted once per table by `qwen4:35b-a3b-nvfp4` on this Mac, through the gateway's `table_card` purpose. The whole
  exchange and the thinking are kept under `agent_runs/live_tests/<run>-table-cards/`.
- The model sees:
  - the dataset's public name and description;
  - the outcome column's name and label words;
  - each column's name and kind, with up to 5 common values or its range.
- It never sees a label next to a row. For an unseen table it sees only rows 1–50, never a check or test row.
- Code refuses a card that misses a column, renames a label, gives two labels the same meaning, runs too long, or
  **predicts** (for example "more likely" or "higher risk"). A refused card is asked once more with its issues.
- Cards are frozen before any X run and never edited after a result is seen.
- Pilot (3 tables): 3 of 3 passed on the first try, about 55 s each.

**Arms** (the renderer is fixed code; the values and band words are stage 1's own):

| Arm | Column names | Task text | Label text |
|---|---|---|---|
| X0 coded | c1 … cN | "outcome" | A, B (sorted label words) |
| X1 names (today) | the column names | the outcome column's name | the label words |
| X2 card | "meaning (unit)", or the name when unknown | the card's question | the card's label meanings |

In X2, a table with no passing card uses X1's text. The number of such tables is reported.

**Method:**

- Every arm gets Phase C's small retrain: 5,000 rows from the 622 training tables, the same rows and seed, stage 2's
  recipe otherwise. Each arm's rows are rendered its own way.
- Then each arm is tuned on 50 rows per selection table, rendered the same way.
- Judged on the 55 selection tables with the keep rule. X1's three seeds give the noise floor.
- Main comparison: X2 against X1. Second comparison: X1 against X0.

**Expected:**

- X1 beats X0 clearly.
- X2 beats X1 by a little, most on the 335 training tables (54 %) whose outcome column has a generic name (class,
  target, status …). After tuning on 50 rows, the gain may be zero.

**Watch:**

- **Text length.** X2's rows are 2–3 times longer, so the 512-token cap cuts more columns on wide tables. The share of
  rows cut is reported per arm. If X2 cuts more than X1 on over 5 % of rows, that confound is stated with the result.
- **Card quality.** Before any run, the owner reviews a sample of 20 cards.

**Limits:**

- One model wrote the cards.
- Only 234 of the 700 tables have their own description. OpenML's descriptions are not fetched; that needs the owner's
  OK to download.
- Coded column names stay unknown, so cards cannot help those tables.

## Results

(Added after each run: the numbers, the keep-rule check, kept or dropped, and the lesson.)

### Phase 0 — data audit (2026-12-04 19:40; `exp/data_audit.csv`, `exp/data_audit_summary.json`)

| What | Count |
|---|---|
| Tables / rows | 622 / 98,898 (OpenML 383, Kaggle 229, Hugging Face 10) |
| One class (teach nothing) | 2 |
| Yes/no tables | 452 |
| 3 or more classes | 168 tables, 26,712 rows (27 %) |
| Unlearnable: boosting AUC < 0.55 | 51 (42 of them yes/no) |
| Shortcut: one column gives AUC ≥ 0.95 | 78 (61 of them yes/no) |
| Rows in one-class, unlearnable or shortcut tables | 20,829 (21 %) |
| Median boosting AUC / best single column | 0.89 / 0.76 |

**Overlap with unseen tables.** The split groups tables whose column names overlap by 60 % or more, counting the
target. The audit counts only the kept columns, without the target. Three training tables reach ≥ 0.57 against an
unseen table:

- **`openml/735` (cpu_small) against the test table `openml/761` (cpu_act).** They share 0.57 of their columns, the
  same Comp-Activ machine measures. cpu_small looks like a column subset of the same records. **Treat `openml/761` as
  contaminated:** the final report shows results with and without it, as it does for the two leaking tables.
  `score` is not changed.
- `kaggle/simaanjali/diabetes-classification-dataset` against the unseen (non-test) multiclass diabetes table: 0.67.
- `openml/962` against Hyperplane (`openml/152`, unseen, not a test table): 0.60.

**Lesson (adds to L23):** group the split on the predictive columns, without the target, and on the source family
(OpenML's cpu_small and cpu_act are one source). The 60 % rule with the target counted missed one.

### A1 — cut-off from the yes share of the 50 rows (2026-12-04 19:10, pool rows, 25 of 31 tables; rerun at 31)

`exp.py rules` → `exp/phaseA_pool_per_table.csv`. Mean over tables, A0 (0.5) → A1:

| Model | F1 | Recall | Precision | MCC | Balanced acc. | Accuracy |
|---|---|---|---|---|---|---|
| **Ours (cross, tuned)** | 0.277 → **0.475** | 0.262 → 0.480 | 0.460 → 0.477 | 0.203 → 0.258 | 0.583 → 0.630 | 0.752 → 0.722 |
| Random forest | 0.508 → 0.567 | 0.487 → 0.569 | 0.613 → 0.573 | 0.378 → 0.390 | 0.673 → 0.694 | 0.790 → 0.771 |
| TabICL | 0.522 → 0.553 | 0.520 → 0.554 | 0.567 → 0.561 | 0.356 → 0.369 | 0.668 → 0.682 | 0.769 → 0.761 |
| Logistic | 0.510 → 0.559 | | | | | |
| Boosting | 0.410 → 0.480 | | | | | |

- **Keep-rule check for ours:** F1 +0.197, with a 95 % range of +0.129 to +0.273. It is better on 19 of 25
  tables. **Kept.**
- Every model gains, so the comparison stays fair. Ours gains the most: its F1 gap to the best model shrinks from
  0.25 to 0.09.
- **Accuracy drops for every model.** On tables where most rows are "no", saying "no" more often scores higher
  accuracy. That is why the 0.5 cut-off looked good on accuracy while F1 and recall were poor.
- **Rerun on all 31 tables (19:25):** ours F1 0.257 → **0.479** (+0.222, 95 % +0.157 to +0.290, better on 25/31),
  recall 0.234 → 0.489, precision 0.465 → 0.479, MCC 0.194 → 0.269. The best models with A1: TabICL 0.577, logistic
  0.576, forest 0.575. The gap in F1 is now 0.10 (was 0.31 at 0.5). **Kept.**
- **Lesson:** our model's ranking was never the F1 problem. The 0.5 cut-off was. What is left to win is ranking
  (ROC-AUC 0.69 vs 0.78), which needs better training (phases B–D).

## Experiment Z — other decision models on our benchmark, zero-shot (written 2026-12-05, before any Z result)

**The owner's question.** How do other open decision models (DeBERTa-v3-large zero-shot, Kev, AnyJev) do on our own
benchmark, beside GLiNER, random forest and TabICL?

**What is measured.** Each model answers the table's yes/no question for a row **without seeing one labelled row of
that table** (zero-shot). Tables: the 55 selection tables. Rows: rows 51 to 250 of each pool, the same rows every
Phase B recipe is judged on, so the numbers sit beside `B0` directly. No test row is read.

**Two texts per model (a free early look at experiment X, no training):**

| Arm | Row text | Question | Labels |
|---|---|---|---|
| Z-X1 | today's text (`name: value (band)`) | the outcome column's name | the label words |
| Z-X2 | the card's row sentence, then the same values under the card's column meanings | the card's question | the card's label meanings |

The values and band words are identical in both arms; only names, question and label wording change. A table whose
card was refused has no X2 text and is left out of both arms of the X2-vs-X1 comparison.

**How each model gives P(yes), fixed now:**
- **DeBERTa-v3-large-zeroshot-v2.0** (NLI): premise = the row text; one hypothesis per label,
  `"{question} The answer is: {label}."`; P(yes) = softmax over the two labels' entailment logits. CPU, no tuning.
- **Kev-0.8B**: its own typed yes/no call on the same row text and question, the two labels as the options; P(yes) =
  its probability of the positive label.
- **AnyJev method**: a local Qwen reads the row text and the question; P(yes) = the next-token probability of the
  positive option against the negative one, averaged over both option orders (AnyJev's order fix). Then the
  `anyjev` package itself on the same inputs, as a check of our reading of the method.

**Reported.** ROC-AUC (main), PR-AUC, log loss, ECE and the A1 decision metrics, mean over tables, per arm; the
X2 minus X1 gain with a bootstrap 95 % range over tables and the count of tables that improve; everything once
with and once without the leak-flagged tables. ROC-AUC is reported as it comes out: a model that ranks rows backwards
scores below 0.5 and is not flipped.

**Expected (written before the run).** Near chance: mean ROC-AUC between 0.50 and 0.58 for every model on Z-X1. Our
own GLiNER scored 0.494 before any training. A zero-shot model has only common sense about the columns; it cannot
know a table's own rule. Z-X2 should be a little higher than Z-X1 (0.00 to +0.04) where names were cryptic and the
card found a meaning. All of them should sit far below random forest with 50 rows (0.776).

**What a result would mean.**
- X2 clearly above X1 (the range above 0, more than half the tables better): cards carry usable meaning; a good sign
  for experiment X, not a proof (X trains, Z does not).
- X2 equal to X1: the card's words do not help a model that has not learned the table; X may still differ.
- Any zero-shot model above 0.65: surprising; check for an outcome restated in a column before believing it.

**Limits.** Zero-shot against tuned-on-50-rows is not a like-for-like comparison; it shows the floor each model starts
from. One prompt wording per model, chosen before the run and not searched. Kev and AnyJev are built for typed
questions in text, not table rows, so a low score here does not judge them on their own job; their fair test is our
decision sets, later.

## Experiment Z-FT — DeBERTa fine-tuned on each table's 50 rows (written 2026-12-05, before any Z-FT result)

**The owner's question.** Zero-shot is not a fair comparison with our GLiNER, which is tuned on 50 rows of each table.
How does DeBERTa do when it gets the same 50 rows?

**Same protocol as Phase B.** For each of the 55 selection tables: start from the downloaded
`MoritzLaurer/deberta-v3-large-zeroshot-v2.0` (a fresh copy per table), fine-tune on rows 1 to 50 of the pool, predict
rows 51 to 250. No test row. Both arms, X1 (today's names) and X2 (the card), on the same rows and settings.

**How the 50 rows become training examples (NLI, the model's own format).** Each row gives two pairs: (row text,
"{question} The answer is: {positive label}.") and (row text, "... {negative label}."); the pair with the row's true
label is "entailment", the other "not_entailment". Prediction is exactly zero-shot's: P(yes) = softmax over the two
hypotheses' entailment logits.

**Settings, fixed now and not searched:** full fine-tuning (all weights; the model is 435M, it fits); AdamW, learning
rate 1e-5, linear decay with 10 % warm-up, weight decay 0.01, batch 8, 10 passes (100 pairs: about 130 steps), seed
42, fp32 on the Apple GPU, rows cut at 512 tokens as in zero-shot. The final copy is used (no validation rows to
choose a copy, as in Phase B). The fine-tuned weights are not kept (about 96 GB for 110 copies); the predictions,
settings and each table's loss curve are.

**Compared with:** GLiNER B0 (0.668) and the best Phase B recipe on the same 55 tables, DeBERTa zero-shot, and random
forest on the same rows. Same metrics and the same keep rule as Phase B.

**Expected (before the run).** DeBERTa's model card reports 0.67 to 0.85 f1_macro from zero-shot to a few hundred
examples a class; we give it 25 to 50 a class. Guess: ROC-AUC 0.62 to 0.70 on X1, close to GLiNER's B0. X2 above X1 by
less than in zero-shot (training on the table's own rows teaches what the card says).

**Runs only after Phase B ends** (one GPU training at a time). About 2 to 4 hours for both arms (to be measured on
the first table).

### Results so far (2026-12-05, 17:50)

**Phase B, first recipes** (55 tables, ROC-AUC, keep rule with the seeds' noise floor: seed means 0.668, 0.667, 0.666,
standard deviation 0.0011, so the bar is the 0.01 minimum):

| Recipe | ROC-AUC | Gain over B0 (95 %) | Better on | Verdict |
|---|---|---|---|---|
| B0 | 0.668 | | | baseline |
| B1e6 (6 passes) | 0.706 | +0.039 (+0.020 to +0.061) | 42/55 | KEEP |
| B2lr2 (2x learning rate) | 0.695 | +0.028 (+0.007 to +0.052) | 33/55 | KEEP |
| B6avg (mean of 3 seeds) | 0.669 | +0.002 (-0.005 to +0.009) | 29/55 | drop |
| B3b4 (batch 4, twice the steps) | 0.689 | +0.022 (+0.006 to +0.039) | 36/55 | KEEP |
| B5mean (plain-words task + label meanings) | 0.673 | +0.005 (-0.012 to +0.032) | 12/55 | drop |
| B4head (LoRA on classifier and span_rep only) | 0.551 | -0.117 (-0.164 to -0.073) | 13/55 | drop |
| B1e10 (10 passes), **22 of 55 tables only** | 0.710 | +0.028 vs B0; +0.009 vs B1e6 (-0.004 to +0.024) | 14/22 | preview, not judged |
| B2lr3 (3x learning rate) | | | | not run |

Added 2026-12-05 21:45, after the owner stopped the night's work (`STATUS_2026-12-05.md`; `resume.sh` continues it).
B3b4 passes but costs log loss (0.688 -> 0.849): sharper, less calibrated probabilities. B4head shows that tuning
only the head is far worse: the encoder's LoRA must move. B1e10 on its first 22 tables is not clearly above B1e6.

B6avg was not trained again: its predictions are the mean of the saved B0, B0s43 and B0s44 predictions, the same
settings (checked), which is what the recipe computes.

**Experiment Z, DeBERTa zero-shot** (55 tables X1, 54 X2; the downloaded weights are float16 and ran as stored):

| | ROC-AUC | PR-AUC | A1 F1 | A1 accuracy |
|---|---|---|---|---|
| X1 (names) | 0.530 | 0.386 | 0.363 | 0.607 |
| X2 (card) | 0.584 | 0.436 | 0.409 | 0.643 |

X2 - X1: +0.054 (95 % +0.005 to +0.104), better on 31/54. **Without the leak-flagged SBA table** (X2 scores 1.000
there: the card names the charge-off columns, which are known only after a default): +0.045 (95 % -0.001 to +0.092),
better on 30/53, so the range touches 0. Above the expected +0.00 to +0.04, but not clearly above zero once the leak
is out. X2 is below 0.5 on 13 tables: a card whose label meaning is reversed makes the model rank backwards (example:
the insurance table's card reads "yes" as "defaulted on premiums"; its X2 is 0.193). This is the review of label
meanings the plan already asked for, now with evidence of what a wrong card costs.

**GPU errors.** At 17:25 the Apple GPU dropped work (`kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`) while
Phase B, the DeBERTa zero-shot run and the fine-tune test shared it; the last four DeBERTa tables came out constant.
They were moved to `runs/_failed_gpu_errors/` and run again alone; every saved file is checked for NaN or constant
predictions, and Phase B's files were clean. Lesson: at most two GPU jobs at a time, and check every prediction file
for a constant before scoring.

**Z-FT, first table (openml/46951).** The first try saved NaN predictions: the stored float16 weights loaded as
float16, AdamW's eps (1e-8) is 0 in float16, so step 1 divided by zero. Fixed by loading float32 (as the plan says),
with a check that refuses non-float32 weights and a stop on a non-finite loss; the broken file is kept in
`runs/_failed_Z_ftdeberta_nan/`. After the fix: X1 0.789, X2 0.672 (zero-shot 0.430 and 0.559; GLiNER B0 0.848,
B1e6 0.883). The loss ends near 0.70 and the predictions sit in a narrow band (0.47 to 0.49): the model ranks but is
barely moved from 0.5 by 130 steps at 1e-5. One table only: no conclusion. Time: 9 to 10 minutes an arm while sharing
the GPU with Phase B, so all 55 tables and both arms need about 9 to 17 hours.

## The sprint (plan of 2026-12-06): 3 days of tracked experiments, then the big training

Written 2026-12-06 03:10, before any of its scores. Plan: `~/.claude/plans/...eventual-planet.md` (owner-approved).
Goal: find what lets GLiNER reach or beat random forest, on most tables and at k = 10, 50, 100 and 200, and turn it
into the recipe of one big training (full fine-tuning on Colab, a LoRA retrain with more tables, or QLoRA).

**Two tracks, reported apart (the owner):** A = GLiNER alone (chooses the big training's recipe); H = GLiNER combined
with trees (the product may use it).

**Sizes, fixed before any run.** k = 10 and 50: learn from rows 1..k, check rows 51..250, all 55 selection tables.
k = 100 and 200: learn from rows 1..k, check rows 201..450, the 31 tables with a pool of at least 450 rows. Every row is
a pool row; no test row is read until the final, once-only check. With one class in rows 1..k (common at k = 10 for
rare positives) a tree model cannot be fit and scores 0.5; GLiNER's zero-shot prior still ranks, so this is a place
where the text model can earn its keep.

**Tracking.** Every run is pre-registered in `sprint_runs.json`; `exp.py register` writes `REGISTER.csv` (a line a run:
scores, gain against its reference with the bootstrap range, verdict) and `WHERE_IT_HELPS.csv` (a line a run and
table: the gain beside the table's traits from `TRAITS.csv`). The same keep rule as Phase B.

**Day 1, H1: baselines at every k** (random forest, logistic regression, boosting; TabICLv2). Expected: RF about 0.77
at k = 50 (0.767 on the 31 test tables' pools), higher at 100 and 200, close to 0.5 at k = 10 on tables with rare
positives.

**Day 1, H2: the hybrid, three rules fixed now** (`exp.hybrid`):
- hyb_boost: XGBoost starting from s x the zero-shot GLiNER logit (centred on the k rows), s in {0, 0.25, 0.5, 1, 2}
  chosen by cross-validation inside the k rows, a tie to the smaller s; s = 0 is plain XGBoost, saved as xgb@k.
- hyb_stack: logistic regression on [random forest's out-of-fold P, the zero-shot logit], fit on the k rows.
- hyb_rank: the equal-weight rank sum of tuned GLiNER (B1e6) and random forest (k = 50, where B1e6 exists).
Expected (literature: LLM-Boost, ForestLLM): +0.00 to +0.02 over RF at k = 50, more at k = 10, about 0 at k = 200.
