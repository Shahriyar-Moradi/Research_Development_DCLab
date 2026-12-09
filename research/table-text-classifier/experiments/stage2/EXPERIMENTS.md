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

**Day 2b, added 2026-12-06 03:49, before any small-retrain score: more tables.** The extra-tables audit
(`sprint_data.py extra`) kept 252 of 354 tables left out by stage 2's filters (201 wide tables cut to their 40 most
useful columns, chosen by a forest on the table's own rows; 51 last-column targets whose name reads like an outcome),
100,180 rows; each kept table is learnable (AUC >= 0.55), has no one-column shortcut (< 0.95) and shares under half its
columns with every unseen table. Deviation from the plan: the 'last' tables were kept by their target's name, not by a
context card (the GPU was busy); said here. Two runs against S_y5k, tuned with pick-tune's choice:
- S_more: stage 2's mix over 870 tables (622 + 252), 5,000 rows (5.7 a table). Expected: +0.00 to +0.01.
- S_xonly: 5,000 rows from the 252 extra tables alone. A quality check: within 0.01 of S_y5k means they are as good.

### Day 1 results (2026-12-06 03:50; 55 selection tables, pool rows; `REGISTER.csv`)

Mean ROC-AUC; k = 100 and 200 on the 31 tables with a pool of 450 rows or more.

| model | k = 10 | k = 50 | k = 100 | k = 200 |
|---|---|---|---|---|
| random forest | 0.653 | **0.757** | 0.804 | 0.821 |
| logistic regression | 0.650 | 0.743 | 0.783 | 0.802 |
| boosting (sklearn HGB) | 0.500 | 0.698 | 0.767 | 0.797 |
| XGBoost (hyb_boost at s = 0) | 0.621 | 0.744 | | |
| TabICLv2 | 0.662 | 0.761 | 0.817 | **0.845** (KEEP vs RF, +0.024) |
| TabPFN v2 (evaluation only) | **0.664** | **0.769** | 0.803 | 0.842 (KEEP vs RF, +0.021) |
| hyb_boost | 0.653 | 0.745 | 0.797 | 0.819 |
| hyb_stack | 0.640 | 0.737 | 0.778 | 0.820 |
| hyb_rank (B1e6 + RF) | | 0.754 | | |
| GLiNER B0 (stage 2's tuning) | | 0.668 | | |
| GLiNER B1e6 (6 passes) | | 0.706 | | |
| GLiNER B1e10 (10 passes) | | 0.7245 (KEEP vs B1e6, +0.018, 38 of 55 better) | | |

What it says:
- **Track H missed its expected gain.** No hybrid beats random forest at any k (closest: hyb_rank −0.003, hyb_boost
  −0.000 at k = 10). The zero-shot prior adds about +0.001 over plain XGBoost, so the untuned GLiNER logit carries
  almost no information trees lack. LLM-Boost's gain came from a much stronger prior (a large LLM on Adult).
- **Track A: 10 passes is the best tuning so far** (0.7245), still 0.033 below random forest at k = 50.
- **The foundation models win at k = 200**, not at k = 50 (TabPFN +0.012 at k = 50, lower bound −0.002: drop).
- HistGradientBoosting scores 0.5 at k = 10 by construction: it needs 20 rows a leaf, so it never splits.
  `check-runs` now counts those 45 files apart instead of calling them bad.

**Where GLiNER helps (B1e10 − random forest, k = 50, by table trait; `TRAITS.csv`):**

| tables | n | mean gap |
|---|---|---|
| random forest AUC < 0.75 (hard tables) | 28 | −0.002 |
| random forest AUC >= 0.75 (easy tables) | 27 | **−0.065** |
| under 80 % numeric columns | 20 | −0.006 |
| 80 % or more numeric columns | 35 | **−0.048** |
| with a text column | 3 | +0.104 |

B1e10 beats random forest on 17 of 55 tables. It is level with trees on hard and mixed tables and loses on easy,
mostly numeric ones: tables where one or two numbers, read precisely, decide the label. Our row text gives each
number with a five-band word, and 435M weights tuned on 50 rows do not learn sharp numeric cut-offs. Lessons for the
next tests: C5 (finer number words) and full fine-tuning are the two that aim at this gap; more tables (S_more) aim at
breadth; a router (GLiNER on text and mixed tables, trees on numeric ones) is a product option for track H, not a
recipe for track A. Caveat: Spearman correlations of the gap with any single trait are weak (|rho| <= 0.30 on 55
tables); these splits are a lead, not a finding.

**Bug found and fixed (03:55): AnyJev on MPS gave NaN on every row.** Yesterday's one-table smoke test saved 200 NaN
predictions (`runs/_quarantine/Z_anyjev08_X1_mps_nan_2026-12-05`). Cause: a padded batch of 8 on MPS; batch 1 on MPS
matches CPU to 1e-5. `zeroshot_anyjev.py` now uses batch 1 on MPS, and both zero-shot scripts refuse to save a NaN.

**Order changed 2026-12-06 03:55, before any of these ran.** B1e10 won, so the "best tuning at other sizes" runs are
B1e10@k10, @k100 and @k200 (B1e6@k* marked dropped in `sprint_runs.json`), and B1e15 (15 passes, against B1e10)
asks whether the gain keeps growing; pick-tune now also considers B1e15. Day 1: F0, BC1, BC2, B1e15, B1e10@k10/100/200.
Day 2: S_y5k, S_full, S_more, S_y5k_s43, S_w25x200, S_w200x25, S_clean, S_xonly, then the rest. Expected: B1e15 within
±0.01 of B1e10 (gains from passes flatten); B1e10 below random forest at k = 100 and 200 by more than at k = 50.

**C5, added 2026-12-06 03:58, before its run: numbers as deciles (S_d10, against S_y5k).** Aimed at Day 1's gap on
numeric tables. `text_styles.py` writes a banded number as "Area: 81702 (6 of 10)" instead of "(middle)" (fewer
groups, "(3 of 7)", when values repeat), on the same rows with band edges fit on the same rows as stage 2's. Proof of
sameness: replaying the original draws rebuilds all 55 selection tables' stored texts byte for byte before any d10
text is written; `superset_d10.parquet` has the superset's 246,096 rows in the same order with the same labels; y5k_d10
has y5k's 5,000 rows and labels (4,362 texts differ; the rest have no banded number). Pre-training and tuning both use
d10. Expected: +0.00 to +0.02 at k = 50, the gain on the mostly numeric tables.

**S_dora, added 2026-12-06 04:09, before its run.** DoRA (weight-decomposed LoRA; GLiNER2's trainer has it as
`lora_use_dora`) in pre-training, the same rows, rank and seed as S_y5k. Last in Day 2's chain. Expected: within
±0.01 of S_y5k (DoRA's published gains are small at r 16).

**Day 4 tools, ready 2026-12-06 04:06, dry-run on the Mac (CPU, 40 rows, LoRA and full).** `colab_train.py` (probe and
train, any of lora / full / qlora; checks the bundle's SHA-256s and refuses a changed file; saves whole models for both
the best and the final copy), `exp.py colab-bundle` (training rows only), `stage2b_colab.ipynb` and `COLAB_GUIDE.md`.
Found in the dry run: with dev loss rising from the first check, "best" is the untouched base (warmup makes step 1's
rate 0); so both copies come back and the Mac's scores decide. QLoRA cannot be tried here (bitsandbytes needs NVIDIA):
its probe on Colab must pass first.

**A router for track H, explored 2026-12-06 04:20 (no new run; the rule is read off these same 55 tables, so these
numbers flatter it).** "B1e10 when under X % of the columns are numeric, else random forest": −0.0024 (X = 60 %),
−0.0022 (80 %), −0.0011 (90 %) against random forest; the rank sum of B1e6 and RF on the mixed tables +0.003. Even
picking the better of B1e10 and RF per table with hindsight gives only 0.778 (+0.021). Not pursued: a router cannot
lift GLiNER past trees while GLiNER is this far behind on most tables.

**C6, added 2026-12-06 04:22, before its run: S_shuf against S_y5k.** The yardstick's 5,000 rows with each row's
"column: value" parts shuffled and 10 % dropped (at least one kept; 89.9 % of parts kept), labels unchanged; tuning
and checks keep stage 2's order. Day 3 chain (`run_sprint3.sh`). Expected: within ±0.01 (stage 2 already shows each
table in one fixed order, and the check rows use that order).

**Experiment Z, Kev-0.8B and AnyJev-0.8B zero-shot, result (2026-12-06 08:31; 55 tables X1, 54 X2, rows 51–250,
no tuning).** As expected (0.50–0.58), all near chance:

| Model | X1 (names) | X2 (card) |
|---|---|---|
| GLiNER pre, untuned | 0.551 | – |
| Kev-0.8B (trained decider) | 0.552 | 0.587 |
| AnyJev on Qwen3.5-0.8B-Base (untrained) | 0.543 | 0.576 |
| DeBERTa zero-shot | 0.533 | 0.584 |

Kev vs AnyJev (trained vs untrained on one base): +0.010 X1 (95 % −0.028 to +0.048), +0.011 X2 (−0.015 to +0.038),
better on about half the tables: drop. X2 vs X1: +0.036 to +0.037, ranges cross 0: drop, though the direction
repeats across all three models. Kev vs GLiNER untuned: +0.002, better on 26/55. **Decision (the owner's condition of
2026-12-06, bigger priors only on a signal at 0.8B): no signal, so no 4B/9B prior is downloaded.** AnyJev ran beside the queue at batch 1 (MPS), two workers from
both ends, which met at the middle (109 of 109 inputs).

**The 20,000-row reference, added 2026-12-06 08:40, before Day 2's scores (S_y20k and S_y20k_s43, `run_sprint4.sh`,
after Day 3 part 1).** Stage 2's recipe on set y20k (stage 2's mix, 20,000 rows, 622 tables, sha256 83d7885a…; its
first 5,000 rows are y5k's, as both are the head of one seeded shuffle), seeds 42 and 43, tuned as every small retrain.
Two questions: what 4× the rows alone gives (against S_y5k and S_y5k_s43), and the reference that Day 2's winners,
combined, are judged against at 20,000 rows (a later chain, once Day 2's scores say what to combine). Expected: +0.00
to +0.02 over S_y5k; stage 2's full run on about 99,000 rows scores 0.7245 with the same tuning (B1e10).

**Experiment X with GLiNER, pre-registered 2026-12-06 10:25 at the owner's request, before any GLiNER X result
(S_X2 and S_X0, `card_arms.py`, Day 2's chain right after S_y5k).** Experiment X as written above, fitted into the
sprint's frame:
- X1 is the yardstick S_y5k (the same 5,000 rows, seed and settings); its noise comes from S_y5k and S_y5k_s43 (2
  seeds, not the 3 planned). S_X2 and S_X0 write y5k's rows (same rows, order and labels) with `cards.render`; every
  row is first rendered as X1 and must equal the stored text byte for byte (y5k_X0: 5,000 of 5,000, 114 rows capped).
  Tuning and check rows of the 55 selection tables are written the same way (`texts_<arm>.parquet`, `arm_<arm>.json`
  for the task and label texts); the tuning is the one pick-tune chooses for every small retrain. k = 50.
- Main comparison S_X2 against S_y5k; second, S_y5k against S_X0. Keep rule as everywhere.
- **The cards are cards_v1 as drafted, with only the 11 cards refused by the code checks drafted again** (a step
  planned on 2026-12-05; last night's try was refused because the one-model switch would have sent it to a hosted
  model; fixed in `cards.local_gateway` to name the local model). No card is changed because of any score: the Z
  results (13 tables below 0.5 under X2) are not used to edit cards, since they were read on the check rows.
- **Deviation: the owner's review of 20 cards did not happen**; the owner asked to go ahead (2026-12-06 10:20).
- Expected: X2 − X1 between −0.01 and +0.02 (after tuning on 50 rows the card's words may add little); X1 − X0 above
  +0.01. Watch: the share of X2 rows cut by the 512-token cap, reported with the result.

**Experiment Z-FT (DeBERTa fine-tuned on each table's 50 rows), stopped 2026-12-06 10:16 after 8 tables (X2 on 7).**
Stopped by the machine rule, not by its scores: table 8's X2 run held 56 GB and swap reached 23 GB (limit 6 GB). On
those 8 tables, X1: 0.696, against GLiNER B0 0.685, B1e10 0.721 and random forest 0.729 (better than RF on 2 of 8).
X2 0.669 against X1 0.691 on 7 tables (better on 3). Too few tables for the keep rule; read as: a fine-tuned DeBERTa
NLI model is about GLiNER B0's level and below B1e10 and trees, and the card did not help it. Not resumed.

**Track H, TabPFN + tuned GLiNER (exploration 2026-12-06 10:40, then pre-registered 10:45; `exp.py hyb-pfn`).**
Exploration on the 55 selection tables at k = 50 (rank blends of saved predictions, no new model): 0.8 × TabPFN's rank
+ 0.2 × B1e10's rank gives 0.774 against TabPFN 0.769 (+0.005, 95 % +0.001 to +0.009, better on 31/55) and random
forest 0.757 (+0.016, KEEP). Weight 0.35: +0.004; 0.5: +0.000; TabPFN + TabICL: +0.001. Where it helps (gain over
TabPFN): under 80 % numeric columns +0.012 (20 tables), text columns +0.024 (3), hard tables (RF < 0.75) +0.009,
mostly numeric +0.001. Unlike the zero-shot prior inside XGBoost (+0.001), the tuned GLiNER adds something the best
tabular model does not have, and only where the rows carry words.
**Pre-registered now, weight fixed at 0.2 (chosen on these same tables, so the k = 50 number flatters it):**
`hyb_pfn@kN` (the blend on every table) and `hyb_pfnmix@kN` (the blend only under 80 % numeric columns, TabPFN alone
elsewhere), each against `tabpfn@kN` and `random_forest@kN`. Fresher evidence: k = 10, 100 and 200, once B1e10@k runs
exist (Day 1's chain); the real verdict: the 31 test tables on fresh rows, once, at the end. Expected at the other k:
+0.00 to +0.01 over TabPFN; the product reading, if it holds: GLiNER is worth running beside TabPFN on tables with
words, not on numeric ones.

**C8, added 2026-12-06 10:50, before its run: numeracy rows in pre-training (S_num against S_y5k; `numeracy.py`).**
Aimed at the numeric gap (GLiNER alone −0.070 against TabPFN on mostly numeric tables, level on the rest). 980 of the
yardstick's 5,000 rows are replaced by invented rows whose answer is a number read against a threshold in the task
("is estimated salary above 2576"; above, below, or between; 98 invented tables of 4–8 numeric columns named after
real numeric columns of y5k, written by stage 1's renderer, 10 rows a table, half yes); the other 4,020 rows are y5k's
first. Question: does training the encoder to compare numbers make the tuned model read numeric tables better?
Expected: +0.00 to +0.02 overall, the gain on mostly numeric tables; a loss on mixed tables would mean the invented
rows crowd out real ones. Day 2's chain, after S_d10.

**F0, stopped 2026-12-06 10:44 at step 138 of 200 (swap rule).** Full fine-tuning of GLiNER2.5-Decide on the Mac (MPS,
fp32, batch 8, 1,600 rows): no NaN, loss 12.9 → 9.0 by step 137, about 4.5 s a step at first; then the process grew
to 59 GB, swap passed 6 GB and steps slowed to 20 s. The reload check and dev predictions were not reached.
**Consequences (2026-12-06 10:47):** S_full is dropped from the Mac's Day 2 chain; D9 (full fine-tuning against LoRA)
is answered at full size on Colab: bundle `big0` = stage 2's 98,898 training rows and settings, method full, tuned and
scored on the Mac against the cross model (LoRA, same rows). Colab is available until the end of 2026-12-08 (the
owner), so the schedule is: big0 (full, then LoRA as a control) on 6–7 December, big1 with Day 2's winners on 7–8
December. B1e10@k100/@k200 moved from Day 1 to Day 3 part 1 so Day 2's results come about 4.5 h sooner.

**Day 2 on Colab, pre-registered 2026-12-06 11:15 (the owner approved sending rows 1–250 of the 55 selection tables
to Colab, 11:05; Colab ends 2026-12-08).** `exp.py colab-day2 day2 ...` builds the bundle; `colab_day2.py` runs, for
each of 22 recipes in this order, S_y5k, S_X2, S_full, S_more, S_d10, S_num, S_X0, S_y5k_s43, S_xonly, S_clean,
S_balanced, S_w25x200, S_w200x25, S_w50x100, S_w100x50, S_lr2, S_b32, S_y5k_d1, S_dora, S_shuf, S_y20k, S_y20k_s43:
the same pre-training as `exp.small_retrain` (stage 2's settings changed only as the recipe says, the same sets, the
same length-grouped batches), then the same tuning as `exp.tune_one` on rows 1..k and predictions on rows 51..250, at
k = 50 and 10. Results are saved as `C_<recipe>[@k10]` and judged with the same keep rule, Colab runs only against
Colab runs (C_S_X2 against C_S_y5k, and so on). Differences from the Mac, fixed now:
- bf16 on an NVIDIA GPU, not fp32 on MPS; so a C_ run is never compared with a Mac run of another recipe. The pair
  C_S_y5k / S_y5k (Mac) shows how much the hardware alone moves the score.
- Tuning is B1e10's for every recipe (the best tuning when the bundle was made), not pick-tune's later choice; the
  comparisons between recipes are unaffected, as all share it.
- S_full (dropped on the Mac for memory) runs here.
- The noise floor comes from C_S_y5k against C_S_y5k_s43 (training seed) and C_S_y5k_d1 (other rows).
The Mac's own Day 2 chain keeps running as a backup until the Colab results are back, then is stopped.

## Day 2 on Colab: what happened at the start (2026-12-06, 07:20–07:45 UTC)

- **GPU.** G4 was not available (three tries), nor L4; Colab fell back to a T4. The second A100 try gave an
  A100-SXM4-80GB (High-RAM). All C_ runs are on it, bf16.
- **torchao.** Colab ships torchao 0.10.0; peft 0.21.2 refuses it at LoRA setup (ImportError). We never use torchao,
  so it is uninstalled (now in cell 2 of both notebooks).
- **Probe** (PROBE_S_y5k, 200 rows, 2 tables, k = 50): pre-training 32 s with model load; tuning 35 s a table.
  Predictions non-constant, no NaN. Serial, the 22 recipes would take about 18 h.
- **big0** (full fine-tuning, 98,898 rows, 12,361 steps) started in the background: 4.5 steps/s alone, 22.8 GB.
- **4 workers beside big0 ran out of GPU memory** (81 of 82 GB). The gliner2 trainer does not stop on an OOM batch:
  it writes it to `failed_batches.jsonl` and goes on, so the model silently sees fewer rows than the recipe says.
  Stopped after about 3 minutes, before any C_ result was written.
- **Fix:** `colab_day2.fit` refuses a fit whose trainer skipped any batch (`BatchFailed`); the recipe or table is
  logged REFUSED and redone on the next pass (a rerun skips what exists). 3 workers, `expandable_segments`.
  Checked with a stub trainer (a skipped batch raises; a clean one passes).
- **To check for big0:** the same skipped-batch file in its output folder before its copies are scored.
- **Budget (07:58):** 193.6 compute units, A100 at about 13.1 units an hour (about 14.8 GPU hours). All 22
  recipes at k = 50 and 10 would take about 14 h, leaving nothing for big1. Cut: k = 50 only, 11 recipes first
  (S_y5k, S_X2, S_full, S_more, S_y5k_s43, S_d10, S_num, S_X0, S_clean, S_balanced, S_w25x200), 2 workers capped at
  28% of the GPU each, about 3.5 h. k = 10 later, for the winners and the yardstick only. Waiting: xonly, w200x25,
  w50x100, w100x50, lr2, b32, y5k_d1, dora, shuf, y20k, y20k_s43 (most also run in the Mac chain; Mac and C_ runs are
  never compared with each other).
- **Memory leak in tuning (08:14–08:32):** each table left about 2 GB (one fp32 model copy) on the GPU even after
  `gc.collect` and `empty_cache`, inside gliner2; with each worker capped at 23 GB, tables after about the sixth were
  refused (the guard saved nothing bad). Fix: `--max-tables 4`, a fresh process every 4 tables (exit code 3, go.sh
  loops), tuning from the same pre-trained model kept on disk (`pretrained.ok`); the work folder is removed only when
  every table of the recipe exists. Tested with a stub trainer (1 pre-training, 5 tables, 3 processes). On Colab:
  memory back to 2.1 GB after a restart, a refused table redone. One tuning needs about 11 GB above what is held.

**Day 2 on Colab, first scores (2026-12-06 09:40 UTC; 55 selection tables, pool rows 51–250, k = 50, B1e10 tuning; the
files passed `check-runs`: no NaN, no constant).** C_ runs are judged only against C_ runs:

| Run | ROC-AUC | Against | Gain (95 %) | Better on | Verdict |
|---|---|---|---|---|---|
| C_S_y5k (yardstick, 5,000 rows) | 0.701 | | | | reference |
| C_S_X2 (context cards) | 0.697 | C_S_y5k | −0.003 (−0.031 to +0.026) | 29/55 | drop |

C_S_X2 is slightly better calibrated (ECE 0.142 vs 0.156; log loss 0.773 vs 0.779) but does not rank better: as
expected (−0.01 to +0.02), the card's words add nothing measurable after tuning on 50 rows. For context only (other
hardware or another pre-training size, so no verdict): random forest 0.757, TabPFN 0.769, B1e10 on the Mac's 98,898-row
cross model 0.724. The 5,000-row yardstick sits 0.024 under the full-size LoRA model, so pre-training size matters.
The noise floor (C_S_y5k_s43) is still running on Colab.

**big0 scored on the Mac, pre-registered 2026-12-06 09:50 UTC, before any big0 score (the owner chose the Mac).**
Bbig0 = big0's best copy (full fine-tuning, stage 2's 98,898 rows, Colab A100 bf16, validation loss 8.97) as the start
model, then B1e10's tuning (LoRA, 10 passes) on rows 1–50 of each selection table, checked on rows 51–250, on the Mac.
Against B1e10 (the same rows and tuning from stage 2's LoRA cross model, validation loss 9.52). Bbig0f = the final copy
(one step later) against Bbig0. Keep rule as everywhere. The copies are refused unless their weights match Colab's
SHA-256 and Colab's skipped-batch search was empty (`exp.colab_model`). Confound, said now: big0's pre-training ran in
bf16 on an NVIDIA GPU, the cross model's in fp32 on the Mac; the difference holds both the method and the machine.
Expected: +0.00 to +0.03 over B1e10 (lower validation loss; full fine-tuning moves all weights, but L12 says loss and
ranking can disagree); still under random forest (0.757). Order on the Mac: after BC1's last table, before BC2.
k = 10, 100 and 200 follow only if k = 50 keeps.

### Results, 2026-12-06 about 11:00 UTC (keep rule: gain >= 0.01, better on > half, 95 % lower bound > 0)

| Run | Reference | AUC | Gain (95 %) | Better on | Verdict |
|---|---|---|---|---|---|
| BC1 (Mac) | B1e10 0.724 | 0.734 | +0.0098 (−0.0066 to +0.0279) | 28/55 | drop (just under 0.01) |
| C_S_full: full fine-tuning in the 5,000-row pre-train (Colab) | C_S_y5k 0.701 | 0.680 | −0.0205 (−0.0418 to −0.0005) | 26/55 | drop: **worse**, the bound is below 0 |
| C_S_more: the same 5,000 rows over twice the tables (Colab) | C_S_y5k 0.701 | 0.702 | +0.0017 (−0.0143 to +0.0195) | 28/55 | drop: no change |
| Bbig0, partial (17 of 55 tables, Mac) | B1e10 0.717 on the same 17 | 0.727 | +0.0103 (−0.0200 to +0.0440) | 6/17 | not final; a few large wins, most tables worse |

Note: full fine-tuning on 5,000 rows hurt (it moves all 486M weights on little data). big0 used all 98,898 rows, so the
small result does not settle it, but it lowers the prior that big0 wins. Its full score is the test.

### Results, 2026-12-06 about 11:35 UTC (partial; the Colab runtime was lost at about 10:46 UTC)

| Run | Reference | AUC | Gain (95 %) | Better on | Verdict |
|---|---|---|---|---|---|
| Bbig0, partial (37 of 55 tables, Mac) | B1e10 0.726 on the same 37 | 0.728 | +0.0014 (−0.0154 to +0.0198) | 15/37 | not final; heading to drop |
| C_S_num, partial (34 of 55, Colab) | C_S_y5k 0.716 on the same 34 | 0.715 | −0.0004 (−0.0169 to +0.0154) | 17/34 | not final; no change |
| C_S_d10, partial (32 of 55, Colab) | C_S_y5k 0.723 on the same 32 | 0.698 | −0.0246 (−0.0588 to +0.0035) | 18/32 | not final; looks worse |

The Colab runtime ended at about 10:46 UTC (the last write to Drive), with 157.5 compute units left, so it was not the
units. The built-in browser pane holding the notebook had closed; Colab Pro has no background execution, so a closed tab
ends the runtime (most likely cause; a pre-emption cannot be ruled out). Everything written to Drive survived: 4 whole
runs (C_S_y5k, C_S_X2, C_S_full, C_S_more) and 2 partial ones. On reconnecting, Colab had no A100 and gave a T4, which
was refused (C_ runs are compared only on the A100) and deleted after 3 minutes.

### big0, final (2026-12-06 12:45 UTC)

| Run | Reference | AUC | Gain (95 %) | Better on | Verdict |
|---|---|---|---|---|---|
| Bbig0 (full fine-tuning on all 98,898 rows, Colab; tuned and scored on the Mac) | B1e10 0.724 | 0.726 | +0.0019 (−0.0132 to +0.0185) | 26/55 | **drop** |

Expected before the run: +0.00 to +0.03 and still below random forest (0.757). It landed at the bottom of that range.
Validation loss was better than LoRA's (8.97 vs 9.52) and AUC on unseen tables did not move: a lower loss on seen kinds of
rows does not buy ranking on new tables (L20 again). Bbig0f (whole_final) was stopped after 17 tables: it is whole_best
plus one step at a learning rate near 0 (steps 12361 vs 12360) and scored exactly as Bbig0 on those 17 tables.
Lesson: LoRA vs full fine-tuning is not the limit at this data size.

## big1 round (plan of 2026-12-06 evening): hints from the labelled rows

**Why.** The models ahead of us (TabPFN 0.769, TabICL 0.761) see the labelled rows while they predict; GLiNER sees one
row and learns the 50 labelled rows only through about 70 weight updates. A CPU check (no training) found a plain
counting rule, per column value "how often yes among the 50 labelled rows", scores 0.734, above tuned GLiNER (0.727 on
the same scale), and their rank mix 0.749. `hints.py` writes that count into the row: `Age: 34 (very high, yes 7 of 9)`,
after a header `labelled rows: yes 14 of 50`, strongest hint first. Checks (`hints.py check 50`, all 55 tables pass):
hints off = stage 2's text byte for byte; a labelled row's own label is not in its text; labels after row k change no
text; no column lost or gained. `hints.py rule 50` rebuilds the counting rule: 0.7318. 1,130 of the pool rows are cut by
the 512-token cap (the weakest hints go first).

**Owner's rule (2026-12-06):** Colab only for the big training (big1); every small test and all scoring on the Mac.

### H0 (pre-registered 2026-12-06 17:40, before any score)
- Change: B1e10's tuning on hint texts (`recipes/H0.json`), today's model. Reference: B1e10 (0.724).
- Expected: +0.010 to +0.025. Below +0.01 means a model that never saw hints cannot use them; the episodic pre-training
  of M_H1 is then the real test.

### Mac small tests of the big1 round (pre-registered 2026-12-06 17:55, before any score)
All: 5,000-row LoRA pre-training on the Mac (`exp.small_retrain`), then pick-tune's tuning on the 55 tables at k = 50.
Compared only with the Mac yardstick S_y5k (never with the C_ runs: another machine and precision). Noise: S_y5k_s43.
Sets from `episodes.py` (`sprint_sets.json`): an episode = k labelled rows (k from 10/20/50/100/200) and 16 query rows
of one training table, the hints counted from the k rows; lines = the 16 query rows and 4 of the labelled rows.
Non-commercial and GPL tables left out (568 of 622 training tables offered).

| Run | Set | Change vs S_y5k | Expected |
|---|---|---|---|
| S_H1 | ep_h1: 5,000 rows, 393 binary tables, hint format | hints + episodes | +0.02 to +0.05 (the main bet) |
| S_H2 | ep_h2: + "is it class X?", "column is value?", the audited extra tables (799 tables, 2,052 tasks) | more tasks | S_H1 ± 0.01 |
| S_P2 | ep_p2: ep_h2's episodes in stage 2's plain text | more tasks, no hints | S_y5k ± 0.01 |

Reading: S_H1 − S_y5k = what hints plus episodes give; S_H2 − S_P2 = what hints give with the task mix fixed;
S_P2 − S_y5k = what the extra tasks give without hints. M_H3 (invented tables) is not built yet: it is dropped first
if time is short (plan).

### H0 result (2026-12-06 21:00)
H0 vs B1e10: 0.724 → 0.725, gain +0.0009 (95 % −0.018 to +0.023), better on 25/55 → **drop**. Log loss worse (0.81 →
1.00). A model that never saw hints does not learn to use them from 50 rows of tuning (the pre-registered reading:
the episodic pre-training of S_H1 is the real test). pick-tune chose BC3 (0.7404) for the small retrains.

### S_y5k (Mac yardstick) result (2026-12-06 23:44)
S_y5k 0.714 on 55 tables (BC3 0.740 on the same rows, −0.026): the reference for S_H1, S_H2 and S_P2. Pre-training
5,000 rows took 3,256 s on the Mac; S_H1's hint pre-training runs at about 5.4 s a step (about 71 min).

### big1: the format rule (fixed 2026-12-07 01:05, before S_H1's score; the owner asleep, acting on the approved plan)
- S_H1 passes the keep rule against S_y5k (gain ≥ 0.01, better on > 27 of 55, 95 % lower bound > 0) → big1 trains on
  `big1_hint` on Colab (A100 or G4 only), after a 50-step probe that sets batch 8 or 16 and the number of parts that fit
  in the units (each part is a whole checkpoint; parts not reached are dropped, never squeezed).
- S_H1 fails → no Colab unit is spent overnight; the result and the choices go to the owner in the morning.
- Bundles built (`exp.py colab-bundle ... --parts 4`): big1_hint (650,000 rows, 1.0 GB) and big1_plain (733 MB); the
  hint bundle is on Drive at `dclab_stage2b/big1/`, all 9 SHA-256s checked there. Note: dev.jsonl holds stage 2's
  plain dev rows, so big1_hint's "best" copy is chosen on plain text; the final copy of the last part is the one scored.

### S_H1 result (2026-12-07 04:05): the hint bet fails
S_H1 vs S_y5k: 0.714 → **0.654**, gain −0.060 (95 % −0.097 to −0.022), better on 19/55 → **drop, clearly worse**.
Log loss 0.86 → 2.37: the probabilities are badly off (recall 0.75, precision 0.48).
Diagnosis (CPU, same check rows): the counting rule alone 0.732; S_H1 0.660; their rank correlation per table median
0.60. So the model does read the hints, but combines them worse than adding them up, and loses what the plain
yardstick knew. 5,000 hint rows over 393 tables were not enough to learn to weigh noisy counts.
Decision by the rule fixed at 01:05: **no Colab unit spent; big1 does not start overnight.** S_H2 and S_P2 keep running
(S_P2 tells whether the extra tasks help without hints).

### S_H2 result (2026-12-07 ~09:30)
S_H2 vs S_y5k: 0.714 → **0.640**, gain −0.074 (95 % −0.111 to −0.038), better on 12/55 → **drop, worse than S_H1**.
More tasks with hints did not fix the hint format.

### S_P2 result (2026-12-07 ~12:20, 53 of 55 tables) and the owner's decision to train big1_plain
S_P2 vs S_y5k: 0.712 → 0.719, gain +0.0075 (95 % −0.0087 to +0.0230), better on 29/53 → **drop** by the keep rule.
By the rule fixed at 01:05 big1 would not start. **The owner decided (12:30) to train big1_plain on Colab anyway**:
the Colab units end on 2026-12-08 and are lost if unused, and the direction of S_P2 is positive. Recorded as an
exception to the rule, not as a pass.

### big1_plain: what counts, fixed 2026-12-07 12:40, before the run
- The run: `big1_plain` bundle (650,000 plain rows, 805 tables, tasks target/class/column; no table with a
  non-commercial, GPL or share-alike licence; no selection, dev or test table), full fine-tuning from GLiNER2.5-Decide
  (base), 4 parts on the Colab A100, batch 8. Tuned on the Mac with the current best tuning settings (10 passes,
  head lr 3e-4) and scored on the 55 selection tables at k = 50 against `cross` with the same tuning (BC3, 0.740).
- **Better**: gain ≥ max(0.01, 2 × noise), better on more than half the tables, bootstrap 2.5 % bound > 0 → big1
  replaces cross as the best model and as the public model (licence-clean).
- **About equal**: within ±0.01 → big1 replaces the public model (licence-clean, Apache-2.0 without the data notice
  caveat), but no improvement is claimed.
- **Worse**: more than 0.01 below → cross stays; big1 is recorded and kept.
- The 31 test tables stay sealed; the owner's request (12:35) to move evaluation tables into training is answered in
  the next note.
- Expected (written before the run): 0.73 to 0.75.
- Changed before the run (12:55, the owner asked for the best settings): batch 8 → 16 (A100 80 GB; big0 peaked at 23 GB
  at 8; faster per row). Learning rates unchanged: encoder 1e-5 (the usual value for DeBERTa-v3-large at batch 16-32),
  head 1e-4. Not measured here: no run compared pre-training learning rates or batch sizes (S_lr2 and S_b32 never ran,
  the runtime was lost on 2026-12-07). Each of the 4 parts restarts its warm-up and linear decay (a warm restart).

### big1_plain started (2026-12-07 12:52, Colab G4)
- GPU: no A100 was available ("No backend with GPU available"; a later A100 request fell back to an L4, which was
  deleted unused). The owner allowed G4 (12:45): NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB.
- Probe (50 steps of part 0, batch 16, full fine-tuning): bundle SHA-256s match, 0.44 s a step, peak GPU 37.7 GB,
  peak RAM 4.8 GB. Libraries: gliner2 2.1.0, torch 2.14.1+cu130, transformers 5.24.1, peft 0.21.2, accelerate 1.15.0.
- Run: part 0 started 08:52:56 UTC from the base, 10,156 steps a part at about 3.6 steps a second (about 47 min a
  part, about 3.3 h for the 4 parts). Log and GPU state mirrored to `Drive/dclab_stage2b/big1/out_parts/` every 2 min.

### big1_plain: parts 0 and 1 done; which copy counts (fixed 2026-12-07 15:00, before any copy is scored)
- Dev loss (the same dev rows for every part; lower is better): part 0 12.81 → best **11.96** (step 8,883) → end 12.15;
  part 1 12.77, 13.51, 12.63, 13.25, 12.78, best 12.50, end 12.86. Part 1 started from part 0's end and never came
  back to part 0's best. No error, no skipped batch; 3.4 steps a second.
- Reading (not measured): each part restarts its learning rate to 1e-5, and a full fine-tune at that rate drifts
  before it settles. The restart was chosen before the run and no run compared learning rates.
- The run is left to finish (parts 2 and 3): the Colab units end on 2026-12-08, and stopping now would throw away
  part 2's first 22 minutes for a change no test supports.
- **Which copy is "big1" for the rule fixed at 12:40: the saved copy with the lowest dev loss over all parts** (today
  part 0's best, 11.96). It is tuned and scored first. The last part's final copy is scored too and reported as a
  second look, not as the result. Choosing between copies by their scores on the 55 tables is not allowed.

### big1_plain: ended after part 2 (2026-12-07 16:25)

- Colab ended the G4 runtime for inactivity at about 15:23 Mac time, 7 % into part 3. Nothing of part 3 was saved.
- Saved on Drive, each with DONE and SHA256SUMS: parts 0, 1 and 2 (`whole_best`, `whole_final`).
- Best dev loss by part: 11.96, 12.50, 12.61. Training past part 0 made the dev loss worse each time.
- Part 3 is not rerun: by the rule fixed before any score, the copy judged is part 0's best (11.96). The "last part's
  final copy" second look is now part 2's `whole_final`.
- Next: copy part 0's best and part 2's final home (SHA-256), then score them on the 55 tables when the owner allows
  Mac GPU work again (the owner stopped new Mac GPU jobs on 2026-12-07 15:23).

### S_y5k_s43 result: the seed alone moves the score by 0.025 (read 2026-12-08 02:40)
- S_y5k_s43 is S_y5k with only the random seed changed (43 instead of 42). On the 55 tables: 0.714 → **0.739**,
  gain +0.025 (95 % +0.008 to +0.044), better on 30/55. By the keep rule this "passes", though nothing changed but
  the seed. Against BC3 (0.740): −0.001, about equal.
- Reading: one seed of a 5,000-row Mac pre-training is a noisy yardstick; a gain of 0.01, and even 0.025, can come
  from the seed alone. S_P2's +0.0075 is inside that noise. S_H1 (−0.060) and S_H2 (−0.074) are still clearly worse
  (more than twice the seed's swing).
- Consequence for the rules: the keep rule's 0.01 bar is below the seed noise for Mac pre-trainings. A recipe must be
  run on two seeds at least before it is kept, and "2 × noise" must use this measured noise (0.025), not 0.01.
- Not finished (the owner stopped new Mac GPU jobs on 2026-12-07 15:23): B1e10@k10 has 9 of 55 tables; B1e15 not run.

### big1_plain: the rule it is judged by, fixed 2026-12-08 02:55, before any big1 copy is tuned or scored
- Noise, measured on the Mac before this note: changing the **tuning** seed on one fixed model moves the 55-table
  score by −0.0006 (B0 vs B0s43, 95 % −0.011 to +0.009). Changing the **pre-training** seed of a 5,000-row Mac
  retrain moves it by +0.025 (S_y5k vs S_y5k_s43). big1 is one fixed model, so the choice "serve big1 or cross"
  carries the tuning noise; the claim "training on more rows is better" carries the training noise, which one big1
  run cannot measure.
- The copies: G1 = part 0's `whole_best` (dev loss 11.96; the one judged), G2 = part 2's `whole_final` (a second
  look, never the result). Each tuned on the Mac with BC3's settings (10 passes, task lr 3e-4, seed 42) on rows 1..50
  of the 55 selection tables, scored on rows 51..250, against BC3 (0.740) scored the same way on the Mac.
- **Serve big1 instead of cross** (G1 only): gain ≥ 0.01, better on more than 27 of 55 tables, bootstrap 2.5 %
  bound > 0. **About equal** (within ±0.01): big1 becomes the public model (licence-clean), no gain claimed.
  **Worse** (below −0.01): cross stays.
- **Claim that more training rows help**: not allowed from this run unless G1's gain is ≥ 0.025 (the measured
  training-seed swing) as well; otherwise it is written as "one run, inside training noise".
- G2 is reported beside G1 and cannot change the decision. No copy is chosen by its 55-table score.
- Expected (written 2026-12-07 12:40): 0.73 to 0.75.

### big1_lowlr: a short retrain on Colab, its rule fixed 2026-12-08 03:35, before it ran
- Question: big1's dev loss fell through part 0 (12.81 → 11.96 as the learning rate decayed) and rose again in each
  later part, where the schedule restarted at encoder lr 1e-5. Is a smaller encoder learning rate better?
- The run: bundle `big1_lowlr` = big1_plain part 0 exactly (the same 162,500 rows, dev rows and `colab_train.py`;
  hashes checked equal), one schedule, `encoder_lr` 5e-6 instead of 1e-5. Nothing else differs. Script
  `colab_lowlr.sh`, run in the foreground of a cell (L43b). About 50 minutes on a G4 or A100 (≈ 12 units of the 125
  left; Colab ends tonight).
- Judged copy: its `whole_best` (lowest dev loss), named L1. Its `whole_final` is not scored.
- Scored on the Mac like G1 (BC3's tuning, rows 1..50 → rows 51..250 of the 55 selection tables), after G1 and G2.
- **Lower lr helps**: L1 ≥ G1 + 0.01 and better on more than 27 of 55 tables. **No effect**: within ±0.01.
  **Worse**: below G1 − 0.01. One run each, so this is a statement about this pair only (the training-seed swing,
  0.025, is larger than 0.01: a "helps" or "worse" below 0.025 is written as "inside training noise").
- L1 is also read against BC3 by the 02:55 rule. If both G1 and L1 pass it, the one served is the one whose rule
  says so first (G1); L1 replaces it only with a gain ≥ 0.01 over G1.

### big1_plain G1 result (read 2026-12-08 05:10, by the rule fixed at 02:55)
- G1 = part 0's `whole_best`, tuned with BC3's settings on rows 1..50, scored on rows 51..250 of the 55 selection
  tables (all 55 scored, no failure). **0.740 → 0.728, gain −0.0120 (95 % −0.0328 to +0.0069), better on 22/55.**
- By the rule: below −0.01 → **worse: the cross model stays** (served and public). Not "about equal": −0.012 is outside
  the ±0.01 band, though only just, and the interval includes 0. The rule is applied as written; no re-reading.
- "More training rows help": not shown (and the run was cut after part 2).
- Other metrics: PR-AUC 0.586 vs 0.606; log loss **0.944 vs 1.021** (better); ECE 0.169 vs 0.173. The big run gives
  better-calibrated probabilities but ranks worse.
- G2 (part 2's final copy, the second look) is being scored now (started 05:10); it cannot change this decision.
- Consequence for the licence question: the licence-clean big1 does not replace cross by this rule. Selling still
  needs either a licence-clean model that passes, or a legal opinion on cross.

### big1_plain G2 (the second look; read 2026-12-08 07:00)
- G2 = part 2's `whole_final`, same tuning and rows as G1. **0.740 → 0.739, gain −0.0017 (95 % −0.0209 to +0.0186),
  better on 22/55.** Log loss 1.115 (worse than BC3's 1.021 and G1's 0.944); PR-AUC 0.596.
- G2 does not change the decision: the rule named G1 before scoring. Choosing G2 now, after seeing both, would be
  picking the luckier of two copies; their gap (0.011) is inside the pre-training seed noise (0.025).
- What it tells us: the later copy, with the *higher* dev loss (12.61 vs 11.96), ranks better after tuning. Dev loss
  of the pre-training is not a reliable guide to the tuned score; checkpoint choice by dev loss is suspect.
- A fair way to use this: a new rule, fixed before a new run, that picks the checkpoint on held-apart selection
  tables (not these 55), then judges once here.

## lr3: does a lower encoder learning rate help? Three runs on Vast.ai, rule fixed 2026-12-08 11:45, before any run

Replaces the single big1_lowlr run (lost at 52 %, then no Colab GPU). The owner: "yes 3 runs is fine". One run
could not answer the question: two runs differing only in seed can differ by up to 0.025, more than the 0.01 asked.

**Runs** (all: big1_plain part 0's 162,500 rows and dev rows, full fine-tuning, one schedule of one pass, batch 16,
task lr 1e-4, the same trainer and base revision; whole_best kept, as for G1; Vast.ai RTX PRO 5000 48 GB, data
center; gradient checkpointing off, which changes speed only):
- **L1**: encoder lr 5e-6, seed 42.
- **L2**: encoder lr 5e-6, seed 43.
- **B2**: encoder lr 1e-5, seed 43 (G1's setting with another seed).
- Already made: **G1**: encoder lr 1e-5, seed 42 (Colab G4).

**Scoring**: each copy tuned and scored exactly as G1 (BC3's tuning: 10 passes, task lr 3e-4, seed 42; learn from
rows 1..50, score rows 51..250 of the 55 selection tables, on the Mac).

**Rule**: per table, low = mean ROC-AUC of L1 and L2; normal = mean of G1 and B2; gain = the mean over the 55 tables
of (low − normal), with a 95 % bootstrap over tables.
- **Lower lr helps**: gain ≥ 0.01, low better on more than 27/55 tables, and the bootstrap's 2.5 % bound > 0.
- **No effect**: −0.01 < gain < 0.01.
- **Lower lr is worse**: gain ≤ −0.01.
- Reported beside it, not judged: |L1 − L2| and |G1 − B2| (seed noise on the same table set; G1 vs B2 also holds
  the change of GPU), and each copy against BC3.
- **Nothing is served from this experiment.** Picking the best of four copies after seeing them would be picking the
  luckiest; serving needs its own rule fixed before a new run.
- A run that fails or skips batches is rerun once with the same settings; if it fails again, the rule is read on what
  exists and says so.

### Postponed (the owner, 2026-12-08): batch 32
- Idea: batch 32 for the next big training. Not now: lr3 runs at batch 16 under a fixed rule. At batch 32 the run
  needs ~65-70 GB (37.6 GB at 16), so a 96 GB card or checkpointing; the GPU is already at 100 % at 16, so the
  expected gain is ~10-25 % in rows a second, and the learning rate would need to change with it.
- When taken up: first a 50-step speed probe at batch 32 on an RTX PRO 6000 (cents); use it only if ≥ 20 % faster,
  with its own rule (and learning rate) fixed before the run.

## S1: reader + comparer (the structure probe), fixed 2026-12-08 16:26, before the run

**Why.** More rows, more tables, full fine-tuning and (so far: L1) a lower learning rate did not beat the cross model
(BC3 0.740); random forest is at 0.757 and TabPFN at 0.769. The models ahead see the labelled rows while they predict;
GLiNER sees one row and holds the 50 labelled rows only in tuned weights. The owner (2026-12-08): work on the
structure. S1 is the cheapest test of it: no weight is changed.

**The question.** Do GLiNER's row vectors, with no tuning, already separate yes from no well enough for a comparer?

**The run** (`s1_probe.py`). Each encoder reads rows 1..250 of the 55 selection tables once (batch 1, the table's own
task and labels in the prompt, as in tuning). Two vectors a row: `cls` = the two label vectors the answer head reads
(2 × 1024), `mean` = the encoder's last layer averaged over all tokens (1024); `both` = the two side by side. A
comparer is fit on rows 1..50 and scores rows 51..250 (never a test row). Everything (scaling included) is fit on the
50 rows only.
- Encoders: `base` (GLiNER2.5-Decide), `cross` (stage 2's), `g2` (big1_plain part 2's final copy).
- Comparers: `logreg` (L2, C chosen among 1e-4..1 by cross-validation inside the 50 rows), `knn` (cosine, 5 nearest,
  weighted), `proto` (cosine to the yes centre minus the no centre).
- 3 × 3 × 3 = 27 arms, saved as runs `S1_<encoder>_<features>_<comparer>`; each encoder's untuned answer as
  `S1_<encoder>_zeroshot`.

**Reading, fixed now.** This is exploration: 27 arms on 55 tables that have been looked at many times, so the best arm
is optimistic and nothing is served from it. Read by family (an encoder's logreg on `cls` or `both`), against BC3
(0.740, tuned), random forest@k50 (0.757) and logistic regression on the raw columns:
- **≥ 0.72** with no tuning: the vectors carry the signal → build S2 (a head trained in episodes over the training
  tables on saved vectors), then S3 (a small in-context transformer).
- **0.65 to 0.72**: S2 is still worth one try, with a trained projection.
- **≤ 0.65**: frozen vectors are not enough; a comparer must be trained together with the encoder (GPU), or the road
  is closed.
- Also reported: time a table (a comparer needs no tuning: seconds, against 1.5–2 minutes).

**Expected:** `cross` and `g2` above `base`; logreg on `cls` between 0.68 and 0.74. Unknown, said before the run.

**Disclosed:** the script's dry run (CPU, base encoder, the first table only, openml/46951) was seen before this was
written: logreg on `cls` 0.855, `mean` 0.745, zero-shot 0.417. One table; no arm or threshold was changed after it.

**The owner's decision, 2026-12-08 16:22:** the 54 training tables with non-commercial, GPL or share-alike terms are
kept out of training from now on. So the cross model (trained with them) is a reference only; a model to sell is
trained without them (big1's tables, or cross's recipe on the tables that remain).

## Track 1 (a model we can sell): steps B, C and E, fixed 2026-12-08 17:20, before any dev-table run

The owner approved the plan of 2026-12-08 (two tracks: a sellable model; a better structure). The 55 selection
tables have been looked at many times, so **choices are made on the 23 dev tables** (rows 1..50 learn, 51..250 check;
no dev table has any run yet) and judged on the selection tables. Tools: `track1.py`.

**Step B: choose the saved copy by its tuned score, not by dev loss** (lesson L45; three times a lower dev loss came
with a worse score).
- Copies, each tuned with BC3's settings (10 passes, task lr 3e-4) on the 23 dev tables: G1 (`big1_best`, part 0's
  best), G2 (`big1_p2final`, part 2's final), L1 best (`lr3_L1`), L1 final (`lr3_L1f`). BC3 itself on the dev tables
  as the reference (never a candidate: trained with the 54 tables that are now out).
- **Choice:** the highest mean dev ROC-AUC; if it is within 0.005 of G2's, G2 is kept (the candidate already named).
- Also read, no decision from it: does S1's untuned probe rank the copies as their tuned dev scores do?

**Step C: retune for the chosen copy.** BC3's tuning was chosen for the LoRA cross model.
- On the 23 dev tables, the chosen copy with: 10 passes × lr 1e-4 (`C_e10_lr1`), 20 passes × lr 1e-4 (`C_e20_lr1`),
  5 passes × lr 3e-4 (`C_e5_lr3`), against 10 × 3e-4 (step B's run).
- The best of the three goes to the selection tables only if it beats BC3's settings on dev by ≥ 0.005; else BC3's
  settings stay (the simpler choice) and C ends. On the 55 selection tables it is judged against the same copy with
  BC3's settings by the keep rule.
- Expected: no setting passes the keep rule (gains under 0.01). Said before the run.

**Step E: blend with random forest** (both are ours to sell; no new model).
- `w × forest's rank + (1 − w) × tuned GLiNER's rank` on the check rows, for the copy chosen in B (and BC3 as a
  reference). `w` chosen on the 23 dev tables among 0.2, 0.35, 0.5, 0.65, 0.8 (highest mean ROC-AUC; a tie to 0.5).
- Judged once on the 55 selection tables against random forest alone (0.757) by the keep rule. Saved as `hyb_rf@k50`.
- Expected: +0.005 to +0.015 over the forest. Under +0.01 → reported, not claimed.

**Step A (later, once):** the winner of B and C on the 31 test tables' pool rows 451–500 (learn) and 501–700 (check),
never used before, against BC3, random forest and logistic regression. Its reading is fixed before it runs, in its own
section. Rows 701–1000 stay unused.

**lr3, not completed:** the owner cancelled B2's scoring (2026-12-08 16:05), so the lr3 rule (low = mean of L1 and L2
against normal = mean of G1 and B2) cannot be read as written. L1 and L2 are reported against G1 and BC3 only. B2's
model is on the Mac (verified); scoring it later costs about 2 Mac hours.

### S1 result (2026-12-09 02:14; base, cross and G2 on all 55 selection tables)

ROC-AUC (PR-AUC) of each encoder's frozen vectors with logistic regression; the best of each family in bold:

| Encoder | untuned answer | cls | mean | both | mean + knn | mean + centres |
|---|---|---|---|---|---|---|
| base (GLiNER2.5-Decide, clean) | 0.535 | 0.718 | 0.723 | **0.723** (0.591) | 0.692 | 0.688 |
| cross (reference only: the 54 tables) | 0.529 | 0.702 | **0.735** (0.609) | 0.723 | 0.708 | 0.706 |
| G2 (big1 part 2 final, clean) | 0.530 | 0.696 | **0.718** (0.583) | 0.712 | 0.690 | 0.678 |

References: BC3 0.740 (0.606), random forest 0.757, logistic regression on the raw columns 0.743.

**Reading, by the rule fixed before the run (≥ 0.72 → build S2):** base (0.723) and cross (0.735) pass; G2 (0.718)
falls just under, in the 0.65–0.72 band. **S2 is built** (on base vectors first: clean and the better of the two
clean encoders). Against BC3 by the keep rule, every family is "drop" (none is better), as expected for a probe:
cross mean −0.005 (95 % −0.029 to +0.015, 24/55); base both −0.017; G2 mean −0.023.

**What it shows:**
- With no tuning and no weight changed, a one-second comparer on frozen vectors gets within 0.005 (cross) to 0.017
  (base) of the tuned model: reading the 50 labelled rows at prediction time carries most of the gain.
- Logistic regression beats distance comparers by 0.02–0.04: the space is not shaped for comparing; S2's learned
  projection is aimed at exactly that.
- **How the reader was trained changes its vectors:** cross (LoRA) is above base (+0.012 on mean); G2 (full fine-tuning)
  is below base (−0.005). New lesson: full fine-tuning bends the reader toward its training task; LoRA improved it.
- **Calibration, not judged by the rule but large:** log loss 0.47–0.50 and ECE about 0.08 for the probes, against BC3's
  1.021 and 0.173. The probe's probabilities are far more trustworthy than the tuned model's.
- Exploration caveat: 27 arms on tables seen many times; the best arm is optimistic. S2 is chosen on the 23 dev tables.

### D: LoRA on licence-clean rows (rule fixed 2026-12-09 02:40, before any D run; the owner's go 2026-12-09)

**Question.** Can LoRA give a model we may sell that is as good as cross (BC3 0.740), and does LoRA beat full
fine-tuning on the same clean rows? S1 adds a second reason: cross's (LoRA) frozen vectors read better than base's,
G2's (full fine-tuning) worse. D tests whether that is the method or cross's data.

**Two runs on one rented Vast machine, one after the other. Each has exactly one change:**
- **D1 "cross-clean":** cross's own recipe (stage 2's `PRE`: LoRA r 16, 1 pass, batch 8, encoder lr 1e-5, task lr
  1e-4, seed 42) on **cross's own rows** minus every row of the 54 non-free tables: 90,312 of 98,898 rows, 568 tables,
  same order (`sprint_data.py cross-clean`; each row's table recovered by replaying stage 2's draw, checked against
  kept.json and each row's column names). One change against cross: the 54 tables. Answers what removing them costs.
- **D2 "big1-LoRA":** G1's recipe (big1_plain part 0, 162,500 rows, batch 16, encoder lr 1e-5, task lr 1e-4, seed
  42) with **LoRA r 16** instead of full fine-tuning. One change against G1: the method.
- Not changed: rank (r 16, alpha 32, no dropout, GLiNER2's default modules). A bigger rank moves LoRA toward full
  fine-tuning, the thing S1 says bends the reader; it is a follow-up only if D2 beats G1.
- Every check's adapter is kept (8 a pass, about 30 MB each; `save_total_limit` 10), and both merged copies (lowest
  dev loss, final). Dev loss misled four times, so **the copy is chosen by S1's probe on the 23 dev tables** (base's
  best family, logistic regression on `both` and on `mean`; the copy with the highest dev ROC-AUC; a tie within 0.003
  to the final copy). Then only that copy is tuned and scored.

**Judging, on the 55 selection tables, by the keep rule (gain ≥ 0.01, better on more than half, 2.5 % bound > 0):**
1. Tuned (BC3's tuning, k 50): D1 against BC3 (expected a small loss: the cost of the 54 tables); D2 against G1
   (0.728). D2 or D1 within 0.01 of BC3 → a clean candidate for step A's confirmation instead of G2.
2. Frozen vectors (S1 probe, logistic regression on `mean`): D1 and D2 against base (0.723) and G2 (0.718). D2 above
   G2 by the keep rule → LoRA keeps the reader, full fine-tuning bends it (the method, not cross's data).

**Expected, said before the runs:** D1 0.725–0.740 tuned (slightly under BC3); D2 0.72–0.74 tuned, a tie with G1 more
likely than a win (on 99k rows LoRA and full tied); D2's vectors above G2's. One seed each: a difference under about
0.02 tuned is within seed noise (0.025) and is reported, not claimed.

**Cost and safety:** about 2.5 GPU hours, about $1.5–2 of the $3.40 Vast credit. Only training rows go to the machine
(no selection, dev-choice or test table row). The machine is destroyed only after both runs are home and their SHA-256
match. Scoring stays on the Mac, one GPU job at a time.

### S2: a trained comparer on frozen vectors (rule fixed 2026-12-09 02:45, before any S2 run; the owner: "also do s2 in colab gpu")

**Question.** S1's comparers were not trained (logistic regression, nearest rows, class centres). Does a comparer
*trained* across many tables to compare rows beat S1's best untrained one on the same frozen vectors?

**Vectors (no weight of the reader changes).** Base GLiNER2.5-Decide (clean), `mean` (1024, S1's base best family with
`both`; it does not depend on the number of labels). Training vectors: the first 200 rows of each of the **809 clean
training tables** (568 of stage 2 + 241 extra; every licence free; no selection, dev or test table), 161,800 rows,
computed on Colab's GPU (fp32, each table's own task and labels in the prompt, as S1). Dev (23) and selection (55)
vectors are computed on the Mac with S1's code (dev rows never leave the Mac). **Check before use:** one training
table embedded on both machines; every row's cosine ≥ 0.999, or S2 stops.

**Practice exams (episodes).** A training table, a positive class (one against the rest for more than two classes;
at least 4 rows of each side), k labelled rows with k drawn from {10, 20, 50, 100, 150} (each side at least 2), 64
other rows to answer. Each episode's vectors are centred on its labelled rows' mean and divided by the training
vectors' per-dimension spread. 10 % of the training tables are held out for early stopping (training tables only).

**Arms (all trained on the same episodes):**
- **H1 proj-proto:** a learned projection 1024 → 256, unit length; score = s × (cos to the yes centre − cos to the no
  centre), s learned. Loss: log loss on the 64 rows.
- **H2 proj-logreg:** H1's projection, then S1's logistic regression (same code, same C grid) on the projected rows.
- Adam lr 1e-3, up to 20,000 steps of 16 episodes, best held-out loss kept; three seeds (0, 1, 2).

**Choice on the 23 dev tables only** (k 50: rows 1–50 learn, 51–250 answer, as S1): the arm with the higher mean
ROC-AUC (the three seeds' predictions averaged). Reference on dev: S1 base `mean` + logistic regression.

**Judging once on the 55 selection tables, keep rule (gain ≥ 0.01, better on more than half, 2.5 % bound > 0):**
the chosen arm against S1 base `mean` + logistic regression (0.723). BC3 (0.740) and random forest (0.757) are
reported beside it.

**Learning curve (the owner's question: are 809 tables enough?).** The chosen arm is also trained on 200 and 400
tables (a seeded draw, seed 0); dev ROC-AUC at 200 / 400 / 809. Rising at 809 → more clean tables are worth
collecting; flat from 400 → more tables of this kind will not help this comparer.

**Expected, said before the run:** +0.00 to +0.02 over S1's logistic regression; beating BC3 unlikely. Reading: a
pass → S3 (an attention comparer) on these vectors; a tie → the comparer is not the bottleneck, the reader is; a loss
→ 809 tables are too few for a trained comparer.

### S2 result (2026-12-09 07:45)

**How it ran.** Vectors of the 809 clean training tables (161,800 rows): 455 tables on Colab's T4 (fp32, batch 32), then
Colab lost its runtime to inactivity at 04:27 and its Drive re-mount needed the owner's click (asleep), so the other
354 were made on the Mac (MPS, batch 1; batch 32 is about 3× slower there). The rule's check passed on both machines:
the same table, Colab against Mac, every row's cosine ≥ 0.99999994; batch 1 against 32 ≥ 0.9999998. Which tables came
from where: `exp/s2/vectors_provenance.json`. The heads trained on the Mac's CPU (about 2.5 min a run; 729 training
tables, 80 held out; seeds 0, 1, 2 stopped at steps 18,500, 14,000, 14,500). Colab spent about 2.8 compute units.

**Choice on the 23 dev tables (k 50):** S1 base `mean` + logistic regression 0.7225; H1 (centres) 0.7261; **H2
(projection + logistic regression) 0.7505** → H2 chosen.

**Judged once on the 55 selection tables, keep rule:** S2 H2 against S1 base `mean` + logistic regression:
0.7229 → **0.7371**, gain +0.0142 (95 % +0.0042 to +0.0245), better on 34/55 → **KEEP**.

| | ROC-AUC | PR-AUC | log loss | ECE | Brier |
|---|---|---|---|---|---|
| **S2 H2 (clean base reader, untouched + trained comparer)** | **0.737** | 0.604 | **0.477** | **0.080** | **0.155** |
| BC3 (cross, tuned per table; not sellable) | 0.740 | 0.606 | 1.021 | 0.173 | 0.189 |
| random forest | 0.757 | | | | |

Beside the references (reported, not the rule's question): against BC3 −0.0033 (95 % −0.024 to +0.019, 23/55): a tie.
Against random forest −0.020 (95 % −0.042 to +0.002, 18/55).

**Learning curve (dev, seed 0):** 200 tables 0.736 · 400 tables 0.738 · 809 (729 trained) 0.752; held-out loss 0.628 ·
0.598 · 0.575. Still rising at 809: **more clean tables are worth collecting** for this comparer (one seed; the step from
400 to 809 is the larger one).

**What it means.**
- A model we can sell (base GLiNER, Apache-2.0, untouched; a comparer of 0.26 M weights trained on clean tables) is as
  good as cross by ROC-AUC, answers a new table in about a second instead of 1.5–2 minutes of tuning, and its
  probabilities are far better calibrated (log loss halved).
- The comparer, not only the reader, was a bottleneck: training it across tables added +0.014 over the best untrained one.
- By the rule's reading, a pass → S3 (an attention comparer on the same vectors) is worth building, with more clean tables.
- Limits: one reader (base), k 50 only, three seeds averaged; the 55 selection tables have been seen many times (the
  choice was made on dev). A confirmation on fresh rows (step A's rows) is still owed before any claim outside this repo.

### D1 result (2026-12-09 11:00)

Copy chosen on dev by S1's probe: checkpoint-4233 (dev 0.752; final 0.739; every copy 0.728–0.752, base 0.723). Tuned with
BC3's settings, judged on the 55 selection tables:

| D1 against | their score → D1 | gain (95 %) | better on | rule |
|---|---|---|---|---|
| BC3 (cross, not sellable) | 0.7404 → 0.7414 | +0.0010 (−0.014 to +0.015) | 22/55 | tie |
| G1 (full fine-tuning) | 0.7284 → 0.7414 | +0.0130 (−0.005 to +0.030) | 34/55 | drop (bound below 0) |
| S2 H2 | 0.7371 → 0.7414 | +0.0043 (−0.021 to +0.028) | 31/55 | tie |
| random forest | 0.7573 → 0.7414 | −0.0159 (−0.042 to +0.012) | 22/55 | — |

PR-AUC 0.606 (BC3 0.606), log loss 0.937 (1.021), ECE 0.161 (0.173). **Reading (fixed before):** within 0.01 of BC3
→ D1 is the clean candidate for step A's confirmation, in place of G2. Expected a small loss; there was none: **the 54
non-free tables were not what made cross strong.**

### 1B: a bigger reader, and checkpoint averaging (rule fixed 2026-12-09 11:15, before any run; the owner: "run both")

From the Fastino research (2026-12-09): GLiNER2.5-Decide-1B (Apache-2.0; ModernBERT/Ettin encoder, 1.19 B parameters,
vectors of 1,792; revision `da610f69e987dcba7f3df3085c1e47c3c8888d58`) and the GLiDE paper's checkpoint averaging
(+0.86 points there, no new training).

**1B reader.** Question: does a 3× bigger reader give better frozen vectors?
- Dev probe (Mac; dev rows never leave the Mac): S1's embed on the 23 dev tables, logistic regression on `mean` (and on
  `both`, reported). Against base's dev `mean` + logistic regression, 0.7225.
- Passes if the 1B's dev `mean` score is ≥ 0.7325 (+0.01). Then S2 is retrained on the 1B's vectors (same settings,
  seeds 0, 1, 2, H2) and judged once on the 55 selection tables against S2 H2 (0.737) by the keep rule.
- The 1B's vectors of the 809 training tables are made on Colab (training rows only) while the Mac finishes D2, so the
  retrain can start at once; they are used only if the dev probe passes. The cross-machine check of S2's rule applies
  (one table on Colab and on the Mac: every row's cosine ≥ 0.999). Tested on the Mac's CPU before: batch 1 against 4,
  cosine ≥ 0.9999999.
- Expected: unsure. On Fastino's text test the 1B is no better (59.6 % vs 60.2 %); a bigger encoder may still give
  richer vectors. Likely between −0.01 and +0.02.

**Checkpoint averaging (D1).** Question: does averaging D1's saved copies beat the single copy chosen on dev?
- Two averages, each base + LoRA merged per copy, then the whole weights averaged (exact for merged models):
  `avg_all` = the eight copies 1411 … 11288 (11288 = final), equal weights; `avg_win` = 2822, 4233, 5644 (the chosen
  copy and its neighbours), equal weights.
- Dev probe (S1, the D rule's score: the mean of `mean` and `both` logistic-regression ROC-AUC) against D1's chosen
  copy, 0.7516. The better average is tuned and judged on the 55 selection tables against D1_pick only if its dev score
  is ≥ 0.7516 − 0.003 (a tie keeps the simpler single copy unless the average is higher by ≥ 0.003 on dev; judged
  anyway when within, because the chosen copy's 0.7516 is the best of nine and so optimistic).
- Keep rule on the 55 against D1_pick. Expected: a tie (+0.00 to +0.01); averaging smooths seeds rather than adding.

## The test programme of 2026-12-09 (plan approved by the owner; tracks P, R, S, T, B, G, O, L, Q, F)

Where every run goes (the owner, 12-09): the Mac when it finishes there within a day and needs neither huge memory nor
CUDA, measured first by a short timed run; rented GPUs for big trainings and for GLiDE sizes the Mac can't hold
(evaluation rows may go there for GLiDE inference only; the fresh exams F1/F2 never leave the Mac). Vast: $2.14 + ~$10.

### G: GLiDE, every size (rule fixed 2026-12-09 13:00, before any GLiDE score)

GLiDE (Fastino; arXiv 2611.26509; Fastino Community License, accepted by the owner 12-09) returns a calibrated
probability for a typed question about a `state`. Revisions pinned: 0.4B `16fb9d63`, 0.8B `34f575d6`, 2B `742ba093`,
9B `eff5e5ff`, 27B `061c7d43`. Its own code (`glide/` in each repo) runs in `.venv-train` (torch 2.14.1, transformers
5.24.1; its pins say 2.14.0 / 5.17.0); the CPU smoke test of 0.4B worked (load 35 s, 0.084 s a row at batch 16).

- **State:** the row's raw features as JSON (`features.parquet`, missing values left out, numbers as they are).
- **Question (fixed):** `noul`, instructions `Is "{task}" equal to "{positive}" for this record?`; P(yes) is the score.
- **G1 zero-shot:** no labelled row. Rows 51–250 of each pool (the rows every k = 50 run is checked on). Dev first,
  then the 55 for the sizes worth it. Run ids `G1_glide{size}`.
- **G2 few-shot in context:** the state is `{"labelled examples": [rows 1–50, each with its "{task}" value],
  "record": the row}`, the same question with "Using the labelled examples, " before it. Run ids `G2_glide{size}`.
  A table whose 50 rows exceed the model's token limit is reported and scored 0.5 (counted, not hidden).
- **G0 timing** on 2 dev tables per size on the Mac (rows a second, peak memory) decides Mac or cloud; recorded here.
- **Readings (fixed now):** G1 is knowledge alone; above forest's dev score would be unexpected and is checked twice.
  G2 ≥ G1 + 0.02 on dev → GLiDE learns in context, and its best size is judged on the 55 against forest and S2.
  The scores are ROC-AUC with the same bootstrap as every run; dev is a choice set, the 55 the judgement.
- **Expected (said before):** G1 0.55–0.65 (knowledge helps on named columns, not on "V1…V20"); G2 between G1 and S2,
  more likely near G1 (GLiDE was not trained on examples in context). Bigger sizes better on both.

### B (step E applied to S2; 2026-12-09 13:20, before the blend is scored)

Step E's rule (fixed 12-08 17:20) with S2 H2 as the model (it has dev and selection runs; D1 gets the same once P-B gives
its dev run): `w × forest's rank + (1 − w) × S2's rank`, `w` from 0.2, 0.35, 0.5, 0.65, 0.8 chosen on the 23 dev tables
(a tie to 0.5), judged once on the 55 against random forest alone (0.757) by the keep rule. Saved as `hyb_rf_s2@k50`.
Expected: +0.005 to +0.015 over the forest (S2 and the forest read rows differently: text vs numbers).

**B result (13:25).** Dev: forest alone 0.8067, S2 0.7505; blends 0.7725 (w 0.2) … 0.8092 (w 0.8) → `w` = 0.8. On the
55: forest 0.7573 → blend **0.7623**, gain +0.0050 (95 % +0.0009 to +0.0091), better on 32/55 → **drop** by the rule
(under +0.01), though its lower bound is above 0: a small, steady gain, reported, not claimed. Against BC3 +0.022
(−0.004 to +0.046); against TabPFN −0.007 (−0.021 to +0.007), a tie. Reading: S2 adds a little to the forest; the
forest carries the blend (w 0.8 was the edge of the grid; a wider grid is not tried on these tables).

### S4: numbers beside the vector (rule fixed 2026-12-09 13:22, before any score)

Question: does the row's own numbers (the same matrix logistic regression uses: one-hot categories, scaled numbers, fit
on the 50 labelled rows only) added beside the reader's `mean` vector beat both alone? Per-table logistic regression
(S1's `logreg` head: CV over C on the 50 rows). Two arms, chosen on the 23 dev tables: `full` (numbers + the 1024 dims)
and `pca16` (numbers + the vector's first 16 principal components, fit on the 50 rows). Readers: base and D1@4233.
Run ids `S4_{reader}_{arm}`. The best arm on dev goes to the 55, judged by the keep rule against logistic@k50 (does the
vector add to the numbers?) and against the vector alone. Expected: pca16 ≥ logistic + 0.01 on dev (the vector brings
the column names' meaning); `full` near the vector alone (1024 dims swamp ~20 numbers at 50 rows).

**S4 result (13:28).** Dev: logistic 0.7781, forest 0.8067; base vector 0.7225; S4 base full 0.7282, base pca16 0.7604,
D1 full 0.7537, **D1 pca16 0.7740** (chosen). The expectation (≥ logistic + 0.01 on dev) failed on dev (−0.004).
On the 55: **0.7570** — against logistic 0.7425 +0.0144 (+0.0017 to +0.0286), 28/55 → KEEP; against D1's vector
alone +0.021 → KEEP; against S2 +0.020 → KEEP; against **random forest 0.7573: −0.0003, a tie** (29/55).
Reading: the numbers and the reader's meaning add up; 16 components of the vector are enough (all 1024 dims swamp the
numbers). A per-table logistic regression on numbers + D1's 16 components ties random forest on the 55. Dev and the
55 disagree on the logistic comparison (dev −0.004, the 55 +0.014): reported as a selection-set result, F1/F2 decide.
Next (fixed 13:30): `S4f` = stage 2's own random forest (trees_fit_predict) with D1's 16 components as extra columns; to the 55 only if ≥ forest + 0.005 on dev; judged against forest by the keep rule.
**S4f result (13:40):** dev 0.7768 against forest 0.8067 (−0.030): 16 extra columns hurt the forest at 50 rows. Not run on
the 55. **Blend B2 (fixed 13:41, step E's rule):** `w·forest + (1−w)·S4` (D1 pca16, logistic), `w` on dev, judged on the
55 against forest; saved `hyb_rf_s4@k50`.
**B2 result (13:45):** dev w = 0.8 (0.8096). On the 55: forest 0.7573 → **0.7630**, +0.0057 (+0.0027 to +0.0085), better
on **41/55** → drop by the +0.01 bar, but the steadiest gain so far (three tables in four). Against TabPFN −0.006 (tie);
against the S2 blend +0.0007 (tie). Reading: any of our readers adds a small, reliable amount to the forest; the bar of
+0.01 is not reached at k = 50 on these tables.

### D3: which rows make a better reader? (rule fixed 2026-12-09 13:55, before any D3 row is built; the owner's go 13:50)

D1 (cross's rows, clean) beat D2 (big1's rows) by 0.017 tuned, and D1's frozen vectors beat base by +0.013 (KEEP).
The rows, not LoRA, look like the difference. Two runs on one rented Vast machine, each one change, as D:

- **D3a "no made-up tasks":** D2's exact rows (big1_plain's first 162,500, order kept) **minus every row of a
  `column` task** ("V3 is very high", the column left out). Same recipe as D2 (LoRA r 16, batch 16, 1 pass, seed 42).
  Answers: were the made-up tasks what made big1's rows weak? Row kinds are recovered by rebuilding big1_plain with a
  kind tag; the rebuild must match the original file byte for byte, else no run.
- **D3b "more real tables":** D1's exact rows plus the audited, free extra tables' real-target rows, each table's
  first 159 rows (cross's mix; multi-class targets kept as cross kept them), shuffled together (seed 0). Same recipe as
  D1 (LoRA r 16, batch 8, 1 pass, seed 42). Answers: do more real tables beat D1?
- Both sets are checked against every dev, selection, test and unseen table (none may appear).

**Choosing and judging (as D):** all checkpoints kept; the copy chosen by S1's probe on the 23 dev tables
(`d_score.py pick`). Then: (1) frozen vectors of the chosen copy on the 55 (S1 `mean` + logistic, and S4's numbers + 16
components) against D1's; (2) only a copy whose dev score beats D1's (0.7516) by ≥ 0.005 is tuned on the 55 (2 h),
judged against D1_pick (0.741) by the keep rule.

**Expected:** D3a between D2 and D1 on dev (0.735–0.750): the made-up tasks are part of the harm, the one-vs-rest
split the rest. D3b ≥ D1 by 0.005–0.015 on dev (more tables helped S2 steadily). One seed each: under 0.02 is noise.

**Cost:** about 1.5 GPU hours on a ~$0.35/h machine, about $0.6; credit $2.14. Only training rows leave the Mac.

**D2 frozen vectors (13:50):** S1 `mean` + logistic on the 55: 0.7307; against base +0.0078 (−0.005 to +0.020), 32/55
→ drop; against G2 +0.013 (−0.001 to +0.028) → drop (bound just below 0); against D1's vectors −0.005 → tie/behind.
Reading: LoRA on big1's rows does not bend the reader as full fine-tuning did (G2 0.718), but gains little; D1's rows
gain more (+0.013, KEEP). Rows matter more than the method, for the reader too.

### R4: GLiDE-0.4B as a frozen reader (rule fixed 2026-12-09 13:55, before any score)

GLiDE-0.4B's encoder (ModernBERT, 8k context) reads each row's G1 prompt (the row as JSON + the yes/no question).
`mean` = masked mean of its last layer; `cls` = the vector its readout reads. S1's probe on the 23 dev tables (logistic
regression on rows 1–50, ROC-AUC on 51–250). **Pass if dev `mean` ≥ 0.7325** (base 0.7225 + 0.01), as the 1B's rule;
a passing reader gets vectors of the 809 training tables and S2 (S2b). Expected: 0.70–0.73 (not trained on tables).
Queued on the Mac GPU after the 1B/averaging probes, then G1 zero-shot on dev for 0.4B and 2B (rule G).
**D3 rows built (14:00):** the rebuild of big1_plain matched the file byte for byte. D2's rows were 61 % `column`
tasks (99,307), 23 % target (37,572), 16 % class (25,621) — the made-up share was larger than big1's average said.
D3a: 63,193 rows, 775 tables. D3b: 128,631 rows (D1's 90,312 + 38,319 from 241 extra free tables). No evaluation table
in either. Note for the reading: D3a also has 61 % fewer rows than D2 (the one change removes rows), so a D3a ≥ D2
means the made-up rows were at best useless.

### Results, 2026-12-09 14:25: the 1B reader and checkpoint averaging (dev probes)

| Reader (dev, 23 tables, S1 probe) | mean | both | score |
|---|---|---|---|
| base | 0.7225 | 0.7198 | 0.7212 |
| D1 checkpoint-4233 (D1_pick) | 0.7498 | 0.7535 | 0.7516 |
| D1 avg_all (8 copies) | 0.7405 | 0.7431 | 0.7418 |
| **D1 avg_win** (2822, 4233, 5644) | 0.7525 | 0.7558 | **0.7541** |
| **1B** (GLiNER2.5-Decide-1B) | **0.7610** | 0.7421 | 0.7515 |

- **1B:** `mean` 0.7610 ≥ 0.7325 → **passes**; S2 is retrained on its vectors (S2b) once Colab's 809 tables are home
  (323 at 14:20).
- **avg_all:** 0.7418 < 0.7486 → not tuned. Averaging every copy mixes the weak late copies in.
- **avg_win:** 0.7541 ≥ 0.7486 and above D1_pick by 0.0025 (under the 0.003 tie margin, judged anyway as the rule says)
  → tuned on the 55 with BC3's settings (`recipes/D1_avgwin.json`, `avgwin_queue.sh`, after the GLiDE queue), keep rule
  against D1_pick.

### Result R4, 2026-12-09 14:35: GLiDE-0.4B as a reader (dev probe)

GLiDE-0.4B (ModernBERT encoder, mean of the last layer): dev `mean` **0.7399**, both 0.7306, score 0.7352.
- Rule: passes at `mean` ≥ 0.7325 → **passes** (+0.017 over base 0.7225).
- Ranking of readers on dev `mean`: 1B 0.7610 > D1 0.7498 > **GLiDE-0.4B 0.7399** > base 0.7225. The 1B stays first
  for S2b; GLiDE-0.4B's vectors are made for the 809 tables only if S2b on the 1B gains (it is a weaker reader).

### Result G1 (0.4B), 2026-12-09 14:30: GLiDE-0.4B zero-shot on dev

GLiDE-0.4B, no labelled rows, the row as JSON and "Is {task} equal to {positive} for this record?": dev ROC-AUC
**0.538** (23 tables; forest with 50 labelled rows 0.807). Near a coin flip, like GLiNER's untuned answer (0.535 on the
55). Reading: the small GLiDE's knowledge alone does not rank rows of these tables; its value, if any, is as a reader
(R4 passed). The 2B is next.

### Result G1 (2B), 2026-12-09 14:58: GLiDE-2B zero-shot on dev

GLiDE-2B zero-shot: dev ROC-AUC **0.560** (0.4B 0.538; logistic regression with 50 rows 0.778; forest 0.807). Four
times the size adds +0.02: still near a coin flip. Reading: knowledge alone does not rank these tables' rows at any
size tried; the 9B/27B zero-shot is not worth a rented GPU on this evidence. G2 (few-shot in the state) stays the
only open GLiDE question; it needs a rented GPU (0.06 rows/s on the Mac's CPU for 0.4B) and is run only if a cheap
2-table timing on the Mac's GPU shows it can finish within a day.

### D3 trained (2026-12-09 15:56)

Vast RTX 5880 Ada 48 GB (instance 64910604, $0.535/h, 14:08–15:56, about $0.97; the 24 GB RTX 4090 before it about
$0.06). D3a 14:12–14:51 (9 copies), D3b 14:51–15:56 (9 copies); peak GPU 34.9 and 27.5 GB. Every file matched the
machine's SHA-256 at home (`d_score.py verify`), no skipped batches; the machine was destroyed after the check
(`vastai show instances`: none). The copies are probed on dev after the D1 average's tuned run (`d3_queue.sh`).

### Result: checkpoint averaging, tuned on the 55 (2026-12-09 16:49)

D1_avgwin (copies 2822, 4233, 5644 averaged) vs D1_pick, tuned with BC3's settings: 0.7414 → **0.7378**, −0.0036
(95 % −0.0169 to +0.0095), better on 23/55 → **drop**. Dev had it +0.0025 ahead, inside the noise, as the tie margin
warned. Lesson: averaging LoRA copies does not help D1; the dev probe's small lead did not carry to the tuned score.

### E1: the 1B reader retrained (rule fixed 2026-12-09 18:00, before any 1B training; the owner approved the rental "if it passes")

Question: does D's recipe on GLiNER2.5-Decide-1B (1.19 B weights, pinned `da610f69`) give a better reader than D3b's
on the 0.49 B base?
- **Gate (free, before any rental):** the 1B's frozen vectors on the 55 (S1 probe, `mean` logistic regression) must beat
  base by the keep rule and be no worse than D1's reader by more than 0.005. Fails → no rental; recorded.
- **Rows:** D3b's (`sets/d3b_d1_plus_extra.jsonl`, sha `c4de9b5e…`), since D3b beat D1 on dev by far more than its bar
  (0.781 vs 0.752); D1's rows instead if D3b's tuned score on the 55 loses to D1's before the rental starts.
- **One change against D3b:** the base model (0.49 B → 1B). LoRA r 16, D's learning rates and epochs, seed 42, every
  checkpoint kept. Effective batch kept at D3b's 8 (gradient accumulation if memory needs a smaller per-step batch).
- **Machine:** an 80–96 GB card on Vast (no China hosts), chosen after a 50-step timing run (rows/s, peak memory);
  about $3–5; files home and checked by SHA-256 before the machine is destroyed.
- **Choice and judgement:** the copy by S1's probe on the 23 dev tables (with the 1B base); then frozen vectors and S4
  on the 55 against D3b's; tuned per table only if its dev probe beats D3b's chosen copy by ≥ 0.005.
- Expected: +0.00 to +0.02 over D3b on dev; a bigger model trained on the same rows may still be limited by the rows.

### Tonight's Mac queue (fixed 2026-12-09 18:05, before the D3b pick ends)

After the 1B gate (`dec1b_sel_queue.sh`), one GPU job at a time (`night_d3b.sh`):
1. **D3b tuned on the 55** (`D3b_pick`, BC3's settings): D3b's dev pick beats D1's 0.7516 by far more than 0.005, so
   by the D3 rule it is tuned; keep rule against D1_pick (0.741) and BC3 (0.740).
2. **D3b's frozen vectors on the 55** (S1 probe, `mean` logistic regression) against D1's reader (0.736).
3. **S4 on D3b's reader** (arm pca16 fixed on 12-09, no new choice): dev, then the 55, against S4 on D1's reader
   (0.757) and random forest (0.757). The new best single model if it passes.

### D3a collapsed in training (found 2026-12-09 18:45, while its copies are probed)

D3a's training loss fell to 16.6 by step 493, then jumped to 22.3 by step 986 and stayed near 22 to the end; its dev
eval loss was best at the first copy (12.92) and never improved. The dev probe follows: checkpoint-493 0.718,
986 0.628, 1479 0.617, 1972 0.589 (base 0.721). D3b, same recipe at batch 8, fell steadily (18.5 → 13–15) and gives the
best reader so far. **Reading: D3a does not answer its question** (were the made-up tasks the harm?): the run broke,
so the rows are not judged. Likely cause, unproven: batch 16 at lr 1e-4 on 63 k rows without the column tasks'
variety. A rerun (batch 8 as D3b, or a lower lr; one change, rule first) is optional and costs about $0.4.

### Result: the 1B gate on the 55 (19:35) — PASSED, E1 may rent

Frozen 1B reader, `mean` + logistic regression, 55 selection tables, k = 50:
- vs base GLiNER: 0.7229 → **0.7418**, gain +0.0189 (95 % +0.0045 to +0.0356), better on 39/55 → **KEEP**.
- vs D1's reader: 0.7361 → 0.7418, gain +0.0057 (95 % −0.0081 to +0.0215), 28/55 → not a keep, but the gate asked only
  "within 0.005 of D1's reader": the 1B is *above* it. **Gate passed.** The untrained 1B reads as well as our trained
  0.49B; E1 (LoRA on the 1B with D3b's rows) is approved by the owner once the Vast credit is added.

### Result L1: review of the 213 tables stopped by the target-name guard (19:40)

`review213.py list` → 213 tables, **172 free-licence** (41 non-free left out). Each judged by its target, values and
columns (`collect/review213/decisions.csv`): **60 accept, 6 accept with the right target** (the guessed last column
was not the outcome: Dropout, event, left, smoking, Corona, FraudFound_P), **9 for the owner**, 97 reject (ids, dates,
counts, provenance, assigned values, attributes, headerless copies, duplicates).
`review213.py audit` (sprint_data's own audit; overlap checked against all 111 unseen tables): 65 audited (the smoking
table has no `smoking` column), **41 kept, 16,197 rows** (`extra_l1.parquet`, sha `98b7e67f…`). Dropped: 10 one-column
leaks (e.g. Drug from Na_to_K, a CLV band from CLV), 11 not learnable (synthetic satisfaction scores), 4 a class under
6 rows, **1 a copy of an evaluation table** (credit-risk `not_pay`, overlap 0.77). Training rows only.
Next: these 41 join D3b's rows for E2 (1B on more tables), if the owner chooses E2.

### E2: the 1B on more tables (rule fixed 2026-12-09 19:55, before its rows are built; the owner: "Yes, E1 and E2")

Question: on the 1B, do more real tables beat D3b's? (D3b answered "yes" on the 0.49 B base, on dev.)
- **Rows:** D3b's rows + the 41 L1 tables' rows (`collect/review213/extra_l1.parquet`, sha `98b7e67f…`), each table's
  first 159 rows as cross's mix, shuffled with seed 0 (`d3_data.py e2`). Checked against every evaluation table.
- **One change against E1:** the rows (D3b → D3b + L1). Everything else as E1 (same rental, run after E1 on the same
  machine).
- **Choice and judgement:** as E1; E2 against E1 on dev by S1's probe (bar 0.005), the better copy to the 55.
- Expected: small (+0.00 to +0.01): 41 tables are 5 % more tables; the question is cheap to answer on a machine already paid for.
- Limit: E1 vs E2 is one seed each; a difference under about 0.01 on dev is noise.

### S2b: the comparer on the 1B's vectors (rule fixed 2026-12-09 20:20, before any S2b head is trained)

Question: does S2's trained comparer gain from the 1B reader, as the per-table logistic regression did (S1: 1B 0.742 vs
base 0.723 on the 55)?
- **One change against S2:** the vectors (base 1,024 → 1B 1,792; Colab T4, 809 tables, SHA-256 checked, Colab = Mac
  to cosine 0.9999998). Same rows, same settings, seeds 0/1/2, arm H2 (S2's choice on dev); no curve runs.
- Trained on the Mac CPU (`s2_train.py`); heads in `exp/s2b/heads/`. Dev and selection vectors: S1's `dec1b` (Mac).
- **Dev check:** S2b H2 against S1 dec1b mean + logreg on the 23 dev tables (reported; S2 gained +0.028 there).
- **Judged once on the 55** with the keep rule against (a) S1 dec1b mean + logreg (0.742: does the comparer still add
  on the better reader?) and (b) S2 (0.737: is S2b the better comparer?).
- Expected: +0.005 to +0.02 over S2; the comparer's gain may shrink on a stronger reader.

### Result S2b (20:45)

Heads trained on the Mac CPU (3 seeds, about 3 min each; held-out loss 0.582–0.585 against S2's 0.574–0.578), SHA-256 in
`exp/s2b/heads/SHA256SUMS`. Dev (23): S2b H2 **0.770** against 1B + logreg 0.761 (+0.009; S2 had gained +0.028 on base).
**The 55, judged once:**
- against 1B + logreg: 0.7418 → **0.7473**, +0.0055 (95 % −0.0032 to +0.0150), 31/55 → **drop** (no proven gain).
- against S2: 0.7371 → 0.7473, +0.0102 (95 % −0.0024 to +0.0216), 38/55 → **drop** by the bound (the gain is the
  rule's size and most tables agree, but the interval still touches zero).
- References: forest 0.7573, BC3 0.7404.
Reading: the 1B lifts the comparer too (S2b is the best no-tuning model on the 55 so far, 0.747), but the comparer's own
gain over a plain logistic regression shrinks on the better reader (+0.006 vs +0.014 on base), as expected. It stays
below forest (0.757) and below S4 (0.757). Next for the single-model goal: S4 on the 1B's vectors (numbers + PCA16 of the
1B mean), which needs no new data.
**Owner's decision (20:55):** S2b is kept as a **finalist** (best no-tuning model on the 55; 38/55 tables better than S2)
and goes to the fresh exams F1/F2. The rule's verdict above stays "drop": the gain is not proven on the 55. The 1B
becomes the default reader for the next S-track work (S4 on the 1B next).

### Result D3b on the 55 (21:29 tuned, 21:50 frozen)

- **Tuned** (BC3's per-table recipe from checkpoint-12054): 0.7332 against D1 0.7414, −0.0082 (95 % −0.0266 to +0.0103),
  28/55 → **drop**; against BC3 0.7404, −0.0072, 21/55 → drop.
- **Frozen** (mean + logistic regression): 0.7428 against D1's reader 0.7361, +0.0066 (95 % −0.0037 to +0.0178), 31/55 →
  **drop** (not proven). The untrained 1B gives 0.7418: the same.
- Reading: D3b's dev lead (frozen 0.781 vs 0.752, +0.029) shrank to +0.007 on the 55: most of it was the optimism of
  choosing the best of 9 copies on 23 tables. More tables did not make a better starting point for per-table tuning.
- **Consequence for E1, by its rule** ("D1's rows instead if D3b's tuned score on the 55 loses to D1's"): E1 trains on
  **D1's rows**. E2 (D3b + L1 rows) would then change two things against E1; to be settled with the owner before the rental.
- Lesson: choose a copy by the method it will be used with; a frozen probe on 23 tables over-promised by about 0.02.

### Result S4 on D3b's reader (22:00; the queue ran dev twice, the 55 rerun by hand)

S4 (row numbers + PCA16 of the reader's mean, logistic regression): dev 0.788 (S4-D1 0.774); **the 55: 0.7608**
against S4-D1 0.7570, +0.0039 (95 % −0.0012 to +0.0091), 29/55 → drop; against forest 0.7573, +0.0035 (95 % −0.0112 to
+0.0176), 30/55 → drop. **The highest single-model score on the 55 so far, but tied with forest within noise.**

### S4 on the 1B (rule fixed 2026-12-09 22:02, before the run; vectors already made on the Mac, no new data)

One change against S4-D3b: the reader (D3b → the untrained 1B, `dec1b`), PCA16 of its 1,792-dim mean, same numbers,
logistic regression. Dev then the 55 once, against S4-D3b (0.7608) and forest (0.7573) by the keep rule.
Expected: about the same (the 1B and D3b read equally on the 55 frozen: 0.742 vs 0.743).

### Result S4 on the 1B (22:05)

Dev 0.775; **the 55: 0.7565** against S4-D3b 0.7608, −0.0043 (95 % −0.0131 to +0.0056), 24/55 → drop; against forest
0.7573, −0.0008, 25/55 → drop. The 1B's richer vectors do not help S4: PCA16 keeps only 16 directions of either reader,
and the numbers carry most of S4's score. Best single model on the 55 stays S4-D3b (0.761), tied with forest.

### E runs, final plan (owner, 2026-12-09 22:10: "do all one by one"; fixed before any rental)

Three LoRA runs on GLiNER2.5-Decide-1B, one after another on one rented machine, D's recipe (r 16, batch 8, seed 42),
every checkpoint kept, each copy chosen by S1's probe on dev, judged on the 55 frozen and in S4:
- **E1** — D1's rows (`d1_clean`, 90,312 rows, 568 tables): E1's own rule, since D3b tuned lost to D1 on the 55.
- **E1b** — D3b's rows (128,631, 809 tables): against E1, one change (more tables on the 1B).
- **E2** — D3b + L1 rows (135,150, 850 tables): against E1b, one change (41 more tables).
Order E1, E1b, E2; if credit runs short, E2 is the one dropped. The 50-step timing probe runs first.
