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
