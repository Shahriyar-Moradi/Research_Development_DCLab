# Training ledger

Every model DCLab has trained: what it is for, how it was trained, what it scored, and where its files are. The owner
asked on 2026-12-04 that nothing about a training is ever forgotten. **Add a row the day a training starts, and fill in
its result the day it is scored.** A failed or stopped run is recorded too, with its cause.

The detailed reports are beside this file (`2026-12-03_round1_report_0N.html`). Run folders are under
`training_records/training_bundle/round1/runs/` (not in git; kept on the Mac).

## Summary

| # | Date | Model | Base | Status | Result in one line |
|---|---|---|---|---|---|
| T1 | 2026-12-02/03 | Small decision classifiers (m1, m2, m3, m6) | logistic regression / boosted trees | done | 98 trained; better than the rule on 2 decisions (identifier, leakage suspect); worse on 17 of m1's 46 |
| T2 | 2026-12-02 | Decision LLM, smoke at LR 1e-4 | Qwen3.5-4B | failed (by design a smoke) | loss rose 1.34 → 3.62: learning rate too high |
| T3 | 2026-12-02 | Workflow LLM (m4), smoke | Qwen3.5-4B | failed | GPU out of memory; examples up to ~8,000 words |
| T4 | 2026-12-02 | Solver LLM (m5), smoke | Qwen3.5-4B | stopped | stopped by the owner's new rule; 6,316 of 8,295 rows longer than 2,048 tokens |
| T5 | 2026-12-02/03 | Decision LLM | Qwen3-4B-Instruct-2507 | done (stopped at ~1,170 of 1,500 steps) | 77 % right vs 64 % untrained (+13 pts, 95 % +9 to +17); rule 85 % vs model 71 % where the rule answers; **not ready** |
| T6 | 2026-12-03 | Option scoring (untrained base, for comparison) | Qwen3-4B-Instruct-2507 | done | 63.1 % on 1,241 dev rows; calibration ECE 0.335 → 0.095 with temperature |
| T7 | 2026-12-03 | GLiNER table classifier, stage 1 (per table) | GLiNER2.5-Decide | done | gate passed (3 of 4 tables, 2 of 2 real); Telco 0.847, HyperAck 0.914 AUC; about logistic's level, not above boosting |
| T8 | 2026-12-04 | GLiNER time-feature ablation (other session) | GLiNER2.5-Decide | done | fine-tuning helps without time features; with time features both tuned adapters collapsed to 0.5 |
| T9 | 2026-12-04 | GLiNER table classifier, stage 2 (cross-table) | GLiNER2.5-Decide | done; **gate failed** | 31 unseen tables, 50 rows: ours 0.695 vs TabICL 0.774 (−0.078, 95 % −0.135 to −0.027); the 622-table training helps (+0.061 over base tuned); stage 2b experiments running |

## Lessons learned (read before any new training)

Each lesson names the training it came from. Add new ones at the end of their group; never delete one, mark it
"superseded by Ln" instead.

**Before a run: time, memory, machine**

- **L1 (T9).** Time 30 to 50 real steps on the real rows before promising a run's length. The written stage 2 estimate
  was wrong by about 5× because it used one table of short, equal rows.
- **L2 (T9).** When row lengths vary, padding sets the speed, not model size. A shuffled batch pads to its longest row,
  and attention cost grows with length squared. Length-sorted batches took stage 2 from 0.71 to 3.9 rows/s.
- **L3 (T9).** Length-sorted batches put the longest rows together, so the worst batch is the true memory peak. Cap
  rows in model tokens, not only in words: numeric rows of 300 words reached 2,260 DeBERTa tokens and crashed the GPU
  at 86 GB. With a 512-token cap the worst batch used 33 GB. Test the worst batch before the long run.
- **L4 (T9).** Check the library for a switch before writing code: GLiNER2 already had a length-grouped sampler, and
  its trainer silently ignored the Apple GPU (only CUDA or CPU) until patched.
- **L5 (T9).** Check every process on the machine, not only your own, before a speed test. Probes beside another
  session's trainings read 1.34 rows/s; on a free GPU, 2.73.
- **L6 (T5).** macOS can kill a long GPU job (`ImpactingInteractivity`). Save checkpoints often and resume from them;
  the decision LLM lost the steps after its last save at 1,050.
- **L7 (T3, T4).** Check how many rows fit the context length before training an LLM: 76 % of solver rows and 19 %
  of workflow rows did not fit 2,048 tokens.
- **L8 (T9).** Activity Monitor counts GPU memory in the Python process on Apple silicon. 63 GB there with 1 GB of
  process memory is the MPS cache, not a leak. Watch swap and memory pressure instead.
- **L19 (T9).** A loop that loads and trains many models in one process leaks memory on the Apple GPU. Stage 2's
  evaluation tuned 7 tables in 20–37 s each, then 900–3,400 s each with 27 GB of swap. Run each model (or table) in
  its own process, write its result to disk, and resume from the saved files. Watch the per-item time, not only
  "still running".

**Settings**

- **L9 (T2, T5).** For LoRA on a 4B LLM in MLX, LR 1e-4 made the loss rise; 1e-5 worked.
- **L10 (T7).** GLiNER per-table training collapsed at task LR 5e-4; 1e-4 (settings v2) worked. Saving the best copy
  can hide a collapse, so check predictions spread after training.
- **L11 (T8).** Adding time features made both tuned GLiNER adapters collapse to 0.5 on every row while the untuned
  model still ranked. New input formats need a stability check before conclusions.

**Judging a model**

- **L12 (T9).** GLiNER2's loss is a sum over rows and labels, so its size says little. A loss barely below a base-rate
  guesser hid a real gain in ranking: within-table AUC 0.49 → 0.71. Judge GLiNER by AUC on validation rows, within
  each table, beside a base-rate guesser, never by the loss alone.
- **L13 (T9).** Report how many tables get near-constant predictions (spread under 0.01). A good average can hide a
  quarter of tables where the model learned only the base rate (17 of 74 in stage 2).
- **L20 (T9).** Validate a cross-table model on *unseen tables*, not only unseen rows of training tables. Stage 2's
  validation (rows of seen tables) read 0.708; on unseen tables, untrained, it read 0.545. Hold out whole tables for
  validation, and check every arm on the test tables' labelled pool rows before the single score.
- **L21 (T9).** An untrained text classifier on a new table guesses which way the label points when the task name
  and label words carry no meaning (`Status`, `binaryClass`: N/P). Below-0.5 AUC on many tables is a direction
  guess, not a bug; check the mapping, then give the meaning ("Status: yes = the loan defaulted") or tune on a few
  labelled rows.
- **L22 (T9).** Read the trainer's code for which settings it really uses. In GLiNER2 with LoRA, every trainable
  weight gets `task_lr`; `encoder_lr` is ignored (`trainer.py:1367`). LoRA alpha (32) and dropout (0) were library
  defaults, never chosen. Write the effective settings into the run record, not only the ones passed.
- **L23 (T9).** Audit the training data before training: stage 2 trained on 2 one-class tables (318 rows that teach
  nothing) and on 172 tables with 3 or more classes (27 % of rows) while every test is yes/no. Check classes,
  shortcut columns and learnability per table first (`stage2/exp.py audit`).
- **L24 (T9).** Run the scoring code end to end on made-up predictions and labels, and check every field of its output,
  before the single real score. Stage 2's `score` cut one letter too many from each arm's name, so its summary named
  boosting as the best baseline and left the gate's differences empty. The verdict happened to be right; the corrected
  summary (`TTC-005_stage2_corrected.json`) was rebuilt from the saved per-table AUCs without reading a label again.
- **L14 (T1).** Small classifiers mostly copy the hand-written rule. They only add value where the rule is weak
  (identifier, leakage suspect). Compare with the rule on the same rows, with intervals, before any claim.
- **L15 (T5).** An LLM can gain a lot over its untrained self (64 % → 77 %) and still lose to the rule (71 % vs 85 %).
  The rule is the bar, not the untrained model.
- **L16 (T7).** Trained GLiNER on one table reaches about logistic regression's level, not boosting's. Untrained, it is
  near a coin flip. Training is what makes it useful.

**Protocol**

- **L17 (T7, T9).** Fix the gate, the test rows and the collapse check before training, and read test labels once, for
  every method together. Diagnose on validation rows only. Once `score` runs, a new recipe needs fresh test rows.
- **L18 (T9).** Baseline code can fail on real tables (boosting's 255-category limit). Run every arm once on a few
  tables before the long run, not only the new model's arm.

## Details

### T1. Small decision classifiers (m1 students, m2 workflow, m3 ML decisions, m6 step-by-step)

- **For:** one small model per decision point, to check or one day replace the hand-written rule.
- **Data:** decision states turned into numbers (each band a yes/no column, name tokens, numbers kept).
- **How:** six candidates per decision: logistic regression (C 0.1, 1, 10) and HistGradientBoosting (depth 2, 3, 12).
  Chosen by 5-fold GroupKFold by table; tie goes to the simpler. Refitted on all rows, Platt-calibrated on the same
  folds. Skipped with fewer than 20 rows, 2 groups or 2 answers; id-like answers refused.
- **Machine:** CPU, five lanes at once. m1 2.6 h, m3 1.9 h, m2 5 min, m6 8 min.
- **Bug found:** one m6 job used 91 GB because answers held ids (125,660 answers in 134,173 rows); fixed by refusing
  id-like answers. Three more bugs in report 1.
- **Result (m1; m3 similar):** logistic won 28 of 46, trees 18. 27 equal to the rule, 17 worse, 2 no dev rows, 9 not
  trained. Better than the rule: `column.is_identifier` 99.94 % vs 99.77 %, `feature.leakage_suspect` 99.17 % vs
  98.40 % (half the mistakes). The paired gate test and the sealed set have **not** been run.
- **Where:** report 2 section 4; cards in `research/llm-fine-tuning/experiments/decisions/models_round1/`.

### T2–T4. LLM smoke tests (20–40 steps each, MLX LoRA on the M1 Max)

- Decision LLM, Qwen3.5-4B, LR 1e-4, batch 4, 16 layers, rank 16: loss up 1.34 → 3.62. Lesson: LR too high.
- At LR 1e-5: Qwen3.5-4B 20 s/step (loss 2.64 → 0.034); Qwen3-4B-Instruct-2507 6 s/step (7.13 → 0.026). **Chose
  Qwen3-4B-Instruct** (3.3× faster, lower loss).
- Workflow LLM: 24 layers, rank 32, batch 2 × 8: Metal out of memory (15.4 GB peak at step 1). 3,964 rows too long and
  5,956 unreadable. Needs smaller settings before its turn.
- Solver LLM: batch 1 × 8: stopped; only 1,979 of 8,295 rows fit 2,048 tokens.
- **Where:** `runs/decision_llm/20261202T184201Z`, `runs/workflow_llm/20261202T185302Z`,
  `runs/solver_llm/20261202T185848Z`; report 1 step 8.

### T5. Decision LLM

- **For:** answer DCLab's decision questions (which column is the target, leakage, split, ...).
- **Data:** 39,672 training rows (65 too long dropped), 12,644 dev rows; with and without the providers' rows.
- **How:** MLX LoRA, Qwen3-4B-Instruct-2507, 16 layers, rank 16, scale 20, batch 4, LR 1e-5, 1,500 steps planned,
  max length 2,048, prompt masked, gradient checkpointing, seed 0. Dev loss every 75 steps.
- **What happened:** macOS stopped the GPU job at about step 1,170 (`ImpactingInteractivity`). The last saved copy,
  step 1,050, had the lowest dev loss (0.017) and was tested. 1,050 × 4 = 4,200 examples, about 11 % of one epoch.
- **Result:** 77 % right on 1,210 dev questions vs 64 % untrained (+13 points, 95 % +9 to +17). Where the rule answers
  (909 questions): rule 85 %, model 71 %. **Verdict: not ready; replaces no rule.**
- **Where:** `runs/decision_llm/20261202T192733Z`; report 3.

### T6. Option scoring of the untrained base

- Qwen3-4B-Instruct-2507, no training, a probability for every option, 1,241 dev rows (up to 100 per decision), 2.6 h.
- Accuracy 63.1 %; ECE 0.335 raw, 0.095 after temperature scaling (fitted on the other half).
- **Where:** `runs/option_scoring_base/20261203-022932/SUMMARY.json`; report 1 step 7.

### T7. GLiNER table classifier, stage 1 (TTC-003)

- **For:** a decision model that reads a table row as text and classifies it (churn, late delivery), like XGBoost.
- **How:** GLiNER2.5-Decide with LoRA, trained per table on its own rows; Qwen behind GLiNER tried as a second arm.
  The first training collapsed and a Qwen cache bug was found; both fixed **before** the test rows were read.
- **Result (test ROC-AUC):**

  | Table | Boosting | Logistic | GLiNER untrained | GLiNER trained |
  |---|---|---|---|---|
  | Subscription churn (invented) | 0.658 | 0.754 | 0.675 | 0.710 |
  | Delivery late (invented) | 0.721 | 0.737 | 0.522 | 0.728 |
  | Telco churn | 0.831 | 0.844 | 0.709 | 0.842 |
  | Bank marketing | 0.799 | 0.769 | 0.497 | 0.704 |
  | Telco churn, all rows | 0.843 | 0.849 | 0.722 | 0.847 |
  | HyperAck | 0.929 | 0.898 | 0.603 | 0.914 |

  Gate passed. Verdict: about logistic's level, not better than boosting; Qwen did not help.
- **Where:** `research/table-text-classifier/`; `runs/table_text/stage1/`, `runs/table_text/real80/`; report 4.

### T8. GLiNER time-feature ablation (built by another session)

- Telco and HyperAck, one adapter seed per arm, dev rows only. Fine-tuning without time: Telco +0.232 AUC (0.854 vs
  XGBoost 0.869), HyperAck +0.041 (0.916 vs 0.919). With time features both tuned adapters scored every row at 0.5
  (a failed fit), while the untuned model still ranked. Not yet explained.
- **Where:** `research/tabular-classification/experiments/gliner_time_ablation/report/README.md` (commit bf324a8c).

### T9. GLiNER table classifier, stage 2 (TTC-005)

- **Question:** does one GLiNER trained on many public tables read a new table better than boosting, logistic
  regression, random forest and TabICL with few labelled rows?
- **Data:** 622 public open-licence tables (grouped split), 98,892 training rows (6 dropped by the trainer's record
  check), 990 validation rows; 31 unseen test tables, each with a pool of up to 1,000 labelled rows and 500 test rows.
- **How:** GLiNER2.5-Decide, LoRA r 16 (7.9 M of 494 M parameters, 1.6 %), batch 8, encoder LR 1e-5, task LR 1e-4,
  warm-up 1,236 steps, 1 epoch = 12,361 steps, seed 42. Apple GPU (MPS, patched in), length-sorted batches, each row
  capped at 300 words and 512 encoder tokens (1,379 training rows cut, no test row). Validation every 1,546 steps; best
  copy kept in `cross/best`.
- **Speed work:** shuffled whole rows 0.71 rows/s → sorted whole rows 3.73 → real run 3.9 rows/s (~6.3 h).
- **First start failed** (02:56): GPU out of memory at step 79 (86 GB); numeric rows reached 2,260 tokens. Fixed with the
  512-token cap; worst batch then 33 GB.
- **Validation loss:** 11.46 (03:56), 10.94, 10.25, 10.18, 9.55, 9.52 (08:19, best), 9.71 at the end (10:04).
- **The loss looked bad and was misleading.** GLiNER2 sums its loss over the 8 rows of a batch and over every label
  (binary cross-entropy, `reduction="sum"`), so 9.52 is about 0.6 per label. On the 990 validation rows a guesser that
  only knows each task's label share scores 9.64 and a coin flip 18.93, which suggested the model learned only base
  rates. The ranking check said otherwise (next line).
- **Within-table AUC on validation rows** (`experiments/stage2/diagnose_dev.py`, `diagnose_dev.json`; 10 unseen
  rows from each of 74 binary training tables, 1,191 pairs, CPU): base GLiNER 0.494, cross GLiNER **0.708**. But on 17
  of 74 tables the cross model's predictions barely move (spread under 0.01): there it learned only the base rate.
- **Collapse check:** passed (best loss 17 % below the first; pool spreads 0.476, 0.010, 0.013, 0.855: two tables
  barely above the 0.01 bar).
- **Baselines:** the first `evaluate trees` failed: boosting takes at most 255 categories and one table's
  `MonthlyIncome` had 526. Fixed for boosting only (the 254 most common values in the k labelled rows, the rest
  "other"); rerun 10:07, TabICL 10:08 to 10:09. 74 prediction files per baseline.
- **Memory:** Activity Monitor showed 63 GB for the training process. That was the GPU memory PyTorch's MPS allocator
  keeps for reuse (unified memory), not a leak; the process's own memory was about 1 GB; swap reached 6.2 of 7 GB.
- **Evaluation slowed by a memory leak** (found 14:48): `evaluate gliner 50` ran every table in one process. The first
  7 tables tuned in 20–37 s per arm; from the 8th, 900–3,400 s, with 27 GB of swap and 0.1 rows/s. After 4.6 hours
  only 11 of 31 tables were done. Fixed: `run_gliner.sh` runs one table per process (`TTC_TABLES_PER_PROCESS=1`)
  and resumes from the saved prediction files; no test label was read. Lesson L19.
- **Early pool check** (`experiments/stage2/pool_check.py`, `pool_check/pool_check_auc.csv`; pool rows only, never
  a test row): each arm learns from pool rows 1–50 and is checked on rows 51–250 of the 31 test tables. Mean AUC:
  TabICL 0.770, random forest 0.767, logistic 0.760, boosting 0.697, **untrained cross GLiNER 0.545**, untrained
  base 0.534. Cross GLiNER is under 0.4 on 9 tables. Its 0.708 on validation came from *seen* tables (unseen rows);
  on unseen tables, without tuning, it transfers little. Tuned GLiNER was not in this check (GPU busy). Lesson L20.
  **Why under 0.4 on 8–9 tables: not a code bug.** The label mapping was checked (the returned label is one of the
  table's words; `positive` is the minority word and y = 1 means it). The model ranks rows but guesses the label's
  direction: mean |AUC − 0.5| is 0.148 for cross (11 tables above 0.6, 8 below 0.4) and 0.143 for base, against
  0.27 for the baselines. Even with the direction set right, cross would read about 0.648 (an optimistic bound),
  under the baselines' 0.77. Task names such as `Status`, `Class` or `binaryClass` with N/P never say what "yes"
  means. Lesson L21.
- **Label meanings test** (`experiments/stage2/label_meanings.json`, written from each dataset's name, columns and
  documentation before any result; 24 of 31 tables, the 7 N/P and synthetic tables left out as unknown; pool rows
  only). Cross GLiNER untrained: original names 0.537 → plain task name 0.555 → task name and label meanings
  **0.585** (tables under 0.4: 7 → 3). Paired over tables: +0.048, 95 % CI −0.014 to +0.117, better on 14 of 24.
  Base GLiNER gains little (0.535 → 0.550). Still far under TabICL (0.735 on the same tables; difference −0.149,
  CI −0.255 to −0.053). Large gains where the meaning names the thing (pumpkin seeds 0.33 → 0.86, grid stability
  0.57 → 0.74, internet churn 0.37 → 0.65); none where knowledge of the domain is needed (vote 0.30 → 0.27,
  Titanic 0.43 → 0.41).
- **Two test tables leak the label into their columns** (found 2026-12-04, while writing meanings): SBA loans holds
  `MIS_Status` and `ChgOffDate`, and loan risk scores 1.000 for every baseline. The fixed test is not changed; the
  result is reported with and without them. Without them the baselines read 0.70–0.71 on the pool check.
- **Then (chained):** collapse check → trees and TabICL → GLiNER at k = 50, 200 (31 tables) and 1,000 (12 tables),
  each tuned 3 epochs on the first k pool rows, as `cross_tuned` and `base_tuned` → score (once).
- **Gate `TTC_GATE_v2`, fixed before training:** at k = 50, `cross_tuned` minus the best baseline above 0 with the
  bootstrap 2.5th percentile above 0, and `cross_tuned` minus `base_tuned` above 0.
- **k = 1,000 GLiNER arms dropped** (the owner, 19:55, before any test label was read; GATE `amended_2`): k = 1,000 was
  reported, not gated; the trees' and TabICL's k = 1,000 arms were kept. The chain finished k = 200 with
  `run_finish.sh` and scored at 20:02.
- **Result (scored once, 2026-12-04 20:02; corrected summary `TTC-005_stage2_corrected.json`): gate failed.**
  At k = 50 on 31 tables: TabICL 0.774, random forest 0.766, logistic 0.758, boosting 0.704, **cross tuned 0.695**,
  base tuned 0.634; not tuned: cross 0.537, base 0.531. Check 1, cross tuned minus TabICL: −0.078 (95 % −0.135 to
  −0.027), better on 11 of 31: **failed**. Check 2, cross tuned minus base tuned: +0.061 (95 % +0.004 to +0.118), better
  on 22 of 31: passed. At k = 200: TabICL 0.834, cross tuned 0.769 (−0.066, 95 % −0.097 to −0.036). Without the three
  ⚠ tables (two leak the label; CPU activity's sister was in training): ours 0.685, TabICL 0.751; the same order.
  The pool preview predicted the test well (cross tuned 0.691 → 0.695; TabICL 0.770 → 0.774). F1 at 0.5: ours 0.26 vs
  TabICL 0.58 (all 11 metrics: `results/benchmark_test_k50_summary.csv`).
- **Score bug (L24):** `score` cut one letter too many from each arm's name, so its summary named boosting as the best
  baseline and left the differences empty; `stage2.py rescore` rebuilt the summary from the saved per-table AUCs
  without reading a label again. The first file is kept as written.
- **After the score:** the data audit (L23) and the A1 cut-off (F1 0.26 → 0.48 on pool rows) start stage 2b,
  `experiments/stage2/EXPERIMENTS.md`; phase B (tuning settings) is running on 55 selection tables.
- **Where:** `research/table-text-classifier/README.md` (stage 2), `experiments/stage2/`, `runs/table_text/stage2/`
  (`chain.log`, `cross_run.json`, `check.json`); interim report 5 and the final result in report 6 (2026-12-04).
