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
| T10 | 2026-12-05/06 | GLiNER stage 2b, phase B: tuning settings on k rows (55 selection tables, pool rows) | stage 2's cross model | B1e10 kept; BC3 running | 10 tuning passes 0.7245 vs 3 passes 0.668; still 0.033 under random forest (0.757) at k = 50 |
| T11 | 2026-12-05/06 | DeBERTa-v3-large NLI, fine-tuned on each table's 50 rows (Z-FT) | deberta-v3-large-zeroshot-v2.0 | stopped at 8 tables (swap) | about GLiNER B0's level (0.696 vs RF 0.729 on 8 tables); a NaN bug from float16 weights fixed first |
| T12 | 2026-12-06 | Track H: GLiNER with trees (XGBoost prior, stacking, rank blends) and the baselines at k = 10/50/100/200 | trees, TabICLv2, TabPFN v2 | done (k = 50 blend pre-registered for k = 10/100/200) | no hybrid beats RF; 0.8 TabPFN + 0.2 tuned GLiNER ranks: 0.774 vs TabPFN 0.769 (+0.005, flattered) |
| T13 | 2026-12-06 | F0: full fine-tuning smoke test on the Mac | stage 2's base GLiNER2.5-Decide | stopped at step 138 of 200 | no NaN, loss 12.9 → 9.0; process grew to 59 GB and swap passed 6 GB; full fine-tuning moved to Colab |
| T14 | 2026-12-06 → | Day 2 small retrains (5,000 rows, one change each), on Colab A100 (`C_` runs) and the Mac (`S_` runs) | GLiNER2.5-Decide, LoRA | running | first scores (k = 50, 55 tables): yardstick C_S_y5k 0.701; cards C_S_X2 0.697 (−0.003, drop); random forest 0.757 |
| T15 | 2026-12-06 | big0: full fine-tuning on stage 2's 98,898 rows (D9 at full size) | GLiNER2.5-Decide, all 486 M weights | trained 08:52 UTC; not scored | 12,361 steps in 76 min on an A100 (bf16, 23.0 GB); validation loss 10.99 → **8.97** (LoRA stage 2: best 9.52); no skipped batch; AUC after tuning decides |
| T17 | 2026-12-07/08 | big1_plain: full fine-tuning on 650,000 training rows in 4 parts (Colab G4) | GLiNER2.5-Decide, all 486 M weights | parts 0-2 done, part 3 lost (inactivity); G1 scored | dev loss by part 11.96, 12.50, 12.61; **G1 (part 0 best) 0.728 vs BC3 0.740, −0.012 (95 % −0.033 to +0.007), better on 22/55: worse by the rule fixed before; cross stays** |
| T18 | 2026-12-08 → | big1_lowlr: part 0's rows again, encoder lr 5e-6, one schedule (Colab L4, checkpointing) | GLiNER2.5-Decide, all weights | **lost at 52 %** (runtime gone ~07:45, nothing saved to Drive) | dev loss 13.28 → 13.08 by step 5,303 (part 0 at 1e-5: 12.81 → 11.96); no tuned score |
| T19 | 2026-12-08 | lr3: full fine-tuning on big1 part 0 at a lower encoder lr (Vast.ai RTX PRO 5000) | GLiNER2.5-Decide, all weights | L1, L2 scored; B2 trained, not scored (the owner) | **L1 0.721, L2 0.730 vs G1 0.728 (−0.008, +0.002) and BC3 0.740 (−0.020, −0.010): a lower learning rate gives no gain**; rule not completed without B2 |
| T20 | 2026-12-09 | D: LoRA on clean rows (Vast.ai RTX PRO 5000, 2 h 3 min, $1.26): D1 cross's rows minus the 54 non-free tables; D2 big1 part 0 with LoRA | GLiNER2.5-Decide, LoRA r 16 | done | copy chosen by S1's probe on dev: D1 checkpoint-4233 (dev 0.752), D2 checkpoint-3807 (dev 0.725). **D1 tuned 0.741 vs BC3 0.740: a tie with no non-free table**; D1's frozen reader 0.736 (+0.013 over base, KEEP); D2 frozen 0.731 (drop); D1 copies averaged 0.738 (drop) |
| T21 | 2026-12-09 | S2: a comparer (projection 1024 → 256, 0.26 M weights) trained in practice exams on frozen base vectors of 809 clean tables (Colab T4 + Mac) | GLiNER2.5-Decide untouched | **KEEP** | **0.737 vs S1's 0.723 (+0.014, 95 % +0.004 to +0.025, 34/55); ties BC3 0.740 with clean parts only and no tuning per table; log loss 0.48 vs BC3 1.02; dev curve 200/400/809 tables 0.736/0.738/0.752** |
| T22 | 2026-12-09 | 1B reader: GLiNER2.5-Decide-1B's frozen vectors (no training) for S1 and for the 809 training tables (Colab T4, 5.5 h); S2b = S2's comparer retrained on them (Mac CPU, 3 seeds) | GLiNER2.5-Decide-1B, untouched | done | **1B + logistic 0.742 vs base 0.723 (+0.019, 39/55, KEEP; the gate for E1 passed); S2b 0.747 vs S2 0.737 (+0.010, 95 % −0.002 to +0.022): drop by the rule, kept as a candidate for F1/F2 (the owner)**; S4 on the 1B 0.757 (no gain) |
| T23 | 2026-12-09 | D3: LoRA on other rows (Vast RTX 5880 Ada, 1 h 45 min, $0.97): D3a big1 without made-up column tasks; D3b D1's rows + 241 more free tables (128,631 rows) | GLiNER2.5-Decide, LoRA r 16 | done | **D3a broke after ~step 500 (dev 0.72 → 0.57): no answer. D3b dev 0.781 (D1 0.752) but on the 55: frozen 0.743 (+0.007, drop), tuned 0.733 (−0.008 vs D1, drop); S4 on D3b 0.761 vs forest 0.757 (+0.004, tie): the best single model so far** |
| T24 | 2026-12-10 (planned) | E1, E1b, E2: LoRA on the 1B with D1's rows, D3b's rows, D3b + 41 new L1 tables; one by one on a rented 80–96 GB GPU | GLiNER2.5-Decide-1B, LoRA r 16 | bundles built and checked; waiting for Vast credit | rule in EXPERIMENTS.md "E runs, final plan"; about $9–13 |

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
- **L25 (T13).** Full fine-tuning of the 486 M-weight GLiNER on the Mac does not fit in practice. The written estimate
  (15–25 GB) ignored how the MPS cache grows: at batch 8, fp32, the process reached 59 GB by step 138 and swap passed
  6 GB, and steps slowed from 4.5 s to 20 s. On an A100 in bf16 the same training holds 22.8 GB. Full fine-tuning goes to
  an NVIDIA GPU; the Mac is for LoRA.
- **L26 (T10, cards).** Ollama loads a model with its default context unless told otherwise: Qwen at 262 k tokens held
  59 GB and swapped; the 64 k variant holds about 25 GB. Set the context length before a local model runs beside a
  training.
- **L27 (T10, T11).** Three or more jobs on the Apple GPU at once can make it drop work
  (`kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`) with no crash: four DeBERTa tables came out constant. A padded
  batch of 8 on MPS gave AnyJev NaN on every row (batch 1 matches the CPU to 1e-5). At most two GPU jobs, and check every
  prediction file for NaN and for a constant before scoring.
- **L28 (T11).** Swap can pass the limit on one heavy item long after the start: Z-FT ran 7 tables, then table 8's
  second arm held 56 GB and swap reached 23 GB. Watch swap per item and stop at the rule, not at the end of the run.

**Settings**

- **L9 (T2, T5).** For LoRA on a 4B LLM in MLX, LR 1e-4 made the loss rise; 1e-5 worked.
- **L10 (T7).** GLiNER per-table training collapsed at task LR 5e-4; 1e-4 (settings v2) worked. Saving the best copy
  can hide a collapse, so check predictions spread after training.
- **L11 (T8).** Adding time features made both tuned GLiNER adapters collapse to 0.5 on every row while the untuned
  model still ranked. New input formats need a stability check before conclusions.
- **L29 (T11).** Weights stored as float16 load as float16 unless asked otherwise. AdamW's eps (1e-8) is 0 in float16, so
  step 1 divided by zero and every prediction was NaN. Load float32 for training, refuse any other dtype, and stop on a
  non-finite loss.
- **L30 (T10).** In GLiNER tuning on 50 rows, the number of passes mattered most: 3 → 6 → 10 passes gave 0.668 → 0.706 →
  0.7245. Learning rate ×2 and batch 4 helped less; tuning only the head (B4head) was far worse (0.551): the encoder's
  LoRA must move. Try the cheap tuning settings before changing pre-training.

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
- **L31 (T12).** A weak prior adds nothing to trees: the untuned GLiNER logit as XGBoost's starting point gave +0.001.
  Published gains (LLM-Boost) came from a much stronger prior. A *tuned* GLiNER blended with TabPFN added +0.005, and only
  on tables whose rows carry words. Check the prior's own strength before expecting a hybrid gain.
- **L32 (T12).** A constant prediction is not always a bug: HistGradientBoosting scores 0.5 at k = 10 by construction
  (it needs 20 rows a leaf, so it never splits). Count such files apart, with their cause, instead of calling them bad.
- **L33 (T10).** GLiNER loses to trees mostly on easy, mostly numeric tables (−0.065 where RF ≥ 0.75; −0.048 with ≥ 80 %
  numeric columns) and is level on hard and mixed tables. Five band words per number cannot carry sharp cut-offs. Read
  where a model loses (by table trait) before choosing the next change.

**Protocol**

- **L17 (T7, T9).** Fix the gate, the test rows and the collapse check before training, and read test labels once, for
  every method together. Diagnose on validation rows only. Once `score` runs, a new recipe needs fresh test rows.
- **L18 (T9).** Baseline code can fail on real tables (boosting's 255-category limit). Run every arm once on a few
  tables before the long run, not only the new model's arm.
- **L34 (T10, cards).** A global switch can silently reroute one part of a pipeline: the one-model switch
  (settings.model_switch) would have sent the card redraft to a hosted model, and the run was refused. A step that must
  use a given model names it explicitly (`cards.local_gateway`).

**Colab and shared GPUs (T14, T15)**

- **L35 (T14, T15).** The gliner2 trainer does not stop on a GPU out-of-memory batch: it writes the batch to
  `failed_batches.jsonl` and goes on, so the model silently trains on fewer rows than the recipe says. Every fit must
  refuse a run whose output folder holds that file (`colab_day2.BatchFailed`), and every big run is checked for it
  before its copies are scored.
- **L36 (T14).** gliner2 keeps about 2 GB of GPU memory (one fp32 model copy) after each tune and predict, even after
  `gc.collect()` and `torch.cuda.empty_cache()`, on CUDA as on MPS (L19). With a 23 GB cap a worker was refused after
  about 6 tables. Fix: a fresh process every 4 tables (`--max-tables 4`, exit code 3, the launcher loops), reusing the
  pre-trained model saved on disk (`pretrained.ok`).
- **L37 (T14).** When several jobs share one GPU, give each a hard cap (`torch.cuda.set_per_process_memory_fraction`)
  and use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; add up the big job's memory (big0 22.8 GB) and every
  worker's peak before choosing the number of workers. Four, then three, workers beside big0 filled 81 of 82 GB.
- **L38 (T14).** Before planning Colab work, check which GPU was really given (`nvidia-smi`), the units left and the
  burn rate. G4 and L4 were not available; the A100 uses about 13.1 units an hour (193.6 units ≈ 14.8 h). The first
  plan (22 recipes at k = 10 and 50, about 14 h) would have left nothing for big1; it was cut to 11 recipes at k = 50.
- **L39 (T14).** Colab's image can break a library: torchao 0.10.0 made peft 0.21.2 refuse LoRA (ImportError). Run a
  small probe (200 rows, 2 tables) on the real machine before the queue; it caught this and measured the speed (32 s
  pre-training, 35 s a table).
- **L40 (T14).** Colab's terminal ignores typed text sent by browser automation; it takes key events after it is focused
  (JS `focus()`), and its screen is read through the page (JS). Keys sent without focus are lost with no error, so
  check every command's effect, not that it was sent.
- **L41 (T14).** A restarted job that appends to the same log mixes old and new lines: counts read from the log (60 OOM
  lines in w0) include the killed run's. Write a restart marker or start a new log, and count only after it.
- **L42 (T14).** On Colab, `/content/drive` is the mounted Google Drive: `du -sh /content/*` walked the whole Drive and
  hung the terminal (09:00 UTC); keys typed after it queued behind it. Never run `du`, `find` or `ls -R` over `/content/*`;
  name the folders. When the terminal freezes, a notebook cell still works (cell 8 copied big0 too).
- **L43 (T14).** The Colab runtime ended at about 10:46 UTC with 157.5 units left and 5 recipes not started: the
  browser pane holding the notebook had closed, and Colab Pro has no background execution (most likely cause). Keep the
  notebook's tab open while a job runs and check the Drive mirror's age every 15 minutes (`colab_status.sh` prints it;
  over 300 s means it stopped). On reconnecting, Colab may hand out a smaller GPU without asking (a T4, "The selected
  GPU type was not available"): look at the GPU before starting anything, and refuse a machine the reference runs did
  not use. What saved the work: results written to Drive per table, not kept on `/content`.

- **L44 (T16).** Writing counts from the labelled rows into the text ("yes 7 of 9") made a 5,000-row pre-trained
  model clearly worse (−0.060), though the counts alone score 0.732. The model followed the counts (rank correlation
  0.6) but weighed them worse than a sum, and its probabilities broke (log loss 2.4). A signal that simple code can
  add up should be added by code (a hybrid), not handed to the text model to learn from a few thousand rows.

- **L45 (T17).** Four times the rows did not help: big1's first part (162,500 rows) already gave the best dev loss,
  and each later part, restarting the learning rate at 1e-5, made it worse. After tuning, its best copy scored 0.012
  below the cross model (inside noise for "more rows", below the −0.01 bar for serving). More rows are not the lever
  at this learning rate; a schedule restarted per part is suspect. Log loss improved (0.944 vs 1.021): the big run
  calibrates better without ranking better.

- **L46 (T18).** A run that saves only at its end loses everything when the runtime goes. big1_lowlr died at 52 % after
  3.5 h on the L4 with no checkpoint on Drive. Every Colab run copies its best checkpoint to Drive at each evaluation.

- **L47 (T23).** Choose a copy by the method it will be used with. D3b's copy was chosen by a frozen probe on 23 dev
  tables (+0.029 over D1); tuned per table on the 55 it lost by 0.008. The best of nine copies on 23 tables is
  optimistic by about 0.02.

- **L48 (T22, T23).** A bigger or better-trained reader lifts what reads its vectors directly (logistic regression, the
  comparer) but not S4: S4 keeps only 16 directions and the row's numbers carry most of its score (D1, D3b, 1B: 0.757,
  0.761, 0.757).

- **L49 (T20, T23).** Averaging LoRA copies did not help (D1: −0.004), and a LoRA run on big1 without made-up tasks
  (D3a) diverged at ~step 500 at D's learning rate: watch the loss of every run in its first 1,000 steps.

- **L50 (T22).** GPUs are not always there when wanted: Colab gave a T4 when an A100 or G4 was asked for, and an Azure
  free trial has no GPU quota at all. Keep a run ready for two places (Vast and Colab) with the same bundle.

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

### T10. Stage 2b, phase B: tuning settings (2026-12-05/06; Mac, MPS)

- **Question:** with stage 2's cross model unchanged, which tuning on a table's k labelled rows reads its other rows best?
- **Data:** the 55 selection tables (not the 31 test tables); tune on pool rows 1–50, check on pool rows 51–250. No test row.
- **Keep rule (fixed before):** gain ≥ max(0.01, 2 × seed noise), better on more than half of the tables, bootstrap 2.5 %
  bound above 0. Seed noise from B0, B0s43, B0s44: means 0.668, 0.667, 0.666 (sd 0.0011), so the bar is 0.01.
- **Results (ROC-AUC, mean over 55 tables):**

  | Recipe | Change | ROC-AUC | Verdict |
  |---|---|---|---|
  | B0 | stage 2's tuning (3 passes, LR 1e-4, batch 8) | 0.668 | baseline |
  | B1e6 | 6 passes | 0.706 (+0.039, 42/55) | keep |
  | B2lr2 | LR ×2 | 0.695 (+0.028, 33/55) | keep |
  | B3b4 | batch 4 | 0.689 (+0.022, 36/55); log loss 0.688 → 0.849 | keep, less calibrated |
  | B5mean | plain-words task and label meanings | 0.673 (12/55) | drop |
  | B6avg | mean of 3 seeds | 0.669 | drop |
  | B4head | LoRA on the head only | 0.551 (−0.117) | drop |
  | B1e10 | 10 passes | **0.7245** (+0.018 over B1e6, 38/55) | keep: best so far |
  | B2lr3 | LR ×3 | 7 tables only | not judged |
  | BC1, BC2, B1e15, BC3 | combinations; 15 passes; 10 passes + LR ×3 | running in the Mac chain (BC3 at table 49 of 55, 08:37 UTC) | |

- **Against the bar:** random forest 0.757 at k = 50; B1e10 is 0.033 below, better on 17 of 55 tables. Level on hard
  and mixed tables, behind on easy numeric ones (L33).
- **Bugs and fixes:** AnyJev NaN on MPS with padded batches (batch 1 now; NaN refused; L27); the Apple GPU dropped work
  with three jobs at once (constant files moved to `runs/_failed_gpu_errors/`, rerun alone; L27).
- **Where:** `research/table-text-classifier/experiments/stage2/EXPERIMENTS.md` (Phase B, Day 1 results),
  `REGISTER.csv`, `WHERE_IT_HELPS.csv`, `recipes/*.json`; runs in `runs/table_text/stage2/exp/runs/`.

### T11. DeBERTa NLI fine-tuned on each table's 50 rows (experiment Z-FT; 2026-12-05/06; Mac, MPS)

- **Question (the owner):** zero-shot is unfair to DeBERTa; how does it do tuned on the same 50 rows as GLiNER?
- **How (fixed before):** a fresh `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` per table, full fine-tuning, AdamW LR
  1e-5, 10 % warm-up, weight decay 0.01, batch 8, 10 passes (about 130 steps), seed 42, fp32, 512 tokens; two arms
  (X1 names, X2 context card). Weights not kept; predictions, settings and loss curves are.
- **Bug first:** the first table saved NaN predictions: float16 weights + AdamW eps (L29). Fixed (float32, dtype check,
  stop on non-finite loss); broken file kept in `runs/_failed_Z_ftdeberta_nan/`.
- **Stopped** 2026-12-06 10:16 after 8 tables (X2 on 7): table 8's X2 held 56 GB, swap 23 GB (L28). Not resumed.
- **Result (8 tables, too few for the keep rule):** X1 0.696 vs GLiNER B0 0.685, B1e10 0.721, random forest 0.729.
  X2 0.669 vs X1 0.691 (7 tables). Reading: about GLiNER B0's level; the card did not help.
- **Zero-shot context (experiment Z, no training, 55 tables):** DeBERTa X1 0.533 / X2 0.584; Kev-0.8B 0.552 / 0.587;
  AnyJev on Qwen3.5-0.8B 0.543 / 0.576; GLiNER untuned 0.551. All near chance as expected; no signal, so no bigger
  prior (4B/9B) was downloaded (the owner's condition).

### T12. Track H and the baselines at every k (2026-12-06; CPU, TabICL/TabPFN on MPS)

- **Baselines (mean ROC-AUC; k = 100 and 200 on the 31 tables with ≥ 450 pool rows, checked on rows 201–450):**

  | model | k = 10 | k = 50 | k = 100 | k = 200 |
  |---|---|---|---|---|
  | random forest | 0.653 | 0.757 | 0.804 | 0.821 |
  | logistic regression | 0.650 | 0.743 | 0.783 | 0.802 |
  | HistGradientBoosting | 0.500 (L32) | 0.698 | 0.767 | 0.797 |
  | TabICLv2 | 0.662 | 0.761 | 0.817 | 0.845 (keep vs RF) |
  | TabPFN v2 (evaluation only; never trains our model) | 0.664 | 0.769 | 0.803 | 0.842 (keep vs RF) |

- **Hybrids:** hyb_boost (XGBoost from s × zero-shot GLiNER logit) 0.653 / 0.745 / 0.797 / 0.819; hyb_stack 0.640 /
  0.737 / 0.778 / 0.820; hyb_rank (B1e6 + RF, k = 50) 0.754. None beats random forest (L31).
- **Exploration, then pre-registered:** 0.8 × TabPFN rank + 0.2 × B1e10 rank at k = 50: 0.774 vs TabPFN 0.769 (+0.005,
  95 % +0.001 to +0.009, 31/55), chosen on these same tables, so it flatters. `hyb_pfn@k` and `hyb_pfnmix@k` wait for
  B1e10 at k = 10, 100, 200; the real verdict is the once-only test.
- **A router** (GLiNER on mixed tables, trees elsewhere) explored and not pursued: even per-table hindsight gives +0.021.

### T13. F0: full fine-tuning smoke test on the Mac (2026-12-06 10:34–10:44 local)

- **Purpose:** find full fine-tuning's bugs and cost on the Mac before paying for a GPU.
- **How:** stage 2's base GLiNER2.5-Decide, LoRA off (486,444,053 of 486,444,053 weights trainable), MPS, fp32, batch 8,
  200 steps on 1,600 rows; then dev predictions and a reload check.
- **What happened:** no NaN; loss 12.9 → 9.0 by step 137; 4.5 s a step at first. Then the process grew to 59 GB, swap
  passed 6 GB and steps slowed to 20 s; stopped at step 138 by the swap rule. Reload check and predictions not reached.
- **Decision:** S_full left the Mac's chain; full fine-tuning is answered on Colab (T15, and S_full in T14). Lesson L25.

### T14. Day 2 small retrains (from 2026-12-06; Colab A100 `C_` runs, and the Mac chain `S_` runs)

- **Question:** which single change to *pre-training* helps, at 5,000 training rows (against the yardstick S_y5k)?
  Recipes, each pre-registered in `EXPERIMENTS.md` before its score: S_X2 / S_X0 (context cards / coded names),
  S_full (full fine-tuning), S_more (870 tables), S_d10 (numbers as deciles), S_num (numeracy rows), S_clean,
  S_balanced, S_w25x200 (25 tables × 200 rows), S_y5k_s43 (seed noise), and 11 more waiting.
- **Colab setup:** bundle `day2` (training rows, and pool rows 1–250 of the 55 selection tables, approved by the owner
  2026-12-06; no test row leaves the Mac); runner `colab_day2.py`, launcher `colab_go.sh`, status reader
  `colab_status.sh` (both kept beside it). A100-SXM4-80GB, bf16, tuning B1e10 for every recipe, k = 50. C_ runs are
  compared only with C_ runs; C_S_y5k against the Mac's S_y5k shows what the hardware alone moves.
- **Timeline (UTC):**
  - 07:20 GPU: G4 and L4 not given, fell back to T4; a retry gave the A100 (L38).
  - 07:25 torchao ImportError at LoRA setup; uninstalled, now in both notebooks (L39).
  - 07:30 probe PROBE_S_y5k: 32 s pre-training, 35 s a table; predictions fine.
  - 07:35 four workers beside big0: GPU 81 of 82 GB, the trainer skipped OOM batches silently (L35). Stopped in about
    3 minutes, before any result was written. Fix `BatchFailed`; three workers, `expandable_segments`.
  - 07:58 budget: 193.6 units at about 13.1 units an hour. Plan cut to 11 recipes at k = 50, 2 workers capped at
    28 % of the GPU each (L37, L38).
  - 08:14–08:32 the 2 GB-per-table leak: tables after about the sixth refused (nothing bad saved). Fix:
    `--max-tables 4` with process restarts and the saved pre-trained model (L36). Checked: memory back to 2.1 GB after
    a restart, a refused table redone.
  - 08:37 C_S_y5k 25 and C_S_X2 20 of 55 tables done, about 50 s a table a worker; about 5 h for the 11 recipes.
- **Also on disk:** one `C_S_y5k@k10` table from the first launch (before the cut to k = 50); kept, not used.
- **Mac chain:** `run_sprint.sh`, `run_sprint2–4.sh` keep running as a backup until the C_ results are back.
- **Result:** not scored yet (filled in the day it is scored).

### T15. big0: full fine-tuning at full size (2026-12-06, Colab A100)

- **Question (D9 at full size):** does training all 486 M weights beat stage 2's LoRA (1.6 % of the weights) on the same
  rows and settings?
- **How:** bundle `big0` = stage 2's 98,898 training rows and settings, method full, encoder LR 1e-5, task LR 1e-4,
  batch 8, 1 epoch = 12,361 steps, bf16, `colab_train.py` (checks the bundle's SHA-256s). Both the best and the final
  copy come back; the Mac tunes and scores them against the cross model (LoRA, same rows).
- **Progress:** 4.5 steps/s alone, 3.5 beside the two workers; 22.8 GB. 08:37 UTC: step 9,269 of 12,361 (75 %), about
  15 min left; no OOM line and no `failed_batches.jsonl` in its log so far.
- **Finished 08:52 UTC:** 12,361 steps in 4,579 s (0.37 s a step), peak 23.0 GB GPU and 4.7 GB RAM. Validation loss
  (best so far at each check): 10.99, 10.78, 10.75, 9.88, 9.42, 9.23, 9.06, **8.97** (the last check, the best). Training
  loss, mean of each 1,000 steps: 11.88 → 8.57. Stage 2's LoRA on the same rows and validation set: best 9.52, final
  9.71; a label-share guesser 9.64. The loss is not the verdict (L12): AUC after tuning on the selection tables is.
- **No skipped batch:** the log has no "Recorded failing batch" line.
- **Copies:** `whole_best` and `whole_final` (about 1.9 GB each) copied to Drive by notebook cell 8 (09:12 UTC), then to
  the Mac. Curves: `exp/colab/curves/big0_train_loss.csv`, `big0_eval_loss.csv`. Full record: `stage2/COLAB_RUNS.md`.
- **Next:** score best and final on the Mac (tuning on the selection tables at k = 10, 50, 100, 200) against the cross
  LoRA model, random forest and TabPFN.

### T22–T24. The 1B reader, D3, and the E runs (2026-12-09)

Every rule, number and reading is in `research/table-text-classifier/experiments/stage2/EXPERIMENTS.md` (sections from
"1B: a bigger reader" to "E runs, final plan") and in report 9 (`2026-12-09_round1_report_09_day.html`). Files:
`exp/s2_1b/vectors` (809 tables, SHA-256 checked, Colab against Mac cosine 0.9999998), `exp/s2b/heads`,
`exp/vast/d/out/D3a|D3b` (18 copies, checked, the machine destroyed), `exp/colab/E1|E1b|E2` (bundles). L1: 41 new clean
tables (16,197 rows) from the review of 213, `collect/review213/`; 9 tables wait for the owner.
