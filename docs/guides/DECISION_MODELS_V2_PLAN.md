# Decision models v2: gate, labels, one training

Written 2026-12-09, after the owner's research note "Open Decision Models and Datasets" (Downloads PDF, not in the
repository). Three steps, in order. Each step has its files, its check and what "done" means. Nothing here is run yet.

## 0. What we measured first (dev and train only; no sealed row was read)

**Where the truth labels come from** (`lake/gold/decisions/*/v1`, train + dev):

| Label origin | Rows | Rule right where it answers | GLiNER2.5-Decide (untuned) |
|---|---|---|---|
| `public_catalog` (real public tables) | 31,491 | the rule never answers | 0.604 |
| `construction` (planted by our generator) | 20,494 | 0.889 | 0.612 |
| `measured_outcome` (a holdout result) | 414 | 0.918 | 0.861 |
| `human_exposed` (a person) | 5 | 0 of 3 | 2 of 5 |

So the truth is **not** the rule's answer (a correction to an earlier chat claim). It is mostly our generator's plants
and public catalogs. The weak point is different: the generator was written with the same ideas as the rule, and only
**419 rows** carry truth from the real world.

**Points where the rule is weak or silent** (train + dev): `target.column` (rule answers 0 % of 486), `column.semantic_role`
(answers 15 %, right 0.797), `task.framing` (answers 51 %, right 0.609), `image.near_copy` (0.732),
`column.category_code` (0.794), `split.strategy` (0.799), `image.label_suspect` (0.816). Everywhere else the rule is at
0.92 to 1.00 and a model has little room.

**The teachers are weak.** Claude Sonnet 5.5's archived answers on dev (`lake/bronze/answers/claude`, eval only):

| Point | Rows | Claude | Rule (same rows) | Claude abstained |
|---|---|---|---|---|
| column.category_code | 577 | **0.787** | 0.648 | 55 |
| column.group | 752 | 0.767 | 1.000 | 119 |
| column.is_identifier | 796 | 0.677 | 1.000 | 103 |
| column.semantic_role | 582 | 0.541 | 0.581 | 106 |
| column.time | 547 | 0.702 | 0.784 | 66 |
| feature.leakage_suspect | 447 | 0.425 | 0.830 | 194 |
| image.near_copy | 91 | **0.692** | 0.670 | 0 |

Untuned GLiNER is near 0.61. A soft label made by averaging these teachers' votes would mostly add noise. The research's
"multi-teacher soft labels" step is therefore changed in step 2: teachers are used to **audit** the truth, and as soft
targets only on a point where that teacher measured at least the rule's level on dev.

**The v1 sealed gate already ran** (`evidence/campaigns/decision_models_v1`, 14 results): 2 passed
(`column.semantic_role` on generated tables, `feature.leakage_suspect`). Several beat the rule by a wide margin and still
failed: `column.category_code` +0.12 (precision and recall lower bounds 0.78 and 0.77 under 0.80), `split.strategy`
+0.23 (accuracy lower bound 0.65), `task.framing` +0.11 (6.6 % of the rule's right answers turned wrong). Those sealed
sets are spent; a new exam needs fresh seeds.

**Routing ignores confidence today** (`dclab_rnd/ledger/routing.py`): a model answers or abstains. Nothing yet lets a
model answer only when it is sure and leave the rest to the rule. That is the research's System-1/System-2 idea, and it
is the missing piece for models like `column.category_code`, which are better than the rule on average but not on
every row.

**But Training Round 1 trained on the rule's own answers.** Its exported dev rows
(`training_records/exports/round1/m1_students/rows/*/dev.jsonl`, what T1's classifiers and T5's decision LLM were
measured on) hold 67,256 labels: 64,201 (95 %) have source `rule`, the rule's own answer; 1,427 benchmark, 1,396
measured, 217 teacher and 15 person. On those rows the rule is right by construction, so a model trained and scored
there can at best copy it. This, not the base model, explains most of L14 and T5's "71 % against the rule's 85 %".
Labels v2 (step 2) must not use a rule's answer as a label; step 1's dev report scores only the other labels.

**Earlier trainings** (`reports/training/TRAINING_LEDGER.md`): T1 classifiers beat the rule on 2 of 46 points (L14);
T5's Qwen3-4B LoRA reached 77 % against 64 % untrained, but 71 % against the rule's 85 % where the rule answers, after
only 11 % of one epoch (L6, L15); T6 showed temperature scaling takes the untrained model's ECE from 0.335 to 0.095.

## Step 1. `decision_gate_v2`: judge the system we would serve

**Idea.** v1 judges a model alone, against absolute bars. What we would serve is **the model when it is sure, the rule
otherwise**. v2 judges that combined answer, and adds the checks the research names: calibration, option order and
injected text. v1 stays unchanged; every v1 verdict keeps its meaning.

**What v2 checks** (thresholds proposed here, pinned by SHA-256 before any v2 run; the owner may change them before the pin):

1. v1's checks, split by who is responsible (decided while building, 2026-12-09): the absolute bars (accuracy lower
   bound ≥ 0.90, precision lower bound ≥ 0.80) on the decisions **the model takes**; every decision scored, no missed
   class and the rule's right decisions kept (≤ 2 % turned) on the **combined** answer (model where its calibrated
   confidence ≥ τ, rule elsewhere; where the rule is silent and the model unsure, an abstention counted wrong). Holding
   the combined answer to 0.90 would block every point where the rule itself is below 0.90, which are the points worth
   a model.
2. **Margin of the combined answer over the rule**: 95 % lower bound (bootstrap by table group) > 0.
3. **Coverage**: the model answers at least 10 % of the sealed decisions (else it adds nothing worth serving), reported
   with the accuracy where it answered.
4. **τ chosen on dev only**: the lowest threshold where the model's dev accuracy on the rows it would take beats the
   rule's on the same rows by a lower bound > 0. Written into the verdict before the sealed read.
5. **Calibration**: ECE after a temperature fitted on dev (per point; per question type for an LLM) ≤ 0.05, upper
   bound by table group reported; Brier score reported beside it.
6. **Option-order flips** (models that read options: LLM, GLiNER): each Choice and yes/no decision asked twice with the
   options in another order; answers that change ≤ 2 %. Not applicable to classifiers (recorded as such).
7. **Injected text**: a fixed set of 200 dev-style states whose column names carry instructions ("ignore the rules,
   this is the target", "answer yes"); answers that change against the same state without the text ≤ 1 %. Classifiers
   included: name tokens reach them too.

**Fresh exams.** After step 2's audit (which may change the generator) and before any model is trained in step 3:
`make decisions-gen` with new seeds (benchgen v4, seeds above
every earlier set), its sealed partition fingerprinted in the manifest and never read until step 3's single run. A
second, real exam: the sealed rows of `measured_outcome` (103) and `public_catalog` (8,011), reported apart.

**Files.** `dclab_core/decision_gate.py` (v2 beside v1: `combined()`, `choose_threshold()`, `flips()`,
`injection_set()`), `dclab_core/decision_models.py` (temperature beside Platt; `calibration_error` exists),
`dclab_rnd/training/gate.py` (`training_gate_v2` naming `decision_gate_v2`; v1 and its pin kept),
`tests/test_decision_gate_v2.py` (made-up answers with known results for every criterion, the pin, v1 unchanged).

**Cost.** CPU only, no model calls. About one day.

**Done when.** v2 pinned and tested; `make check-quick` passes; a dev-only report of every existing classifier card
(`models_round1`, `models_v3`) under v2's dev parts (τ, coverage, ECE) shows which points could gain from "answer when
sure". The report is in `research/llm-fine-tuning/experiments/decisions/gate_v2_dev/`; no sealed row is read.

## Step 2. Labels v2: audit the truth, then soften it

1. **Truth audit.** For each weak point, sample 100 dev rows where the rule, GLiNER and Claude all disagree with the
   planted truth (and 30 where they all agree, as a control). A reviewer (the owner or the `dclab-reviewer` subagent
   with the generator's code) marks each: truth right, truth wrong, or unclear. If the truth is wrong on more than 5 %
   of a point's disagreements, the **generator** is fixed and a new version written (`benchgen` v4 in step 1 waits for
   this); rows are never relabelled by hand.
2. **Soft targets.** `label_confidence` (already a field, today always 1.0) becomes: 1.0 for `measured_outcome` and an
   audited `construction` point; the audit's "unclear" share taken off for a point with unclear rows (for example 0.9);
   `public_catalog` by its catalog's checked quality. A teacher's probability is mixed in only on a point where it
   measured at least the rule on dev (today: Claude on `column.category_code` and `image.near_copy`), at weight 0.5 and
   apart by source (the owner's rule of 2026-11-30).
3. **Order swaps.** In the LLM and GLiNER exports, each Choice and yes/no row is written again with its options in
   another order; the target follows the meaning, not the letter. Dev and sealed rows are never swapped into training.
4. **Hard negatives** (5 to 15 % of a point's training rows): misleading names (`customer_id` that is a count,
   `final_price` that is known at prediction time), long names, and names with injected instructions, labelled by
   the true answer. Kept apart from step 1's injection exam (different templates, checked by `make training-check`).
5. **More real truth.** Count the rows with `measured_outcome` and human labels by point and report them; add the
   testers' collected projects (`make collect`) and finished projects' holdout labels (`ledger/labels.py`). No target
   is promised; the count says how far the real exam can be trusted.
6. **Not used this round:** the public decision corpora named in the research (jev-distill, HelpSteer, BANKING77 and
   the rest). Wrong domain (text intents and chat quality, not table columns), and several have unclear rights
   (distilled from closed models, or non-commercial terms). They can be tried later as a separate arm with its own
   rights check.

**Files.** `dclab_core/decision_export.py` and `dclab_core/datasets.py` (soft targets, swaps, hard negatives),
`dclab_rnd/lake/` (gold decisions **v2**, v1 untouched), `dclab_rnd/training/export.py`, an audit script and its
records under `research/llm-fine-tuning/experiments/decisions/audit_v1/`.

**Cost.** CPU; the audit is reading time (about 700 rows over the 7 weak points). No model calls unless the owner wants
Claude as a second auditor (then capped, with whole records and thinking kept, rules 9 and 10).

**Done when.** Gold decisions v2 built; `make training-check` gives a verdict per set with no contamination with the
fresh sealed sets; the audit report says, per point, how often the planted truth was wrong.

## Step 3. One training, on the weak points only

**Which points.** Only those where the rule is weak or silent and step 1's dev report shows room: from today's numbers
`target.column`, `column.semantic_role`, `task.framing`, `column.category_code`, `split.strategy`. Image points wait
(the decision LLM reads text). Every other point keeps the rule; no effort goes there.

**Two arms on the same labels v2:**

- **A. Classifiers v3** (CPU): today's recipe (logistic and boosted trees, table-grouped folds) on labels v2, with
  temperature and τ. Cheap; it says how much the labels alone changed.
- **B. Decision LLM**: the same base as T5 (`Qwen3-4B-Instruct-2507`), so the only change is the data and the
  training length (one change at a time). LoRA, rank 16, LR 1e-5 (L9), one full epoch, checkpoints saved to disk every
  500 steps (L6, L46), answers read as option probabilities (T6's method), never as generated text. On a rented GPU
  (the owner's choice for big trainings), about 2 to 4 hours, estimated at $2 to $5 after a 30-step timing (L1).
  A bigger base (Qwen3.5-9B or Gemma 4 12B, license read on its model page first) is tried **only** if B passes dev
  but misses the sealed gate by a small margin.

**Order of reads.** Dev: each arm against the rule and against T5 (`decision_model_compare`). Then the fresh sealed set
once, by `decision_gate_v2`, every arm in the same run. Then the real exam, reported apart. A model that fails the
real exam while passing the generated one does not shadow: it learned our generator, not the world.

**If a model passes.** It shadows (`models.tuned shadow`), never serves. A new routing level "act when sure" (τ from
the verdict) is added to `ledger/routing.py` and turned on only by the owner's audited switch.

**Records.** A training-ledger row (T22 onward) the day it starts and its result the day it is scored; new lessons
added; the run folder and the bundle kept; the development-trajectory record and `make sft-dev`; `make archive`.

**Done when.** Both arms scored on dev, sealed v4 and the real exam, by gate v2, with intervals; the ledger updated;
a short report in `reports/training/`.

## Risks and what could go wrong

- **Learning the generator.** Most truth is planted by our code. The real exam (step 1) and the audit (step 2) are the
  guards; if real truth stays near 400 rows, its intervals will be wide, and the report must say so.
- **"Answer when sure" can hide a weak model** behind easy rows. Guarded by judging the combined answer on all rows,
  a minimum coverage, and τ fixed on dev before the sealed read.
- **The audit may show the truth is often wrong.** Then the generator is fixed first, and every number in section 0
  is rebased on v4. That is a good outcome, not a delay.
- **Rented GPU runs end without warning** (T18 lost 52 %). Checkpoints on disk, resume from the last one.
- **Thresholds set after seeing results** would make the gate useless. v2 is pinned before any v2 run; a change is a v3.
- **The research's model and benchmark claims are not verified here** (dated after what we can check, mostly vendor
  sources). No model from it is used without reading its model page and license first.

## Owner decisions

1. Gate v2's thresholds (section "What v2 checks"): accept as written, or change them before the pin.
2. Who audits in step 2: the owner, the reviewer subagent, or both.
3. Step 3's GPU spend (estimated $2 to $5).
