# DCLab inventory and supervision priorities

## What is actually available for training?

### Takeaway

The local preflight dated December 1, 2026, checked 260 sets and guarded 4,529 frozen-exam rows. The fastest improvement is to audit whether already recorded fields survive the training pipeline, and collect independently checked repairs, retrieval judgments and business decisions. Counts are records in overlapping model-family views. They cannot establish a number of unique cases, a model's skill or what reached a trainer. [Preflight](../../training_records/TRAINING_CHECK.md) · [Machine-readable report](../../training_records/TRAINING_CHECK.json)

### Cited Findings

The second numeric column below is the preflight's post-cleaning and rights-eligible **train-split count**, before set verdicts, export conversion, consent checks at export, weighting, context caps and trainer behavior. A set can contain eligible rows yet receive a skip verdict on label quality or sample sufficiency. [Checker](../../dclab_rnd/training/check.py) · [Exporter](../../dclab_rnd/training/export.py)

| Family | Raw train rows | Eligible train rows | What merits collection or checking |
|---|---:|---:|---|
| M1 point classifiers | 232,367 | 229,636 | Collect underrepresented alternatives at each point and independent labels. Some prominent sets such as cleaning-step decisions have one class. |
| M2 workflow decisions | 23,849 | 23,523 | Same pre-turn situation with multiple legal moves; what was missing; what each move cost; whether a later event unblocked a task. |
| M3 technical ML decisions | 168,251 | 165,996 | Separate rule imitation from measured comparisons; prediction-time constraints, true evaluation group, out-of-fold baseline variance, ablation costs. |
| M4 workflow LLM | 16,635 | 7,981 | Named Home business set contains 37 eligible training rows, advice 9, analysis 64. Record realistic multi-turn corrections, business-owner confirmation, stalls, stops and abstentions. |
| M5 solver LLM | 1,608 | 1,403 | Named verified-code set contains 4 eligible train rows, Studio trajectories 7, self-play trajectories 801, failed trajectories 62. Other sets may contain code. Capture paired attempts and independent semantic checks. |
| M6 next-step classifiers | 5,224 | 5,217 | Join state before tool selection, legal action set, actual response, next state, stopping decision and independent end result. |
| M7 judges | 12,450 | 3,718 | The review-findings set has 2,980 eligible train rows with a 99.8% majority among labeled training rows. The correction set falls from 7,112 raw train rows to 12 eligible, including 7,089 removed for matching sealed rows. Collect challenging, demonstrably worse alternatives and independent blind judgments. |
| M7 routing | 7,349 | 7,302 | Same request across capability-available, degraded and unavailable conditions. Capture rule, model and human answer separately and eventual valid route or stop. |
| M8 retrieval | 136 | 61 | Both sets skipped in this round. Capture the exact query and index version, several plausible candidate sources, expert relevance and rejection rationale. |

All counts and named sets are from the [set-by-set report](../../training_records/TRAINING_CHECK.md). The [runbook](../../docs/guides/TRAINING_RUNBOOK.md) describes M7 judging and M8 retrieval as outside Round 1 training. Its descriptive historical totals differ from the current preflight. Use the single dated preflight for the table and an actual export manifest to count training examples. The M4/M5 exporter converts supported shapes, can skip preferences, selects assistant turns and trims long contexts. [Conversion](../../dclab_rnd/store/export_chat.py) · [Round 1 export](../../dclab_rnd/training/export.py)

The checker counts reasoning for cleaned, rights-eligible **train and dev together**. Its field-presence helper tests top-level reasoning, assistant reasoning_content/thinking and step reasoning/thinking. Native chat rows use message.reasoning with provenance; native solver trajectories use step.thought with provenance. The wire exporter translates qualifying native fields into reasoning_content. The apparent zeros for M4 and M5 cannot establish that their source runs or stored datasets lack reasoning. [Counter](../../dclab_rnd/training/check.py) · [Storage contracts](../../dclab_core/store.py) · [Wire exporter](../../dclab_rnd/store/export_chat.py)

A read-only count inspected the **raw training split only** in two local sets. The M4 reasoning/silver_frontier v1 train file had 511/511 rows with an assistant message carrying a populated native reasoning field marked recorded; the current check's field rule matched 0/511. The M5 trajectories/development v2 train file had 64/361 rows with at least one native step thought marked recorded; the check's field rule matched 0/361. These figures precede cleaning and rights filtering, and count tagged content, not its truth, completeness or eligibility. No example content or exam rows were read for analysis beyond reading the two train files to count fields. [M4 set](../../training_records/store/sets/m4_workflow_llm/reasoning/silver_frontier/v1) · [M5 set](../../training_records/store/sets/m5_solver_llm/trajectories/development/v2) · [Preflight for published totals](../../training_records/TRAINING_CHECK.md)

### Inferences

- First reconcile source archive → native training record → eligible export → actual tokenizer/chat template → supervised target. Audit missing, summary-only, native recorded, teacher-supplied, derived and redacted by role and split. Only report recoverable source content. A structured, checkable explanation is a separate label.
- The M7 correction and review examples show why counting stored text or tallying one grade cannot establish training readiness. For each slice count genuinely independent project groups, unique targets, majority share, independent labels and labels withheld or uncertain.

### Gaps

The preflight gives no unique cross-family real-company count, causal ground truth, per-role export retention rate or measured gain from the proposed acquisitions. The report's source-specific legal-review annotations record a project policy state, not a legal conclusion. Keep provenance and source-specific authorization; never automatically grant training use to material just because its model weights or web page are public. [Inventory](../../dclab_rnd/training/inventory.py) · [Preflight](../../training_records/TRAINING_CHECK.md)

## Which public precedents teach what DCLab is missing?

### Takeaway

Different supervised tasks require distinct records: retrievers learn comparative relevance, judges need defensible comparisons, business-policy estimators need exposure information, and skill retention needs a historical reference. Public evaluations can inspire locally generated cases without admitting their items to training.

### Cited Findings

- **Retrieval training.** Dense Passage Retrieval trained on question/positive/negative passage examples. Its training compared random negatives, high-scoring BM25 distractors and positives for other questions. The authors report a benefit from adding a hard BM25 negative in their experimental setting. [DPR, §§3.2 and 5.2](https://aclanthology.org/2020.emnlp-main.550.pdf)
- **Preference evaluation.** RewardBench is an evaluation resource. Its prompt/chosen/rejected trios include pairs with verifiable defects such as a bug or factual error. Copy the design for separately authored training pairs and locked tests. Its benchmark remains evaluation evidence. [RewardBench](https://aclanthology.org/2025.findings-naacl.96/)
- **Commercial decision data.** The Open Bandit Dataset records item recommendations from two logging policies on a real fashion-commerce platform, with positions, click rewards and action selection probabilities. The probability for the Thompson Sampling policy was computed using Monte Carlo simulation with the parameters used during collection. Outcomes of actions that were not taken remain unobserved. [Project documentation](https://zr-obp.readthedocs.io/en/latest/about.html) · [Study](https://arxiv.org/abs/2008.07146)
- **Selection bias.** Schnabel and colleagues show how selection by users or the recommendation system biases evaluation and training data, and investigate estimators that use propensities. Their motivating examples concern recommendation systems. Cross-domain application to a retention or pricing decision requires evidence of assignment, overlap and outcome observability. [Primary paper](https://proceedings.mlr.press/v48/schnabel16.html)
- **Contamination.** Lee and colleagues found repeated and near-duplicate training text and train–validation overlap in language modeling datasets; deduplication improved the reliability of evaluation in their experiments. DCLab can add family and source-lineage grouping on top of exact checks to separate paraphrases, translations, code repairs and repeated synthetic templates. [Lee et al.](https://aclanthology.org/2022.acl-long.577/)
- **Continual learning.** Chaudhry and colleagues studied mixing past examples into new training on four supervised visual continual-learning benchmarks. This provides a rationale for testing replay. It gives no universal LLM replay percentage or guarantee. DCLab's default samples 30% from each earlier eligible stratum; its grouped, frozen per-section regression gate and actual data-mixture manifest are the relevant local mechanisms. [Study](https://arxiv.org/abs/1902.10486) · [Replay contract](../../dclab_core/replay.py) · [Frozen exam](../../dclab_core/exam.py)

### Inferences

For retrieval, collect document snapshot, timestamp, authorization at search time, rank, acceptable alternatives, a stale but semantically close passage, and cases with no supporting material. Keep restricted candidate text out of other workspaces. For judging, originate both candidates against the same question, blind order, preserve independent grader, reason and disagreement. For business, log feasible actions, eligibility and costs, policy version, action actually assigned/applied, real assignment probability only when known, outcome due/observed dates and missingness. Keep author preference, software correctness and commercial impact separate.

### Gaps

The studies do not establish that a click, acceptance, conversation length or a favorable project result alone rewards the right agent move. None proves what closed laboratories privately collect.

## What should be collected first, and how will success be judged?

### Takeaway

Proposed order: establish coverage at each pipeline boundary; collect executable contrast cases and hard evidence retrieval judgments; obtain appropriately consented business choices with actual later outcomes. Expand sample volume after a paired comparison with the same base model, dataset grouping and training budget demonstrates value for the target role.

### Cited Findings

DCLab already plans the underlying conversation/task/decision/artifact capture, source reasoning provenance, restore and policy controls. New investment should add independent labels and sample design. Existing training gates use frozen sections and shadow operation. [Home plan](../../Dev_Plans/Home_Intelligence_2026-11-24/HOME_SPECIALIST_COLLABORATION.md) · [Observer and archive](../../Dev_Plans/Home_Intelligence_2026-11-24/BACKGROUND_OBSERVER_AND_DECISION_ARCHIVE.md) · [Serving gate](../../dclab_rnd/training/gate.py)

### Inferences

1. **Measurement repair.** For a consented sample, build a per-role and source table of expected calls, complete receipts, native fields, eligible rows, exported targets and rendered fields. Require no unexplained missing links in qualified runs; track legitimate absences separately. Independently verify positives and negatives by source/split. Do this before scheduling paid generation.
2. **Checked reasoning and code.** Collect success, subtle wrong output with successful exit, unsuccessful attempts, second independent fixture, verified repair, and the reason for choosing one transformation. Compare semantic pass rate on unseen project groups, verified repair rate, wrong-but-accepted rate and cost per resolved case against the current model.
3. **Retrieval and business-language understanding.** Sample distinct projects, not paraphrase counts, across billing, retention, routing and experiments. Include gross/net confusion, outdated definitions, English/Persian and mixed domain terminology, missing support, and user clarification. Measure recall@k, citation support and abstention accuracy; compare to the existing rules or lexical search.
4. **Policy outcomes.** Start with invented data with known effects, then an opt-in pilot with delayed outcomes and a defensible comparison design. Collect cost, capacity, compliance, maturity, censoring and actual exposures. Separate a forecast score from causal incremental value. Audit treatment/control overlap and missing outcomes before judging impact.
5. **Continual updates.** Group source scenarios before generating variations. Preserve process and person decisions as provenance. Train a comparison adding one data category at a time at fixed budget with uncertainty clustered by case family. Track class prevalence in natural evaluation as well as a balanced diagnostic set. Pre-register priorities, costs and material-error limits, evaluate on dev, then use sealed artifacts only within the one-use protocol. Retain earlier skills through source-qualified replay and report confidence intervals per prior skill.

**Worked proposed example.** In a synthetic project a Sales user asks why net sales fell. Save the gross-versus-net clarification and the authorized metric version at that turn. Rank current and superseded definitions for a retrieval pair. Preserve a double-counting join and corrected order-level calculation with independent expected totals for a solver pair. Preserve two plausible replies, one attributing a numerical drop to a marketing campaign without comparison evidence, for a blind judge pair. Only if a subsequent authorized campaign records assignment, cost, actual outreach and mature outcomes should that new event feed a policy-effect view. Split this whole case and all derived turns/repairs/translations together. No individual or company data is implied.

### Gaps

A fixed quota cannot guarantee learning. Pilot targets may be chosen to estimate acquisition cost and label agreement; credible promotion depends on independent held-out cases, blocked leakage, representative deployment mix and measured quality, retention and cost rather than the number of samples alone.
