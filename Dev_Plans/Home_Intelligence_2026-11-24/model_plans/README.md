# Implementation plans for DCLab's ten model training targets

Use these plans when assigning the next dataset, experiment or evaluation to an engineer. Each ends with a decision the result can change. The counts describe the 3 December 2026 snapshot. Refresh the manifests before running a plan. The ten entries represent training targets. M1, M2, M3 and M6 each contain multiple fitted classifiers, and the two M7 entries need different examples and different tests.

| Order in the inventory | Implementation plan | First deliverable |
|---|---|---|
| 1 | [M1 · Technical decision classifiers](01_technical_students.md) | Independent identifier comparison |
| 2 | [M2 · Workflow decision classifiers](02_workflow_decisions.md) | Corrected workflow journeys |
| 3 | [M3 · Machine learning decision classifiers](03_ml_decisions.md) | Matched timing and leakage cases |
| 4 | [M4 · Home and Lead workflow language model](04_workflow_llm.md) | Reloadable memory and masking smoke |
| 5 | [M5 · Analysis and coding language model](05_solver_llm.md) | Reproducible repair pairs |
| 6 | [M6 · Next-step prediction](06_stepwise.md) | Branch-aware episode replay |
| 7 | [M7 · Home request routing](07_router.md) | Bilingual routing comparison |
| 8 | [M7 · Evidence and output judges](08_judges.md) | Independently adjudicated judgments |
| 9 | [M8 · Evidence retrieval and citation](09_retrieval.md) | Judged queries and frozen corpus |
| 10 | [Decision LLM · One adapter across technical decision points](10_decision_llm.md) | Four-way dev comparison of the saved checkpoint |

## Execution order

Use the [agentic episode collection plan](../AGENTIC_EPISODE_COLLECTION_PLAN.md) to collect shared, verifiable specialist trajectories for these learners.

The [multitask consolidation plan](../MULTITASK_MODEL_CONSOLIDATION_PLAN.md) identifies which targets can train a common model and records the overlap measured in the current exports.

The [physical science and simulation roadmap](../PHYSICAL_SCIENCE_AND_SIMULATION_ROADMAP.md) extends collection to measured observations, numerical trajectories and live science-agent experiments.

For local teacher selection, live tests for each student, archive checks and distillation record formats, use the [local teacher collection runbook](../LOCAL_TEACHER_LIVE_TEST_AND_DISTILLATION_RUNBOOK.md).

1. **Establish the baseline.** Freeze case IDs, source rights and the eval manifest. Start with the Decision LLM checkpoint. In parallel, compare M1 and M3 on independent labels and review M2 and M6 errors. Reuse existing fits where their data lineage matches.
2. **Collect missing supervision.** Start M5 repair fixtures, M7 routing requests, judge adjudication and M8 passage labels while CPU evaluations run. Sample across fraud, churn, segmentation, retention, market sizing and marketing. Count independent projects alongside turns and rows.
3. **Use one GPU training slot at a time.** Review the Decision LLM results first. Run an M4 smoke and review its evidence before longer M4 training. Queue M5 after M4 review. The GLiNER routing recipe uses CPU. Judges and retrieval need new pilot recipes and a gate before promotion.
4. **Review one candidate at a time.** Provide a versioned candidate card, inspect failures with the owner and record one decision to shadow, collect specific labels, revise the recipe or stop. A successful evaluation qualifies a candidate for shadow. Serving requires the audited owner switch.

## Shared handoff contract

- **Data engineer.** Record original case family, workspace permissions, split, source, label author, timestamps, visible state, legal options, target and verification artifact. Preserve corrections as new revisions. Where reasons matter, collect an authored decision summary with supporting evidence, rejected options and uncertainty. The evaluator should be able to check it.
- **Experiment owner.** Freeze group splits before expanding turns, steps or paraphrases. Detect duplicates across related exports. Keep sealed examples, their labels and frozen exam material out of training and replay. For permitted data mixtures, compare included and excluded sources at matched budgets. Record unsupported comparisons as inconclusive.
- **Evaluation owner.** Use identical case IDs, legal actions and budgets across candidates. Register metrics and slices before scoring. Record all missing predictions and failed runs. Preserve allowed live-test exchanges for every arm via the repository gateway and archive workflow. Report uncertainty by independent project or table family.
- **Owner review packet.** Supply dataset and base hashes, code version, recipe, seed, counts by split and source, paired results, failures, runtime, peak memory and rollback target. On a failed gate, attach a specific data or engineering follow-up. Keep the previous accepted answerer available.

## Entry points and acceptance

The [training runbook](../../../docs/guides/TRAINING_RUNBOOK.md) describes the environments and bundle launchers. The [recipe registry](../../../dclab_rnd/training/recipes.py) provides existing export and training commands. Use a fresh output directory per run. For the four classifier families, run the training module's `export --type TYPE --out DIR` and `train-classifiers --export DIR --out NEW_DIR` only if a fresh export or fit is needed.

The [pinned gates](../../../dclab_rnd/training/gate.py) define shadow eligibility. The classifier section requires a positive paired dev lower bound over the rule, a sealed pass and acceptance on the frozen retention exam. For M4 and M5 the LLM section requires mean exam performance at least as high as the base, zero forgotten sections, at most 5% unanswered, and passing harness and dev journey results. Evaluate earlier skills such as Persian, code and tool use on frozen cases. If a section regresses, review the corresponding dev errors and compare a versioned historical-training replay mixture at the same token budget. Seek owner review before a sealed run. A failed sealed comparison needs fresh independent evaluation material for a later version.

See the [portfolio roadmap](../MODEL_TRAINING_ROADMAP_2026-12-03.md) for dated inventory, hardware and base revisions, and the [data acquisition plan](../TRAINING_DATA_ACQUISITION_PLAN.md) for collection and provenance.
