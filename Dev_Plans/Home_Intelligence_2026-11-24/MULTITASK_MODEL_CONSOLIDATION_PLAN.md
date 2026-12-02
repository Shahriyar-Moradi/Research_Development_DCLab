# Which DCLab training data should share a model?

**Decision proposal · 3 December 2026**

My recommendation is one shared case collection, with **M4 Lead and M5 Solver as the first joint language-model experiment**. Start a fresh adapter on the same pinned base for the comparison. The same model can receive a Lead assignment in one call and a Solver assignment in another. Preserve their different tools, state visibility, budgets and verification. The product can continue using independent deterministic checks and specialist models wherever they do better. Quality gain from joint training is an open empirical question.

## What the current exports show

I compared the Round 1 training and validation JSONL files for the two conversational targets and the Decision LLM. The fingerprint for a row was SHA-256 of canonical JSON containing its full ordered messages and offered tools, with sorted object keys, compact separators, UTF-8 and an empty list for absent tools. This ignores outer IDs, split labels and sample weights. No sealed partition was read.

| Export | Train rows | Unique train payloads | Validation rows | Unique validation payloads | Unique payloads shared between its train and validation |
|---|---:|---:|---:|---:|---:|
| M4 workflow | 20,770 | 13,837 | 10,932 | 6,771 | **205** |
| M5 solver | 8,295 | 8,294 | 2,574 | 2,573 | **3** |
| Decision LLM | 39,737 | 39,737 | 12,667 | 12,667 | **0** |

M4 and M5 train files shared zero exact payloads. Across all three exports, every cross-target train-versus-validation intersection was also zero under this fingerprint. Identical content within training can arise from weighting or reused prefixes. Inspect its source before setting weights. Exact hashes miss paraphrases, shared prefixes and tasks derived from the same table. The Decision export has only a messages field in these files. Reconstruct source ancestry from upstream manifests before mixing it. A row with unresolved ancestry stays out of the comparison. [Round 1 bundle](../../training_records/training_bundle/round1/data) · [Training exporter](../../dclab_rnd/training/export.py)

## Decision for each training target

| Target | Proposed use in the common system | Data admitted to a shared language-model pilot |
|---|---|---|
| M4 workflow | Core, first experiment | A verified next Lead action, including asking a useful question, delegating, accepting a correction and stopping. |
| M5 solver | Core, first experiment | An analytical tool action, executed repair or interpretation with an independent check. Retain tool results as context. |
| Decision LLM | Optional second experiment | A capped sample of verified, bounded decisions with their legal answers. Preserve exact option scoring for evaluation. |
| M1 technical students | Keep the cheap per-point model available | Map eligible independent labels to the Decision LLM view once by decision ID. Its recipe already consumes M1 and M3 sources. |
| M3 ML decisions | Keep fast leakage and split checks | Use timing and split witnesses as decision supervision. Resolve overlapping M1 points and conflicting labels before sampling. |
| M2 workflow classifiers | Keep rules and specialists as baselines | Select independently verified ask, route or stop cases. If M4 already teaches that event, use a single training target or assign an explicit total weight budget. |
| M6 next-step classifiers | Keep step and full-journey replay comparisons | Admit observed next actions only with an outcome, recovery check or independent confirmation. Cap each parent trajectory's contribution. |
| M7 routing | Retain router for low-latency dispatch | Later test a small share of independently labelled routes as Lead actions. Measure route accuracy and extra latency against the dedicated router. |
| M7 judges | Retain an independent evaluator | Use verified feedback to select supervised examples or build blinded preference pairs. Keep reserved judge cases and reviewer identities out of the learner input. |
| M8 retrieval | Retain the index, access checks and retriever | Teach the shared model when to search, cite or abstain using the permitted retrieved result. Keep passage ranking triples for the retriever's own objective. |

This proposal combines **training examples**. Current M4 and M5 recipes specify different adapter ranks, target layer counts and context budgets. A common base family by itself does not validate adding their adapter weights. The classical models, GLiNER and retriever have separate interfaces. Keep them callable as tools or baselines. If a joint adapter damages a specialist skill, a shared base with separately selected adapters is a practical alternative to measure. [Existing recipes](../../dclab_rnd/training/recipes.py)

## Build one clean comparison

1. **Freeze the source graph.** Join each row to its project, episode, step, source and time. Build groups spanning shared projects, tables, template families, translated cases, duplicated payloads and derived decision views. Inspect frequent generic payloads for spurious joins. Quarantine ambiguous bridges. Preserve historical files and publish a new split manifest. Keep all reserved evaluation families outside training. Review existing validation collisions, re-split eligible dev material by family, repeat the hash checks and audit near duplicates.
2. **Normalize examples.** For each target store role, task type, permitted input prefix, tool schema, supervised assistant span, independent check, rights and source revision. Detect the same input with incompatible targets. Keep justified alternatives with explicit labels and adjudicate unresolved conflicts. Render through the real tokenizer and inspect tool arguments, observation masking and retained evidence on long solver cases.
3. **Run matched arms.** Use a single pinned compatible base, adapter capacity, seed schedule, resolved context cap, tool environment and supervised-token budget per training arm. Compare base, Lead-only, Solver-only and joint Lead/Solver. Include the two separate specialists working together as the product baseline. Record their combined training cost, inference time and memory separately. Start the joint pilot at 50/50 by supervised tokens as a proposed experimental control. Sample by family within each task and log effective token shares after masking. Compare a second mixture only if dev errors indicate which skill is being displaced.
4. **Test composition directly.** Use a fresh family where Lead must revise a business constraint and Solver must repair a join. Also test direct answers, requests with no executable solution and tasks requiring honest abstention. Score end-to-end verified completion, Lead handoff correctness, code passing a second fixture, critical scientific errors, unnecessary calls, total latency and cost per completed case. Compare on identical cases by family and report paired uncertainty plus Persian and English slices.
5. **Decide what earns a third task.** Proposed joint-pilot criterion: a positive lower bound on the paired 95% interval for end-to-end completion versus the routed specialists, both role-specific retention checks passing, and no new critical leakage or unauthorized-action failures on the fixed test cases. Fix the tolerable role-specific margins and latency budget with the owner before running the comparison. The existing LLM gate also applies. If quality is comparable but operating cost improves, present that as a separate cost decision. Small or incomplete samples remain inconclusive.
6. **Add one source at a time.** If the joint pilot holds up, try a 45/45/10 supervised-token mixture of Lead, Solver and verified Decision examples. Compare against the two-task adapter at the same total budget. Test forced-choice decision accuracy as well as conversational and executable work. Only then test incremental M2/M6 examples or M7 routes, one family of tasks per experiment. Archive failed mixtures and restore the best verified configuration. Keep independent judging and retrieval evaluation available throughout.

The first engineering deliverable is a split-and-lineage report resolving the 205 and three exact overlaps, followed by a jointly rendered Lead/Solver fixture and a costed experiment card. Use the [episode collection plan](AGENTIC_EPISODE_COLLECTION_PLAN.md) for new data, the [per-target plans](model_plans/README.md) for specialist tests and the [pinned training gate](../../dclab_rnd/training/gate.py) for shadow eligibility.
