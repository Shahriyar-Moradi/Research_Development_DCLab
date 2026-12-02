# Published data science, business analysis and decision datasets

## What have specialist models actually been trained on?

### Takeaway

Three published training recipes support collecting a problem grounded in a specific data state, the attempted computation, the returned evidence and a separately attributed check. The recipes also illustrate distinct kinds of supervision: generated demonstrations, human refinement and environment-derived feedback.

### Cited Findings

- **DeepAnalyze / DataScience-Instruct-500K, training.** The authors synthesized multi-turn work using three roles. A questioner built a problem and acceptance checklist from source data. A solver interacted with an environment. An inspector checked the interaction and resulting environment, including requested files. The paper's methods version reports approximately 470,000 single-ability examples (including general reasoning examples), 20,000 multi-ability cold-start examples and 15,000 for reinforcement learning. These counts are examples across training stages, not half a million unique production interactions. The public dataset release and ICML paper confirm a data-grounded training curriculum. [Detailed methods, sections 3.3–3.4](https://arxiv.org/html/2510.16872v1) · [Author dataset release](https://huggingface.co/datasets/RUC-DataLab/DataScience-Instruct-500K) · [ICML paper](https://proceedings.mlr.press/v306/zhang26aq.html)
- **TableGPT2, training.** The report describes approximately 2.36 million query–table–output examples. Synthetic questions, context-dependent follow-ups, weaker-model drafts, stronger-model corrections, executable Python checks and human review were used. The authors also generated instruction variants for irregular tables. An export of only the final answer would lose relationships between a bad draft, a repair and evidence from execution. [Methods, particularly sections 5.1–5.2](https://arxiv.org/abs/2411.02059)
- **DAAgent, training versus evaluation.** DAInstruct contains generated CSV-based questions and GPT-4 response trajectories interleaving code writing, execution and revision, filtered with programmatic rules and GPT-4. DAEval is the separate evaluation collection. The final ICML paper counts 603 benchmark questions from 124 CSV files. These are benchmark counts, not DAInstruct's training size. A teacher's verdict is a weaker label than independent ground truth. [DAInstruct methods, section 2.5](https://arxiv.org/html/2401.05507) · [Final ICML publication](https://proceedings.mlr.press/v235/hu24s.html)

### Inferences

- For DCLab's solver, export an inexpensive single-skill exercise, a linked multi-turn episode and a repair pair when evidence permits. Store the assignment, visible schema/data fingerprint, library versions, prior state, code, output, typed check, actor who supplied the check and accepted result. Make the grader check semantic correctness on an independent fixture. A named output file can exist but contain the wrong totals.
- Include ambiguous requests where the correct action is to ask a question, as well as complete requests where asking costs an unnecessary turn. Label a teacher's generated explanation or checklist with origin and preserve any human edit or disagreement. The cited corpora give examples of selection procedures, not scale targets or rights to ingest third-party text.

### Gaps

- The public papers do not establish what private customer conversations other vendors collect, or how frequently a trained model makes profitable, causally supported decisions for businesses. A downloadable dataset or named training model alone cannot settle DCLab's reuse eligibility.

## What do realistic benchmarks teach us to measure?

### Takeaway

Benchmarks expose missing case types for Home, including semantic ambiguity, notebook state, cross-source business rules and bounded experiments. Use their evaluation designs to create separate DCLab-owned training families and untouched case groups.

### Cited Findings

- **Adyen / Hugging Face DABStep, evaluation.** Workload-derived payments questions require using structured records alongside manuals, fee schedules and business metadata. The authors describe 450+ tasks. The manual contains distilled business knowledge, not a full customer company's underlying operating history. [Joint Adyen and Hugging Face publication](https://huggingface.co/blog/dabstep)
- **BIRD-Interact, evaluation.** The database is coupled with documentation, a knowledge base and a simulated user who can clarify ambiguity. The paper evaluates fixed conversational and agent-selected interactions with executable checks. The published schema includes task ambiguity, masked business knowledge and follow-up context. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/496b549556509bbb9770bf9d335c5800-Abstract-Conference.html) · [Author repository](https://github.com/bird-bench/BIRD-Interact)
- **Spider 2.0, evaluation.** Enterprise SQL workflow tasks can require metadata search, dialect documentation and repository context across large schemas. DCLab can test whether the retrieved and cited data actually answers the user's question. [Author paper](https://arxiv.org/abs/2411.07763)
- **ARCADE and DS-1000, evaluation.** The final ACL ARCADE paper uses 1,078 notebook tasks with earlier cells, execution state and prior turns. DS-1000 uses 1,000 practical questions from Stack Overflow across seven libraries. Its grader combines execution and surface constraints, and tasks include perturbations to reduce memorization. These benchmarks establish a rationale for recording notebook state and evaluating semantically equivalent fixes across held-out variants. [ARCADE final paper](https://aclanthology.org/2023.acl-long.9/) · [DS-1000 authors](https://ds1000-code-gen.github.io/)
- **MLE-bench, evaluation.** The authors assembled 75 Kaggle competitions with competition-specific grading and reference points from human leaderboards, and studied resource scaling and contamination. This tests experiment and modeling capabilities under specified conditions. Business intervention value is a separate endpoint. [ICLR manuscript](https://arxiv.org/abs/2410.07095)

### Inferences

- Save the business glossary and formula **as of the decision date**, units, time zone, definition owner, applicable segment and source revision. Assign a positive source and plausible wrong sources, including an obsolete policy, similar column, inaccessible document or wrong tenant. Store the minimum clarifying question that distinguishes gross and net, its actual answer, and whether asking was necessary.
- Save executable notebook state as artifact references, upstream cell revisions, execution order, schema fingerprints and reproducible environment. Collect close counterexamples: a join that doubles revenue, a null coerced to zero, an order-level discount counted once per item, incorrect time-window closure, and a correct-looking chart with a wrong denominator.
- Record model prediction moment, feature-availability timestamps, group and time split fingerprints, tuning/test isolation, preprocessing fit scope, experiment-selection rule, baseline, run budget, uncertainty and holdout-read receipt. A real deployment shift, delayed label, or no stable outcome can warrant abstention. Test by whole project, source family, table/template ancestry and time period. Exclude sealed benchmarks and linked paraphrases from teaching rows used to claim generalization.

### Gaps

- None of these benchmark results validates DCLab's own domain choices, eligibility criteria or end-user utility. High results on borrowed tasks would not demonstrate retention, transfer to Persian, or improved business action.

## What new labels are needed to train decision-making from business outcomes?

### Takeaway

Separate what someone recommended, what was assigned, what actually happened, the outcome that was observed and the information needed to credibly compare policies. These are different learning targets.

### Cited Findings

- **Criteo uplift dataset, intervention research.** Criteo's public dataset results from randomized incrementality tests, with features, assignment to treatment or control, an exposure indicator and measured visits or conversions. Sampling and anonymization limit interpretation of the original absolute commercial effect. [Criteo's dataset documentation](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)
- **Open Bandit Dataset, logged policy feedback.** Its maintainers report data from multiple policies run on one e-commerce platform with known action-selection probabilities. This permits comparisons against empirical on-policy references in their setting. Only the chosen action's outcome was observed for that event. [Authors' framework documentation](https://zr-obp.readthedocs.io/en/latest/) · [Research paper](https://arxiv.org/abs/2008.07146)

### Inferences

- In first-party business trials record eligibility, available actions (including no action), constraints and costs, policy version, logged assignment probability **only when genuinely known**, assignment mechanism, actual exposure or override, reason, outcome definition, due date, maturity, missingness, organization-level shocks, reference and provenance. Record an observational recommendation as observational. Unknown outcomes stay unknown; a customer not yet due to renew is not a negative case. Randomized assignment permits inference about assignment under an appropriate analysis, not automatic causal claims about the subset actually exposed.
- Pair each recollected history with independently labeled decisions that DCLab could have made using the information available then. A human approving a recommendation means accepted, not proved effective. Rank recommended actions by predicted incremental net value only where comparison assumptions are supportable. Otherwise supply the useful prediction, explicitly label evidence limitations, and collect a prospective comparison or authorized trial.
- Pilot one reconciliation with a known arithmetic answer, one time-bounded prediction with a planted leak and one action-choice case with randomized assignment in an invented environment. Add supported/unsupported twins and delayed-label variants. Use a human reviewer blind to the model's candidate where practicable. Track distinct independent families, agreements by skill, unresolved outcomes and comparison coverage before scaling.

### Gaps

- Each company's intervention data and constraints must be checked. Anonymized advertising exposures and bandit clicks cannot establish that phone calls help a particular DCLab customer. A decision can have evidentially correct reasoning and an unlucky outcome.
