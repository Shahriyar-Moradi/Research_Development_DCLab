# Training signals for orchestration, coding and review

## What do tool and workflow models actually train on?

### Takeaway

Published releases range from a single verified function call to a policy-governed dialogue and an orchestration environment with separately measured quality, cost and user preferences. The published data can reveal the recipe even when reutilizing the rows would require separate rights review.

### Cited Findings

- Salesforce APIGen released 60,000 synthetic function-calling examples in train format. The card describes a natural-language query, the available tools and the expected calls, generated using DeepSeek and Mixtral models with 3,673 executable APIs across 21 categories. Generation includes format checks, actual execution and a semantic check. Authors report a human spot-check on 600 examples, not human labels for every row. Their changing release includes regenerated examples. [Dataset card and revisions](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k/blob/main/README.md)
- Salesforce's APIGen-MT-5k is an actual, partial xLAM-2 training release. Its 5,000 synthetic retail and airline trajectories contain interleaved user messages, function calls, observations and agent replies, plus domain policy and tool definitions. Tasks underwent format, execution/policy and semantic checks. The reported 99% pass rate is from author human evaluation of 200 sampled trajectories. The card states research use and a condition concerning GPT-4-derived data. Treat as a design example and review exact terms independently before ingestion. [APIGen-MT card and schema](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k)
- NVIDIA ToolOrchestra trained an 8B orchestrator with synthetic environments and tools including expert models. Outcome, efficiency and preference were separate reward components. The ToolScale card includes expected actions, their arguments, information to communicate and natural-language assertions about success. The authors identify untested areas including broader code generation. [ToolOrchestra project](https://research.nvidia.com/labs/lpr/ToolOrchestra/) · [ToolScale training data](https://huggingface.co/datasets/nvidia/ToolScale)
- The original tau-bench is an **evaluation benchmark**. A model simulates a user, an agent interacts with domain tools under rules, and the grader compares the final database state to its annotated goal. It measures reliability under repeated attempts. The Salesforce work reuses domains for synthetic training. Overlap in domains is a generalization limitation even when individual tasks differ. [Tau-bench paper](https://arxiv.org/abs/2406.12045) · [APIGen-MT domain disclosure](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k)

### Inferences

- For each Lead decision collect the exact pre-turn assignment and accessible evidence, active tool schemas and versions, handoff contract, permission scope, dependency state, eligible routes, selected route, exact arguments, observed result, applied effect and independent final-state judgment. Collect direct-answer, abstention, missing prerequisites, duplicate calls, permission changes, user corrections, no-effect failures and pending decisions. Attach cost, latency, user's stated preferences and topology as separate signals. An instruction from a simulated person is synthetic even when it occupies the user role.
- Create paired routing cases that differ in a decisive constraint. Example: a proposed forecast has a label with a valid horizon in one case and only a post-decision label in the other. Preserve available inputs and explain why a forecast is feasible in one case. Split related pairs into the same project-family partition.
- Grade the requested effect and critical path constraints separately. Two feasible action sequences may yield the right answer. A final state that looks correct can hide an unauthorized read or a duplicate irreversible action. A cheap incorrect answer cannot be preferred merely by weighting costs more heavily.

### Gaps

- Public synthetic telecom, retail and airline simulations do not establish the true distribution of DCLab's permitted business requests, corrections or capacities. The released rows are a subset of some training mixtures. Public access or open weights do not establish unrestricted training rights for upstream inputs, generated outputs or customer records.

## How do coding models and verifiers obtain useful evidence?

### Takeaway

Executable tasks, versioned environments and independent outcome labels allow a model to learn from failing and repaired attempts. The optimizer needs different rows from the reviewer. Passing one weak test or adding more successful trajectories can leave sizable gaps.

### Cited Findings

- SWE-Gym covers about 2,400 real tasks from 11 Python repositories with repository context, dependencies and executable tests. A reported OpenHands solver experiment fine-tuned on 491 successful trajectories from two external model families. The verifier used successful and failed trajectories labeled from tests. Authors explicitly warn that some environment history can reveal shortcuts and publish a cleanup notice. The use of commercial teachers is relevant to a DCLab rights decision. [SWE-Gym paper](https://arxiv.org/html/2412.21139v2) · [Authors' release and evaluation-integrity caveat](https://github.com/SWE-Gym/SWE-Gym)
- A particularly relevant mixed result appears in the same paper. Further training on 868 on-policy successful trajectories mixed with the previous 491 decreased the reported 32B model's SWE-bench Lite task resolution from 15.3% to 8.7% in that OpenHands experiment. Other scaffolds and experiments differ. This is a measured example of why additional successful rollouts do not guarantee improvement, not proof of catastrophic forgetting as a specific mechanism. [Study, section 4.2](https://arxiv.org/html/2412.21139v2)
- Qwen3-Coder-Next reports two paths: mining issue-related pull requests into a buggy repository state, fix and test patch, and synthesizing additional tasks inside executable environments. It filters nonfunctional verifiers, ambiguous tasks and misaligned tests, handles downstream benchmark overlap, and reports approximately 800,000 verifiable software-engineering tasks. The paper documents the method; the count is not a recommended DCLab collection target or evidence that every row can be obtained. [Qwen3-Coder-Next technical report, section 2](https://arxiv.org/html/2603.00729v1)

### Inferences

- Capture the issue as given, permitted input revision and schema, clean starting state, exact patch, versioned environment and dependencies, tools, seed, deadlines, full permitted output/error and terminal reason. Keep an acceptance test that fails on the starting state and passes on the fix plus a second independently written case that exposes shortcut solutions. Safe examples: duplicated money after a join, future-label data in a feature, wrong null handling, and correct code that answers gross instead of net.
- Retain all attempts for audit, a verified subset for solver imitation, and positives plus realistic negatives for the verifier. Record a repair link and the first wrong observable action. Omit a training preference when alternatives used incompatible case snapshots or the test cannot distinguish them. For test design, combine failing-to-passing and previously passing regression fixtures. The task-solving model sees only authorized inputs; protect hidden tests, labels, reference patches and private evaluator state.

### Gaps

- Success on software-repository test suites does not establish statistical validity, causal identification, implementation correctness on unseen inputs or business usefulness. DCLab needs independent labels for each. The number of examples needed for any particular DCLab adapter remains an empirical question.

## What should be collected for preferences, reasoning and retrieval?

### Takeaway

Demonstrations, ranked alternatives, step-level judgments, source-support labels and outcome rewards each answer a different learning question. A model-supplied rationale is one data source. It should retain provenance and cannot substitute for evidence supporting a decision.

### Cited Findings

- Ai2's Tülu 3 uses curated skill-focused SFT, preference tuning on off- and on-policy candidates, and reinforcement learning for verifiable outcomes. One published synthetic preference component contains 19,890 examples with prompt, constraints, chosen/rejected replies and model identity. To construct negatives, the authors relax one constraint and pair that response against the original request. The preference card identifies English as its language. [Tülu 3 documented recipe](https://allenai.org/tulu) · [Constraint-pair dataset and schema](https://huggingface.co/datasets/allenai/tulu-3-pref-personas-instruction-following/blob/main/README.md)
- The PRM800K study released 800,000 human step-level feedback labels on mathematical solutions. The authors tested process-supervised against outcome-supervised reward models and report benefits in that setting. This is evidence for the training design of localized checking, not a demonstration of transfer to business or ML judgment. [Original study](https://arxiv.org/abs/2305.20050)
- Self-RAG separately models the decision to retrieve, passage relevance, support for a generated segment and answer utility, using a critic to annotate training records. Such critic-derived labels are teacher judgments. [Author project and training release](https://selfrag.github.io/) · [Authors' implementation](https://github.com/akariasai/self-rag)
- Turpin and coauthors demonstrated experimentally that generated reasoning explanations can omit influences on a prediction in their tested tasks. The study supports separating a reported explanation from a verified causal account of how a model arrived at an answer. [Primary paper](https://arxiv.org/abs/2305.04388)

### Inferences

- Teach the judge with a localized, externally inspectable error: identify the first broken join, unsupported causal claim, invalid time split, stale artifact, or untested repair. Keep reviewer identity/type, rubric version, pre-answer visibility, individual labels, disagreement, tie/unknown and appeals. Verify a sample against independent reviewers or execution and report agreement per family. Retain the provenance of concise, outward-facing justifications and provider-returned reasoning if supplied and permitted. Tag later reconstructions, summaries and absent material distinctly.
- For retrieval record query, corpus/index revision, role and access filter at query time, candidates and ranks, selected passage or project-memory revision, claim-to-source mapping and support verdict. Curate hard negatives such as prior revisions with the same title, wrong cohort/time window, or a passage that mentions a metric without supporting the claimed value. Permission-denied cases should be constructed without exposing restricted text. Include questions solvable without retrieval and those that remain unanswerable after retrieval.
- Add two or more candidates generated from the identical pre-decision view, named policies/models, comparable resources, a winner or tie and concrete reason. Distinguish correctness, cost, avoidable clarification, evidential support and appropriateness. Begin with grades that have defensible measurable targets before experimenting with preference training or reinforcement learning.

### Gaps

- No inspected project establishes full access to private internal reasoning or a complete usable record of all rejected generation attempts. Existing reasoning text and programmatic success labels do not prove a human-level business trade-off, clinical/financial fitness or a counterfactual effect in the user's business. Teach DCLab explicit unknowns and later outcome follow-up.
