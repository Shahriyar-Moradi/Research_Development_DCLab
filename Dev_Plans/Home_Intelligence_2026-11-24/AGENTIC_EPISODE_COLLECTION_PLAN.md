# Collecting agentic training episodes for DCLab

**Engineering handoff · 3 December 2026 · proposed collection pilot**

Collect the path from a person's request to a checked decision. The first question for the collection is whether an agent can choose, delegate, verify and revise work on an unfamiliar business problem. A polished answer gives little evidence about those skills. A useful episode shows which information was available at each choice, what happened when the agent acted and who checked the result.

## 1. What the collection owner delivers

Deliver one manifest of independent case families, an event history for each run, versioned evidence, a verifier's receipt and a manifest of examples admitted to each training view. A **family** includes the original problem, translations, paraphrases, simulated users, related tables, alternative agent runs and corrected versions. An **episode** is one attempt by one system on one version of that problem. Give each attempt its own ID, including abandoned attempts. Report original families, episodes, verified decisions and exported targets separately.

Build on the [Home collaboration contract](HOME_SPECIALIST_COLLABORATION.md), [background archive and restore plan](BACKGROUND_OBSERVER_AND_DECISION_ARCHIVE.md) and [training data acquisition checks](TRAINING_DATA_ACQUISITION_PLAN.md). The [studio trajectory exporter](../../dclab_rnd/studio/trajectories.py) provides an existing source of governed moves and agent steps. Inventory what it emits and join any permitted missing evidence from its owning system by ID. The fields below specify the proposed collection contract. Implementers must demonstrate which fields survive the full path into a rendered training example.

## 2. Which cases to obtain first

Use the proposed 24-case analysis and repair collection budget from the portfolio roadmap. Allocate four independently authored families to each domain. For each domain include a routine request, missing or ambiguous evidence, a corrected requirement, and a tool or data failure. Use different underlying problems within those four cells. Additional variations on one problem belong to its original family. Balance English and Persian across the pilot and include at least one original request in each language in each domain.

| Domain | Agent work worth recording | Independent check |
|---|---|---|
| Fraud review | Business sets the review capacity. Data identifies fields available at order time. ML proposes a ranked queue. | Check the timestamp of each feature, exclusions, queue size and confirmed fraud against matured review labels. Track selection bias when only flagged cases receive review. |
| Churn prediction | Data defines one customer per cutoff. ML compares a simple baseline and candidate on a later period. | Verify entity separation where required, label horizon, feature availability and reproducibility. |
| Customer segmentation | Analyst proposes actionable groups. Data Scientist compares groupings. Business explains what changes for each group. | Recompute assignments and test stability on a second sample. Record whether Business accepts each intended action. |
| Retention | Lead asks which interventions are feasible. Data Scientist distinguishes risk from benefit. Coder checks eligibility and budget. | Reconcile the eligible population and expense. Track assignment, contact and matured outcome separately when available. |
| Market sizing | Business defines buyer, region, period and units. Analyst compares bottom-up and top-down estimates. | Recompute both estimates from dated inputs, examine overlapping buyers and test a changed geography. |
| Marketing | Analyst examines campaign response. Data Scientist checks exposure and control assignment before estimating incremental impact. | Reconcile spend, assigned units, observation window and uncertainty. Where no credible comparison exists, verify the stated limitation. |

Start with invented, executable fixtures and known answers. Add independently authored cases from domain specialists and consented workspace journeys with documented training rights. Use open-weight model runs as candidate attempts on the same fixtures. Label synthetic, human-authored, rule-produced and observed business outcomes distinctly. For external traces, inventory license, provenance, tool definitions, split ancestry and replayability before import. Quarantine examples with unknown rights, missing lineage or benchmark overlap. Keep evaluation-only sources in their assigned partition.

## 3. Record the causal order of work

| Record | Required information | Check before export |
|---|---|---|
| Case and run | Family, episode, scenario version, language, source rights, consent revision, initial user goal, available tools, resource budget, model or policy revision and terminal status | Each manifest entry resolves to an authorized source. All variations and arms share the family partition. |
| Decision and handoff | Event ID, parent and dependency IDs, assignment, acting role, state revision read, visible artifact revisions, legal actions, selected action, recipient, expected deliverable and acceptance check | Every prerequisite existed and was visible to that role at decision time. Independent parallel activities have no invented ordering dependency. |
| Tool interaction | Call and attempt IDs, permitted arguments or scoped reference, environment revision, returned observation or error, timestamps, latency, cost where known and artifact digest | A real execution has a receipt. Distinguish planned, attempted, succeeded, failed, cancelled and unknown. Retries reference the preceding attempt. |
| Decision explanation | Concise authored justification, evidence references, plausible alternatives, constraint that settled the decision and remaining uncertainty | Label author and provenance. Verify cited evidence was visible. Mark missing justification explicitly. |
| Correction and outcome | Superseded revision, affected downstream work, reviewer verdict, reproducible check, selected recommendation, action actually taken, eventual outcome and observation date | Later corrections and outcomes are available to the labeler. They enter an agent input only on subsequent turns when actually observable. |

Use existing governed capture paths and permission checks. Real workspace exports inherit redaction and consent restrictions. Store scoped references for restricted artifacts. For permitted invented live tests, capture each arm through the repository gateway and reconcile exchange counts with attempts. Queue archive processing according to the observer plan. A failed upload remains pending until remote integrity is checked. Keep revoked material out of future exports and identify affected dataset versions through lineage.

## 4. One worked episode

An invented retention case asks who should receive a call. Lead starts Business and Data independently. Business returns the eligible customer definition and a capacity of ten calls. Data finds duplicate contact rows. Data Scientist requests a cardinality check through Lead. Coder supplies a tested join, and the verifier independently counts unique accounts. There is no treatment comparison, so Lead can recommend a measured pilot and explain why expected lift is still unknown.

The user then reduces the limit to six. Lead reopens selection and budget verification. The join proof still applies to the same table revision. Capture three separate learning examples: the request for the missing join check, the repair with its execution receipt, and the revised recommendation using the new capacity. An earlier snapshot must still show ten. Record six only after the correction arrives. If no calls took place, mark realized impact as unobserved.

## 5. Turn an episode into supervised examples

| Learner | Input prefix → supervised target | Acceptance evidence |
|---|---|---|
| M4 Lead and workflow | Current goal, authorized case state and available reports → delegate, ask, revise, answer or stop | Checked downstream result or independently accepted action. Include cases where Lead answers directly. |
| M5 solver | Task, environment, code and tool observations so far → next tool call, patch or interpretation | Executable result plus a second fixture with different values. Hide expected outputs from the model. |
| M2 workflow and M6 next step | Current legal state or episode prefix → acceptable move or set of equivalent moves | Transition validator and successful replay or independent adjudication. A recorded move alone gives an imitation label. |
| M1, M3 and Decision LLM | One bounded decision and legal options → checked option | Point-specific independent truth or explicitly identified weaker label. Share original family across all three views. |
| M7 routing and judges | Request and available roles → route. Task, rubric and artifact → verdict or preference. | Blind independent route or artifact judgment. For a preference, both candidates must answer the same visible task. Preserve ties. |
| M8 retrieval | Query and authorized corpus snapshot → supporting passage or no support | Passage relevance, effective revision and access scope. Collect plausible obsolete or irrelevant passages. |

Keep failures with their observed consequences. Use a verified correction as a supervised target, a genuinely compared alternative as preference data, and a confirmed error as a negative or diagnostic. If a candidate takes a different tool action during replay, execute that action in the fixture or mark the branch unscorable. A recorded response to another action cannot verify it.

## 6. Delivery phases and acceptance

| Phase and owner | Deliverable | Acceptance test |
|---|---|---|
| 1 · Data engineer and domain reviewer | Two pilot fixtures, one business and one ML, with declared prediction times, tools, roles, splits and expected checks | Reconstruct one success and one failed attempt from source records. Every model attempt, handoff and tool result is accounted for or explicitly marked missing. |
| 2 · Capture engineer | Same fixtures run with rules, Lead alone and Lead with specialists, sharing starting state and budget where applicable | Stop the observer, retry a failed tool and restore the archive on a clean workspace. No duplicate exported action, orphan result or unresolved artifact digest in a certified run. |
| 3 · Domain reviewers | Complete the 24-family manifest. Double-label at least ten families independently, then adjudicate disagreements. | Counts by domain, language, origin, rare behavior and disposition reconcile. Any incomplete attempt stays identifiable. Pilot counts measure feasibility and annotation cost. |
| 4 · Training-data engineer | Family-grouped, versioned views, split manifest and rendered examples | Zero shared families across partitions, zero future observations in sampled prefixes and zero unauthorized examples. A correction reopens exactly its dependent outputs. Inspect a rendered target for every supported view. |
| 5 · Evaluation owner | Compare the existing learner, final-answer-only training and trajectory training under a matched base, project split and supervised-token budget where feasible | Report verified task completion, successful recovery, unnecessary handoffs, invalid actions, cost per completed case and older-skill retention. Show paired results by family and the first material disagreement. Record budget mismatches. |

For the first investment decision, price each verified independent family and each checked rare behavior. Expand the domains where trajectory training improves held-out task completion or recovery with acceptable cost and retained earlier skills. If uncertainty is large, collect more independent families in the disputed slice. If the archive loses crucial observations, fix capture before generating volume. A pilot result feeds the [per-model plans and promotion gates](model_plans/README.md).
