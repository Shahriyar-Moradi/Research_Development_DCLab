# DCLab collaborative workspace and team agents

**Implementation plan · 20 November 2026 · Proposed design**

## What a team member experiences

A Business colleague opens the company workspace, starts a project called **Renewal retention**, and tells the Business Agent, “Customers are leaving. Who should Sales call before renewal?” The agent helps the colleague define the decision, creates a problem in the project and asks the Data Science Agent for help. The colleague can leave the chat and return tomorrow. The answer, its evidence, any outstanding question and the team responsible for the next action are in the original conversation.

Each team talks to its own agent. The agents carry requests and answers between teams. One project can contain several problems. Each problem has one shared record with its own history. Project members can follow shared progress while team conversations and individual working notes have their own access rules.

**First usable release:** Business opens a problem, Data Science asks a clarifying question, Business answers, and Data Science returns a useful finding or a precise blocker. This round trip has value before any model runs. The next release lets Business continue directly with Sales, Marketing, or both. The modeling path adds evidence to the same conversation when the problem requires it.

## Who does what

| Team agent | Decision it can make | Deliverable and recipient |
|---|---|---|
| Business | Clarify the business decision, choose which team to consult, request a revision or prepare a decision for approval | Problem brief for Data Science. Separate requests for Sales capacity or Marketing offer terms. Final options for the Business owner. |
| Data Science | Decide whether the question is answerable, ask for missing facts, analyze the available data or delegate an experiment | Feasibility assessment, measured result or specific blocker back to Business. Experiment request to ML Engineering when justified. |
| ML Engineering | Choose an allowed implementation for an agreed experiment and run it within the project budget | Versioned model reference, run record, comparison with the baseline and limitations back to Data Science. |
| Sales | Ask its team for contact capacity and exclusions, then draft a feasible outreach list | Capacity, exclusions and a restricted list reference back to Business. |
| Marketing | Check available offers, eligibility, campaign dates and cost with its team | Offer terms, evidence and unresolved constraints back to Business. |

Use one runtime with five team configurations. A configuration defines a team identity, permitted capabilities, tools and memory scope. Give every handoff one accountable recipient. The agent chooses whether to answer, ask a question, delegate or stop. Application code checks the choice and delivers it. Several requests may be open on a problem, each with its own next owner.

### How the existing agent plans fit

| Role in the earlier plans | Responsibility in this workspace |
|---|---|
| Project Agent | Maintains the project objective, members, linked problems, milestones and shared decisions. Supplies project context to each authorized team agent. |
| Problem Agent | Maintains the stable problem identity, agreed definition, outstanding questions and current evidence. Supplies one resumable brief across handoffs. |
| Model Agent | Answers questions about a specific model version, its training contract, evaluation and limitations. ML Engineering supplies its version and run references to Data Science. |
| Home, Lead and Advisor | Home can start the Business conversation. Lead can coordinate work within the problem. Advisor can review evidence and suggest a next step. All use the current actor’s permissions and the same problem revision. |

Keep team agents as the human-facing contacts. Reuse the Project, Problem and Model responsibilities behind them through scoped reads and tool calls. A handoff identifies a team and the problem it is working on. A model-backed result also identifies the exact model version. A team agent can use a different language model later without changing who owns the request or which predictive model produced the evidence.

## Follow one churn problem from question to decision

| Step | Exchange | What the receiving team can act on |
|---|---|---|
| 1 | Business member → Business Agent | Start the project in the signed-in workspace. Agree on a decision owner and the question of whom Sales should call. |
| 2 | Business Agent → Data Science Agent | Send the problem brief, eligible population, decision date, requested output and references the recipient may open. |
| 3 | Data Science Agent → Business Agent → Business member | Ask whether churn means cancellation or failure to renew. The member confirms failure to renew by the contractual renewal date. Their agent returns the answer to the open request. |
| 4 | Data Science Agent → Business Agent | Report whether renewal outcomes and information available seven days before renewal can support a ranking. If dates are missing, name the field, the team that can supply it and how work can resume. |
| 5 | Data Science Agent ↔ ML Engineering Agent | When modeling is justified, agree on a baseline and evaluation, run an authorized experiment, and return the version and run evidence. Data Science explains what the result supports in the original Business thread. |
| 6 | Business Agent ↔ Sales Agent | Ask how many eligible accounts Sales can contact this week. Sales confirms capacity and exclusions through its own agent. Business receives a draft list reference and its assumptions. |
| 7 | Business Agent ↔ Marketing Agent | Independently ask which renewal offer is available, to whom, and at what cost. Marketing can answer while Sales is still working. Both replies attach to the same decision. |
| 8 | Business Agent → Business owner | Present the feasible option, evidence, assumptions and missing inputs. The owner records a decision. At the agreed follow-up date, record what actually happened and the evidence supporting it. |

A risk score estimates who may leave. Estimating who will renew *because of a call or offer* requires a credible intervention comparison. Keep these questions separate in the decision brief. For the first demo, stop at an approved draft plan and record a simulated follow-up as such.

## What travels between agents

Use the proposed delegation contracts from Plan 5A. Persist the smallest request that another team can answer without reading the sender’s private chat.

| Record | Required content |
|---|---|
| Request | Workspace, project, problem and brief revision. Initiating member, sending agent, receiving team, originating thread, request and optional parent IDs. One question, requested output, allowed evidence references and an execution budget where needed. |
| Reply | Request ID, responding agent or member, finding, limitations, evidence references and next owner. A reply can ask for clarification, report a blocker or complete the request. |
| Decision | Decision owner, chosen option, time, evidence and constraint revisions, approval where applicable, follow-up date and eventual outcome. |

A clarification keeps the same request open. A specialist delegation creates a child request. A child reply returns to the delegating agent, which interprets it and answers the parent. Each branch keeps its own status. A late Marketing reply cannot close a Sales request. Display the problem timeline as **who asked whom, what they need, who acts next, and what came back**.

Persist the request and pending delivery together. A worker delivers it using the persisted request ID. Deduplicate delivery and replies, and post each reply to its recorded originating thread. Support waiting for a person, waiting for a specialist, completed, blocked and cancelled. Retry temporary failures within the budget. On repeated delegation with no new input, exhausted budget or missing permission, return the specific blocker to the requesting agent. Restarting the service resumes outstanding work.

## What the agents remember

| Scope | Examples | How it is used |
|---|---|---|
| User and team | A member’s preferred summary format. Sales working notes and draft territory exceptions. | Available in the authorized personal or team conversation. Share a sourced fact deliberately when another team needs it. |
| Workspace and project | Membership, team directory, project goal, decision owner and agreed policy. | Establish identity and permissions. Supply the project context relevant to the current task. |
| Problem | Churn definition, prediction date, open questions, confirmed capacity, decisions, corrections and follow-up. | Resume the case with a short versioned summary and links back to the underlying facts. |
| Model version | Data snapshot, feature cutoff, run, evaluation, limitations and permitted uses. | Allow a recipient to verify the result that informed a particular decision. |

Record material events as they happen. Save their source, author, timestamp, visibility and revision. Rebuild the short summary from current facts after a material change. Mark a proposed assumption as unconfirmed until its owner or an authorized source confirms it. At each turn retrieve only the current user, team, project, problem and relevant model context that the actor may read. Apply the same access checks to summaries, search, cached context and artifact links. A shared summary must not reveal a restricted list or a private note.

**Correction test:** Sales originally confirms capacity for 50 calls. Tomorrow it corrects this to 30 in its own chat. The Sales Agent records the superseding fact and alerts Business on the same problem. The shortlist and any approval based on 50 become stale. Business sees a revised list capped at 30 and the decision owner reviews it. The churn model can be reused when capacity was only applied after scoring. If capacity drove model selection, revisit that selection as well.

## Engineering sequence and acceptance

| Deliver in this order | Implementation | Evidence needed to accept it |
|---|---|---|
| 1. Workspace and priority round trip | Bind memberships, team conversations and problem identity to the signed-in workspace. Implement request, clarification, reply and scoped case summary. Start with a deterministic test agent. | Two signed-in people in separate team chats complete steps 1–4. The answer returns once to the original thread after a restart. A second project or workspace cannot read it. |
| 2. Direct commercial handoffs | Add Sales and Marketing configurations and independent subrequests. Handle partial answers and revisions. | Business receives a Marketing reply with Sales offline, and a Sales reply with Marketing offline. In both cases the other branch stays open. The 50-to-30 correction survives a new session and invalidates the affected decision. |
| 3. Real modeling evidence | Add the Data Science ↔ ML Engineering path. Check an authorized dataset, label maturity, pre-renewal cutoff and time-based splits. Fit preprocessing on training folds. Compare with an agreed baseline on validation, freeze the selected candidate and evaluate once on the sealed holdout. | On a churn fixture with a planted post-renewal feature, the feature is excluded. Data Science receives the evaluated version, baseline comparison, uncertainty and run reference. Missing outcomes or a failed run produce an actionable blocker. |
| 4. Agent-selected workflow and follow-up | Enable agent selection among permitted capabilities. Record the reason, recipient, status and result. Link owner approval and eventual outcome to the decision revision. | Replay the full churn case through normal team chats. Paraphrased questions reach the right team. Ambiguous requests trigger clarification. Duplicate deliveries create one visible result. An agent cannot approve its own recommendation on behalf of the owner. |

Use the project’s existing role checks, memory, job store and lineage before adding storage or services. Team membership describes whom an agent represents. Permission to contribute an answer is distinct from permission to train, approve, deploy or contact customers. Recheck authority at delivery, artifact read and tool execution using the initiating member and the recipient’s permitted scope. Keep model calls, experiment budgets and the sealed holdout under the existing controls.

Test both scripted delivery and agent judgment. For each scenario record the expected and actual recipient, reply thread, source evidence, final owner and duplicate count. Test concurrent problems, a revoked membership, a late reply to an obsolete revision and restart after persistence but before delivery. Use invented customer records in the demo. The release is usable when a Business member can open the original conversation and answer four questions: What did we decide? Why? Who acts next? What changed since yesterday?

## Tasks, actions and the report that comes back

A **task** is a question with an owner and a definition of done. An **action** is one recorded attempt to move that task forward. A **work report** accompanies the answer and tells the requester what actually happened. A team member should be able to open a task and see the requested output, completed actions, evidence, remaining work and who owes the next response.

### Action directory

The following are proposed capabilities. Each action must be bound to an authorized tool or a recorded human response before an agent may claim it completed the action.

| Agent | Assigned task | Actions it may take | Required return |
|---|---|---|---|
| Business | Turn a business concern into a decision and own the return conversation | Open a project problem, confirm terms with the owner, delegate analysis, request Sales or Marketing input, reconcile replies, present options and record the owner's decision | Decision brief with the question answered, contributing teams, evidence, unresolved constraints and next owner |
| Data Science | Decide what the data can answer | Inspect permitted schemas and source dates, confirm prediction moment and target, check leakage, define a baseline, create specialist tasks, review evidence and explain uncertainty | Feasibility answer or evaluated finding, checks performed, exclusions, limitations and remaining inputs |
| ML Engineering | Run an agreed experiment within its budget | Validate the contract, execute permitted training and evaluation stages, compare with baseline, register an evaluated version and return run evidence | Model/version and run references, comparison, data boundary, failed or skipped checks and intended use |
| Sales | Produce an outreach plan within confirmed capacity | Ask its team for capacity, check exclusions, draft the contact list, return a restricted reference and revise on correction | Capacity source, eligible count or blocker, draft revision and next approver |
| Marketing | Determine whether a proposed offer can be used | Check eligibility, campaign dates, cost and owner-confirmed terms, then return conditions | Applicable offer or reason none qualifies, source, constraints and next reviewer |
| Project Agent | Keep the shared project coordinated | Resolve membership, list open problem tasks, identify owners and refresh the project summary from authorized records | Current project summary, outstanding dependencies and references to the underlying tasks |
| Problem Agent | Keep the problem definition consistent across handoffs | Retrieve the latest brief, record confirmed corrections, identify affected tasks and flag stale conclusions | Revised brief, what changed, dependent tasks to reopen and unaffected evidence |
| Model Agent | Answer a bounded question for one model version | Verify cutoff and input contract, invoke an allowed version for scoring, retrieve evaluation and report unsupported inputs | Versioned estimate or refusal with snapshot, available evidence, limitations and caller |
| Home / Lead / Advisor | Start, coordinate or review a task through an existing team conversation | Home opens or resumes the scoped case. Lead checks prerequisites, delegates and joins replies. Advisor reviews evidence and proposes a revision. | A link to the case, a coordinated reply, or an advisory finding, attributed to the role that produced it |

An ETA model and a HyperAck acceptance model can each have a Model Agent. They reuse the same specialist contract. An inference request uses an existing version. A request to train a candidate belongs to ML Engineering and needs its own experiment scope and budget.

### From an assignment to a reply

1. **Accept the assignment.** Record the goal, requesting and receiving team, project/problem revision, expected output, completion criteria, allowed inputs/tools, parent request and budget. The recipient checks scope and either accepts, asks one clarifying question, or returns a blocker. The open task stays visible to its owner.
2. **Choose actions.** The agent lists the smallest useful next steps, dependencies and evidence needed. Independent specialist requests can proceed together. If two answers are required, the parent stays open until both have returned or it explicitly delivers a partial result.
3. **Record execution.** Each attempted action has a task ID, action ID, actor, tool or human source, input revision, status, start/end, output or failure reference, and retry key. The worker records completion after the tool returns. A planned action, permission denial, timeout and successful result have distinct states. On restart, resume from durable records and deduplicate attempts that would repeat a side effect.
4. **Return an answer and a report together.** Store the report at a specific revision and link it in the originating conversation. Give the receiving agent enough information to check the result and explain it in its team's terms. A short human-readable answer comes first. Action details and evidence can be expanded.
5. **Close or continue.** The recipient verifies the deliverable against the original completion criteria. A blocker or partial result names an owner and the input needed to resume. A correction records a new revision, marks dependent conclusions stale and links replacement reports. Project memory keeps significant decisions and report references with their visibility.

| Required report field | What the reader sees |
|---|---|
| Answer and status | The answer for the requester, with complete, partial, blocked, failed or superseded status |
| Assignment and owner | The question being answered, what counted as done and who performed the work |
| Actions and observations | Completed actions with their results, failed attempts and relevant skipped work with reasons |
| Evidence and limits | Authorized source, run or model references, input revision, uncertainty and assumptions |
| Next task | Remaining work, responsible team or human and what will unblock it. A finished task explicitly says it is closed. |

The report builder reads the action log and child reports. Never count a suggested tool call as executed, silently turn a missing specialist reply into a result, or expose a private team note in a shared report. A successful run supports claims about that run. A simulated action is labeled as such throughout the demo.

### Second walkthrough — food delivery

At first dispatch Business asks two questions about one invented order. Data Science opens two child tasks. The ETA specialist estimates arrival in minutes. The HyperAck specialist estimates the probability that a courier accepts the first offer. Both replies go to Data Science. The originating Business conversation receives one answer with both specialist reports.

| Example Business report | Simulated result |
|---|---|
| Answer | At 18:00 the estimated arrival was 18:32. The first-offer acceptance estimate was 72%. |
| Actions completed | Data Science delegated ETA and acceptance separately. Each model specialist returned a fixture result. Data Science joined both replies and returned the dispatch brief. |
| Evidence | ETA fixture E1 and acceptance fixture A1, both for order 1042 at initial dispatch. These figures illustrate the handoff. |
| Correction | The restaurant adds eight minutes of prep. Under the fixed-route assumption, the ETA specialist returns 18:40 and identifies the superseded estimate. The original first-offer score retains its original timestamp. |
| Next owner | Business reviews the revised brief. A new courier offer would open a new acceptance task against its own dispatch snapshot. |

### Acceptance checks for actions and reports

| Exercise | Pass condition |
|---|---|
| Complete a Business ↔ Data Science round trip | The original chat receives one answer and one linked report. Every claimed action has a terminal action record, actor and permitted evidence. |
| Finish the two delivery branches in opposite orders | The same dispatch brief contains both child results exactly once. The parent shows which result is outstanding while only one has returned. |
| Fail or deny a specialist action | The report names the failed attempt and the owner of the next task. No fabricated score or success appears. Retrying the same delivery adds no duplicate visible result. |
| Change the kitchen estimate after completion | The revised ETA report links back to the superseded one. The acceptance report retains its dispatch snapshot and the unaffected acceptance task is not rerun. |
| Open the case as another team or after a restart | Authorized readers see the saved answer, action status and next owner. Restricted evidence and internal notes stay within their authorized scope. |

Prototype entry points: [food delivery and agent work reports](../docs/ui-demos/team-workspace/delivery.html) and [renewal retention and capacity correction](../docs/ui-demos/team-workspace/index.html). Both use local scripted interactions. The contracts and acceptance checks above describe the proposed product implementation.

## Repository references

The linked plans specify the intended architecture. The linked code provides integration points. Team membership, private team conversations and cross-team delivery need to be verified through the acceptance flows above.

- [Project identity, relationships and organizational memory](DCLab_Priority_and_Agents_Plans_English_2026-11-15/02_Model_Problem_Project_Agents_v2/plans/PLAN_4A_project_identity_relationships_and_organizational_memory.md)
- [Problem identity and knowledge](DCLab_Priority_and_Agents_Plans_English_2026-11-15/02_Model_Problem_Project_Agents_v2/plans/PLAN_3A_problem_identity_and_knowledge.md)
- [Model onboarding, versions and knowledge](DCLab_Priority_and_Agents_Plans_English_2026-11-15/02_Model_Problem_Project_Agents_v2/plans/PLAN_2A_model_onboarding_versions_and_knowledge.md)
- [Delegation contracts and capability routing](DCLab_Priority_and_Agents_Plans_English_2026-11-15/02_Model_Problem_Project_Agents_v2/plans/PLAN_5A_delegation_protocols_and_capability_routing.md) and [execution and failure recovery](DCLab_Priority_and_Agents_Plans_English_2026-11-15/02_Model_Problem_Project_Agents_v2/plans/PLAN_5B_planning_execution_and_failure_recovery.md)
- [Agent context plan](Agentic_Plan_and_Context_Plan_2026-11-20/PLAN.md) and [active memory plan](Agentic_Decisions_and_Active_Memory_2026-11-19/PLAN.md)
- [Account roles](../dclab_rnd/accounts/roles.py), [signed-in principal](../dclab_rnd/accounts/principal.py), [agent context](../dclab_rnd/agents/context.py), [project memory](../dclab_rnd/studio/memory.py), [job store](../dclab_rnd/jobs/store.py) and [run lineage](../dclab_rnd/studio/lineage.py)
