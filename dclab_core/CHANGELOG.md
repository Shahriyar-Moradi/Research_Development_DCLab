# Changelog of dclab-core

The library's version (`pyproject.toml` and `dclab_core.__version__`, kept equal by a test) moves when what a host
installs changes. Each contract keeps its own version (`dclab_core.problem_brief.v1`, ...): a contract's shape changes
only with its version, and its frozen schema is in `schemas/baseline/`. A host pins the library version it tested.

## 0.177.0 (2026-12-09)

- `decision_gate` (decision models v2, step 1): `decision_gate_v2` beside v1 (unchanged). It judges the answer that would
  serve, the model where its calibrated confidence reaches a threshold fixed on dev (`choose_threshold`) and the rule
  elsewhere (`combine`): the absolute bars on the decisions the model takes, the margin, missed classes and turned
  answers on the combined answer, a minimum coverage, calibration error (`calibration_bounds`), answers changed by
  reordered options and by an instruction in a column name (`changed`, `inject`, `injection_set`). Thresholds pinned
  (`THRESHOLDS_V2`, `PIN_V2`); a missing measurement fails. `bounds` takes `macro`. `decision_models`: `fit_temperature`
  and `apply_temperature`. No contract changed.

## 0.176.0 (2026-12-07)

- `fewshot` (the few-shot section): `frame_question` (a column as a yes/no question: two values, "is it X?", or "above
  the middle value?"; refusals with the reason and values to pick), `answers`, `choose_rows` (k labelled rows with both
  answers, the check rows, the rows to predict) and `FewshotRun` v1 (a run's counts, settings, model, scores and
  seconds; never a cell value). `table_text`: a row as the text the DCLab GLiNER table model reads, equal to the
  published model's `table_text.py`. New contract; no existing contract changed.

## 0.175.0 (2026-12-01)

- `rights` (Training Round 1, lean D1 of the training-data factory): `SourceRights` v1, a training source's class
  (`synthetic`, `first_party`, `public`, `customer`, `human_labelled`, `commercial_model`, `open_weights_model`), licence,
  allowed use (`train`, `evaluate`, `restricted`, `excluded`), weight and any check still owed; a source with an unknown
  licence cannot be used to train (validator), and `trainable()` is the one test an export asks. New contract; no
  existing contract changed.

## 0.174.2 (2026-11-30)

- `kpi_analysis` (Home intelligence G5): when `revenue_chain` has `caution="data_gap"`, its text leads with the caution
  and names no driver (a gap in the data is not a cause); `data["main_driver"]` is still computed, for a reader that
  wants it. No contract's shape changed.

## 0.174.1 (2026-11-24)

- `kpi_analysis` (Home intelligence F1–F3): added `periods` (`E1`) stating both compared windows; added `too_few_rows`
  guard when either period has fewer than `FLOOR` valid orders; updated `revenue_chain` to count orders without a
  customer id in total revenue (naming `"orders_without_customer"` when guest orders drive the change); added
  `caution="data_gap"` on `revenue_chain` when `coverage.longest_empty_run_b >= 7`; added `data["names"]` on
  `by_segment` (excluding `other (small groups)`); handled mixed-timezone date strings via UTC fallback. No contract
  version changed.

## 0.174.0 (2026-11-24)

- `kpi_analysis` (Home intelligence T1): deterministic pure-pandas KPI decline analyses (`windows`, `revenue_chain`,
  `repeat_rate`, `cohort_retention`, `by_segment`, `flag_share`, `margin`, `coverage`, `year_ago`, `run_all`) turning
  an orders table into ordered evidence items (`E1`, `E2`, ...).
- `replicas.orders_decline` (Home intelligence T2): deterministic 24-month invented orders replica generator with 7
  planted causes (`order_value`, `repeat_purchases`, `stockouts`, `margin`, `seasonal_only`, `no_change`, `data_gap`)
  and separate pack/key saving.
- `intelligence` (Home intelligence T3): frozen versioned contract `dclab_core.intelligence_result.v1`
  (`Evidence`, `Finding`, `RoleReport`, `IntelligenceResult`) plus deterministic `parse`, `validate` (evidence-id
  pruning, injected `unsaid` numeric grounding check, ungrounded-fact downgrade), and `digest`.

## 0.173.2 (2026-11-24)

- `team_brain.claimed_actions` (B4.1, the first dev round of the team-arms comparison; each from a real sentence of that
  run): "scored" claims the scoring only when it is finished (after a subject that did it, "we scored", or a finished
  passive, "the accounts were scored", "is now scored"), never a design ("each account is scored once", "what the model is
  scored on", "accounts scored seven days before renewal"); "approved" after an article or a determiner is an adjective, no
  approval ("an approved offer"); "recorded" claims a decision only with "decision" as its object ("we recorded the
  decision", "the decision was recorded"), never "a renewal recorded before the decision point". No contract changed.
- `team_work.lead_route`: a request that asks for an offer, a credit, a discount, a budget or a campaign also goes to Sales
  and Marketing (`OFFER`, `asks_for_offer`), unless its sentence leaves the offer out ("leave the offer out", "no offer",
  "without a discount"); a courier's first offer on a dispatch is no customer offer, and a credit score or card is no
  credit. Found by the same run: the rules arm never asked Marketing for the offer the person asked for. No contract changed.

## 0.173.1 (2026-11-24)

- `team_brain.claimed_actions`: a denial carries over a list joined by "or" or "nor" inside its own clause ("it does not
  say a model was trained or an account was scored" claims neither); not over "and", which may start a new statement, and never past a new clause or subject inside the list's item ("no
  data was missing or late and we scored every account" still claims the scoring). Found by the team-arms smoke run (B4): a helper's plain explanation was
  read as claiming the scoring it denied. No contract changed.

## 0.173.0 (2026-11-24)

- `team_brain` (B3 of the team workspace, the agent arm acts): in the `agent` arm a model chooses the turn's calls inside
  the strict layer, plan first. `AGENT_OUTCOMES` (`acted`, `fell_back`, `ended`, `repeat`), `AGENT_STOPS` (the model's
  own end, a budget of steps, seconds or euros, a failing model, a turn cut off by a crash, no plan), `REPORT_REFUSALS`
  (why code refused a report sentence: a number or number word no record holds, an action claimed without its terminal
  record, an overclaim, a promise of an action), `PLAN_CHARS`. `CLAIMS` and `claimed_actions(sentence)`: the actions a
  sentence says were done (a denial, a request or a future is no claim); `unrecorded_claims(sentence, done)` against the
  actions with a terminal record (`CLAIM_ACTIONS` maps a claim to the directory actions that meet it; `NEVER_RECORDED`:
  train, deploy, approve and contact customers have no tool, so a claim of them is always refused);
  `promises_action(sentence)`. The claims cover every directory action a team performs, contact by any verb (called,
  sent, told, notified, offered...) in the active and the passive, approval given or signed off, and a person's
  confirmation (`person_confirmed`, met only by a recorded human answer, `PERSON`); a denial counts in its own clause only.
  `FALLBACKS` adds `budget` (a budget ended before the first action), `person_entry` (a turn a person's own message
  starts is code's) and `no_action` (a plan followed by no write on a task still open: the work never waits on a model
  that did nothing); `SEAT_OUTCOMES` is written out and unchanged. `AgentTurnRecord`
  (`dclab_core.team_agent_turn.v1`): one agent-arm turn, its plan as a measure (length, steps, SHA-256: the words stay
  with the host), its calls, writes and refusals, its report's kept and refused sentences, its cost; a fallback only
  before the first write.
- `experience`: `ExperienceEvent` v23 adds `team.agent.turn` (codes, ids and measures; never the plan, a prompt or a
  reply). v22 reads unchanged.
- `ledger`: the workflow point `team.agent_report` (does an agent-arm report keep every sentence the model wrote?), with
  the state fields `sentences_kept`, `sentences_refused` and `report_refusal`.

## 0.172.0 (2026-11-23)

- `team_brain` (B2 of the team workspace, the helper arm): in the `helper` arm code still decides everything and a model
  helps at named seats, its answer used only where a code check passes. `SEATS` (`read_target`, `route_teams`,
  `word_question`, `explain_report`, `list_risks`); `BEFORE_SEATS` (they change what the rules do next, so a host asks
  them before the rules act, within a bounded number of seconds per turn) and `AFTER_SEATS` (they change nothing the
  rules do: asked after the turn, never waited on); `ROLE_SEATS` (which seats each role's helper has: the Lead reads its
  person's words and adds Sales where the keyword rule missed outreach, Business reads its member's words, Data Science
  words its clarifying question, and every team explains its own reports and lists their risks); `UNSURE`;
  `SEAT_OUTCOMES` (`used`, or one of `FALLBACKS`, which now also holds `unsure` and `check_failed`). `SeatRecord`
  (`dclab_core.team_helper_seat.v1`): one seat on one turn, whose answer was used and why, a code seat's answer as a
  code, the check's refusal as a code, the model request and the seconds waited. `check_code(answer, allowed)` and
  `check_question(text, options=, limit=)` (one question, no number, no promise of an action, every option of the rules'
  question still named, `QUESTION_CHARS` at most; `QUESTION_CHECKS` names each refusal).
- `experience`: `ExperienceEvent` v22 adds `team.helper.seat` (codes, ids and the seconds waited; never the person's
  words, a prompt or a reply) and `read_by` on `team.target.confirmed` (`helper` when the helper read the event from the
  person's words and code checked it). v21 reads unchanged.
- `ledger`: the workflow point `team.helper_seat` (at a helper seat, does the turn go on with the model's answer or the
  rules'?), with the state fields `helper_seat` and `seat_outcome`; recorded at level 2 (act with a check).

## 0.171.0 (2026-11-23)

- New `team_brain` (B1 of the team workspace): which brain a team agent runs with. `ARMS` (`rules`, `helper`, `agent`;
  `DEFAULT_ARM` `rules`), `ROLES` (the six team agents a host may switch: lead, business, data_science, ml_engineering,
  sales, marketing; a specialist or the Home entry is always `rules`), `REVIEWERS`, `SOURCES` (`default`, `stored`,
  `override`) and `FALLBACKS` (why a model arm fell back to the rules: `no_model`, `no_live_models`, `refused`,
  `timeout`, `invalid_output`, `error`, `stopped`: the turn ended before the rules finished, so no model was asked; `busy`: too many shadow requests were out
  at once, so no model was asked). `BrainSetting` (`dclab_core.team_brain_setting.v1`): one role's arm as a
  reviewer or the owner set it, with the arm it replaced, who, why and since when. `parse_override(text)` reads a host's
  override (`helper`, or `lead=agent,sales=helper`; anything else is an error, never ignored). `arm_of(settings, role,
  override)` gives the arm a turn runs with and where it came from.
- `experience`: `ExperienceEvent` v21 adds `team.brain.answered` (the agent, the arm and where it came from, the arm that
  acted, the fallback code, the rules' first tool and the model's, whether they agreed, the model request; codes and ids
  only, never a prompt, a reply or the person's words). v20 reads unchanged.
- `ledger`: the workflow point `team.brain` (which brain's call a team agent's turn acts on: `rules`, `helper`, `agent`),
  with the state fields `brain_arm`, `brain_source`, `brain_fallback`. The rules always answer; a model arm's answer is
  the arm when its output passed its check, None with the fallback as its reason when it did not.

## 0.170.0 (2026-11-23)

- New `target_contract` (T1 of the team workspace): a feasibility claim means the outcome the person confirmed.
  `TargetContract` (`dclab_core.target_contract.v1`): the event the outcome means as a code (`non_renewal_by_date`,
  `explicit_cancellation`), the person's own words whole, the entity, the prediction time, the horizon, the label
  source (by reference), the maturity rule, the brief revision it stands on, who confirmed it and the response that
  carried it. `LabelDeclaration` (`dclab_core.label_declaration.v1`): which event a table's column records, declared
  (never read from a column's name), by whom, and whether its outcomes are known. `agreement(contract, declarations)
  -> TargetVerdict` (`agrees`, `no_target`, `no_label`, `event_mismatch`, `immature`; the missing event, the events
  recorded, codes and columns only). `read_event(words, offered)` reads a person's words as one event by a keyword rule
  that reads negation ("explicit cancellation only, not non-renewal"); words that name two events, none, one both ways,
  or hedge return `None`: the question stays open, never a guess. `EVENTS`, `event_label`, `changed`.
- `team_work`: `TeamTask` v2 (`dclab_core.team_task.v2`; a v1 task reads unchanged, with no target) adds `target`, the
  outcome confirmed for the task (never on a later brief revision than its task). `TeamWork` v3 carries it and reads v1
  and v2; `CONTRACT` is `dclab_core.team_work.v3`. New `confirm_target(task, target, by) -> (task, revised)`: a first
  target given while the task works stands on its brief revision; the same event in other words changes nothing;
  another event, or a first one after the task answered without one, raises the brief revision by one and an answered
  task (`REVISABLE`: complete, partial, blocked) works again (accepted), its delivered report kept until the next one
  supersedes it. Only the task's owner or requester records it; a cancelled, superseded or failed task takes none.
  `target_revision(task, event)` says which revision a target stands on. `delegate(..., target=)` carries a target
  to a child as a field, on the child's revision. `join_status` counts a child revised since its current report as
  outstanding, so a parent never joins an answer to an outcome nobody asks any more.
- `meet`: `ProblemDataCheck` v2 (reads v1) adds the blocking mismatch `target_event`: with `check(card, data,
  labels=, target=)` given what the label columns record, an outcome that means another event than the one recorded
  is a question with its evidence (the missing event, the events recorded, the columns).
- `experience`: `ExperienceEvent` v20 adds `team.target.confirmed` (the event code, who, the brief revision, whether
  it replaced an earlier answer and how many reports that made stale) and `team.target.mismatch` (the verdict, the
  missing event, the events recorded, the team that can supply the record). Codes, ids and counts: never the person's
  words. v19 reads unchanged.
- `ledger`: the workflow point `team.target_agreement` (does the table record the outcome the person confirmed: the
  rule's answer, `agrees`, `no_target`, `no_label`, `event_mismatch`, `immature`), with the state fields
  `target_event`, `label_columns`, `event_recorded`, `outcomes_mature`, `answer_changed`.
- `team_work` (T2 of the team workspace; pure functions, no contract changes): a correction of a team's answer names
  the report revision it is based on. `correction_revision(snapshot, field, value, base_revision)` is the corrected
  input revision (`dispatch:1042@18:00;kitchen_minutes=8@r1`): an explicit zero (a delay withdrawn) is a correction of
  its own, never the uncorrected snapshot, and the same value on another base is another correction.
  `read_correction(revision)` reads one back (None when uncorrected). `accept_correction(current, base, *,
  already_applied=False)` is the rule, one of `CORRECTION_VERDICTS`: `apply` (based on the current revision),
  `duplicate` (already applied), `stale_base` (an older base: refused, so the last correction to arrive never wins
  because it arrived last); a base after the current revision, or before the first, raises.
- `team_work` (T3 of the team workspace; no shape change, the schemas are unchanged): Marketing's `confirm_terms` is
  bound to `human:marketing_team` (was `human:marketing_owner`, a role nobody held): like Sales's `ask_capacity`
  (`human:sales_team`), it asks a member of the agent's own team, who must be in that team. The two descriptions say
  what is asked (Sales: a capacity from 0 to 30; Marketing: the offer's dated terms and cost).

## 0.169.0 (2026-11-23)

- `team_work` (T5a of the team workspace): only the decision owner approves, and an approved decision is never edited.
  `TeamDecision` v2 (reads v1 unchanged, at revision 1) adds `revision` (each accepted write is the next one, from 1),
  `request_id` (the same request again is the same write), `supersedes` (the earlier decision this one replaces),
  `outcome_at`, `outcome_by`, `outcome_measure` (who observed the outcome, when, on which measure; only with an outcome)
  and `policy_ref` (the measure and the policy are a name and a reference, with an id's pattern: never a sentence). `TeamWork` v2 carries it and reads a v1 document; `CONTRACT` is `dclab_core.team_work.v2`.
  New rule `decision_write(stored, new, actor, may_approve_role) -> DecisionVerdict` (`ok`, `kind`, `reason`,
  `revision`), which every write of a decision passes: an approval is the act of the decision owner in person
  (`may_approve`: never an agent or a team) who also holds the host's permission (`not_owner`, `agent`,
  `no_permission`); once approved, the option, the evidence and constraint revisions, the policy and the approval
  itself cannot change, and what a decision supersedes is said when it is first recorded (`immutable`: a change is a new
  decision naming `supersedes`); the owner never changes (`owner_changed`); an outcome follows an approval already
  recorded, names the actor as its recorder (`no_approval`, `not_actor`), and once kept is never rewritten or erased
  in place (`immutable`). Kept writes are `recorded`,
  `approved`, `outcome`, or `unchanged` (the same content: nothing to write). Reasons name ids and states, never the
  option's words. The host keeps the revision, compares the one the writer read and remembers request ids.
- `experience`: `ExperienceEvent` v19 adds `team.decision.recorded`, `team.decision.approved`,
  `team.decision.refused` (with the rule that refused and the revisions compared), `team.correction.applied` and
  `team.correction.refused` (a correction of a team's answer: the verdict `apply`, `duplicate` or `stale_base`, the
  revision it was based on and the current one). Ids, states and counts only. `dclab_core.experience_event.v19` reads
  every earlier event unchanged.
- `ledger`: two workflow points, `team.decision_approve` (does the decision owner approve the team's decision; a
  person's answer) and `team.correction_accept` (is a correction of a team's answer applied: `apply`, `duplicate`,
  `stale_base`; the rule's answer), with the state fields `evidence_reports`, `constraints`, `replaces_earlier`,
  `base_revision` and `current_revision` (counts and a flag). `DecisionRecord`'s shape is unchanged.

## 0.168.0 (2026-11-21)

- `team_work`: the Lead hands work to more teams. `LEAD_ROUTES["model"]` is Data Science then ML Engineering (asked
  after Data Science has answered, to check how the model would be trained and held out; this release binds no training
  tool, so a host that binds `run_stage` keeps the Lead's tasks check-only); `lead_route(track, question="")` adds Sales
  after them when a model or an analysis is about calling or contacting people (`OUTREACH`: a contact verb aimed at
  accounts, customers or leads, or "who/which … should … call"; `OUTREACH_TRACKS`: words, not an understanding). Sales plans the calls and never contacts anyone (`contact_customers` stays forbidden to every
  agent). `lead_route(track)` alone answers as before for every kind of help but a model. No contract's shape changed.
  The review of 2026-11-22: `OUTREACH` reads "phone" and "calls" as nouns, never as contact verbs ("Do phone service
  customers churn more?", "Forecast how many calls customers make"); between a contact verb and the people only
  the/our/these/those (and one word after them: "call the at-risk customers"); "who/which … call" needs should, shall
  or must ("Which users will call support next month?" is a forecast, not outreach).

## 0.167.0 (2026-11-21)

- `team_work`: the workspace's Lead and Home's way in. `AgentKind` adds `coordinator` (the Lead: it owns a case, hands
  it to team agents and joins their reports) and `entry` (Home: it opens a case for the Lead, for the person who asked).
  `AgentConfig` v2 (reads v1 unchanged) carries the two kinds. `DIRECTORY["lead"]` is a coordinator (`check_prerequisites`, `delegate`, `confirm_with_requester`, `review_evidence`);
  `DIRECTORY["home"]` is an entry (`open_case`, `confirm_with_person`, `present_report`); both forbid `approve` and
  `contact_customers`. New rules: `opening_refusal` (a team agent opens a case for a team; the entry only for a
  coordinator; nothing else opens one), `delegation_refusal` (a coordinator hands work to team agents only; the entry never
  delegates), and `LEAD_ROUTES` / `lead_route` (the team agents the Lead asks for each kind of help: data work to Data
  Science in this release; business decisions and advice are not the Lead's). A configuration of the two older kinds reads
  unchanged.

## 0.166.0 (2026-11-21)

- `experience` (W7 of the collaborative workspace): `ExperienceEvent` v18 adds the kinds of the work between team agents
  (`dclab_core.team_work`), written where it is saved: `team.task.created` (with `routed_by`, who chose the owning team),
  `team.task.moved`, `team.task.stale`, `team.task.delivered`, `team.action.started`, `team.action.ended` (its terminal
  status and its output's reference, never the output), `team.report.written` (counts of evidence, actions and child
  reports; the answer as `agent_text`), `team.report.superseded`, and the teams' own `team.created`, `team.renamed`,
  `team.removed`, `team.member_added` and `team.member_removed`. Names, ids, states and counts only; never a cell or a
  team's private note. `dclab_core.experience_event.v18` reads every earlier event unchanged.

## 0.165.0 (2026-11-20)

- `memory` (W6 of the collaborative workspace): `MemoryItem` v3 adds the `team` scope, between `person` and `project`
  in `SCOPES` (wide to narrow): a team's own memory (its working notes, its draft exceptions), read only by its
  members. `team_scope_id(workspace_id, team_id)` is its canonical scope id (`<workspace>:<team>`, no `:` inside a
  part). `dclab_core.memory_item.v3` reads every v1 and v2 item unchanged (same fields; the id is still the hash of
  kind, scope and words, so no id moves). A host decides who is a member; `resolve` shows team items only to a chain
  that names the team, and a shared summary's chain never does.

## 0.164.0 (2026-11-20)

- `team_work` (new, W1 of the collaborative workspace): the records and rules of work passed between team agents.
  `TeamTask` (one question, one accountable owner, done criteria, allowed inputs and tools, budget, a parent for a
  delegation, ten statuses), `TeamAction` (one attempt bound to a tool or a recorded human response: planned, running,
  denied, timed out, succeeded, failed, skipped or simulated), `WorkReport` (the answer, the assignment, completed,
  failed and skipped actions, evidence, limits, the next owner or closed, the outstanding children, the report it
  supersedes, a simulated flag), `TeamDecision` (the decision owner's option, the revisions it rested on, the approval,
  the follow-up and outcome), `AgentConfig` with `DIRECTORY` (eleven job descriptions from the owner's action
  directory, each forbidding approve and contact_customers) and `TeamWork` (one problem's work in one document,
  `dclab_core.team_work.v1`). Six new contracts, each `v1`. Pure rules: `validate_transition`, `delegate`,
  `may_take`, `can_claim`, `accept_reply` (refuses another branch, an obsolete brief revision, a duplicate and a
  closed parent), `join_status`, `build_report` (only terminal actions, never a missing child result, never a private
  note, only the task's allowed inputs and tools), `supersede`, `next_owner`, `budget_fits` and `may_approve` (only
  the decision owner, a person). A completed human-bound action names the person who responded (`responded_by`).
  Names and references only, never a table value.

## 0.163.0 (2026-11-19)

- `split_hints` (new): `new_entities(brief)` reads whether a problem statement asks the model to serve entities it has
  not seen (new stores, new presses, next year's intake) and names the kind; `entity_candidates` and `entity_column`
  name the key column for them (named as a key, ten or more values, two or more rows each; the one the noun names, else
  the finest); `first_known_time(frame, names)` picks, of several date columns in the same period, the one known first on
  95 % of rows or more. Pure functions, no contract: what they decide is written into the host's own solution.

## 0.162.0 (2026-11-19)

- `leak_evidence` (new): `weigh(frame, target, task, suspects, features, time_column, unsure)` weighs each column
  suspected of leakage by its name, on the rows a build reads before its holdout (`modifiers.provisional_reading`).
  Three checks: its timing (a time after the row's own time is late, one before it existed in time, a column blank
  far more often on the latest rows is filled in later); too good (a model on it alone scores as well as every other
  column together); and the score with and without it, on the same folds (by time when a column orders the rows). Late
  or too good keeps it out; an earlier time keeps it in; no evidence follows `unsure` (out by default). Each column gets
  a sentence for the person. The new contract `dclab_core.leak_evidence.v1` holds names, scores and counts, never a
  value.

## 0.161.0 (2026-11-16)

- `task_catalog.solution_path` (new): the path from a problem to its solution as one numbered list: the breakdown's
  sub-problems in the order their dependencies allow, each with the checks the plan chose for it and what each found,
  then the build's stages. A step names its sub-problem in the new optional `CatalogTaskCall.subproblem`; a step with
  none belongs to the first sub-problem. Names and reasons only. Every part carries its reason: a step's is the
  plan's own purpose for it; a sub-problem's place and each build stage's (`BUILD_STEPS`) are written by code, from
  the dependencies and the build's fixed order. No model is asked to write its reasoning.
- `validate_catalog_plan` returns only the calls that passed: a call with an issue (a column or a table the project does
  not have, a key the catalog does not know) was returned as valid beside its issue, and ran. It is now refused alone.
- `validate_decomposition(..., keep_valid=True)` (new option) returns the breakdown without the parts that failed (a
  malformed risk, a risk on a column the tables do not have, a dependency on a sub-problem that does not exist), each
  named in the issues. The default is unchanged. A sub-problem's dependencies are now checked.

## 0.160.0 (2026-11-15)

- `case.quote_problem` (new) says why a quote is not accepted: `short`, `not_found` or `unrelated`; `quote_ok` is its
  yes or no, unchanged in what it accepts but for one thing: the quote marks and the punctuation around a quote are not
  part of it (the case shows the person's words inside quote marks, models copied the marks, and a true quote was refused).
  `check_fact` says which rule failed: a quote that is the person's but shares no word with the value is told so, apart
  from a quote that is not theirs. No contract, schema or adapter field changes.

## 0.159.0 (2026-11-15)

- `query`: any measure may carry its own condition (`Measure.where`): a sum, a mean, a median, a minimum, a maximum, a
  percentile or a distinct count over the rows that meet it, so two periods or two groups are compared in one plan
  (before: only a count and a share; the harness ablation's live run HAB-002 recorded eleven refusals of "the sum of the
  amounts in one quarter"). The condition never names one identifier or a free text, and a conditioned measure over fewer
  than the floor's rows is withheld. A minimum or maximum of a time column gives its first or last date (`is_time`).
- `case.check_options`: an option that holds a number nobody gave or code computed is no longer refused whole: the
  sentences holding such a number are removed and the option is kept, said in the returned notes; an option whose title
  holds one, or that is left without what the person gets, its trade-off or its effort, is still refused.
- `query`, after the review of the above: a condition on a time column is compared as a time, never as text (a date
  written 28/11/2025, a timestamp with its hour), and a bound given as a day covers the whole of that day; a condition
  that names single values (`eq`, `ne`, `in`, `not_in`) of a time column holding nearly one row a value is refused, as an
  identifier's value is (text dates are times now, so the identifier rule no longer caught them); `exposure` records a
  conditioned measure as a comparison of its column with its condition's column.
- `QueryPlan` v1 and `QueryResult` v1 keep their shape (the field existed; what it may be used with widened; a date comes
  back as text in a row). No published schema or adapter field changes.

## 0.158.0 (2026-11-12)

- TP-05: pure measured training/OOF proof helpers and criterion verdicts in `task_verification`; bounded failure
  decisions, dependency invalidation and explicit verification rebasing in `task_recovery`.
- No tool execution, persistence, model call, approval grant or holdout-label read in these helpers. Hosts still
  authenticate current owner records and inputs. No frozen contract, published schema or adapter field changes.

## 0.157.0 (2026-11-04)

- TP-01C: pure `task_validation.validate_graph`, `ready_tasks` and `validate_execution_plan`, plus canonical graph,
  plan, workflow and capability identities in `task_fingerprints`. They check source coverage and ordering,
  dependency/artifact validity, approved current inputs, scoped capabilities, duplicate effects and verified host
  receipts. Readiness returns at most one action and never records completion or executes it.
- Changed or missing fingerprints, stale source/input evidence, ambiguous effects and unsupported source mappings
  are refused explicitly. Existing workflow/map validators remain authoritative; complex programmes stay atomic.
- Existing task v1 contracts, all published schemas and adapter field mappings are unchanged. No registry access,
  persistence, model call, scheduler, dispatcher, workflow conversion or default rollout is added. Hosts must still
  recheck current authorization, inputs, approvals, guards, stop/budget controls and holdout accounting at dispatch.

## 0.156.0 (2026-11-04)

- TP-01B: additive `task_graph.TaskGraph` v1 and `task_execution_plan.TaskExecutionPlan` v1, with bounded immutable
  structural nodes/edges, source and capability references, evidence checks, ordered action proposals, typed argument
  references, budgets and conservative stop/escalation policy. No execution, source authorization or canonical hash
  computation is added. Those checks belong to later packages.
- Both new documents require an explicit supported `schema_version` on construction/validation as well as `read`.
  Existing contract readers, versions and schema bytes are unchanged. All new collections are immutable tuples.
- Two current schemas and two v1 baselines are added. Main-product conformance lists both as library-only proposals;
  the pinned host has no corresponding fields. No host adapter invents a mapping or changes execution behavior.

## 0.155.0 (2026-11-04)

- `case.CHIPS` and `case.chip_conflict` (the owner's chips on Home): the kind of help a person picks before writing, and the
  track their words clearly point to when it is another one (another kind of help named, or a Model chip with figures and no
  model words). No contract changed shape.

## 0.154.0 (2026-11-04)

- `bench.paired` (B6): arm B against arm A on the same cases: both means, B's signed mean difference with a 95% bootstrap
  interval over cases, wins, losses and ties, and the exact McNemar p-value for yes/no scores. No contract changed shape.

## 0.153.0 (2026-11-03)

- `bench` (new, DCLab Bench B1): `BenchRow` v1, one measurement of one evaluation result (its verdict, a count with its
  95% interval, or a summary number, with split, gate, cost, model, prompt and commit). `verdict_of` reads every verdict
  shape the suites wrote (a string, a dict with `pass`, `passed` or `status`, a top-level `result` or `passed`, the
  `passes` list) into True, False or None, never a silent failure; `counts` reads the `[k, n]` counts with the interval the
  suite stored or Wilson's; `layer_status` says red, amber, thin, green or empty from each suite's latest result.

## 0.152.0 (2026-11-01)

- `case.named_tracks` (new) and `case.readiness`: the kind of help a person's own words plainly name ("which bookings are
  going to get cancelled", "send me the ids", "drop the worst 3", "real or hype"), each with the phrase that names it; a
  bare "prediction" or "forecast" is not a request. A person who said their goal and named the help they want may be
  proposed to at once (`may_propose`, with the reason); advice words alone never count, and nothing is started early.
  No contract changed shape.

## 0.151.0 (2026-10-31)

- `case`: `CaseFile` v2 (Phase 13, 37.6 and 37.7) adds `findings` (what a specialist found: a fact, a risk, a question or an
  assumption, by whom) and `build` (the build the person said yes to, with their words from their latest message). v1 reads
  as v2 with neither.

## 0.150.0 (2026-10-31)

- `case.check_options` (Phase 13, 37.5): an option is shown only when it says what the person gets, its trade-off and its
  effort, besides what DCLab would do; no contract changed shape.

## 0.149.0 (2026-10-30)

- `case`: `declined` records a question the person passed over (a version, counted toward the ceiling).

## 0.148.0 (2026-10-30)

- `case` (new, Phase 13 package 37.1): `CaseFile` v1, the one living record of a case: the goal, the decision it serves,
  who uses the result, the data and what it cannot answer, limits, assumptions, unknowns ranked by what they block, the
  options offered and chosen, and the route. Every fact says where it came from (`said` quotes the person exactly,
  `computed` names what computed it, `assumed` is never counted as known until the person confirms it); every change is a
  version with who and why; `readiness` and `check_options` are code; the problem card is a view (`from_card`, `to_card`,
  unchanged on a round trip). A question ceiling (about six asked, or two declined) lets an agent propose with what is open
  stated as assumptions.

## 0.147.0 (2026-10-30)

- `store`: `m7_judges` sets may hold `chat_example`s: a judge's lesson as the case it read, its verdict and its summarized
  thinking (Phase 13's conversation exam judge). No contract changed shape.

## 0.146.0 (2026-10-30)

- `plan`: an advisor may not replace the primary metric the rules set (by the positive rate for a binary task, or by the
  person's own word in the brief); it may report another metric beside it (`metric.secondary`). The team's planner had made
  average precision primary on a balanced churn outcome (TEAM-001, TEAM-002).

## 0.145.0 (2026-10-30)

- `store`: `decision_example.v4` and `episode.v3` add `no_reasoning` (on the example, and on each episode step): why a row
  a model made has no reasoning (its thinking was not kept, or cannot be linked to its request), said as a chat turn's is.
  Earlier versions read as the new ones.

## 0.144.0 (2026-10-30)

- `ledger`: state flags for `workflow.next_question`: `action_known`, `costs_known`, `data_plan_known`, `entity_known`,
  `labels_known`, `budget_known`, `family_known`, and the count `declined`: which of Home's questions are already settled
  when the next one is chosen. Without them a reviewer saw only
  whether the outcome and the moment were known, and read `labels: unknown` (no separate file of cases) as "nobody said
  whether outcomes are recorded".

## 0.143.0 (2026-10-29)

- `ledger` (the owner's Telco test): two workflow points for Home's understanding conversation. `request.understand_turn`
  (ask one more question, or offer options now: the code's rule used, the model's own "enough" beside it; labelled offer
  when the person asks for the options early) and `request.options` (the kinds of help and tools offered from the request's
  context, labelled by the option picked). New state fields, counts and a flag only: `turns`, `known_fields`,
  `tracks_in_view`, `asked_for_options`, `offered`, `with_columns`.

## 0.142.0 (2026-10-29)

- `ledger` (P8's gaps on the Home plan): two routing points. `request.suggestion`, whether a request's words point to
  another kind of help than the one Home is on (a track, or `none`), labelled by the person's switch to it or by a
  confirmed result on their own track; `request.tool`, the tool serving a kind of help (`ml_project`, `query`,
  `segmentation_project`, `recipe`, `dashboard`, `business_brief`, `cited_answer`), one per track by rule and the
  person's choice for groups of customers. Both are workflow points, not learned from journeys (`workflow_labels`), and
  not mapped to the main product (no front door there yet).

## 0.141.0 (2026-10-29)

- `routing_example` (P8 of the Home plan): `RoutingExample` v1, one routing decision as the 7th model (a routing model)
  learns it: the person's words (or why not: no consent, an exam's shape only), the ledger's state (bands only), every
  answerer's reading (`RoutingReading`: the rules', a model's with its API thinking summary or why none, our own model's in
  shadow, the person's), the route taken, the outcome, and the label with its class (`real`, `written`, `silver`; written
  and silver weigh at most 0.5). `label_class` maps a ledger label's source to its class (a scripted person's is written).
- `store`: `MODEL_TYPES` gains `m7_routing` (nine model types) with `EXAMPLE_SHAPES["m7_routing"] = ("routing_example",)`.
  `ModelType` keeps its eight: naming the ninth there would move every example contract's version. `SetManifest` v2: its
  model type is any of `MODEL_TYPES` (v1 reads).

## 0.140.0 (2026-10-29)

- `variants` (31.3): a sealed variant of the groups family draws its domain from `SEALED_SKINS`, eight domains written by
  an independent agent that read no file of the repository, pinned by `SEALED_SKINS_SHA256`; no column name is shared with
  the practice skins, and the key's knobs say `skins: sealed_v1`. Learning and check variants are unchanged byte for byte
  (80 seeds compared). `family_names` includes the sealed names, so no lesson may name one. The sealed set had never been
  read.

## 0.139.0 (2026-10-29)

- `lesson` (31.5): `Lesson` v1, a lesson drawn from a graded attempt with its gap type (knowledge, reasoning, decision,
  rule, capability, data), the decision point it concerns, what was observed and expected in the grader's words (never a
  column's name), how far it reaches, the confidence and the evidence; `ROUTE` says where each gap goes, and a rule or
  capability gap is acted on only once a person confirmed it. `propose(...)` is the rules' proposal from a grader code
  (`rule:gaps_v1`). A lesson's evidence (pack, trace) names the attempt, so it joins that attempt's loop record.

## 0.138.0 (2026-10-29)

- `loop_record` (31.17): `LoopRecord` v1, one turn of the learning loop for one attempt: the pack (its id, the table's and
  the key's hashes, never the key), the attempt (who solved it, its arm, where its whole trace is kept, what it read from
  the playbook), the grade, the reflection drawn from it and the playbook changes it caused, with its producer, consent
  and whether it is an exam's (a sealed variant's attempt is never open to training). `replay(records, logs)` lists what
  stops a chain of records from replaying from the records alone; `row(records, result)` recounts a scoreboard row from
  them; `training(records)` the records a training set may take.

## 0.137.0 (2026-10-28)

- `model_version` (36.7): `TrainedVersion` v1, a trained version of DCLab's own models with the replay round it was
  trained on (number, train-set hash, share, the sets read), the frozen exam it sits, and a history that only grows
  (trained, accepted or refused by the no-forgetting gate, retired with the roles switched back and why).

## 0.136.0 (2026-10-28)

- `replay` (36.5): `ReplayRound` v1 and `pick(rows, share, salt, round)`, a training round's set: its new rows plus a fixed
  share (30 %) of every earlier round's new rows, drawn stratum by stratum (set, kind of help, language) by a hash of the
  salt, the round and the row's id; ceil of the share, so a stratum of one row comes back too. The round's record keeps
  what it read, every draw per stratum and the hash of what it wrote, so it can be rebuilt byte for byte.

## 0.135.0 (2026-10-28)

- `track_outcome` (36.2): `TrackOutcome` v1 and `read(track, actions)`, what a person did with what a kind of help that is
  not a prediction produced (an answer, a prepared table, a brief, a dashboard): kept, changed, refused, asked again, or
  open while nothing was done with it. Read by rule from the conversation's ordered action names (the last decisive action
  wins; asking for a second result before judging the first is the rules' reading); names and counts only.
- `experience`: `ExperienceEvent` v16 adds `track.outcome` (the track, exit, kinds produced, verdict, who decided it, the
  actions' count and names). v15 events are read as v16. The main product produces none yet (`KINDS_MISSING` says why).

## 0.134.0 (2026-10-28)

- `ledger`: two workflow and technical points Home decides and no point recorded (S4 of the students plan):
  `query.plan` (how a question about the person's table is computed: the rules' plan from the brief or a model's, its
  answer the plan's shape, column names only; labelled by the plan of the answer the person keeps) and
  `column.statistics_only` (on the column: a column kept out on statistics alone, `feature` or `keep_out`, the rule's
  recommendation against the person's answer, H3.1). State fields `brief_fields`, `reviewer` (a code), `names_moment`.
  Both are in the conformance's `POINTS_NOT_MAPPED`, `query.plan` in `workflow_labels.NOT_LEARNED`. No contract version
  changed: the points and fields are additions to the vocabulary.

## 0.133.0 (2026-10-28)

- `exposure` (H8's open gap, rule 2): `holdout_exposure(exposure, time_column, holdout_range)` reads what an analysis in
  the chat explored (the columns it related, the dates its answers covered) against the split that ran: `after` (the
  holdout starts more than a day after every date the answers covered, a margin for time zones: a first look), `seen`
  (they covered dates the holdout holds) or `may_hold` (not bounded on the split's time column, a machine that does not say
  its holdout's dates, or the day after), with a note built from names and dates only; `mark_claims(claims, seen)` adds
  the note once to the holdout's claim. It never moves the split; the studio's final stage (every kind, its own machine
  included) and the programme keep it in their records. No contract changed.

## 0.132.1 (2026-10-28)

- `from dclab_core import query` as a program's first import works again: `contracts` imported `query` while it was
  loading and then `recipe`, whose `from dclab_core.query import Filter` found no `Filter` yet (ImportError, and
  `tests/test_home_chart.py` failed on its own). `query` now imports `recipe`, `change` and `dashboard` at its end; no
  contract or schema changed.

## 0.132.0 (2026-10-28)

- `store`: every training example carries its reasoning (the owner, 2026-10-28). `DecisionExample` v3 and `EpisodeStep`
  (in `Episode` v2) gain `reasoning` and `reasoning_source`: why the decision or the action, from what was known when it
  was made (never the label or a person's answer); the two come together or not at all. A new reasoning source,
  `replayed`, marks thinking from a past call asked again with the same inputs and thinking on, kept only when its answer
  agrees with the original's; it is never `recorded`. Because `Message` and `TrajectoryStep` use the same sources,
  `ChatExample`, `PreferencePair` and `SolverTrajectory` move to v3 with no other change. Every earlier version reads.

## 0.131.0 (2026-10-28)

- `dashboard` (H10 of the Home plan): KPIs and dashboards on a person's table. A `Kpi` is a named
  `query.QueryPlan` with its version, so every tile's number comes from the query engine with its row floor; a
  `Dashboard` v1 holds the KPIs, who it is for, how often it is refreshed, the data version (the table's hash) the tiles
  were computed on and each `RefreshRun` (when, on which data version, per tile its plan's hash, the hidden groups or the
  error). `refresh` computes every tile and records the run; a tile that fails says why and never stops the others.

## 0.130.0 (2026-10-28)

- `change` (H11 of the Home plan): why a number changed between two periods. `compare` splits the change of a total (a
  sum of a column, or a count of rows) per segment of one grouping column into volume, mix and rate, which sum exactly to
  each segment's change and the segments to the total (the order, volume then mix then rate, is said in the result).
  Segments under the row floor are pooled into one "other" group, itself held to the floor; rows with no value for the
  measure are left out and counted. `best_split` picks the grouping column whose largest segment moving with the total
  carries the most of it; `split_scores` gives every column's score. `ChangeResult` v1 always says association, not cause.

## 0.129.0 (2026-10-28)

- `recipe` (H9 of the Home plan): a table prepared step by step, the original never changed. `Recipe` v1 holds typed
  `Step`s (rename, drop_columns, filter with the query engine's filters, dedupe, to_date, drop_missing, sort, months_since,
  join, pivot); `preview` says what a step does (rows and columns before and after, the share it removes, what it added or
  dropped) with the guard's verdict: a step removing more than 5% of the rows, a join changing the row count, or dates that
  fail on more than 5% of the values needs the person's yes. `apply` runs a recipe on a copy; `undo` drops the last step.
- `ledger`: the point `recipe.step` (is a guarded preparation step applied? labelled by the person's yes or no) and the
  state field `step_kind`.

## 0.128.0 (2026-10-28)

- `ledger` (H8 of the Home plan): the point `request.exit`, where a request leaves Home (`ml_project`, `analysis`,
  `dataset`, `dashboard`, `decision_brief`, `answer`), by rule from its kind of help; labelled by where it really left.
  State fields `track` and `suggested` (codes: the kind of help it is on, and the other route its words suggest; never
  the words). Not mapped to the main product, which has no such front door yet.

## 0.127.0 (2026-10-28)

- `query` (H6 of the Home plan): questions answered from a table, never by listing its rows. `QueryPlan` v1 (filters,
  up to three groups, a period with its grain, the measures count, count_distinct, sum, mean, median, min, max, rate and
  percentile, a sort and a limit of at most 500) and `QueryResult` v1 (aggregates only, the groups suppressed by the row
  floor counted, the rows scanned, the plan's hash). `validate` refuses unknown columns, free-text or identifier-like
  groups, a numeric measure on a non-numeric column and any plan without a measure; `execute` runs a valid plan with pandas
  and removes every group under the floor (5 by default); `exposure` names the columns a plan related.

## 0.126.0 (2026-10-28)

- `exam` (36.4): a frozen exam per model type. `Exam` v1 names each item's sealed row by its key, hashes and group, with its
  check and expected answer (an expected answer can quote the row's reply; it stays in the store), in sections (one per
  set, and general skills for the language models); its `hash` pins it. `ExamResult` v1 is one model version's item and
  section scores with 95% intervals by whole groups. `no_forgetting` (`no_forgetting_v1`, fixed before any run) refuses a
  version when any section's paired difference against an accepted version has its upper bound below -0.01; a section
  with fewer than 10 groups is judged item by item and named weakly protected. The main product trains no model of its
  own at the pinned commit (conformance says why).

## 0.125.0 (2026-10-28)

- `experience` (35.3): `ExperienceEvent` v15 adds the memory kinds: `memory.written`, `memory.proposed`, `memory.retired`,
  `memory.shown`, `memory.recalled` and `memory.cited` (the item's id, kind, scope, source and author; a written or
  proposed item's text as person text, so it leaves only under consent, redacted). v14 events are read as v15. The main
  product produces none yet (`KINDS_MISSING` says why).

## 0.124.0 (2026-10-28)

- `memory` (35.1): one memory for the agents. `MemoryItem` v1, one visible line (no control character, line or
  paragraph separator or invisible mark but Persian's joiners) with its kind (`fact`, `episode`, `know_how`,
  `knowledge`), scope (`global` to `session`) and scope id, a required source, its author, status, the item it corrects
  (a correction is a person's only) and counters; its id is the hash of its kind, scope and normalised words in any
  script, with the signs that change a meaning kept. `Brief` v1, what an agent reads at a session's start.
  `named`/`check` refuse a protected column's name however written (plurals and full-width letters too); `resolve` gives
  a reader its scopes' active items, a correction replacing what it corrects (an agent never hides a person's
  correction; a cycle hides nothing; retired is final), corrections first, then the narrower scope, then the newest;
  `select` builds the brief under a token budget counted on its whole text. `adapters/main_product_memory.py`: the row
  the main product would add (no memory table there yet).

## 0.123.0 (2026-10-28)

- `ledger`: the decision point `request.intent` (H2): the kind of help a request needs on Home (prediction, analysis,
  preparation, reporting, business or advice), read from the person's words by rules or, where they find no winner, a
  model; labelled by the person's choice on the card. State fields `has_data`, `words` and `signals` (counts and a flag:
  never the words). Not mapped to the main product, which has no such front door yet.

## 0.122.0 (2026-10-27)

- `model_evaluation.review_budgets(evaluation)`: the top 1, 5, 10, 20 and 30 % of the rows by score, each with the rows
  flagged, the cases caught, recall, precision and lift over a random pick. `evaluate` keeps them exact in
  `curves["budgets"]` for a binary task; an evaluation kept before reads them from its gains curve (`source: "gains"`).
  Nothing is scored again. `BUDGETS` is the list of shares. The `Evaluation` contract is unchanged (curves is open).

## 0.121.1 (2026-10-26)

- `signals.task_contradicts_words` reads machines' sensor readings with "anomaly" words (the card's streams family since
  0.121.0) as the anomaly problem they still are: nothing labelled, so a saved labelled task is flagged again. The card's
  reading is unchanged.

## 0.121.0 (2026-10-26)

- `card` family words, found in the live replay of 45 written people: an offer given to some and not to others, "so we
  don't waste discounts on people who would buy anyway" and "some already got the promo" read as uplift; readings from
  machines' sensors with "anomaly" words read as streams before the general anomaly reading. On 649 written dev people's
  first messages: 113 right against 107, 84 wrong against 86, no other family's reading changed.

## 0.120.1 (2026-10-26)

- `choose_operating_point`'s holdout gains `samples_mean`: the mean of the holdout-sized samples' values, beside the
  prediction interval (whose centre is the midpoint of their 5th and 95th percentiles). For daily_centre_v1, which reads
  whether the realised value's small lead over that midpoint is the samples' skew.

## 0.120.0 (2026-10-26)

The decision's holdout interval holds the model's fit-to-fit spread.

- `decide.choose_operating_point(..., sample_scores=)`: K score vectors (K at least 2) for the out-of-fold rows, each
  from the model refitted on a resample of its training rows, finite on every `sample_rows` row. Each holdout-sized
  sample ranks its rows by one refit drawn at random, so the interval holds the spread of the model's own ranking: the
  holdout is ranked by a model fitted once more, and a small capacity (one call a day) hangs on fine ranking
  (time_decision_v4: the daily interval too narrow by about a fifth, RMS z 1.20, as narrow from every fold). Refused
  without `sample_rows`, with one refit, or with a refit missing a row. Without it every interval is as before.

## 0.119.0 (2026-10-26)

- `retrain.RetrainPolicy` v2 (`dclab_core.retrain_policy.v2`): `promote`, `unless_clearly_worse` by default (the
  challenger, fitted on the champion's rows and newer ones, replaces the champion unless the window's 90% upper bound of
  its gain is below `margin`), or `only_clearly_better` (v1's rule: the lower bound above `margin`). Measured on real
  tables in time order: v1 kept champions whose challengers were better later (ABL-004, 5 of 9); the dev confirmation,
  fixed before it was read (ABL-005, 8 tables, 24 decisions), found 23 promotions under the new rule and none worse later,
  against v1's 20 champions kept with 6 gains missed. A host that wants v1's rule sets `promote="only_clearly_better"`.

## 0.118.2 (2026-10-26)

- `replicas.subscription_churn.generate(..., drift=0.3)`: the cancel rate's drift over the two years can be set (0
  keeps it the same throughout); the default draws exactly the table it drew before. For time_decision_v3.

## 0.118.1 (2026-10-26)

- `choose_operating_point`'s holdout gains `drift` when its interval is drawn from the rows nearest the holdout: the
  interval assumes the world stays as it was in the latest fold. time_decision_v2 measured it on a drifting replica:
  with a share capacity it passes every gate (28 of 30 inside, mean z 0.12); with one call a day 26 of 30 land inside
  and the centre stays above (mean z 0.40), every miss above.

## 0.118.0 (2026-10-26)

The decision's holdout interval on a time split, from the rows nearest the holdout.

- `decide.choose_operating_point(..., sample_rows=)`: the out-of-fold rows the holdout-sized samples are drawn from
  (with entities, an entity whose first row is among them). A host passes a time split's latest fold: time_decision_v1
  measured the interval from every fold too low on a drifting table (30 seeds of the churn replica, every miss above,
  mean z 0.80 with a share capacity and 1.00 with a daily one), the earlier folds' rows being further from the holdout's
  world. Refused beside `folds`. The expected value's own interval still reads every row.

## 0.117.0 (2026-10-26)

What to collect next knows nine business domains, not five.

- `collect.SIGNALS` and `collect.DOMAIN_WORDS` gain maintenance (sensor readings, operating age, maintenance history,
  error codes, load, environment), conversion (recency and frequency, engagement, the offer, the channel, spend), claims
  (the policy, past claims, what is insured, the incident, its timing) and returns (the item, the customer's past
  returns, the order, the timing, the channel). They come after the first five, so a problem those named keeps its
  domain, and their words are phrases that rarely mean anything else ("machine failure", not "machine", which would
  catch "machine learning"; "lead scoring", not "lead"). As before, a missing kind is prior knowledge, never measured.

## 0.116.0 (2026-10-25)

DCLab's agents behind an external chat (A7): what such a chat sends is its model's words, kept apart from a person's.

- `experience` v14 (`dclab_core.experience_event.v14`, v13 read as v14): `draft.created` gains `surface` (meta): `home`
  when a person started the draft on the page, `mcp` when an external chat (DCLab Code, Hugging Face Chat UI) started
  it through `/mcp`; `chat.person` and `chat.agent` already carry their surface.
- `datasets.conversations` leaves out a conversation whose `draft.created` surface is not `home` (an event without
  the field reads as `home`): its "person" turns were written by the external chat's model, and the set teaches the
  understanding conversation from a person's words only.
- `datasets.episodes` keeps a turn an external chat started (surface `mcp`) without its message: its counts stay, its
  words (that chat model's) never become a person's message.

## 0.115.0 (2026-10-25)

A capacity per day, filled day by day: a team that reviews 5 rides a day cannot review 15 on a busy day and none on a
quiet one.

- `decide.choose_operating_point(..., days_test=, day_rows=)`: given each holdout row's day, the holdout is read day by
  day. Each day's best rows (the same worth and threshold rule) fill that day's own `capacity_per_day` slots, spread so
  that no part of a slot is lost or made up (12.5 a day: 12, 13, 12, 13); a share cap beside it is spread over the days
  the same way. Pass days only when the holdout holds its days whole (a time split): a holdout holding a sample of each
  day ranks a row only among the day's few holdout rows and reads far from what the team would do (the review: a
  quarter of the truth on a random split, 2.4 times it on a time-and-group split), so such a holdout stays one pool.
  `day_rows` (each day's rows in the whole period) gives a day partly before the holdout (a time split's first day) its
  part of the slots. The holdout-sized samples of the prediction interval are cut to the holdout's rows and into days of
  its sizes, the rows placed at random from their own random stream, so without days the interval is unchanged. The
  training choice stays one pool, said in `applied_as`; the holdout's `days` says how many days, slots and full days.
- `decide.target_by_uplift(..., rows_per_day=, days_test=, day_rows=)`: targeting accepts `capacity_per_day` (refused
  before) as a share of `rows_per_day`, and treats the holdout day by day when its days are given;
  `targeting_what_if(..., rows_per_day=)` passes it on.
- Days are refused where nobody would read them (a decision with no capacity per day, no holdout, a day's rows without
  days) or cannot be placed (a row with no day).

## 0.114.0 (2026-10-25)

The decision's holdout prediction interval, measured too narrow, rebuilt (fraud_decision_v2: on 30 seeds of the
delivery-fraud replica, 25 of 29 inside, but the misses a quarter larger than the interval said).

- `decide.choose_operating_point(..., folds=)`: in each bootstrap draw a sample of the holdout's number of rows (whole
  entities, with replacement, until the rows are reached) is drawn and the decision applied to it as it runs; with
  `folds` (the fold whose model scored each out-of-fold row) each sample comes from one fold's rows, one model's
  ranking as the holdout's is. The interval is those values' 5th and 95th percentiles, in place of the normal
  approximation (kept only when fewer than 20 draws exist); the holdout says its method (`prediction_interval_method`);
  the samples have their own random stream, so the training intervals do not move. A fold is picked by a random row;
  a small fold is drawn on until the holdout's rows are reached; time splits pass no folds (their models are unlike).
  Explored on v2's own seeds: 26 of 29 inside, misses of about the size it says (root mean square of z 1.08; row-sized
  samples without folds: 1.24); without real model differences one-fold samples widen it (more with more folds). The
  verdict is fraud_decision_v3's, on fresh seeds, with a width gate in both directions.

## 0.113.0 (2026-10-25)

What-if for targeting and for several actions (34.3's open item), no refit, no contract changed; and a binding capacity
read as the quota it is.

- `decide.choose_operating_point`: when the capacity, not the value, ends the list, the decision is applied as a quota
  (the highest-ranked rows the capacity allows, each still worth acting on alone), in the interval's draws and on the
  holdout; a threshold carried to rows scored on another scale acted on too few (on the delivery-fraud replica, 6 rides
  where the team could review 16, far below its interval). The result says how it was applied (`applied_as`). Without a
  binding capacity the threshold reading is unchanged.

- `decide.targeting_what_if(score, treated, outcome, spec, changes)`: whom to treat (34.2) chosen again under a changed
  conversion value, treatment cost or capacity share; the same top rows kept are valued under the new numbers (cut to a
  smaller capacity), with the regret of not changing. A base rate is refused: an uplift is read from the arms' difference.
- `decide.actions_what_if(values, capacities, changes)`: which action each row gets (34.2) solved again under changed
  capacities, a value scale or an added cost per action; the old assignment kept is cut to the new capacities (its rows
  worth least go to no action) and valued anew, with the regret.

## 0.112.1 (2026-10-25)

One split per public table, everywhere (S8 of the 100-students plan, the owner's "capture everything for every model").

- `datasets.split_of`: a public table's group, however a record names it (`dataset:openml:<id>`, `draft:openml-<id>`,
  or the lake's own `openml:<id>`), takes the lake's split, so the store and the lake never disagree on a table. Every
  other group keeps its hash. (The store's sets held 545 public tables, all lake-train by id; 90 of them sat in its dev
  split and 96 in its sealed split by the old hash.)
- `datasets.table_key(group)`: the table's key, read strictly (digits without a leading zero, nothing after them), or
  None.
- `lake.split_of` and `lake_twins.json` (package data): OpenML holds one table under several ids, and the hash split the
  copies apart (a copy of a table sealed for an exam was in training). A train table with a twin in dev or sealed, and
  a sealed table with a twin outside sealed, are dev: never trained on, never read as a blind exam. A table only ever
  moves to dev. `lake.base_split_of` is the hash alone; `lake.twins()` the file (built by `dclab_rnd.table_twins`).
- `ledger.STATE_FIELDS`: `cost_ratio`, `calibration_error`, `window_rows`, `gain_low`, `gain_high` and
  `capacity_share`, for the measured decide, data and learn decisions on real tables (the operating point, would more
  rows help, a challenger's promotion), each recorded with its measured label.

## 0.112.0 (2026-10-25)

More ability for the students (S7 of the 100-students plan): an expert's guess before the screen, and homework whose
layout does not name its truth.

- `ledger.POINTS`: `model.first`, "which model family is tried first, before the screen measures them all?" (the rule:
  the kind's fixed order; its measured label: the family that then measures clearly best on the training folds, ahead
  of every other by their combined spreads; a student is trained on the screens' best mean and judged on both).
- `ledger.STATE_FIELDS`: a table at a glance, as counts of its columns by kind: `numeric_columns`, `category_columns`,
  `text_columns`, `high_card_columns`, `missing_columns`, `usable_features`; and `of` (what an operating point is a value
  of: a share or a threshold), whose `threshold.operating_point` records were refused since 0.109.0.
- `benchgen3`: `craft_table` (a planted structure: a linear signal, an interaction, thresholds, a high-cardinality
  category, a seasonal date, a skewed outcome or a rare positive class, informative missing values, or none; the task,
  size, plain columns, missing values and no-effect decoys (a big category, a date) drawn apart from it; the winner
  measured by a screen, never planted), and `split_table` and `dirty_table` rebuilt with each trap beside its
  counter-example (unique plain digits that are numbers beside digits that are an identifier, an id-like name that never
  repeats, a repeating category that is no entity). Tested: neither a table's width nor a count of the table at a glance
  names a truth by a lookup.

## 0.111.0 (2026-10-25)

The learn layer (34.10 to 34.12) and what to collect next (34.14).

- `live`: `BatchProfile` v1 (scored rows' inputs as bin shares over twenty rows or more, never linked to a request),
  `Profiler`, `monitor_log` (`LiveReport` v1: window by window, the score's and the inputs' drift, the flagged share, and
  live performance once a window is mature, against `reference`'s holdout interval; one worse window warns, two alert;
  `as_of` reads the logs as they stood then) and `reference` (the holdout's measure and interval, over groups when kept).
- `retrain`: `RetrainPolicy` v1, `should_retrain`, `ChallengerRecord` v1 and `compare` (a paired bootstrap on the window
  neither model trained on, over whole groups when given, with the host's own measure; never a promotion on fewer than
  30 rows or 5 of a class).
- `collect`: `CollectAdvice` v1 and `advise`: what each column group adds beyond the others with its interval (named only
  above zero), the domain's usual kinds missing (prior knowledge, matched by whole word parts, never measured), where more
  rows still helped (34.13) and the open data questions.

## 0.110.1 (2026-10-25)

A running number is never a label-join key.

- `analyse.label_join`: a column that is a running number in both files (whole numbers from 0 or 1, one step each, in
  each file's order: "line", "S.No", "ردیف"), whatever its name, is no key candidate. Before, only a saved pandas index
  was refused, by its name; when a tenth of the labelled cases were missing from the table, such a column found more
  label rows than the true key and marked the table's first rows as the cases. A real key in a label file is a
  subset of the table's, never the run 1 to k again, so it stays a candidate even when the table's own ids run 1 to n.

## 0.110.0 (2026-10-25)

Honest selection under many attempts (34.6, the library's part).

- `selection.selection_split`: a selection fold set aside before a search, cut the way the project splits (the latest
  rows, whole groups, by class, or at random).
- `selection.choose` and `SelectionRecord` v1: the candidates scored on the search rows, the winner read once on the
  selection fold, both scores, the number of attempts and the measured optimism. `top_k=1` (the default) only confirms
  the winner, which keeps its selection score honest whatever the number of attempts (measured on simulated candidates:
  about 0.002 at 5, 50 and 200 attempts, against 0.019, 0.039 and 0.051 for plain cross-validation's winner); choosing
  among more than one there holds that choice's own luck (about 0.025 with three) and the record says so.

## 0.109.0 (2026-10-25)

Decisions in the product (34.4).

- `decide.read_spec(text)`: a decision read from a person's words ("a call costs 5 euro; a lost customer costs 300"):
  each clause with exactly one amount, a money word (a currency, costs, worth, lose, save, pay...) and a word that says
  what it is (a false alarm, a miss, a case's value, the cost of acting); a clause whose number is a count, a time, a
  share or a total ("the top 100", "5 minutes", "3 customers", "15 percent", "2 million") is left out, and a text with
  ".5", "-300" or "10.000" gives nothing; None unless a cost and a value (or a miss) are both said. The words are kept in
  the spec's notes.
- `report`: the decision section writes an operating point (the share acted on, its value with its interval, the
  holdout read once, what moves it) and a cost matrix's choice; a requirement on costs or budgets is covered by
  `final.evidence.decision`.

## 0.108.0 (2026-10-25)

Targeting and several actions (34.2), what-if (34.3).

- `decide.target_by_uplift`: whom to treat. Rows ranked by an uplift model's score; the share whose treatment is worth
  the most, measured from the arms of rows the model never trained on (the treated and untreated among the top rows,
  weighted when the arms were not randomised), under a capacity; the holdout read once with a prediction interval;
  compared with treating everyone, no one and a random share. On the campaign replica it leaves less value on the table
  than treating everyone or a random share of the same size.
- `decide.choose_actions`: which of several actions each row gets under each action's capacity, exactly (successive
  shortest paths; no difference from an exhaustive search on 1,200 random cases; 10,000 rows in about 3 seconds).
- `decide.choose_by_cost_matrix`: the class with the lowest expected cost for each row.
- `decide.what_if` and `decide.sensitivity`: a chosen operating point under changed costs, values, capacity or base
  rate (cases weighted by the new rate over the old), nothing refitted; and how far each stated number can move before
  the share chosen moves. `choose_operating_point` takes row weights.
- `target_by_uplift` says whether targeting pays (`yes`, `no`, `cannot tell` when the value's interval reaches zero),
  refuses decision fields it does not read, non-finite inputs and weighted arms without the holdout's weights.

## 0.107.0 (2026-10-24)

Would more rows help? (34.13)

- `data_value.DataValue` v1 (new contract) and `data_value.learning_curve`: each training fold's fit rows cut to 25, 50, 75 and
  100 % (whole groups for a grouped split, the latest rows for a timed one, within each class otherwise; the smaller cuts drawn
  twice), fitted by an injected `fit_predict` and scored on the same validation rows. The score at each size and the last step's
  gain come with 90 % intervals from paired draws (validation rows, groups or blocks of time, and the repeats, resampled within
  each fold). The answer, by `data_value_rule_v1`: `unlikely_help` when the gain's interval tops out below the practical gain
  (0.005 on a 0-1 score, 1 % of an error), `likely_help` when it is above zero and the gain reaches it, `cannot_tell` otherwise,
  with the assumption written down. The levels where out-of-fold errors concentrate get their own curve. A fold naming a row
  past the training rows given is refused: the holdout never enters.
- `replicas.learning_curves`: a table whose curve still rises (100 small weights on 1200 rows, a noisier region) and one that is
  flat (one strong column, a third of the labels noise). On ten seeds with a logistic model the rising one said `likely_help`
  9 times and `cannot_tell` once, the flat one `unlikely_help` 10 times.
- `ledger`: the point `data.more_rows` (technical, a project's, the three answers).

## 0.106.0 (2026-10-24)

The prediction and outcome log (34.9).

- `serving.PredictionRecord` v1 and `serving.OutcomeRecord` v1 (new contracts): one row scored by a model in use (the model
  and its version, the batch and the row's place in it, the row's key, the score, the class by index, the decision as a code,
  the threshold, the time) and the true outcome of a key once known (coded as the model predicts it, when it became known,
  when it was recorded). Neither holds a value of the scored table: the key must be a 32-hex hash, a decision a short code,
  and readers refuse any other field.
- `serving.key_hash(key, secret)` (HMAC-SHA-256, a secret of 16 characters or more; a CSV's 123.0 is a JSON's 123),
  `serving.new_key()` for a row with no key of its own, `serving.code_outcome` (binary 1/0 from either label, a value that
  is neither refused; multiclass the class's index; regression a finite number), `serving.read_log` (a JSONL log read
  back strictly) and `serving.join` (the predictions that have an outcome, the latest outcome per key, the delay from
  scoring to knowing).

## 0.105.0 (2026-10-24)

One decision core (34.1).

- `decide.DecisionSpec` v1 (new contract): what acting on a row is worth and costs (a value per case or a row's value
  column, a cost per action, a false alarm's and a miss's cost, a capacity as a share or per day).
- `decide.choose_operating_point`: the number of rows to act on with the highest expected value, chosen on out-of-fold
  scores under the capacity; rows ranked by expected gain when each has its own value and the scores are probabilities.
  Its interval is the expected value's at the share chosen (90 % held the true value 57 of 60 times in a simulation);
  the holdout, read once, comes with a prediction interval for one new sample (54 of 60), since a confidence interval
  holds a same-sized holdout's value only about three times in four.
- The review budget and the stated-cost threshold are special cases with the same answers; `assess`'s stated-cost path
  now reads the core.
- `adapters.main_product.objective_of`: the costs to the main product's objective, a note for each part with no field.

## 0.104.0 (2026-10-24)

- `benchgen.decide` takes `truths` (a column's right answers by point, from the caller) and `label_by` (where they came
  from), so a challenge pack's key labels the rules' decisions on its own table. Without them nothing changes.

## 0.103.1 (2026-10-23)

- `analyse`: the conflicting-labels check groups only the combinations the rows hold (`observed=True`). With category
  columns pandas built every combination of every category: a real table of 36 category columns (OpenML 3, found by the
  real-table shadow run) ran the machine out of memory.

## 0.103.0 (2026-10-23)

The playbook: lessons a solver reads, kept as deltas merged by code (H2 of the harness that learns).

- `playbook` (new): `Bullet` (a lesson of at most 300 characters, its scope `invariant` or `domain:<family>`, the grader
  codes it answers, its status draft, probed, accepted or retired, counters shown, helpful and harmful, the graded
  moment it came from), `Delta` v1 (add, count, status, retire, with who, why and when) and `Playbook` v1, rebuilt from
  its deltas by `apply` and `build`. ACE's curation as code: a duplicate merges, counters only rise, a bullet harmful
  three times more than helpful is retired and stays retired, a text never changes. `render` gives the accepted
  lessons, invariant first, best first, within a token budget; `cited` finds the ids a reply names.

## 0.102.0 (2026-10-23)

Challenge packs, their keys and their grades: H0 of the harness that learns.

- `challenge_pack` (new): `ChallengePack` v1 (what a solver may read: the request, the outcome, the moment, the task, the
  columns, the table's fingerprint), `ChallengeKey` v1 (what only the grader reads: the planted columns and the knobs),
  `Observed` (what a solve did), `Grade` v1 (a check a trap and a guard, the verdict, and codes that name a kind of
  mistake, never a column or a value). `grade(key, observed)`, deterministic; `partition_of(family, seed)` puts a seed
  in one of learning, check and sealed (about 5 : 3 : 2) by a salted hash.
- `variants` (new): `generate(family, seed)`, the first family `groups` (duplicate and group leakage: entities with a
  lasting risk, a key with a key-like or a plain name, a column written after the outcome, a decoy named like a leak,
  exact copies, a time column or none, four domain skins, binary or regression); `reference(key)`, the statements
  that must pass for a variant to count as solvable.

## 0.101.0 (2026-10-23)

Every recorded turn has a thinking slot, and an example carries the tools its model was offered.

- `store.ReasoningSource` gains `visible`: the agent's own words before its tool call, kept as the step's thought when
  the model's reasoning was not returned; never counted as recorded reasoning (a reasoning-only set excludes it).
- `store.Message.tool_call_id` (new): a tool turn says which of the assistant's calls it answers.
- `store.ChatExample` v2, `store.PreferencePair` v2 and `store.SolverTrajectory` v2: `tools`, the schemas the model
  was offered, on the chat example and the trajectory; a v1 row reads as v2 with no tools known.
- `experience` v13 (`dclab_core.experience_event.v13`, v12 read as v13): `agent.step` gains `thought_source` (meta),
  what filled the step's thinking slot.

## 0.100.2 (2026-10-22)

Whole numbers that code classes are read as classes.

- `analyse.coded_classes` (new): whole numbers from 0 or 1 without a gap, at most 50 of them, the rarest holding at least
  a quarter of an even share: letters coded 1 to 26 qualify, a count with a long tail or ages from 18 do not. Numbers
  alone cannot tell codes from an evenly spread quantity (months 1 to 35), so a host should show the reading.
- `analyse._infer_task` and `datacard`'s task reading use it above 20 levels (multiclass where they said regression).
- `datacard.after_outcome_words` (new, public): the after-the-outcome words in a column's name, for hosts that must not
  take such a column for the time order.

## 0.100.1 (2026-10-21)

pandas 3 support (pandas 2 unchanged).

- `times` (new): `is_text` (a text column is `object` on pandas 2 and the string type on pandas 3) and `read_times`
  (per-value time parsing that leaves a time without a written year missing: pandas 3 read "Oct  1 14:32:00" as year 1).
  `datacard`, `analyse`, `leaves` and `anomaly` read times through it, so a year-less column is not taken for a time.
- `anomaly.split` and `datacard.column_card` copy the arrays they change (pandas 3 hands out read-only arrays).

## 0.100.0 (2026-10-20)

Prompt caching on Anthropic's Messages API.

- `experience` v12 (`dclab_core.experience_event.v12`, v11 read as v12): `model.request` gains `cache_read_tokens` and
  `cache_write_tokens` (counts): of a request's input tokens, those read from the prompt cache and those written to it.

## 0.99.0 (2026-10-20)

Packages 32.12 to 32.31 of the storing phase.

- `store`: `DecisionExample` v2 (its `split_group`, the one group a project's examples share everywhere; v1 reads as v2);
  `ExperimentRecord` v1 (32.20: one fitted model, its table's hash and shape in bands, every fold's scores, the holdout's
  metrics only for the model chosen; never a row).
- `store_rules`: `capture_rules_v2`, every project-bound rule sealing by that one group.
- `service` (new, 32.24 to 32.31): `ModelBuild` v1 (one model built: its context in bands, its data's shape, its recipe
  with reasons, what it cost, its result against its bar, what went wrong, what a person changed, whether it was used),
  `BuildVerdict` v1 with `verdict(build, facts)` over `CHECKS` (correct only when every check passed; a check its records
  cannot say stays unknown, never assumed passed), `LearningCurve` v1, `KnowledgeItem` v1 (a practice with its evidence,
  scope and status, accepted only by a person), `ServiceEngagement` v1 and `PlaybookItem` v1.

## 0.98.0 (2026-10-20)

Package 32.1, the storing phase's first: the store's contracts.

- `store`: the eight model types (`MODEL_TYPES`, each a folder) and the raw kinds (`KINDS`); `StoreEntry` v1 (a source
  kept whole, its version and hash), `Provenance`, `StoreRecord` v1 (a normalised record with its capture rule's flags);
  the examples per model type: `DecisionExample` v1 (M1 to M3), `ChatExample` v1 with each assistant turn's labelled
  reasoning and `PreferencePair` v1 (M4, M5, M7), `SolverTrajectory` v1 (M5), `Episode` v1 (M6), `JudgedExample` v1 (M7),
  `RetrievalExample` v1 (M8); `CurationDecision` v1 and `SetManifest` v1.
- `store_rules`: `CaptureRule` v1, one per task (each naming its keeper and, where it feeds a set, its sealed key), and
  `check(record)`: what is missing, late or untimed (a state written after, or without, its decision's time), unconfirmed
  or unsealed, as findings; a check never removes anything. The ledger's label sources read in the store's words
  (`LEDGER_SOURCES`).
- `store`: an example's state passes the ledger's state check (never a value); every assistant turn and trajectory step
  has its reasoning with its source or says why not; an episode says its gaps; `WorkflowRecord` v1 (32.5): a walk from
  a draft to a report as one record; the raw kind `other`, so nothing a workspace holds is left out.

## 0.97.0 (2026-10-20)

Packages 30.19 and Part G (30.21 to 30.24).

- `datasets`: the `case_trajectories` builder (a solved project from its problem to its report: the card, the map, the
  routes, the stages and the report's kept sentences, never a row), refused below `CASE_MIN_PROJECTS` projects;
  `DatasetManifest` v8 (reads v1 to v7).
- `workspace_chat` (30.21): `Computation`, a typed computation (count, sum, mean, median, min, max, share, distinct;
  grouped by up to two columns, filtered by equality) run by pandas; `masked`, a result's personal-looking text replaced
  before a model reads it; `ungrounded`, an answer's numbers no computation returned.
- `department_agent` (30.22): `Policy` v1 (typed actions, the largest change, a budget, an approval amount, the level),
  `Agent.consider` checking every proposal before anything happens, `Step` with the value before, `undo`, `TrackRecord`
  and `level_for` (up one level after its count of right calls in a row, down one on a wrong one).
- `foundation` (30.23): `TableEntry` v1 (owner, keys, date column, checks run), `entry`, `as_of` (no row written after the
  date; for a history table the row valid on it) and `resolve` (one entity across systems through the matching kind).
  `matching.link`: the chosen model's links over every record.
- `triage` (30.24): `Request` v1 and `Portfolio` v1, `score` (value, readiness, effort, risk, each with its reason),
  `choose` (K of N, never one without a success number, the reuse said) and `retire`.
- The replica `four_systems`: one customer in four systems.

## 0.96.0 (2026-10-20)

Package 30.6: bigger and more problems, from what the sealed programme journeys missed.

- `card`: more ways of saying nothing was confirmed ("nobody ever confirmed", "never ran an investigation", "only
  suspicions", "not marked any") and that some were ("have marked some"); a card with nothing labelled and no kind of
  answer said is the unusual rows (or the groups), inferred and said so. `conversation`: a file or a list denied in its
  own clause ("there is no list") is no file.
- `problem_map`: fraud said by its deeds ("closing jobs with no movement", "accounts set up together to feed fares")
  sets the fraud programme off; it draws the parts the words support from everything said: linked accounts alone are one
  problem (`fraud_rings`), the rides alone are one problem (`fraud_rides`), a review list only where the team's checks are
  limited (a number, a share, "a few", "a shortlist"); the confirmed cases are denied only by words near them.
- Prompt `decomposer`: a team's limited review list is its own part, cut by a budget step.

## 0.95.0 (2026-10-19)

Package 30.18: the knowledge the roles read.

- `mapping.draw(..., examples=)`, `solutions.route_with(..., examples=)` and `review.critique(..., examples=)`: the closest
  business examples, one line each, in the decomposer's and the router's evidence (`similar_problems`) and the critic's
  (`pitfalls_of_similar_problems`), only when the host gives them. Advice: a part still rests on the person's words, a
  route is still a candidate nothing refutes, a hypothesis still cites a measured weakness. Their prompts say so.

## 0.94.0 (2026-10-19)

Package 30.20: why did this number change.

- `metric_change` (new): `SemanticLayer` v1 (approved sums and ratios of sums, the dimensions and the column each table
  names them by, factorizations checked to telescope, what the data does not hold and what it would need) and
  `MetricAnswer` v1. `ask` turns a question into one of four tested templates (`metric_value`, `metric_change`,
  `why_changed`, `top_segments`): exactly when it names its template, else an `Advisor`'s choice (purpose
  `metric_question`: it chooses and fills, never writes SQL) validated against the layer and the data, else the rules'
  reading. The template's SQL runs with bound parameters on an in-memory SQLite copy of the tables, so the query under the
  answer made its numbers. A why decomposes the change in logs into its factors with intervals over days (one for all the
  factors, Bonferroni), drills the first factor down by every dimension into mix against rate (intervals over all the
  segments searched; one 10% chance of a false move in all, half to each), and suggests an action. Coverage checks each
  ratio's two tables at the grain they share (the day and every dimension both hold): a key with a positive numerator and
  no denominator row or a zero, or a positive denominator and no numerator row, refuses what it touches with what is
  missing, in every template. A sum is compared per calendar day, so periods of unequal length compare; a period or its
  comparison outside the data, a key the template does not take, or a store with no rows is refused, never a crash. What
  the layer does not hold is refused with what it would need when asked about as a cause (or when no metric is named),
  else said beside the answer.
- `replicas.mall_sales` (new): two years of a mall group's door counts and tills, with a footfall drop, a conversion drop
  in one category, a basket drop from the mix, a store's failed counter and a steady brand planted, eight questions and
  their paraphrases, and the group's layer.
- Prompt `metric_question` (the template chooser's role).

## 0.93.0 (2026-10-19)

Package 30.17: the screening cascade.

- `cascade` (new): `run` screens the rows day by day as a team of capacity K would: a wide net (a rule, a link check, the
  day's most unusual `NET_SHARE` of rows by a robust z-score fitted on the days before, or, once learned, the model's
  highest), a queue of the K minus `audit` highest by one fused risk plus a random audit sample of the other rows, the
  reviewers' confirmations (`review`, asked about one reviewed row at a time) and a supervised model refitted on them
  every `retrain_days`; recall per stage on the latest period from a replica's truth (`measure`, after the run) and always
  the audit's estimate for the net and the queue; a column named in `keep_out` is refused as anything read; the case
  summary (`summarize`, a model's words) is shown only what screening reads, never asked for a `private` project, never
  changes a rank or a label, and is kept whole with why it was written, its source and any error, beside each queued
  row's risk, learned score and anomaly score.
- `capacity.audit_recall`: the interval also bounds the cases the uncaught rows may hold (Wilson's interval on the audited
  uncaught rows, times their number), so an audit that found no case among them no longer reads as recall one.

## 0.92.0 (2026-10-19)

Package 30.16: the matching kind.

- `matching` (new): records matched pair by pair. `setup` fixes the split by entity before any pair is formed (the known
  matches join records into entities, each goes whole to training, validation or holdout, seeded), one table or two;
  `setup` refuses a repeated id or more than 5% of the known matches unfound, and every pair inside an entity is a match;
  `candidates` pairs a part's records with every record it may see (`SEES`: validation with training, the holdout with
  all, as a new record would be matched) by key equality with a time window, or the nearest neighbours by character
  n-grams both ways, and measures blocking's recall; `features` compares each field by kind (a text's TF-IDF cosine and
  token overlap, a number's relative difference, a time's minutes apart, a category's equality, a flag's either and
  both) and gives the exact rule's verdict on the key fields; `validate` fits on training pairs and chooses among the
  exact rule, the single best field, logistic regression and gradient boosting by pair F1 on the validation pairs, each
  threshold searched over every distinct score (a tie to the simpler); `score` reads the holdout once, with the F1's
  interval and the difference to the exact rule and the single field by an entity bootstrap; `evaluate` does all three.
- `solutions`: the precondition `pairs_table` (a related table of two identifiers and little else: the known pairs) and
  the approach `matching` for rare events, anomalies and entity tables, chosen only where such a table is shown.

## 0.91.0 (2026-10-19)

Package 30.15 (part A): the Workflow Run and G4.

- `workflow_run` (new): `STEPS`, the framework's twelve fixed steps; `RunStep` (status done, partial, missing or not
  applicable, its check and the record path of its evidence); `WorkflowRun` v1 (the twelve, each once, in order) and
  `GateResult` v1 (any gate's verdict: passed, or the phase the work goes back to, the problem, the data, the brief or the
  workflow, with why); `g4` on one run's facts: the holdout read once, the folds' score explaining the holdout's (within a
  tenth of the folds' value, never below a hundredth on a 0 to 1 scale, or twice the folds' spread, or inside the
  holdout's interval), nothing too good to be honest (a value that is not finite is unread), the signed brief's bar, a
  rule to act on, a monitoring plan; the earliest phase a failure names wins.
- `calibration` (new): `Calibrator` v1 and `fit`, a calibrator chosen among none, Platt's sigmoid and isotonic by the
  Brier score on the out-of-fold scores' own folds (a tie to the simpler) and fitted on all of them; `apply`, `brier`.
- `monitoring` (new): `MonitoringPlan` v1 (each column's bins and shares on the training rows, the score's, the share the
  rule flags; a person's column and an identifier left out; numeric edges at the shortest number between two training
  values, shares to four decimals, so no edge is a row's value) and `monitor(plan, new_rows, scores)` → `MonitorReport` v1
  (each column's and the score's PSI against the warn and alert lines, the flagged share against its band, too few rows
  said and never alerted on).
- `report`: the calibrator's effect on the holdout's Brier score and G4's verdict.
- `ledger`: the point `workflow.g4` (65 points).

## 0.90.0 (2026-10-19)

Package 30.14: the Solution Brief and G3; and the coordinator's fix from the first live harness run.

- `solution_brief` (new): `SolutionBrief` v1 (`dclab_core.solution_brief.v1`): the approach level on the ladder (`LADDER`:
  rule, template, classical ML, a small model, a frontier model) with why the simpler rungs cannot meet the bar, the recipe,
  the baselines (`Baseline`: today's process or the recipe's simple model), the validation, the success bar (`SuccessBar`: an
  absolute target, or a factor or a margin against a named baseline, with `Guard`s that must hold beside it), the decision
  rule, the features kept out, the risks with their checks, the alternatives with why each lost, and the `Approval`.
- `problems` (G3): no bar, no target, a bar against a baseline the brief does not name, no baseline, no alternative.
  `sign` refuses while G3 has problems; `signed` holds only while the `fingerprint` (everything but the approval) is the
  one signed. `fill` writes a brief by rules (the honest least: better than the recipe's simple model).
- `judge` and `BarVerdict`: the holdout's one read against the signed bar: met, not met (which guard failed is said),
  or cannot be judged, with why; a simple model's metric under the engine's own name is read (`SIMPLE_METRIC_ALIASES`).
- G3 also refuses a bar or a guard whose comparison goes against its metric's direction (`HIGHER`), a guard without a
  target or against a baseline the brief does not name, a relative bar on a metric the engine's simple model does not
  report (`REPORTS`), a bar against today's process with no number for it (`Baseline.value`), and two baselines of one
  name. `judge` reads a guard's reference as the bar's (aliases, today's number), and says cannot be judged for a guard
  it cannot read or a value that is not finite. `fill(simple=, budget=)`: a kind's own first baseline (none: the bar is
  left to a person), and recall at the review budget against reviewing that share at random.
- `report`: the results say the verdict against the signed bar (`final.evidence.success_bar`), and which guard failed.
- `coordinator.Facts.open_field` and the step `ask` (live, 2026-10-19): a field of the host's plan never asked, while
  questions are left, is asked before the build (a model's turns may end without it: a fraud walk was built without its
  entity, its folds never grouped).

## 0.89.0 (2026-10-19)

Package 30.13: Problem Card v2 and the fit verdict.

- `card.ProblemCard` v2 (`dclab_core.problem_card.v2`, v1 read as v2 with its new fields unfilled): `decision`,
  `decision_owner`, `error_costs` (`ErrorCosts`: a false alarm's cost, a miss's, which is worse), `capacity` (`Capacity`: K a
  period), `success` (`Success`: the business number and the model's metric), `baseline_today`, `horizon`, `open_fields`
  (`OpenField`: a field nobody filled, with who can answer it; never blocking) and `complete` (G1). `problem_card(...,
  answers=)` fills them; `capacity_said` and `costs_said` read the person's words.
- `datacard.DataCard` v4 (v1 to v3 read as v4): `ColumnCard.known_at_prediction`, `detected_modifiers` (the recipe
  modifiers the rows show, read on the earlier rows when a column orders them) and `fit`.
- `meet.fit` and `FitVerdict` v1 (`dclab_core.fit_verdict.v1`, `CardEdit`): G2's three verdicts, fits, fits with changes (each
  change a card edit with why) or does not fit (the missing data named).
- `modifiers.facts_of`, `label_source_columns` and `provisional_reading`: the facts the modifiers read and the rows
  they may be read on, now in the library.
- `ledger`: the state field `noisy`.
- `ledger`: the point `data.fit_verdict`, 64 in all. `adapters.main_product.problem_card` carries the v2 fields beside the
  spec (`card_v2`) and the capacity as `constraints.review_capacity`.

## 0.88.0 (2026-10-19)

Package 30.12: labels and capacity, and the first certification.

- `capacity` (new): `queue` and `kth_threshold` (K a period; the K-th score of an average period), `precision_at_k` (on
  confirmed labels, with its Wilson interval), `audit_recall` (recall estimated only from rows reviewed at random within
  their stratum and period, weighted N/n; the interval the wider of a bootstrap over periods and a Wilson interval on the
  weighted cases' effective count), `rule_columns` (the rule behind a noisy source's labels), `agreement`, `summary`.
- `modifiers`: two parts, `noisy_labels` and `review_capacity`, with `Facts.label_sources`, `confirmed_rate`, `audit_rate`,
  `capacity_k` and `capacity_period`; under noisy labels the rare-positives test reads the audit's rate (else the
  confirmed rows'); review capacity is asked on every binary problem and applies when K is stated.
- `recipes`: `CRITERIA` (the recipes document's five pass criteria), `run_passes` and `certify` (certified only on a trap
  replica and two real datasets passing every criterion; a criterion not measured keeps a part experimental and is named).
- `ledger`: points `modifier.noisy_labels` and `modifier.review_capacity`, 63 in all; `adapters.conformance` lists them
  unmapped.

## 0.87.0 (2026-10-19)

Packages 29.15 (real homework from public data), 29.16 (a committee) and the rest of 29.6 (the small processes' points).

- `declared` (new): a public table's declarations read as truths: `identifier` (only the declared row identifier),
  `role` (the identifier, else the declared type) and `task` (the outcome's declared type with the values the data holds;
  None where the two disagree), with the reasons a declaration gives no truth.
- `committee` (new): `weight` (the log-odds of a member's measured accuracy over chance, 0 at chance or unmeasured),
  `vote` (the heaviest option; a tie to the heaviest member, then the committee's order), `fingerprint` and `Committee`, an
  answerer whose version is its members' and weights' fingerprint.
- `ledger` (29.6): four points, 61 in all: `data.structure_format` (a choice among `STRUCTURE_FORMATS`, the structure
  reader's readers), `data.cleaning_keep` (yes or no), `data.synthetic_shape` and `evidence.records` (values); state
  fields `suffix`, `signature`, `delimiter`, `cleaning`, `method` (codes), `json_head`, `json_lines`, `log_like`,
  `model_available`, `weak` (flags), `hits` (a count) and `top_score` (a measure). `adapters.conformance`: the four as this
  studio's points, unmapped with their reason.

## 0.86.0 (2026-10-19)

Package 29.12: harder homework where a student fails.

- `benchgen2.task_table(seed, rows, kind=None)`: a curriculum may ask for an outcome kind; without it the seed's kind, so
  every set built before is built the same.

## 0.85.0 (2026-10-19)

Package 29.11: students ask for the labels they need most.

- `active` (new): `priority`/`select` (a disagreement with the rule first, the least sure first) and `select_mixed` (half the
  least sure answers, half drawn at random), the orders measured on invented tables (neither passed its gate: see the
  module), `split_labels` (labels an estimate may read, and labels chosen to teach: a blind label without a weight never
  estimates) and `TEACH_NOTE`.

## 0.84.0 (2026-10-19)

Package 29.10: every user is a teacher.

- `ledger.DecisionLabel` v5 (`dclab_core.decision_label.v5`, v1 to v4 read as v5): `shown`, the answers (their answerers)
  a person giving an exposed label saw; only an exposed label names them.
- `ledger.effective_label`: an exposed label counts when it differs from an answer the person was shown, a shadow named
  in `shown` included; a person who saw the rule and a student and sided with either is heard. The rule stands: such a
  label may demote, never promote (the host keeps it out of the figures a promotion reads).
- `datasets.decisions`: a row's `label` carries `shown` when its label is an exposed one that names what was shown.

## 0.83.0 (2026-10-19)

Package 29.9: one language model for every point with a set.

- `decision_export.normalize(row)`: a decision row in the shape every builder reads (a workflow set's row gets its point's
  choices, a subject and the rule's recorded answer); `summary` counts every point by split (`by_point_split`); the dataset
  card describes any point's state, not only a column's.
- `answerers.ModelAnswerer` answers any point (every state is bands, counts and codes, never a table's value); a name that is
  not a point is refused. `answerers.compare(..., accepted=)`: per decision, every answer that counts as right (a workflow
  journey may accept several).
- `prompts/decision_answer.md` describes a column's, a table's, a split's, an image set's or a conversation's state.

## 0.82.0 (2026-10-18)

Package 29.3: truth by measured outcome.

- `measured` (new): `clear_best(options, higher_is_better)`, the option that measured clearly best on validation (its
  mean ahead of every other eligible option's by more than the two options' combined fold standard deviation, in the
  metric's own direction), or None when validation cannot tell the best apart, an option has no spread, or the direction
  is not known. A host labels a choice among measured options with it: right when the rule chose that option, wrong when
  it chose another.
- `ledger.DecisionLabel` v4 (`dclab_core.decision_label.v4`, v1 to v3 read as v4): the evidence kinds
  `validation_clear_best` (its value the margin over the runner-up, in the metric's units, positive) and `fresh_draw` (a
  tuning judged on new rows of a replica's own process: its value the candidate's paired gain over the default there,
  in the metric's direction).

## 0.81.0 (2026-10-18)

Package 28.6: the second opinion, a team pattern measured before it is kept.

- `second_opinion.Opinion` v1 (`dclab_core.second_opinion.v1`) and `judge_family(reader, rules)`: two readings of the problem
  card's family, the conversation reader's (a model's) and the card rules' (the words and the data). They agree, or only one
  names a family: the card stands and nothing is asked; they differ: the person chooses, the two readings as the choices,
  once (`question`, `choices`, `option_label`, `from_label`, `chosen`). The person's choice is a family they stated.
- `ledger`: the state fields `verdict` (a code) and `agreed` (a flag), for the judge's decision on `problem.family`.
- `debate.Debate` v1 (`dclab_core.debate.v1`) and `debate(designer, challenger, judge, brief, findings)`: two solution
  designers and a judge over the rules' plan. The first is the solution planner; the second, the role `solution_challenger`
  (prompt `solution_challenger.md`), reads the same evidence and the first design and proposes what it missed; a change
  both make is kept, a disputed one goes to `debate_judge` (prompt `debate_judge.md`), who keeps a side or neither citing
  the findings; every kept change passes the planner's guard and validator again. No judge, or a refused ruling: the first
  design stands. `agents.roles()` lists the two new roles.
- `plan`: an advisor's column lists must be shaped as the rules write them (identifiers are names, a column kept out is
  `{column, reason}`, a column to confirm `{column, question}`); and the validator refuses a grouped forward split
  (`time_and_group`) on an entity whose later rows were seen before at `RECURRING` or more, unless a person decides it
  (found by the debate's live run: the engine refused the split a challenger proposed). `plan_with` and `debate` take
  the table's `columns` when the host has them: a change naming another column (a kept-out column, an identifier, a
  column to confirm, a split's group or time column) is refused at every seat.

## 0.80.0 (2026-10-18)

Package 28.4 (the rest): the understanding team's critic, in the records.

- `experience` v11 (`dclab_core.experience_event.v11`, v10 read as v11): `chat.agent` gains `question_source` (meta), who
  sent the question: `critic` when the understanding critic sent a card field back to the person.
- `datasets.conversations`: each example's `critic` lists the turns in which the critic asked (`turn`, `field`); the
  person's answer is the turn after it (a question whose answer the example does not hold is not listed). The manifest
  counts the critic's questions by field.
- `datasets.TEAM_FAMILY`: a team's `analyse` and `analyse_problem` hand-offs (the problem analyst's readings: the brief
  before and after) are `understand_problem` examples.

## 0.79.0 (2026-10-18)

Package 30.11: the first three modifiers.

- `modifiers`: the parts `rare_positives` (the minority under 5% of the training rows: average precision; a yes/no problem
  only, macro F1 already weighs a small class), `groups` (an identifier repeating at two rows per value at the median: a
  group split on the finest such key) and `time_order` (a time column orders the rows: a forward split; a moving target is
  said and strengthens the evidence); `Facts` (aggregates of the training rows, never a row), `detect(facts)` (each modifier,
  whether it applies, why, how strongly, with which column) and `applied`.
- One cut-off for rare positives: `plan.RARE` and `plan.IMBALANCED` are `modifiers.RARE_BELOW` (were 1% and 10%).
- `ledger`: the points `modifier.rare_positives`, `modifier.groups` and `modifier.time_order`, and the state fields
  `rows_per_key`, `rate_change`, `class_shift`, `level_shift` (measures) and `strength` (a ratio).

## 0.78.0 (2026-10-18)

Package 30.10: the recipe registry.

- `recipes.RecipePart` v1 (`dclab_core.recipe_part.v1`): one task kind or one modifier as the owner's nine-field contract
  (detection, required inputs, split, metrics, models, leakage checks, calibration and threshold rule, artifact needs, report
  items), with a version and a certification level (experimental, certified, product default) and the evidence behind it.
- `recipes.ResolvedRecipe` v1 (`dclab_core.resolved_recipe.v1`) and `recipes.resolve(kind, modifiers, stated)`: every choice
  with the part that made it and why. What the person states wins (and is checked: a split must be one of `Split`, an unknown
  field is refused); splits combine and a kind's time order is never dropped by a modifier's split; for one-value fields the
  most specific modifier wins (review capacity, then rare positives, then the kind); lists add up in order; a conflict the
  rules cannot settle (splits that do not combine, modifiers of equal rank that disagree) is left open in `ask`.

## 0.77.0 (2026-10-18)

Package 30.8: pattern cards.

- `business_examples.practice_recall(examples, top)`: for every practice question, whether the search (which never indexes the
  questions) ranks its own example in the first ``top``: the knowledge base's evaluation, the same on every host.

## 0.76.0 (2026-10-18)

Package 30.9: the retail returns replica.

- `replicas.retail_returns`: point-of-sale bills and the returns filed against them, with staff return fraud on copied bills
  planted (the owner's interview patterns 1 to 5): rare positives, labels from a late-evening rule beside expert reviews, a
  random audit sample and clustering, a cashier statistic computed with future data, the review verdict written after the
  review, copies linked only across the two tables, a few dishonest cashiers, drift in the last three months, and a daily
  review capacity. `generate(seed)`, `save(replica, folder)`; `truth` is for tests only.

## 0.75.0 (2026-10-18)

Package 30.7: what a model may read.

- `business_examples.BusinessExample` v2 (`dclab_core.business_example.v2`; a stored v1 reads as v2): `visibility` (`model`
  or `rules_only`: the owner's private solutions are read by the search and never put in a model's context), the source kind
  `owner_document`, the `pattern` (what was said without names, the general problem, why it is hard, how to solve and
  measure it, the common mistakes, the same problem in other industries), `practice` questions with what a strong answer
  names, the `recipe` it maps to (kind, modifiers, built / planned / knowledge), and the `replicas` that plant its traps.
- `business_examples.for_model(examples)`: the one filter every model reader goes through; `brief` adds the pattern (never
  the conversation) and the recipe.

## 0.74.0 (2026-10-18)

Package 28.7 (a finding of the fifth sealed set): an outcome named but left open is asked once more.

- `conversation.outcome_again(card, answers, columns, asked)`: when the outcome was asked, its answers named the table's
  columns without settling one, and the card still blocks on it, the question asked once more (`target_check`), narrower,
  with the columns named as its options; None when settled, asked so already, or no column was named.
- `conversation.named_columns(text, columns)`: the columns an answer names, in the order it names them.

## 0.73.0 (2026-10-18)

Package 30.5: business examples.

- `business_examples`: `BusinessExample` v1 (`dclab_core.business_example.v1`: a real problem as problem → understanding →
  data → pitfalls → solution → workflow → results, with its source: a research track, a campaign, a replica, an owner's
  solution, or written from public knowledge and marked so), `search(examples, words, top)` (shared words weighed by
  their rarity: no model) and `brief(example)`.

## 0.72.0 (2026-10-18)

Package 29.13: a student explains itself.

- `answerers.contributions(model, state, cls)`: how much each state field moved a classifier toward ``cls`` (the
  probability with the state as it is, less the probability with the field left out; any model), strongest first;
  `answerers.explain(...)`: the two or three strongest as an answer's reason. `ClassifierAnswerer` answers with its
  reason when its ``explain`` is on.

## 0.71.0 (2026-10-18)

Package 29.6: points for the teams' own choices.

- `ledger.POINTS`: `team.next_node` (every node a team's walk takes next, the coordinator's answer beside it) and
  `critic.send_back` (each concern the understanding critic weighed, sent back to the person or not). `STATE_FIELDS`:
  `team`, `field`, `concern_source` (codes), `pending`, `critic_passed`, `answered` (flags), `rounds` (a count).

## 0.70.0 (2026-10-18)

Package 28.9: a team's walks as training data.

- `datasets.team_walks(items)`: one example per hand-off of a team's walk (the board before the node, the node and what it
  did, the board after; the problem's short phrases redacted), each with its family (`TEAM_FAMILY`: the design and the
  routes `solution_design`, the audit `leakage_judgment`, the run `read_results`, the report `report`, the critic's
  send-back `ask_question`, every other node `agent_step`).
- `DatasetManifest` v7 (`dclab_core.dataset_manifest.v7`, v1 to v6 read as v7): the builder `team_walks`.

## 0.69.0 (2026-10-18)

Package 28.5: the auditor of a solution team.

- `auditor`: `screen(frame, labels, rows, columns)` (each column alone against the confirmed cases on the rows given, the
  training rows: a single-column ROC AUC at least `BAR` = 0.98, or at most 0.02, is a leak suspect; a missing value is its
  own value; a code column with more than `MAX_CODES` codes is not screened; fewer than `MIN_POSITIVES` cases and the
  screen says nothing), `AuditVerdict` v1 (`dclab_core.audit_verdict.v1`: the suspects with their scores, the columns
  the moment says are written after it, the verdict `pass`, `send_back`, `stop` or `not_screened`, the round),
  `verdict(...)` and `as_lines(...)`. `ROUNDS` = 2 send-backs before a stop. It fits nothing and forbids nothing.
- `ledger.STATE_FIELDS`: `separation` (2·|AUC − 0.5| of a column alone, a ratio).

## 0.68.0 (2026-10-18)

Package 28.4: the understanding critic.

- `understanding_critic`: `concerns(card, columns, mismatches)` (the rules: the meet check's blocking mismatches, each on the
  card field it names; an outcome the data card reads as an identifier, an entity, a time, a leak suspect, a row number or a
  constant; a time in the table and no prediction moment), the role `UNDERSTANDING_CRITIC` (a model adds concerns about
  card fields only; an answer naming a column the tables do not hold, in its list or its words, is refused) and
  `critique(advisor, card, columns, mismatches)`. `FIELDS`, `ROUNDS` (two send-backs a walk). The prompt
  `prompts/understanding_critic.md`.

## 0.67.0 (2026-10-18)

Package 28.2: the contracts of a team of agents, framework-free.

- `orchestra`: `Board` v1 (`dclab_core.orchestra_board.v1`: the thread, its version, the coordinator's state, the problem as
  understood in names and codes, the tables as counted, the map's parts with their routes and workflow step names, the open
  questions and blockers, the spend, the hand-offs, the interrupts, the ledger ids of its decisions; never a row),
  `Handoff`, `Interrupt` (a question, a confirmation or an approval), `Part`, `NodeRun`, `TeamRecord` v1
  (`dclab_core.team_record.v1`: a walk node by node). `values_in(board, values)` says where a board would hold a table's
  value; `advance(board, node, what, at, **changes)` returns the next board, validated, its hand-off recorded.
- `experience` v10 (`dclab_core.experience_event.v10`, v9 read as v10): `team.handoff`, `team.interrupt` and `team.recorded` (a walk's record: its nodes, pauses, cost and time).

## 0.66.0 (2026-10-18)

Package 29.2: homework for table-level choices, with planted truths.

- `benchgen2`: `task_table(seed)` (the outcome's kind, with small counts that are numbers and many codes that are
  classes), `split_table(seed)` (the row's own time and a repeating entity, with a date that is not the row's time, an id
  that never repeats, an entity under a plain name), `cases_table(seed)` (a list of known cases or not, with a cases list
  without a status and a transaction table with a reason), `dirty_table(seed)` (each column's cleaning step, with a country
  code "NA", codes with leading zeros, versions like 1.10 and a date-like id). Seeded, small, facts true by construction.
- `ledger.STATE_FIELDS`: `integer_valued`, `date_columns`, `id_columns`, `repeat_share`, `key_unique`, `reason_like`,
  `status_constant`, `name_says_cases` (counts, ratios and flags). No contract's shape changed.

## 0.65.0 (2026-10-17)

Package 26.8 (its decision points): what an image problem decides, as ledger records with their truths.

- `image_decisions`: `rule_decisions(images, sources, labels, threshold=)`, the rules of three new points on the images
  given (a host gives its training rows only): `image.near_copy` (two images of different sources whose pictures' cosine
  reaches the near-copy threshold), `image.label_suspect` (most near copies, else most nearest images, carry the other
  label), `image.flip_safe` (a classifier fitted on half the sources loses at most `FLIP_DROP` accuracy on the others
  mirrored). `decide(replica, table=, at=)` adds the replica's truths as benchmark labels.
- `ledger`: the three points (technical, subject `project`, yes or no) and their state fields (`similarity`,
  `near_threshold`, `margin`, `same_label`, `images`, `copies`, `copies_agree`, `neighbours_agree`, `flip_drop`,
  `flip_accuracy`, `plain_accuracy`, `image_side`): measures and counts, never a pixel. No contract's shape changed.
- `replicas.shapes_and_notes.shapes(..., reshot=, mislabel=, arrows=)`: scenes filed again under a new name, shots given
  the other label, and left or right arrows (a flip changes the label), in `facts`; drawn from a stream of their own, so
  the defaults draw the same images as before.
- `adapters.conformance.POINTS_NOT_MAPPED`: the three points, with why the main product has no name for them.

## 0.64.0 (2026-10-17)

Package 26.6b (data only): invented tables for pretraining an in-context tabular model.

- `priors`: `sample(seed, prior=None)`, one classification table from a random structural causal model, random shallow
  trees or a noisy linear model, with categories (permuted codes), missing cells, uneven classes and noise columns;
  the same seed always makes the same table; `learnable(table)` measures a quick model's lift over the majority class.
  numpy and scikit-learn only; no contract, so no schema.

## 0.63.0 (2026-10-17)

Packages 27.2 and 27.3: who answered, and the solution workflow.

- `datasets`: conversation and trajectory rows carry `models` (the model each purpose was served by in that session), so a row
  an outside model wrote can be kept apart from DCLab's own.
- `reasoning`: a trace for `solution_design` (the split, the leakage audit, the features, the model family, the single holdout
  read), written only for a workflow given as a list of steps.

## 0.62.1 (2026-10-17)

- `clean.impure` reads a table-level sample's outcome column (`target_state`) as a column state and a count of columns as a
  count: 0.61.0's check refused every task-framing decision of OpenML's real tables (package 26.9 found the set empty).

## 0.62.0 (2026-10-17)

Package 26.8: images in the engine.

- `embeddings`: `Pixels` (an image averaged down to a grid and standardised: what finding a near copy compares), `Centred`
  (an encoder's vectors centred on a mean fitted on training items: pooled rectified features are otherwise all alike),
  `pixel_columns` (an image table's pixel columns in pixel order, by number) and `images_of`; `calibrate` takes `sources`
  (two items of one source are not counted as different items).
- `replicas.shapes_and_notes.shapes_table`: the shapes as one row per image with its pixels as columns.

## 0.61.0 (2026-10-17)

Packages 26.7, 27.5 and 27.9: a company's own decision models, the cleaning pass, verified reasoning traces.

- `own_models` (new): `tune` fine-tunes DCLab's base classifier for a point on a company's own decisions by stacking (the base
  model's probabilities read as `base:<value>` features beside the state; the base is never changed), `TunedAnswerer` answers like
  every answerer, `LIMITS` says what its card cannot claim.
- `clean` (new): `impure` (a decision's features must be a state of bands, a table-level sample checked column by column),
  `personal` (what `redact` would replace), `near_key` and `dedupe` (one copy per split, exact or near; no train row nearly equal
  to an evaluation row), `quality` (0 to 1 per example), `card` and `card_markdown` (a dataset card per set).
- `reasoning` (new): `trace` (the steps from an example's own inputs to its verified answer, for problem type, leakage, split,
  algorithm choice and reading results), `grounded` (no number, no column the example does not hold), `think` (the `<think>`
  block), `of_messages`.

## 0.60.0 (2026-10-17)

Package 26.3: decision models for the workflow's own points.

- `workflow_labels` (new): the labels of the workflow points (`problem.family`, `problem.ready`, `workflow.next_question`,
  `solution.route`) from a written journey's truth (`Truth`, `truth_of`, `label` → `Label`: the answers the journey accepts and the
  one learned, never chosen by DCLab's answer), `canonical` (an accepted answer scored as the label, for the rules and a model
  alike), `QUESTIONS` (every field the Home conversation can ask) and `SAME`; `NOT_LEARNED` names every other workflow point with
  the reason it gets no classifier from journeys.
- `decision_models.train` takes `limits`: what the card says its rows cannot show (the generated tables' by default).

## 0.59.0 (2026-10-16)

Package 26.1 (with 27.1): the training lake's records, for DCLab's own decision models and its ML-solver model.

- `lake` (new): `DecisionSample` v1 (`dclab_core.decision_sample.v1`, the decision plan's sample record: one answer about one subject at one
  point, its features as bands and tokens, the same input as text, the label, the rule's and other answerers' answers), `TrainingExample` v1
  (`dclab_core.training_example.v1`: one example of one task family, the conversation a served model gets, its verification and quality),
  `GoldManifest` v1 (`dclab_core.gold_manifest.v1`: counts by split, origin and family, inputs' hashes, what was dropped), `Provenance` (source,
  origin, consent, licence, group, split), the origins (`TRAINABLE`, and `EVAL_ONLY`: Claude's answers are evaluation only), the solver's
  `FAMILIES`, `split_of` by group, and `gold_problems`: a group in two splits, a teacher's answer outside `eval_only`, a holdout key, a repeated id.

## 0.58.0 (2026-10-16)

Package 25.7: the twin's training sets; package 25.8 (its dashboard): every answerer's evaluation.

- `evaluation` (new): `EvaluationBoard` v1 (`dclab_core.evaluation_board.v1`): each answerer (the rules, the roles, the classifiers, the AI-first agent)
  at each decision point or twin step's field, against its truth, with `n`, the answered share, accuracy with a Wilson interval, precision, recall
  and F1: the positive class for a flag (a missed or unanswered positive is a false negative), the macro mean over the truth's classes for a choice
  (a class never named has precision 0, as scikit-learn's `zero_division=0`), items summed over the cases for a set; text and numbers by accuracy.
  `from_twin_steps` scores both arms on the same judged cases; `from_ledger` every answer on a labelled decision against its effective label.
- `datasets`: `twin_sets` (the builder `twin`: `twin.steps`, `twin.preferences`, `twin.expert`, `twin.teacher.workflow`, `twin.teacher.technical`,
  with `TEACHER_POINTS`); `DatasetManifest` v6 (`dclab_core.dataset_manifest.v6`; v1 to v5 read as v6): the builder `twin` and the source kind `step`.

## 0.57.0 (2026-10-16)

Package 25.3: the expert's record, how an AI-first agent asked to act as a machine-learning expert of twenty years understands, explores and designs.

- `expert` (new): `ExpertTrace` v1 (`dclab_core.expert_trace.v1`): one version of the record in typed sections, each beside the system's own record of the same thing: the
  problem (restatement, the decision it serves, the unit, the moment, the outcome and how it is known), the problem's type (family, kind, task, labels, why, the alternatives
  set aside), the data (each table's grain, the columns' roles, identifiers, times, groups, leak suspects with the test that settles them), the exploration (each question,
  the tool, the aggregate answer, the conclusion), the preparation (each step, whether it is fitted inside the folds), the problem's workflow (its parts and how they
  compose), the algorithms (ranked with why, the baseline, what would change the choice), the evaluation, the solution's workflow (steps on WF-01 to WF-10 with the tool, the
  why, the evidence, the rule, the dependencies) and its routes back, the risks, the questions for the person, the changes from the last version with the evidence, the
  retrospective. `read` builds one leniently from a model's answer (what is missing is kept in `problems`, never refused); `workflow_problems` checks the workflow on its
  content (the holdout read once, after the leakage audit, no model chosen before it, ids, dependencies, routes, tools); `intents` keys its decisions by the ledger's points;
  `twin_steps` compares a version with the system's answers as twin steps (25.1); a step the system never makes there is a skipped arm.
- `twin`: a step whose system arm was skipped (the system makes no such step there) is not judged: an answer nobody contested is no win.

## 0.56.0 (2026-10-16)

Package 25.1: the twin, the system's answer and an AI-first agent's answer to the same step.

- `twin` (new): `TwinStep` v1 (`dclab_core.twin_step.v1`): one step answered by both approaches on one input (its fingerprint on the step and on both answers; two inputs are refused),
  each answer an `ArmAnswer` (the value in the step's shape, what it said, its reasons, the tools it used, whether the step's validator accepted it, tokens, cost, seconds, status),
  the `Difference` of every field, the `Truth` (planted, a person's pick, measured, a label) and the `Verdict`. `STEPS`: the Home steps (understanding, the next question, the
  pack, the map, the routes, the workflow, ready), the solution's column decisions, the stages' choices and the report's summary, and `decision:<point>` for every ledger point;
  fields compared as equal, set, ranked, numeric, text by key terms or mapping. `effectiveness` gives `TwinMatrix` v1 (`dclab_core.twin_matrix.v1`): per step, each arm's
  accuracy with its interval, the agreement, what one got right that the other missed, the AI with the validator's fallback, median cost and time, and the mode by
  `twin_rule_v1` (software, software reviewed by the AI, the AI checked by the software, the AI, undecided below 10 judged steps; ties to the software).
- `adapters.main_product_twin` (new): `semantic_decision_answers` rows as twin steps: the rule the system arm, Jev the AI-first arm, the question digest the input, a label row
  the truth.

## 0.55.0 (2026-10-16)

Package 24.7: the capture of phase 2.

- `experience` v9 (`dclab_core.experience_event.v9`, v8 read as v9): five kinds for a problem of several parts. `problem.mapped` (the map's fingerprint, size, template, source, who drew
  it, its parts and the families of its sub-problems: names and counts, never the person's words), `problem.part_changed` (an add, remove, merge, confirm or a dropped leaf, by whom,
  parts before and after, the person's reason as person text), `solution.routed` (the approach routed to a sub-problem, the candidates and the ones that were refuted),
  `solution.composed` (the composition chosen on validation, the best leaf, the confirmed cases it rested on) and `programme.built` (the programme's state and, when it read the holdout,
  the composed score, the best leaf's, their difference with its interval).
- `ledger`: a decision point `solution.compose` (how the leaves of a programme are combined, with the candidates as options and a measured label after the holdout: the composition when it
  beat the best leaf with its interval above zero, the best leaf when the composition was clearly below it) and the state field `positives`. `DecisionLabel` v3
  (`dclab_core.decision_label.v3`; v1 and v2 read as v3): the evidence kind `holdout_vs_best_leaf`.
- `datasets`: two builders. `problem_maps` (brief to map: the problem card, the map first drawn, the map built from, the person's edits as the correction, and what the programme did
  against its best leaf) and `routes` (sub-problem to approach: the state, the candidates with the codes that refuted them, the one chosen, what became of it; codes and counts only);
  `problem_maps` takes the host's decision that a person corrected the map (`corrected`), made before any redaction; `episodes` rows carry the map and programme events of their turn (`problem_parts`: codes and counts, no reason text). `DatasetManifest` v5 (`dclab_core.dataset_manifest.v5`; v1 to
  v4 read as v5) names the two builders.
- `ledger`: `solution.compose` is never drawn for a blind review (a reviewer cannot answer it from counts and names, and a guess would outrank the measured label); a second look at a holdout already read labels nothing.
- `adapters.main_product_experience`: the five kinds are listed as missing there, each with its reason; `adapters.conformance`: `solution.compose` has no governed point there.

## 0.54.0 (2026-10-16)

Package 24.5: programmes, the composition of leaves and the one read of the holdout; 24.6: the fraud programme's replica.

- `compose` (new): the leaves' scores put together. Candidates are every leaf alone, `rank_mean`, `rank_max`, `rank_weighted` (each leaf's score turned into its rank among
  the rows of its period; over the `fused` leaves only) and, when the map has a gate, `gate:<a>><b>@<percent>`. `choose` picks one on the validation rows (recall at the review
  budget, or average precision without one; a tie goes to the simpler candidate, so a combination that does not help is not chosen and the result says so); the best leaf alone,
  the bar to beat, is taken among every leaf. `read_holdout` scores the composition and every leaf on the holdout once, with a bootstrap over clusters of rows and the paired
  difference against that bar; with fewer than fifty resamples no gain is claimed, and resamples with no confirmed case are counted. `recall_at` is the expected share over the
  rows that tie at the cut, never the order the rows are in.
- `leaves` (new): the runners of a programme's blocks by approach (`anomaly`: a screen with a detector chosen on planted anomalies; `rare_event` and `binary`: a classifier on the
  confirmed cases reading the scores of the leaves it depends on, learning a case only from the day it was confirmed (`confirmation_column`, `case_dates`); `entity_tables`:
  accounts that share a contact and the people who serve them, history counted to the ride's own moment and groups counted as of the ride when the table says when accounts
  opened), the one split (`partition`: a design that names a moment is never answered by another split; rows with no usable time are counted, and more than 5% are refused) and
  the two protocols (fit on `fit`, judge on `validation`; refit on `train`, predict the `holdout`). No leaf scores the holdout; a leaf that cannot run is blocked with the
  reason, never skipped. `mark_cases` joins confirmed cases on a key of one or more columns as the analysis joins them.
- `programme` (new): `Programme` v1 (`dclab_core.programme.v1`): a leaf per block of a solution map (names, counts and scores, never a row), the composition chosen on
  validation, the holdout result, and `reads_before` (how many times an earlier programme on the same split read the holdout). `plan` (refuses a foreign or unsound solution
  map), `replan` (keeps a person's drops for the same solution map and the read count for the same split), `build_leaves` (a topological order; a reader whose source has not
  run is blocked), `compose_leaves`, `read_holdout`, `execute`, `resume`, `drop_leaf` (a person's, with a reason, refused once any programme read the holdout), `open_issues` (the
  holdout opens only when every leaf that was to run has run, the composition rests on at least five confirmed cases and nothing has read it before; a holdout with fewer than
  five cases is not read), `validate` (the invariants of a read), `sections`, `markdown` and `report` (a `SolutionReport`: a section per leaf, the composition and the holdout,
  every number traced to its record path). A programme is never edited in place: every step returns a new one.
- `replicas.fraud_programme` (new): invented rides, accounts and partial confirmed cases (with the date each was confirmed) with fake delivery marks, rings of linked accounts and
  both planted, the honest look-alikes (a family's shared phone, a short delivery next door, a cancelled ride) and a review budget.
- `problem_map`: the budget phrase keeps its percent sign ("about 2%", not "about 2").
- `adapters.main_product_problem_map.programme_experiments`: each leaf that runs as an `ExperimentPlan` proposal with the programme's one split; the composition and the single read of the
  holdout have no counterpart there and are said. `adapters.conformance`: `programme` is mapped by it.

## 0.53.0 (2026-10-16)

Package 24.4: the solution map.

- `solution_map` (new): `SolutionMap` v1 (`dclab_core.solution_map.v1`): a block per sub-problem (the approach routed to, the solution workflow of that leaf,
  the split it uses, and whether it scores the holdout itself or hands its predictions to the composition), the composition's steps ending in one step that
  scores the composed result, and one `HoldoutDesign` for the whole; `solution_map` builds it from a problem map, its routes and the data card; `validate`
  refuses leaves that split differently, a leaf that scores the holdout on its own in a map of several parts, a composition that reads the holdout before its
  last step or more than once, a workflow that does not hold, a step on what nothing made, and a stale fingerprint; `split_for` draws the one split from the
  data card's entities and time.
- `adapters.main_product_problem_map.holdout_plan` gives the one holdout as a `HoldoutPlan` proposal (a split by time and entity together is 'unsupported'
  there, as its own planner says).
- `adapters.conformance`: `solution_map` is mapped by `holdout_plan`.
- 0.52.0's router: the review of 24.3 made an outcome nobody named unknown (never a guess from the table's candidates), a card's one outcome judged only for
  the part that owns it, a count of a few values not refuted as a number, two columns of place a latitude and longitude pair, a file of known cases not a
  table of events, a treatment or duration found by name or unknown, the approach the map itself names asked first, and a detected kind used only for a single
  problem the rules drew (and said when the data refutes it).

## 0.52.0 (2026-10-16)

Package 24.3: the solution router and its catalogue.

- `solutions` (new): `CATALOGUE` (16 approaches for the 12 families: what each needs, its strengths and risks, the research track that measured it; the
  studio's problem kinds by key, and `review_budgeted`, the one that is a composition), `check` (one need judged met, unmet or unknown, in names and
  counts), `candidates_for` and `route` (the candidates ranked with each need judged, the chosen one the first none refutes, the alternatives with
  what blocks them; a single problem keeps the kind the host detected), `routes`, the role `SOLUTION_ROUTER` (prompt `solution_router`: a choice must
  be a candidate in the catalogue that the data card does not refute) and `route_with`; `Route` v1 (`dclab_core.route.v1`).
- `ledger`: the decision point `solution.route`.
- `adapters.main_product_problem_map.problem_specs(map, routes=)` keeps the route in the sub-problem's free-form place.
- `adapters.conformance`: `route` is a library output; the point is listed as not mapped, with its reason.

## 0.51.0 (2026-10-16)

Package 24.2: the understanding agents of phase 2.

- `mapping` (new): the roles `DECOMPOSER`, `MAP_REVIEWER` and `DATA_NEED` (prompts `decomposer`, `map_reviewer`, `data_need`) behind validators:
  every part rests on the person's words or names a rule template, a unit and a moment are kept only as the person's words, the map is refused
  whole unless `problem_map.validate` finds nothing; a model's question rests on a quote or something the map or the data card holds and never
  blocks; a table or a column the data card does not hold is dropped. `review_rules`, `coverage`, `fill_needs` and `find_table` run with no model;
  `add_part`, `remove_part` and `merge_parts` are the person's edits, refused with the validator's reasons (`MapEditRefused`); `MapReview` v1
  (`dclab_core.map_review.v1`) is the reviewer's output.
- `coordinator`: the state `map` between `problem` and `data` (actions `draw_map`, `confirm_map`); `Facts` gains `map_size` (None: not drawn; the
  default 'single' leaves a host that draws no map unheld), `map_parts`, `map_blockers`, `map_confirmed`.
- `ledger`: the decision points `map.size` and `map.edit`; the state fields `parts`, `parts_before`, `parts_after` and `template`.
- `problem_map`: the fraud and routing templates no longer write a moment the person did not give, and each part says why it is there.
- `adapters.conformance`: `map_review` is a library output; the two points are listed as not mapped, with their reason.

## 0.50.0 (2026-10-16)

Package 24.1: the problem map.

- `problem_map` (new): `ProblemMap` v1 (`dclab_core.problem_map.v1`: parts, sub-problems with their reads, a composition of ordered steps, a
  size and a fingerprint of the structure), `decompose` (rules: the brief's parts, a fraud problem, a routing asked as a team and then an
  urgency, a forecast with planned promotions, else one part; a template needs the words to say its shape and the problem card not to say
  another family) and `validate` (units and moments agree between a part and its sub-problems, no outcome read before it is known, a key
  wherever two units meet, no cycle, a composition built in order from sub-problems and earlier outputs that leaves nothing solved out,
  a stale fingerprint, the size).
- `adapters.main_product_problem_map.problem_specs`: one `ProblemSpec` proposal per sub-problem with its place in the map in the free-form
  `constraints["dclab_problem_map"]`, and the composition once; a map that is not sound maps onto nothing.
- `adapters.conformance`: `problem_map` is a mapped-out contract.

## 0.49.0 (2026-10-16)

Package 23.12: the conformance gate.

- `adapters.conformance`: `CONTRACT_ADAPTERS` (every contract: the adapter that fills it, or why it has none), `POINTS_NOT_MAPPED`
  (every decision point without a main-product name: why), `problems()` (what is missing or wrong, empty when conformant) and
  `summary()`. `main_product_experience.IDS_MISSING` lists the parent id, the trace, the span and the parent span (23.11).
- `conformance.FROM_ROWS` says which five adapters read the main product's rows and which five map a library contract out to its own;
  a value of `CONTRACT_ADAPTERS` is an existing `module:function` or a reason starting "library output" (a word is no adapter);
  `produced_kinds()`; a point read through `DECISION_TYPE_POINTS` is mapped; `data_findings` is mapped by `problem_profile`.

## 0.48.0 (2026-10-16)

Package 23.11: trace ids for a collector.

- `tracing` (new): `parse_traceparent`, `format_traceparent` (W3C `00-<trace>-<span>-<flags>`), `new_trace_id`, `new_span_id`,
  `trace_id_for(request_id)` (the request id itself when it is 32 hex characters, else the first 32 of its SHA-256: the same request
  id always gives the same trace).
- `experience`: `Ids` gains `trace`, `span` and `parent_span`; the contract moves to `dclab_core.experience_event.v8`
  (v1 to v7 read as v8).

## 0.47.0 (2026-10-16)

Package 23.10: the lake's shape.

- `datasets`: the builders `episodes` (one row per turn of a conversation: the message, the steps, the model calls, the moves,
  the decisions, the feedback and the outcomes, joined by ids and the turn's time window; a project event that names no
  conversation belongs to exactly one turn; every number a count or a sum of all the events named in `event_ids`, a cut list
  says its total; no free text unless `text=True`, which is train) and `model_calls` (each call whose prompt and reply were
  kept, with the verdict of its check and the feedback on the message it produced). `DatasetManifest` moves to
  `dclab_core.dataset_manifest.v4`: `scrubber`, `commit` and `files`; v1 to v3 read as v4. (The builders, the manifest move, `columnar`,
  `redact.VERSION` and the kind `model.checked` were committed with 23.9 under 0.46.0; this version wires and fixes them.)
- `columnar` (a set's rows as Parquet beside the JSONL; a column of mixed kinds or nested values as JSON text; a file that cannot
  be written is removed and the build goes on; the optional extra `dclab-core[parquet]`); `catalog`: model text is "leaves at
  train, redacted" (`TRAIN_ONLY`), and the consent notice moves to 2026-10-16.

## 0.46.0 (2026-10-16)

Package 23.8: steps inside a stage.

- `steps` (new): `Step` (name, kind, parameters, rows and columns in and out, fold, metric and value, time, a digest of what it
  produced), the `collect()` and `step()` context managers (free when nothing collects; a callback that raises never stops a
  run), `digest_of` (a bounded, rounded hash of arrays, frames and sparse matrices), and `compare(recorded, replayed)`
  (the first step whose name, kind, fold or digest differs; time is not compared).
- `lineage`: `RunRecord` moves to `dclab_core.run_record.v2` (`steps`, `steps_dropped`; a v1 record reads as v2);
  `compare` adds `same_steps` and `first_step_difference`; `event_payload` carries the step count.
- `experience`: the kinds `pipeline.step_started` and `pipeline.step_finished` (committed with 23.6 and 23.7 in
  `dclab_core.experience_event.v7`).
- `adapters.main_product_experience.steps_from_run_events`: the main product's fold and candidate rows (the ones
  `from_run_event` leaves out) as steps.

## 0.45.0 (2026-10-16)

Package 23.9: the catalog and the standard questions.

- `catalog`: `build(emitted_by)` gives the parts of a data catalog that follow from the contracts: every event kind with the
  class of each field, what never leaves and the level an export needs, the decision points, the contracts with their
  versions, and the field classes. A host adds where each kind is emitted, its tables and retention, and renders the page.
- `queries`: nine standard questions as pure functions over events, decisions, labels and outcomes (`request`,
  `project_story`, `rejections`, `failed_calls`, `overrides`, `outcomes_by_point`, `cost`, `training`, `deletion`), so the
  main product asks them of its adapted rows.

## 0.44.0 (2026-10-16)

Package 23.7: column sensitivity. (Committed with 23.6: the experience event moves once, to v7, for both.)

- `sensitivity`: `classify(name, values)` gives a column a class (`restricted`, `pii`, `sensitive`, `none`) from its name's
  tokens and the shape of its values (e-mail, phone, IP, card number by the Luhn check, national id, IBAN) with the
  rule in words and never a value; `strip(doc, class)` removes what carries a column's values from a description of it.
- `datacard`: `ColumnCard` gains `sensitivity` and `sensitivity_why`; a column that is not `none` keeps no category name,
  prefix, shape or example, and a `pii` or `restricted` one nothing of its distribution; the contract moves to
  `dclab_core.data_card.v3` (v1 and v2 read as v3).
- `experience`: `data.analysed` gains `sensitivity` (column to class).

## 0.43.0 (2026-10-16)

Package 23.6: feedback of every kind, tied to a version.

- `feedback`: `check(body)` validates a request into a `feedback.given` payload (kinds `thumbs`, `rating`,
  `correction`, `edited_output`, `override`; targets answer, message, step, proposal, decision, note, report) and
  `verdict(feedback)` reads the feedback on one message: the person's edit (the label), an approval or a rejection.
- `experience`: `feedback.given` gains `kind`, `version` (the release that wrote what was judged), `score`, `edited`;
  `chat.agent` gains `message` and `version`; the contract moves to `dclab_core.experience_event.v7` (v1 to v6 read as v7).
- `datasets.conversations`: a person's edit of a reply is the example's reply (the original kept beside it), a thumb up
  marks the example, a thumb down ends it before that reply; rows carry `label` and `edits`.
- `adapters.main_product_experience.feedback_events`: a person's accept, reject and revert of a proposal as feedback.

## 0.42.0 (2026-10-15)

Package 23.5: outcomes linked to decisions.

- `outcomes`: `Outcome` v1 (`dclab_core.outcome.v1`: the decision it follows, the metric, value and interval, the
  reference, how it was observed — holdout, promotion, business — and the verdict), `judge(value, reference,
  higher_is_better)`, `join(records, outcomes)` (the current outcome per decision) and `by_point`.
- `experience`: the kind `outcome.observed`; the contract moves to `dclab_core.experience_event.v6` (v1 to v5 read as v6).
- `datasets.decisions` rows carry `outcome`; `datasets.outcome_labels` builds the set of decisions with their outcome
  (the builder `outcomes`: `DatasetManifest` moves to v3, v1 and v2 read as v3).
- `adapters.main_product_outcomes`: `from_experiment` maps an `experiments` row's `result` onto outcomes of the
  decisions linked to it; `model_versions` is not in the field lists read (`FIELDS_MISSING`).

## 0.41.0 (2026-10-15)

Package 23.4: errors with fingerprints.

- `errors`: `fingerprint(exc_type, frames)` and `from_exception(exc)`, the exception's type and the top frame inside
  our own code as twelve hex characters, so the same failure is one group wherever its message differs; a host adds
  its own package prefixes (`own=`).
- `experience`: `error.raised` carries `fingerprint`, `frame` and `status` (meta), `stage.failed` carries
  `fingerprint` and `frame`; the contract moves to `dclab_core.experience_event.v5` (v1 to v4 read as v5).

## 0.40.0 (2026-10-15)

Package 23.3: sign-in and session events.

- `experience`: the kinds `auth.sign_in`, `auth.sign_in_failed`, `auth.sign_out`, `auth.session_expired`,
  `auth.token_created`, `auth.token_revoked`, `auth.workspace_switched`, `auth.role_changed`; `hash_user_agent` and
  `truncate_ip`.
- `adapters.main_product_experience.KINDS_MISSING` lists them until the main product's auth and token rows are in the
  field lists.

## 0.39.0 (2026-10-15)

Package 23.2: the browser's own events. The experience event moves to `dclab_core.experience_event.v4` (a kind
vocabulary is part of the contract's shape: a v3 reader would refuse the new kinds); v1 to v3 are read as v4.

- `experience`: the kinds `ui.page_viewed`, `ui.action`, `ui.upload_started`, `ui.upload_finished`, `ui.error_shown`;
  `UI_KINDS` and `ui_payload` (only a kind's fields; a value must be a route, an element's name or a code, a count a
  non-negative number; an empty string is left out).
- `adapters.main_product_experience.KINDS_MISSING` lists them: the web app's own sender writes them there.

## 0.38.0 (2026-10-15)

Package 23.1: consent stamped at write time.

- `consent.py`: the ladder `operate < improve < train`, `level_of(workspace, project)`, `exportable(level, use)`,
  `changes(before, after)` and `NOTICE_VERSION`.
- `experience.ExperienceEvent` v3 (`consent`, default `operate`; v1 and v2 read as v3) and the kind
  `consent.changed`; `make(..., consent=)`.
- `ledger.DecisionRecord` v2 (`consent`; v1 reads as v2).
- `adapters.main_product_experience.events(..., consent=)` stamps every event with the host's level;
  `CONSENT_MISSING` says the main product has none on its rows today.

## 0.37.0 (2026-10-15)

The owner asked Claude to help label decisions.

- `ledger.DecisionLabel` v2 (`dclab_core.decision_label.v2`): the source `model`, a model's answer to a decision's blind
  view, named (`by="model:<name>"`) and weighted like a person's blind label. A v1 label reads as v2. `effective_label`
  never takes a model's label as the truth.
- `datasets`: the decision sets keep a `model` column beside each source's.
- `prompts/decision_labeler.md`: what the model is asked; `conversation_reader.md` names every family the card knows and
  tells cases to review from items to rank.

## 0.36.0 (2026-10-15)

Package 20.10 v2 and the open half of 16.15 C. No contract changes shape.

- `card`: the less common families read from people's own words: lifetimes with rows still waiting ("expected lifetime",
  "hasn't cancelled yet"), items a person is likely to buy, an offer that changes a mind, early warnings from logged
  readings, an outcome as no order in the next days, a model that reads the note itself. Time to event is tried before
  forecasting. A label situation said ("no history of confirmed fraud", "never confirmed any") is nothing labelled, and
  outweighs a coverage the words only suggest. `refine_family`: an answer that only gives the output's shape ("a yes or no
  per note") keeps the family the words name. `problem_card`'s `data` takes `text_only` (the table's only input is a long
  text: text_or_images); several tables with an outcome said in words is entity_tables.
- `conversation`: family answers for survival ("the chance they are still with us at 90 days"), alerts per machine,
  ordered lists of items and an offer's lift.
- `embeddings.near_duplicates`: blocks hold at most `BLOCK_CELLS` similarities; above `EXACT_UP_TO` items, candidates
  come from random-hyperplane hashing and are checked exactly (`method`, `candidates_compared`, `recall_at_threshold`
  from `hashed_recall`). Folds for a multiclass task are stratified by class and grouped by source.
- `replicas.shapes_and_notes.notes(outcomes=True)`: a ticket's topic (seven classes) and minutes to resolve; the default
  table is unchanged.

## 0.35.0 (2026-10-15)

Package 16.15 B: the library kinds run stage by stage in the engine. No contract changes shape, and every library
function's output is unchanged (checked on each replica).

- `uplift.split` (by arm only, with the holdout's fingerprint), `uplift.validate` (the training rows' outcomes only) and
  `uplift.score` (the holdout read once): `evaluate` is their composition.
- `ranking.setup`, `ranking.validate` (the log up to the moment) and `ranking.score` (the window after it): `evaluate`
  is their composition.
- `segment.search` (the two passes, never an outcome) and `segment.describe_outcome` (a later outcome per segment):
  `segment` and its report use them.
- `card.OUTCOME_AS_EVENT`: ranking's outcome, an event in the window after the list, may be said in words.

## 0.34.0 (2026-10-15)

Package 22.7: adoption by the main product. A new module; no contract changes shape.

- `adapters.main_product_ledger.to_semantic_answer`: a classifier's yes or no is written as the probability of yes
  (a confident no was written as its confidence, read there as a yes), a choice as its label; `in_acting_band` and
  `agreement` follow the main product's bands. `as_raw` is the reading.
- `adapters.main_product_r3` (new): the state as the main product sends it (`project`), a DCLab answerer as its R3
  `Answerer` (`R3Answerer`), the R3-shaped reading (`run`, an `r3_runs` row with its digests) and its answer and label
  rows; `main_product_fields.json` records the releases and the R3 fields read at the same commit.

## 0.33.0 (2026-10-15)

Package 21.5: what the owner's morning's other half found. No contract changes shape.

- `meet.check`: "anomaly" stated while known cases are here (a joined file of cases, a named outcome column) is a
  `labels_contradict` question, blocking while the family was stated and until the person says nothing is labelled.
- `card.LABEL_WORDS`: "the cases we found", "the frauds the team caught" are known cases, tried after the words for a
  column.
- `datasets.failures`: a candidate keeps the person's answers by question field, so a reviewed session can be replayed.
- `coordinator.FAMILY_NOT_RUN` (0.32.0, 20.10): the build's rule for a family no machine runs, said at the problem.

## 0.32.0 (2026-10-15)

Package 20.10: the acceptance suite of conversations found where the card misread people. No contract changes shape.

- `card.problem_card`: the words name three more families (streams: sensor readings, an alert before a failure;
  entity tables: an outcome from several related tables; text or images: an outcome read from text or images), and
  more of how people say time to event ("how long will each subscriber stay") and uplift ("people it would make
  buy"). `data["columns"]`: with a table, an outcome said in words counts only for a family whose outcome is computed
  from related tables (entity tables, streams); for the others it is a column or a file of cases.
- `conversation.read_answer`: the family answers for streams, more of time to event and uplift; an answer naming
  several columns names its outcome first (by where it names them, not the table's order).

## 0.31.0 (2026-10-15)

Package 22.8: decision models for data scientists. No contract changes shape.

- `answerers.compare`: a label superseded by a later one counts no more, wherever the later one is (a person's second
  answer on the same column is a new record that supersedes their first label).

## 0.30.0 (2026-10-15)

Package 22.5: open-source decision models. A new module; no contract changes shape.

- `decision_export` (new): the same decision rows as a table (`tabular`, one column per state field), chat
  conversations (`chat`, the shape fine-tuning tools take, with `card`, its Hugging Face dataset card) and typed
  questions (`typed`: the question, the state, the primitive, the answer); a sealed row is never written.
- `answerers.ModelAnswerer`: a language model as an answerer, asked through an injected `Advisor` (the host's
  `decision_answer` purpose) with the question, the options and the state's bands and name tokens; an answer outside
  the options, no answer or a failed request is an abstention (failures counted).
- `prompts/decision_answer.md`: its prompt.

## 0.29.0 (2026-10-15)

Package 22.4: the decision classifiers in shadow. No contract changes shape.

- `ledger`: an answer whose source is `shadow` (recorded beside the others, never used) is no answer of the record:
  `DecisionRecord.answer` and `agreement` set it aside, and `effective_label` never counts it among the answers a
  person was shown. `blind_view` keeps every band in the state (a band left out when it equals the answer would give
  the answer away); only a name equal to the answer is left out.
- `datacard`: `dtype_band` and `value_pattern`, the bands a decision's state and a data card share, made public.

## 0.28.0 (2026-10-15)

Package 20.8: the pipeline of workflows. A new contract, `pipeline.v1`.

- `pipeline` (new): `Pipeline` and `PipelineStep`, every step behind a project's numbers (the problem card, the
  table, the solution, the workflow, each stage, the report) in order, each with what it read and made by hash, its
  run and fingerprint, where the host keeps its record and how it is rerun; a step depends only on earlier steps.
  `stale_from` carries a stale, failed or unrun step forward to every step that read it; `produced` gives the steps
  behind a number's record path; `resume` the first step to run again; `graph_definition` and `content_digest` the
  graph and digest of the main product's `pipeline_versions` row (`adapters/main_product_pipeline.py`).

## 0.27.0 (2026-10-14)

Package 16.15 C (third part): long texts in the engine. `embeddings` gains what an engine runs stage by stage; no
contract changes shape; `evaluate` is unchanged.

- `embeddings.split`: whole sources held out, chosen from their names alone (each source's place is the SHA-256 of the
  seed and its name; more rows of the same sources never move one); the record keeps a fingerprint of the held-out set,
  not the names. `holdout_mask`. `choose`: the regularisation (C 0.1, 1 or 10) by folds grouped by source on the
  training rows, the chosen one also on random folds, near copies across both counted. `score`: fitted on the training
  rows only and scored once on the held-out sources, with the holdout's predictions.
- Every function reads a source as the same text (a date, a number or a string alike); `choose` uses folds grouped by
  source and stratified by class for a binary target and refuses folds that hold one class; `score` says, rather than
  scores, a holdout of one class (`why_no_score`).

## 0.26.0 (2026-10-14)

Package 16.15 C (second part): streams in the engine. `streams` splits into what an engine runs stage by stage; no
contract changes shape; `evaluate` is unchanged.

- `streams.split`: the holdout's start (`cut`, the latest 30 % of window ends) and the validation's (`validation_from`)
  from the windows' dates alone, never an incident. `known_by` keeps the readings before the cut and the incidents
  known by it (their label delay included); `training_view` builds and labels the fit and validation windows from
  those only. `choose` fits every method on the fit windows, sets each threshold on the validation windows for the
  alert budget and picks the best incident recall there; `score` builds the holdout's windows from every reading and
  scores the chosen method and the two that need no label once, and the chosen one again on machines left out.
- `split` cuts on the time axis (a machine down after a failure writes fewer windows and never moves the line);
  `choose` refuses a validation period with no scoreable incident; `score` leaves the machines-left-out measure empty
  (and says so) when the other machines have no validation window.
- `written_ahead`: sensors that follow the hours to the next known incident on windows far before it (more than twice
  the horizon), to be confirmed; `without` drops a sensor's features from a view; `wilson`, the interval of a share.

## 0.25.0 (2026-10-14)

Package 16.15 C (first part): several tables in the engine. `entities` splits into what an engine runs stage by stage;
no contract changes shape.

- `entities.split`: the holdout is the latest cutoff whose horizon the log reaches (from dates alone), the training
  cutoffs those whose horizon ends by it, the validation the latest of them; cutoffs past the data's end are left out
  and said. `clip` keeps the events before a moment; `training_view` builds every training row and target from the
  log clipped at the holdout. `choose` picks among `CANDIDATES` (boosted trees, logistic regression, recency alone)
  on the validation cutoff, fitted on the cutoffs whose horizon ends by it; `score` builds the holdout from the whole
  log at its cutoff and scores the chosen model once, beside recency. `build` takes `data_end`; `data_end_of`.

## 0.24.0 (2026-10-14)

Package 20.7: anomaly detection without labels. A new module; no contract changes shape.

- `anomaly` (new): `split` (the rows to review are the latest whole days, a validation period before them; without a
  time column a seeded share); `Features` (numbers robust-scaled, skewed ones logged, and an entity's behaviour without
  labels) and `with_history` (rows scored with the earlier rows as their history, nothing after their own day);
  detectors `rules`, `isolation_forest`, `nearest_neighbours`, `entity`; `plant` (three generic shapes: a value beyond
  its range, a correlated pair broken against its direction, a row's entity counts pushed high); `choose` (each
  detector fitted on the earlier rows and judged on anomalies planted in the validation period, with its stability
  across halves); `review` (the chosen detector ranks the rows to review into a list of the budget's size, measured on
  anomalies planted in a copy of them, with its limits); `evaluate`; `numeric_columns`; `budget_rows`.

## 0.23.0 (2026-10-14)

Package 20.6: the solution workflow from the two cards. A new module and a new contract, `dclab_core.solution_workflow.v1`.

- `solution_workflow(problem_card, data_card, findings)`: the steps of one problem's solution, each with its purpose,
  inputs and outputs (from a closed list of artefacts), the decision it makes (`analyse.AFFECTS`), its check, its rule,
  the findings it answers and the columns it acts on: the safety steps (lock the holdout, analyse the training rows,
  audit leakage, choose on validation, a person's gate, score the holdout once, report the limits), the family's
  steps, the data card's split and label join before the lock, the findings' steps (the leaks in one step naming their
  columns, per-entity features, censoring kept), and a second lock with the analysis read again when the analysis finds
  a split the cards did not name. A family not settled is refused, never guessed.
- `validate(workflow, current)`: on the steps' content: the safety and family steps as their template, blocks never
  going back, the holdout read by the final score alone, after the gate, only the choice on validation choosing, and
  after the leakage audit, nothing but reporting after the holdout is read, every finding answered by a step.
  `propose(current, proposed)`: a model's workflow used only when it validates.
- `analyse`: `F-behaviour-<entity>` names its column in its evidence.

## 0.22.0 (2026-10-14)

Package 20.5: analysis by family. No contract changes shape; `analyse` gains arguments and findings.

- `analyse(..., family, entity, time, treatment, event)`: a family's own findings, all on the training rows. Without
  labels (anomaly, streams, a rare event with no or partial labels): `F-normal` (each column's robust centre and
  spread), `F-rules` (rows beyond 3.5 robust deviations, and whether a few entities hold them), `F-behaviour-<entity>`
  (rows per entity, those far busier) and `F-detectable` (two generic shapes planted in a copy of the training rows: a
  value beyond the column's range, and a pair of columns broken against its direction; what an isolation forest finds
  among as many top rows as were planted). Time to event: `F-censoring` (or why the durations cannot be read) and
  `F-counted-<col>` (columns counted during follow-up). Forecasting: `F-series`, `F-season`. Uplift: `F-arms` (the
  propensity of the arms). Ranking: `F-popularity-<item>`. Segmentation: `F-scales`.
- `AFFECTS`: the decisions a finding may name, each with its decision-ledger point; a finding naming any other raises.
- The label join reads the training rows only (which rows the label file marks is a fact about the target);
  `F-labels-unmatched` (scope `all_rows`) counts the label rows that match no row of the table at all.

## 0.21.0 (2026-10-14)

Package 21.2: the coordinator's state machine. A new module and a new contract, `dclab_core.coordinator_situation.v1`.

- `coordinator` (new): `situation(facts)` walks the states problem → data → links → meet → analysis → workflow → build
  → built and returns the first one not satisfied, its blockers (each a question with its evidence) and the next
  action; a question a file can settle (a file of known cases, and the outcome while the draft holds only cases) waits
  for the data and links states; a file that could not be read stops the walk; from a table's draft, known cases in
  another draft are named; nothing is built while a question to the person is open or a build check refuses.
  `Handoff`, `gate(handoff, data_card)`: a role's hand-off naming a column the tables do not hold is refused whole;
  `investigator_handoff` reads the data investigator's raw answer as one (column names, never its words; an answer
  not in the hand-off's shape is refused as malformed); without a data card nothing is taken on trust.

## 0.20.0 (2026-10-14)

Package 22.3: the promotion gate of a decision model. A new module; no contract changes shape.

- `decision_gate` (new): `decision_gate_v1`, fixed before any sealed run, in the shape of the main product's R3: every
  sealed decision scored (an error counted, never skipped), lower bounds on accuracy (0.90), precision and recall (0.80)
  and a margin over the rule above zero, each from a bootstrap of whole table groups (`bounds`, `margin`); no class of
  30 or more decisions below recall 0.70; at most 2% of the rule's right decisions turned wrong. For a choice, recall is
  the mean over the classes in the truth and precision the mean over the classes answered. `DEMOTION` declares the bars
  a promoted model is demoted by; `verdict` returns the criteria, the bounds and the scores of the model and the rule.

## 0.19.0 (2026-10-14)

Package 22.2: classical decision classifiers. A new module and a new contract, `dclab_core.decision_model_card.v1`.

- `decision_models` (new): `train(point, train_rows, dev_rows, exclude)` chooses a logistic or gradient-boosted
  classifier and its strength by out-of-fold accuracy over folds grouped by table (a tie to the smaller strength, then
  the logistic model; a fold that cannot be fitted counts its rows wrong), refits it on every training row, calibrates
  it (Platt scaling on the same grouped folds) and measures it on the dev rows beside the rule; sealed rows are refused,
  in training and in dev. `metrics` gives accuracy (an abstention counts wrong); for a yes/no point the positive
  answer's precision and recall with Wilson intervals; for a choice, macro means over every class true or answered (a
  class never answered counts precision 0, as scikit-learn's `zero_division=0`) with a bootstrap interval clustered by
  table group, and each class's figures with Wilson intervals. `calibration_error` (expected calibration error over ten
  bins). `ModelCard` (`decision_model_card`): the point, the model's version (a hash of its candidate and its training
  rows), the family and strength, the features and the state fields they came from, the training rows, their
  fingerprint, groups and label sources, each candidate's out-of-fold accuracy, the calibration, the dev score by
  source, the rule's dev score, the calibration error and the limits.

## 0.18.0 (2026-10-14)

Package 22.1: generated decision benchmarks. A new module; no contract changes shape.

- `benchgen` (new): `plant(base, target, seed)` adds seventeen kinds of column to a table: eight positives (a unique
  identifier, a recurring key, a numeric category code, a date in time order, free text, a column written after the
  outcome, a copy, the sum of an exact identity) and nine negatives with the same signatures (so no single band gives
  a label away); `obfuscate(..., seed)` renames every column `f000`… in a shuffled order; `decide` runs the data card's
  rules on the planted columns and returns their `DecisionRecord`s (bands only) with benchmark `DecisionLabel`s from
  `TRUTH`, the record's `dataset` the group a table shares with its hidden-name twin.

## 0.17.0 (2026-10-14)

Package 22.0: one interface for every decision model. A new module; no contract changes shape.

- `answerers` (new): `DecisionAnswerer`, the protocol every decision model answers through (a point, its state in
  the ledger's bands, its options → an `Answer` with a confidence, or None to abstain), with a registry by
  `name@version` and the points each answers; `RecordedRule` (the rule's recorded answer, today's code),
  `ScriptedAnswerer`, `ClassifierAnswerer` (logistic regression on the state's bands and name tokens, abstaining below
  a confidence); `with_answers(record, answerers)`, every answer beside the rule's (a shadow, never used);
  `compare(records, labels, answerers)`, each answerer's coverage, agreement with the rule and accuracy against the
  labels that count, overall and by point. `features(state)`: a state as features, a column's name only by its tokens.

## 0.16.0 (2026-10-14)

Package 20.2: the understanding conversation. A new module; no contract changes shape. `card.WORDS` reads more ways
of saying time to an event ("the time until each customer cancels").

- `conversation` (new): `card_for(problem, said, columns, data, kinds=)`, the card of a conversation (a host passes
  the outcome column's kind from its table); `next_question(card, contradictions, asked)`, the question that unblocks
  the most (a contradiction first, then the files, the labels, the outcome before the kind of answer, the moment);
  `read_answer(field, text, columns)`, an answer read by rules ("it is anomaly detection" states the family whatever
  was asked); `converse(...)` plays a written conversation in at most five questions; `summary(card)` is what the
  person confirms; `READER`, the conversation reader role (pinned prompt `conversation_reader`), kept only behind its
  validator (a value from the field's vocabulary, quoted from the answer, a column of the table), the rules its fallback.

## 0.15.0 (2026-10-14)

Package 20.4: the problem meets the data. A new contract; no other contract changes shape.

- `meet` (new): `check(problem_card, data_card) -> ProblemDataCheck` (`dclab_core.problem_data_check.v1`): every
  mismatch between what the person said and what the tables are, each a `Mismatch` (code, blocking, a question to
  the person, evidence in column names and counts): the outcome named is not a column (`target_absent`) or may never
  be one (`target_refused`); it does not fit the family (`target_family`: blocking when the person stated the family,
  a question when it was read from words); one row is not what is predicted (`unit_grain`); a time is needed and
  absent (`time_absent`); a file of cases is not joined (`labels_not_joined`); the words say nothing is labelled but a
  column looks like the outcome (`labels_contradict`); a check that could not run (`not_checked`, set by a host).
  `ready` when nothing blocks. A unit blocks only when the person stated it, and matches an entity by its noun
  (`customer_id` for "a customer", never `delivery_zone_id` for "a delivery"); `check(..., joined=)` takes the host's
  own label review over the data card's guess. Inserted words are clipped: a check never fails on a long answer.

## 0.14.0 (2026-10-14)

Package 20.3: what each column is for. `DataCard` moves to v2 (`dclab_core.data_card.v2`); a v1 card is read as v2,
since v2 only adds optional fields.

- Each `ColumnCard` has a `purpose` (identifier, time, entity, target candidate, feature, text, place, constant, leak
  suspect), the rule that gave it (`why`) and the unit its name says. `purposes(frame, cards, target)`.
- Each `TableCard` has its `grain` in words, the `key` (the fewest columns that tell rows apart, after whole repeats),
  the share of rows repeated whole, its `target_candidates`, and, for a labels table, `joins_on`.
- `card_of(..., target=)`: the outcome the problem names, judged as an outcome. It sharpens leak suspicions: a column
  empty for exactly one outcome, naming it almost perfectly, separating it alone, tracking a number outcome, or a time
  that gives it with another time. It is refused, with a `target_refused` problem, when its name says it is a key, it
  counts the rows, it is one value, free text, a time, a coordinate or a leak suspect: `customer_id` is never an
  outcome. `outcome_named(name)`: an outcome by its whole name or its form, never by a token inside a longer name.

## 0.13.0 (2026-10-14)

Package 19.12: training and evaluation sets from real use. A new contract; no other contract changes shape.

- `datasets` (new): `DatasetManifest` (`dclab_core.dataset_manifest.v1`): a set's builder and version, when, on what
  consent, every source by id, its counts and how it was split. Builders over what a consented export let through:
  `decisions` (one set per decision point, each label source in its own column and the label that counts, whole groups
  split into train, dev and a sealed partition), `conversations` (Home conversations that ended in a build),
  `preferences` (a proposal and the person's choice used instead), `trajectories` (an agent run's steps, never a
  tool's arguments), `workflows` (problem card, data card, workflow, solution and pipeline), `failures` (flagged
  sessions as candidate benchmark cases, a case only once a reviewer accepts it). `group_of` (a dataset, else a
  project, a draft with the project it became) and `split_of(group)` with one salt: a group lands in one split in
  every set. Each row names its sources; `refit` recounts a manifest from the rows a host kept.

## 0.12.0 (2026-10-14)

Package 19.11: data cards and synthetic tables. A new contract; no other contract changes shape.

- `datacard` (new): `DataCard` (`dclab_core.data_card.v1`), the tables of one problem without their rows: each
  column's role, dtype and bands (the ledger's vocabulary), the aggregates needed to draw it again (rounded quantiles,
  category shares with invented codes unless kept, an identifier's shape, a date range), the relations between columns
  and tables (`key`, `join`, `disjoint`, `agrees`, `equals`, `null_when`, `one_to_one`), and the problems they show
  (a coarse join that inflates labels, rows not in the table, one name with two meanings, values that disagree,
  labels gathered on a few entities, a column empty for one category). `card_of(tables)`, `synthesize(card, seed)`:
  invented tables with the same roles, relations and problems, no row of the source, marked synthetic.
- `bands` (new): the state's vocabulary and `ratio_band`, `cardinality_band`, `name_tokens`, `rows_band`, moved out
  of `ledger` (which re-exports them) so a card and a decision's state band a column the same way.

## 0.11.0 (2026-10-14)

Package 19.10: redaction before anything leaves a workspace. A new module; no contract changes shape.

- `redact` (new): `redact_text(text)` replaces e-mail addresses, web and IP addresses, IBANs and card numbers, phone
  numbers, amounts of money, street addresses, long ids and probable names (two or three capitalised words outside the
  product's own words) with placeholders, and counts what it replaced. A rule, not a guarantee: that is why a table's
  values and model prompts never leave at all. A host redacts person and agent text with it on every export.

## 0.10.0 (2026-10-14)

Package 19.9: signals of quality. A new module; no contract changes shape.

- `signals` (new): failure detectors over one session's events, each a `Flag` (detector, severity, the events that
  show it, plain words): an outcome the analysis called an identifier (or, with no analysis, named like a key: medium),
  a build while a blocking question of its conversation had no answer, a draft's latest words that say anomaly (any
  task) or rare events (a plain multiclass or regression) against the solution saved for it, the problem rewritten or
  a message sent again before a new question, an error, model spend with nothing built, run, exported or answered, a
  build refused again, the same question (field and options) asked again, a draft left unbuilt. `detect(events, only=)`; `DETECTORS`. The main product runs them on its own sessions
  (read with `adapters.main_product_experience`).

## 0.9.0 (2026-10-14)

Package 19.8: which label counts, and blind labels. New functions; no contract changes shape.

- `ledger.effective_label(record, labels)`: the one label that says what was right: among the labels no later one
  supersedes, blind, then benchmark, then measured, then exposed (the latest within a source); an exposed label (a
  person who saw the answers) counts only when it says the value used was wrong: it may demote, never promote.
  `current_labels`, `PRECEDENCE`.
- Blind labels: `blind_probability` (fixed per stratum of agreement, disagreements over-sampled, `BLIND_RATES`),
  `blind_draw` (a hash of the record's id and a seed against that probability: reproducible, its probability known
  before anyone labels; a label's weight is 1 / it), `blind_view` (what a blind reviewer sees: the question, the
  subject, the state and the options; never an answer, the value used or who decided).

## 0.8.1 (2026-10-14)

Package 19.7: the ledger's vocabulary as the studio's capture needs it; no contract changes shape.

- `ledger`: `workflow.template` is decided on a draft (Home) or a project; a state may say whether a person gave a
  reason (`reason_given`, a flag: a holdout reuse).

## 0.8.0 (2026-10-14)

Package 19.6: the decision ledger. Two new contracts at v1; the others unchanged.

- `ledger` (new): `DecisionRecord` (`dclab_core.decision_record.v1`): one decision at a point of one shared vocabulary
  (`POINTS`: 45 points: 28 technical (what a data scientist decides) and 17 workflow (what steers solving, the main product's
  ops points among them), each naming the
  main product's governed point, Jev's purpose and the solution plan's key where it has them), about a subject (a
  column, a project, a draft, a conversation, the workflow, a proposal), in a **state** that holds no table value (only
  `STATE_FIELDS`, each a band from a closed set, Jev's own where Jev has the field, a name, name tokens, a flag, a
  count, a ratio, a measure or a code; anything else refused), with its options, every answer (rule, model role,
  classifier, person: value, the model's raw answer, confidence, reason, source; each checked against its point's answer
  shape, as are the options and the value used, so none carries a row's text), the value used, who it came from, whether
  it was held for review, the level (L0 to L3; a model's answer is used only from L2), the evidence partition and its ids;
  `agreement()` and `policy_outcome` as the main product says them. `DecisionLabel`
  (`dclab_core.decision_label.v1`): the right value from one source (benchmark, blind with its sampling weight,
  measured, user_decision_exposed), who and when, what it supersedes, its evidence; a blind label carries its sampling
  weight, or says where its source keeps it (`weight_note`), never an invented one.
- `adapters.main_product_ledger` (new): `from_semantic_answer` (a `semantic_decision_answers` row as a record and,
  a label row a label of the decision at the root of its chain, never a second decision; Jev's raw answer banded with
  each purpose's acting band, a leakage rule's words read as a flag, an unavailable answer as none, a score never in
  band), `to_semantic_answer` (a record back as that row's content, every recorded row shape unchanged),
  `from_decision_record` (`project_decision_records` at their points, the value from the facts each service writes,
  a rejected or proposed row as such; the types that are not decisions with options listed with why). Columns checked against the lists read at the recorded commit.

## 0.7.0 (2026-10-14)

Package 19.5: lineage. One new contract at v1 and the event contract at v2; the others unchanged.

- `lineage` (new): `RunRecord` (`dclab_core.run_record.v1`): one run (a stage, a pipeline step, an agent, a job) with
  what it read (`RunInputs`: the table's SHA-256 and size, the sampling rule, the solution's hash, the settings, the
  earlier runs' choices it used and their ids, the seed, and `refs` for ids and digests no field names), its
  parameters, what it made (`RunOutputs`: metric, value, interval, choice, and every number by its record path), its
  duration and its code (`RunCode`: commit, whether tracked code differed and the hash of that difference, this
  library's version, the runner, the prompts' and tools' hashes). `fingerprint` hashes the inputs and parameters (not
  when, not which run, not the code; fields at their default left out, so a field added later keeps stored records
  valid), is computed on validation, and a record edited after its run is refused. `numbers`, `flat`, `run_for_path`
  (a report path's first part names the stage), `compare` (same inputs, code, value, choice, and every number written,
  timings left out), `event_payload` (with the run's own id), `latest`.
- `experience`: `ExperienceEvent` is `dclab_core.experience_event.v2`: one kind added, `run.recorded` (a run's flat
  parts, meta and counts only). `ExperienceEvent.read` reads a v1 event as v2 (every v1 event is a valid v2 event).
- `adapters.main_product_lineage` (new): `from_experiment`, `from_stage_run`, `from_agent_run`; columns checked against
  the lists read at the recorded commit (`experiments` and `pipeline_stage_runs` added), a live row is not a run,
  `INPUTS_MISSING` names what the tables cannot fill; an experiment's `intent` (the person's text) and a stage's input
  summary (only its numbers kept) never become meta. `main_product_experience.events(..., experiments=, stage_runs=)`
  adds each finished run as `run.recorded`; `from_run_record`.

## 0.6.0 (2026-10-13)

Package 20.1: the problem card. One new contract at v1; the others unchanged.

- `card` (new): `ProblemCard` (`dclab_core.problem_card.v1`) holds the brief and adds the problem's family
  (classification, regression, rare events with labels (all or a sample), anomalies without labels, forecasting,
  time to event, ranking, segmentation, uplift, entity tables, streams, text or images; the last three named by a host,
  no word rules) with how it was decided (a family the person stated first, then the label situation, then a stated
  task, then the words), the families still in play when the words do not settle it,
  the label situation (a column, a file of known cases, nothing), the outcome, the questions still open (each marked
  blocking or not) and a readiness verdict with its reasons. `problem_card(brief, words=, data=)`: rules in code; words
  like "anomaly" or "fraud" with no label situation leave rare events and anomalies in play and raise a blocking
  question about confirmed cases; an outcome is a column or a joined file of known cases, never a file only spoken of;
  the outcome blocks for a family that learns from one; the moment blocks for every family scored at a moment; the
  unit and the action are open questions that never block. `adapters.main_product.problem_card(card)`: the ProblemSpec
  content, the family at `spec.objective`, the outcome at `target.column`, `lock` only for a ready card.

## 0.5.0 (2026-10-13)

Package 19.1: the record of what a person and DCLab did. Two new contracts, at v1; the six earlier ones unchanged.

- `experience` (new): `ExperienceEvent` (`dclab_core.experience_event.v1`): one event with the ids every event shares
  (workspace, user, visit, conversation, project, run, job, request, model request, parent), `seq`, the actor, a kind
  from a closed vocabulary (`KINDS`, 33 kinds in 15 namespaces) and a payload whose every field carries its declared
  content class (meta, count, person text, agent text, model text, cell values). Refused: a field recorded as another
  class, a field outside the vocabulary, a field without its class, anything nested or long in meta, a count that is
  not a number, a time without its zone (times are stored in UTC), and anything shaped like a credential in the
  payload, the ids or the source (API keys of the common providers, JWTs, private keys, bearer tokens, a password in a
  connection string), without refusing ordinary hyphenated words. A tool's arguments and result are cell values; an
  error's message and a refusal's reason are agent text. The vocabulary, the classes and the field-class pairing are
  in the JSON Schema too. `make`, `timeline` (UTC time, then `seq`, each event once), `redact` (the vocabulary's classes
  decide, never an event's own labels), `session_card` → `ExperienceSession` (`dclab_core.experience_session.v1`:
  the problem as first written, its kind, turns, model requests, spend by currency, refusals, errors, outcome; the
  last stage is this studio's `final` or the main product's `terminal`). The contracts register in `CONTRACTS` when
  `dclab_core.contracts` is imported.
- `adapters.main_product_experience` (new): the main product's own append-only rows read as events, no new table on
  its side: `agent_events` with their `agent_runs` (a thread is the conversation, each `lead` run a turn of it; the
  `message` of a user or assistant message; a tool call that is not ok, or denied, with its code; a validator's
  reasons), `llm_invocations` (cost in its own currency: its gateway writes USD), `project_decision_records` (an
  untrusted rationale left out), `ml_run_events` by the main product's own stage rules (a fold or a candidate is a step
  inside a stage; `terminal` closes the run). Every recorded type is mapped or listed with the reason it is left out;
  every contract kind is produced or listed in `KINDS_MISSING`; the tables not read are in `TABLES_NOT_READ`; a column
  not recorded at the read commit fails loudly; the ids it does not store today (a visit, a request) are in
  `IDS_MISSING`.

## 0.4.0 (2026-10-13)

Package 16.15: the parts a host needs to run a forecast or a time to event in its own stages, choice and holdout
apart. The six contracts are unchanged: all still at v1.

- `forecast.holdout_origin` (new): the last origin, whose horizon dates after the gap end the data: the holdout a host
  locks first. `forecast.origin_scores` (new): each model's scores at one origin, optionally over given series only, so
  models are compared on the same forecasts; each with its MASE per series and the series it forecast.
- `forecast.backtest` changed: each score says whether the model forecast every series the seasonal naive did
  (`covers_every_series`); `best` is chosen only among those, as a model that skips the short series is scored on fewer
  forecasts.
- `forecast.covariate_check` changed: a numeric column the same on every row of a series that follows each series'
  mean of the target (|correlation| at least 0.9 across series) is kept out and listed to confirm, as a summary
  computed from the target, perhaps over future dates, would be; declared known ahead, it is kept. Pass training rows.
- `survival.split`, `survival.choose` and `survival.score` (new): `evaluate` in three steps, so the holdout is split
  first, the model chosen on the validation cut, and the holdout scored once afterwards. `evaluate` composes them and
  returns what it returned before.

## 0.3.0 (2026-10-13)

Packages 16.2, 16.9, 15.9, 18.7, 18.8, 16.3 to 16.8 and 16.10 to 16.12. The six contracts are unchanged: all still at v1.

- `decide` (new): decisions on top of a model. `review_budget` chooses the share of rows to review from the value of
  a case found and the cost of a review, on out-of-fold scores, with a bootstrap interval over rows or entities, read
  once on the holdout. `price_curve` models acceptance by price inside folds and gives the expected margin at each
  price multiple of a reference, selling or paying, with the best multiple and a bootstrap interval.
  `price_variation` refuses to draw a curve when prices were not varied: too few levels, too little spread, or prices
  set by a formula of the other columns. Every result states its assumption (16.9).
- `forecast` (new): many series forecast a horizon ahead (16.3). `backtest` cuts rolling origins with an optional gap, fits
  each model on the target up to the origin only (each origin records the last target date it read, and every forecast
  is returned with its dates and values), and compares naive, seasonal naive, a moving average, one boosted model for
  all series and a smoothing model per series by MASE and sMAPE. Intervals by horizon step come from residuals scaled by
  each series' own error; their coverage and pinball loss are measured on the last origin from the earlier ones, for
  the boosted model and the seasonal naive. `covariate_check` keeps the covariates declared known ahead and those that
  describe a series, keeps the others out, and marks a declared one that moves with the target "to confirm".
- `survival` (new): time to event with right-censoring (16.4). `kaplan_meier` (also per group; None past the longest
  follow-up), `censoring_bias` (survival at each horizon honest, with censored rows dropped, and with them counted as
  events), `duration_check` (columns that move with the duration among rows still going and rows that ended, or are
  filled only when the event happens), `censoring_check`, and `evaluate`: rows split by start day, training censored
  at the holdout's first day, a model chosen on the latest training rows, then Kaplan-Meier, Cox (ridge, Breslow) and
  discrete-time logistic and boosted hazards scored once on the latest starts by C-index, the integrated Brier score
  and Brier and time-dependent AUC at the horizons the follow-up reaches, weighted by the scored rows' own censoring;
  the chosen model is also fitted with censored rows dropped and counted as events, to show the bias.
- `replicas.subscription_lifetimes` (new): signups over two years, Weibull lifetimes, right-censored where the data
  ends, two columns counted during the follow-up, the true survival and every true lifetime in its facts (for judging).
- `ranking` (new): what to show each user next (16.5). `evaluate` reads the interactions up to the recommendation
  moment and the items created by it; it chooses a model at a validation origin one window earlier, then scores every
  model once on the window after the moment: popularity, recent popularity, matrix factorisation (dense, bounded) and
  a pointwise boosted ranker on candidates (trained on the window before an origin, its features ending before that
  window; item columns that track interactions kept out of it) by NDCG@k and recall@k (each against popularity, with a
  paired 90% bootstrap interval over users), coverage and novelty, for users with and without a history. `item_check`
  finds item columns that know counts after the moment (beyond everything the log knew then, for any event, on the raw
  or log scale) and the items created after it. `choose` never picks the popularity baseline. Relevant events may be a set.
- `replicas.shop_interactions` (new): a shop's views and purchases with category tastes, items arriving later, and an
  item column of lifetime sales.
- `segment` (new): groups in a table with no outcome (16.6). `prepare` records every preprocessing choice (log scale
  for skewed positive numbers, median fills, standardising, one-hot scaled by 1/sqrt(levels) with a missing level,
  identifiers and constants left out); `segment` refits k-means and a regularised diagonal Gaussian mixture on bootstrap
  resamples for each k, keeps a k only when its stability (adjusted Rand against the full fit, the lower end of a 90%
  interval) holds and its silhouette rises above the one the same method reaches on data with no groups (one Gaussian
  with the data's spread, a flat box over its ranges), chooses by silhouette, leaves out columns no plausible grouping
  of a first pass uses and searches again, adds an HDBSCAN density view, profiles each segment in the data's columns,
  describes it with a named outcome (numbers or two levels in words; never used to form it), and states that there is
  no ground truth.
- `replicas.customer_behaviours` (new): three planted buying behaviours, a tenth of customers following none, two
  columns that carry no behaviour, the planted labels and a later outcome in its facts (for judging).
- `uplift` (new): who responds to an action (16.7). `binary` reads a two-valued column (1/0, yes/no, true/false) or
  refuses it by name; `overlap` (out-of-fold gradient-boosted propensities, their AUC, the share inside a band that
  allows a small control arm, imbalanced columns); `wording` (effects only with randomisation the columns do not
  contradict; effects under an assumption with balanced overlap; differences between unlike arms; associations
  otherwise, said in the record); `evaluate`: a T-learner, an X-learner and a transformed-outcome uplift tree against a
  response model and random targeting, the model chosen on a validation cut of the training rows by the Qini
  coefficient, then the Qini coefficient and the AUUC on a holdout split once by arm, each with a paired 90% interval,
  and the uplift by decile; arms weighted by inverse propensity when the action was not random.
- `replicas.campaign_uplift` (new): a discount campaign, randomised or chosen by the team, a planted responsive
  segment and every row's true uplift in its facts (for judging).
- `entities` (new): several tables related by keys (16.8). `check_join` refuses a join that repeats rows, counted by
  the join itself (missing keys included), with the numbers; `snapshot_rows` makes (entity, cutoff) rows for entities
  with an event strictly before the cutoff; `window_features` counts, sums, recency and trend from events strictly
  before each row's cutoff, recording the last event read; `window_target` reads [cutoff, cutoff + horizon), leaves a
  row unknown when its horizon passes the data's end, and records the last event it read; `entity_check` keeps out
  entity columns written after a row's cutoff (later dates; numbers that follow a whole-log total or last event time,
  over the entities that have both); `label_join` joins a label table by key, only before the label's time;
  `build` and `evaluate` (trained on earlier cutoffs whose horizon ends by the latest, scored once on the latest,
  against recency; the training targets' last read reported).
- `replicas.shop_customers` (new): customers, orders, tickets and addresses, an export-day snapshot in the customer
  table, churn in the 30 days after monthly cutoffs.
- `spatial` (new): places (16.10). `project` and `blocks` (square cells in km), `morans_i` (nearest-neighbour
  autocorrelation with a permutation p-value), `correlation_range` (the distance within which values stay alike),
  `neighbourhood_counts` (fitted rows within a radius, never a row itself; a host fits it per fold, the studio's engine
  does not use it yet), `split_optimism` (random folds against folds of whole blocks). Longitudes are unwrapped across
  the antimeridian; coordinates not in degrees give no blocks.
- `analyse`: `F-places` when the rows carry coordinates and nearby targets are alike, with the block size and how much a
  random split flatters on the training rows. `plan`: a `spatial_block` split for it instead of a random split (an
  entity group or rows in time come first, with the blocks named as the risk); `validate` refuses a random split while
  F-places stands, and an advisor may not replace the blocks by a random split.
- `replicas.city_prices` (new): flat prices over a city with a smooth district field.
- `streams` (new): readings per unit over time and rare incidents (16.11). `windows` (rolling time windows up to each
  end: mean, spread, last, slope, change against the unit's own level read before the window, none without a baseline;
  no window across a gap longer than itself), `label_windows` (an incident in the horizon after the end; downtime
  dropped), `incident_metrics` (incidents caught in their horizon, never before the previous repair ended; lead time;
  alerts and false alerts per unit-day), and `evaluate`: the holdout line from the windows alone, training labels
  complete and known (a label delay) before it, every method fitted on the first part of the training period with its
  threshold set out of sample on the second for an alert budget and chosen there, the holdout read once, unseen machines
  on the same periods, injected detectors (the studio's percentile rules and ECOD), and a future check that recomputes
  the windows with every later reading changed.
- `replicas.machine_sensors` (new): machines with hourly readings, rare failures and the warning signs before them.
- `embeddings` (new): images and long text through an injected encoder (16.12). `content_key` (SHA-256 of the content,
  tagged by type: arrays and images by their values, files by their bytes; anything else refused), `Cache` (vectors by
  encoder and content, written through a temp file of its own), `encode` (the cache first; widths checked),
  `calibrate` (the near-copy threshold for an encoder, from items against slightly changed copies of them),
  `near_duplicates` (pairs across sides), `evaluate` (a logistic or ridge baseline: whole sources held out once, folds by
  source, near copies counted across the holdout, folds by source and random folds, the holdout's predictions kept),
  and two local baselines that need no download and say they are not pretrained: `HashingText` and `RandomFeatures`.
- `replicas.shapes_and_notes` (new): shapes photographed several times per scene, and tickets by authors with a few
  pasted again by another author.
- `replicas.store_demand` (new): daily units per store and product, a planned promotion known ahead, the day's rain not.
- `replicas`: `subscription_churn` (binary), `product_reviews` (text + tabular) (16.2), and `ride_pricing` (fees
  offered to couriers, varied or set by a formula, with the true best multiple) (16.9).
- `report.REPORTER` and `report.write_prose` (18.7): a model's summary above a section's lines, labelled as a model's, each
  sentence kept only when the host's check and the report's own stricter rules pass it; nothing kept without a check.
- `plan`: rows that arrive over time get a time split even when no drift is measured (DCLAB-R02); a random split only when no time orders them (18.8).
- `understand.label_coverage`: "partial" when a sentence about the labels says unmarked rows are unknown (15.9).
- `report`: the decision, when a run made one, in "Results, with their intervals", every number traced to
  `final.evidence.decision`; a requirement asking for a price or a fee maps to it.

## 0.2.0 (2026-10-12)

Everything after the first release, built in packages 17.2 to 17.8 and 18.1 to 18.3 of
`docs/guides/PRODUCT_BUILD_PLAYBOOK.md`. The six contracts are unchanged: all still at v1.

- `understand`: a description and its files' column names give a `ProblemBrief`; narrow rules that give up rather than
  guess; the problem analyst (an advisor role) may fill only unknown fields, with quoted words that support the value;
  the brief checker turns a disagreement into an open question, never a changed field (17.2, 18.2).
- `analyse`: tables, a brief and the host's training rows give `DataFindings` for binary, multiclass and regression;
  target statistics on the training rows only, measured out of fold against chance; label files, keys that inflate
  labels, leaks by name, power, recomputation, a missing value that speaks and parts that add up to the target; the
  data investigator role reads names and kinds only (17.3, 18.3).
- `replicas`: seeded, invented data with planted traps and their acceptance decisions: `delivery_fraud`,
  `ticket_routing`, `delivery_time` (15.1, 17.3).
- `plan`: a `SolutionPlan` of decisions with reasons, cited findings and the alternatives set aside; `validate` and
  `override` (a person's override stands, a model's is checked) (17.4).
- `agents` and `prompts`: a role contract (`Role`, `run_role`, `ScriptedAdvisor`); prompts as files pinned by
  `prompts/HASHES.json` and shipped in the wheel (18.1).
- `assess`: what to check after the first model, per task: the threshold from a review budget or stated costs chosen
  on out-of-fold predictions, calibration, per-class figures, intervals and their coverage (17.5).
- `review`: weaknesses from out-of-fold errors, hypotheses that cite them, ranked next experiments, and the paired
  rule that keeps a change (`adopt`) (17.6).
- `behaviour`: fold-safe behaviour features of an entity (counts, repeats, shrunk rates, distances) (15.4).
- `adapters.main_product`: every output above mapped onto DCLab main product's contracts (`ProblemSpec` content,
  `ProblemProfile`, `MetricPlan`, `HoldoutPlan`, `ValidationPlan`, `Objective`, the decision threshold,
  `ExperimentPlan` per decision point, `ExperimentReview`, `ExperimentChangeSet`), field by field, from field lists
  recorded from its code at commit `7fa23b9` (`adapters/main_product_fields.json`); a field it cannot fill is `None`
  with a note. Proposals only: the main product adopts them through its governed decision points (17.8).
- `features`: a small feature language compiled into fold-safe transformers, and the feature engineer role (18.5).
- Roles: the solution planner (`plan.plan_with`, its proposals guarded and validated, 18.4) and the critic
  (`review.critique`, each hypothesis citing a weakness its experiment addresses, 18.6).
- `report`: the solution report from the records, every number traced to its record path; Markdown and HTML, and
  PDF with the `pdf` extra (17.7).
- `challenge`: a brief read into its parts and their kinds, requirements with rubric points, and confidentiality (16.13).
- Packaging: the wheel carries the adapters' field lists and this changelog; it is built and used from a clean Python
  3.12 environment by `make core-wheel-check`.

## 0.1.0 (2026-10-12)

The first release (package 17.1).

- `contracts`: six frozen, versioned pydantic contracts (`ProblemBrief`, `DataFindings`, `SolutionPlan`, `Decision`,
  `Review`, `SolutionReport`) that refuse unknown fields and NaN and are read only with their version
  (`Versioned.read`); typed facts (stated with a quote, inferred with a reason, unknown without a value).
- `schemas`: the published JSON Schemas (`make core-schemas`) and each version's frozen shape in `schemas/baseline/`.
- `evidence`: what may be called evidence, a compact summary, never rows.
- `advisor`: the `Advisor` protocol a host implements over its own model gateway; `consult` checks the evidence and
  returns a validated answer or nothing.
- Dependencies: numpy, pandas, scikit-learn and pydantic (2.10 or later) only; Python 3.10 or later.
