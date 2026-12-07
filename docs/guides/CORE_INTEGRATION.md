# Adopting dclab_core in DCLab's main product

Package 17.8 of `docs/guides/PRODUCT_BUILD_PLAYBOOK.md`. This guide says where each `dclab_core` call goes in DCLab's
main product (github.com/Shahriyar-Moradi/DCLab), what the main product implements around it, what never crosses,
and the tests it adds on its side.

**Wiring it in is done in the main repository, as its own change, by its own process** (its ADRs, reviewers and gates).
Nothing here changes the main product, and nothing of the main product is copied into this repository: its contracts
were read with `gh` (read only) at commit `7fa23b977685634c9e103771a9a502c96830afde` (2026-10-09) and only their field
lists were recorded, in `dclab_core/adapters/main_product_fields.json`. The function and file names below are the ones
read at that commit; read them again before wiring.

## What the main product installs

- **The wheel.** `dclab-core` 0.6.0, pinned:
  `dclab-core @ git+https://github.com/Shahriyar-Moradi/Research_Development_DCLab.git@<tag or commit>#subdirectory=dclab_core`.
  It depends on numpy, pandas, scikit-learn and pydantic (2.10 or later) only, runs on Python 3.10 to 3.13, never
  imports `dclab_rnd`, never calls a model provider, never touches a database or the network. `make core-wheel-check`
  here builds it, installs it in a clean Python 3.12 with only those dependencies and runs a replica end to end
  (2026-10-13, 0.6.0: passed, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, pydantic 2.14.1; the optional pdf extra is not a direct dependency). What changed between versions
  is in `dclab_core/CHANGELOG.md`.
- **The contracts.** `ProblemBrief`, `DataFindings`, `SolutionPlan` (of `Decision`s), `Review`, `SolutionReport`:
  frozen, versioned (`dclab_core.problem_brief.v1`, ...), read only with their version (`Versioned.read`), with JSON
  Schemas in `dclab_core/schemas/`. The main product stores them as JSON beside its own records if it wants the
  reasons and citations; it does not have to.
- **The adapter.** `dclab_core.adapters.main_product` turns each output into a plain dict shaped like the main
  product's contract, field by field: `{"contract", "main_product": {repository, commit, path, version}, "status",
  "decision_point", "fields", "notes", "excluded", "about"}`. `fields` has exactly the recorded field names; a field
  the core cannot fill is `None` with a note (never a guess); values use the main product's names (`pr_auc`, not
  `average_precision`; `group_disjoint`; `StratifiedGroupKFold`; the open-ingest family portfolio).

| Function | Main product contract (file at the commit read) | Status |
|---|---|---|
| `problem_spec(brief, plan=None)` | ProblemSpec content: `_content_payload` in `apps/api/app/services/problem_spec_service.py`, `ProblemSpecCreateRequest` in `apps/api/app/domain/workspace_identity.py` | proposal (`spec.objective`) |
| `problem_profile(findings)` | `ProblemProfile` in `apps/api/app/engine/modeling/problem_profile.py` | evidence beside the host's own profile |
| `metric_plan(plan)` | `MetricPlan` in `apps/api/app/engine/modeling/metric_planner.py` | proposal (`spec.objective`) |
| `holdout_plan(plan)` | `HoldoutPlan` in `apps/api/app/engine/modeling/holdout_planner.py` | proposal (`split.strategy`) |
| `validation_plan(plan)` | `ValidationPlan` in `apps/api/app/engine/modeling/validation_planner.py` | proposal (`split.strategy`) |
| `objective(plan, brief=None)` | `Objective` in `apps/api/app/engine/modeling/objective.py` | proposal (`spec.objective`) |
| `experiment_plan(plan, brief=None, findings=None)` | `ExperimentPlan` (and `PlanSplit`) in `apps/api/app/domain/run_plans.py`, one field group per `PLAN_FIELDS` key | proposal (an `ExperimentPlanProposal` payload) |
| `decision_points(plan)` | each plan decision with its point in `REGISTRY` (`apps/api/app/agents/governance/decision_points.py`), its cap, and the translated value, or why no point takes it | proposals |
| `decision_threshold(assess_result)` | the dict of `select_decision_threshold` in `apps/api/app/engine/modeling/objective.py` (binary only) | evidence / proposal |
| `experiment_review(review)` | `ExperimentReview` in `apps/api/app/agents/classes/experiment_critic.py` | advice (`experiment.review`) |
| `experiment_changes(review)` | `ExperimentChangeSet` in `apps/api/app/domain/experiment_changes.py` | proposal (`improve.next_action`) |
| `proposals(brief, findings, plan)` | all of the above that the inputs allow | |

Every mapped value is a **proposal**: the host adopts it through its own governed decision point, where its validator
re-checks it against its own data and a person accepts it at the point's level (`split.strategy`, `spec.objective`,
`target.column` and every exclusion are capped at L1). The adapter never applies anything.

## Where each call goes

The auto-train job runs its stages in this order (`run_auto_train_job` in `apps/api/app/services/auto_train_service.py`):
`run_load_profile` → `run_target_resolution` → `run_structural_cleaning` → `run_holdout_lock` →
`run_train_only_decisions` → `run_split_plan` → `run_column_roles` → `run_preprocessing_setup` → `run_training` →
`run_persistence` → `run_finalize`. The AI-before answers travel into a run in its `plan` (an accepted
`ExperimentPlanProposal`, `apps/api/app/services/run_plan_service.py`); the worker never waits on a model.

### 1. Understand: the problem-spec service and the wizard

- **Call:** `dclab_core.understand.understand(description, {file name: column names}, advisor=...)` →
  `ProblemBrief`; then `adapters.main_product.problem_spec(brief)`.
- **Where:** a new backend read beside `POST /v1/projects/{project_id}/problem-specs` (`create_problem_spec_v1` in
  `apps/api/app/api/v1.py`, which calls `create_problem_spec` in `services/problem_spec_service.py`) that takes the
  person's description and the dataset's column names and returns the mapped fields, their notes and the brief's
  open questions. The wizard (`apps/web/lib/application/studio-wizard.ts`: steps data, target, objective, train;
  `buildSpecBody`; `NewRunWizard.tsx`) pre-fills its target and objective steps from it, shows each note beside its
  field and asks the open questions; the person submits through the existing POST, which validates the objective
  (`parse_objective`) as it does today. The lead agent's `lead.propose_problem_spec` tool can call the same read.
- **Rules kept:** the spec is the person's intent: a field the description does not state is `None` with a note, an
  inferred one says so, and a person locks the spec (`status` is not content and is never set by the adapter).
  Agent-written specs still pass `_check_agent_spec_text`. The brief's constraints travel in `constraints` under a
  free-form key `brief_constraints` (`parse_objective` keeps unknown keys); stated costs of both errors on a binary
  task become `constraints.cost_matrix`; a review capacity has no structured key and stays text for a person.

### 2. Analyse: structure before the holdout lock, the target after it

- **Before `run_holdout_lock`:** only structure may inform the split (`split.strategy` takes evidence of partition
  `metadata`). Call `dclab_core.analyse.analyse({name: frame}, target=None, brief=None)` in `run_load_profile`
  (`apps/api/app/services/auto_train/load_profile.py`, beside `profile_frame` and `quality_report`): duplicates, keys,
  constant and impossible values, repeated entities and time columns, with no target statistic. **Pass no brief
  here**: given a brief that names a target column, `analyse` reads that target, and its statistics would include the
  rows the holdout is about to take (`tests/test_core_adapters.py` checks the call above reads no target). The
  entities the brief names (`brief.entities`) are read from the brief directly. Together, this is all a split
  proposal may rest on before the lock.
- **After `run_holdout_lock`:** in `run_train_only_decisions` (`apps/api/app/services/auto_train/decisions.py`),
  beside `plan_model_development(locked_train, ...)`, call
  `analyse({name: locked_train}, target=target.column, task=target.task_type, brief=brief,
  train_index=locked_train.index)` on **the locked training partition only** (the holdout rows are not passed at all;
  `train_index` tells the core these rows are a training partition, without which it warns that target statistics
  use every row and the adapter refuses to carry them: `problem_profile` then leaves the class balance and the
  target's distribution `None`, listed under `excluded`). `problem_profile(findings)` is evidence beside the
  `ProblemProfile` the host builds there, never a replacement: record it as an event or trace. The leakage findings
  (`features.forbidden`, `features.to_confirm`) go to the `feature.leakage_suspect` cross-check beside
  `resolve_leakage_point` (cap L1: a flag for a person; keeping a column out is an exclusion, which a person decides).
- **Known limit:** dclab_core groups folds by an entity when that entity tells the target out of fold, which needs
  the target. Before the lock the core can only see that rows repeat (its entity findings are then `info`), so its
  split proposal is weaker there than in the studio. A target-reading finding after the lock that would change the
  split never re-splits the locked holdout: it becomes a finding for a person and a proposal for the next run.

### 3. Plan: the experiment planner and the investigator, as proposals through governed points

- **Call:** `dclab_core.plan.plan(brief, findings)` → `SolutionPlan`; `validate(plan, findings)` must be empty; then
  `experiment_plan(plan, brief, findings)` and `decision_points(plan)`.
- **Where:** the experiment planner agent (`apps/api/app/agents/classes/experiment_planner.py`, points
  `spec.objective`, `split.strategy`, `training.families_budget`) outputs an `ExperimentPlanProposal` whose payload is
  exactly an `ExperimentPlan`. `experiment_plan(...)["fields"]` is such a payload, from rules: it can be the planner's
  deterministic proposal (or the context the agent is given), validated by `run_plan_service` (`plan_for_request`,
  `_check`) at request time and by `plan_points` (`resolve_target_point`, `resolve_objective_point`,
  `resolve_split_point`, `resolve_families_point`, `resolve_missing_point`) at job claim. Target, metric and split are
  L1 answers: only a plan a person accepted may carry them; a split tighter than the rule's stops the run at
  `needs_input` before `run_holdout_lock`. The dataset investigator agent
  (`apps/api/app/agents/classes/dataset_investigator.py`, `target.column`, `column.missing_value_action`) sees
  column metadata only; dclab_core's `data_investigator` role reads the same partition (names, kinds, missing and
  distinct shares, never values) and its proposals are tested by code before they count.
- **What has no point (said in each decision's note):** partial labels (`labels.coverage`: the main product treats an
  unlabelled row as a negative), a label file's join key (`labels.join`: the host builds the label column before the
  upload), secondary metrics, baselines (always evaluated there), feature directions (no point builds
  entity-history features), cleaning steps (the host's structural cleaning), a review budget for the threshold.
  Families the main product does not have (positive-unlabelled bagging, anomaly detectors, rules, a quantile model)
  are named in the note, not proposed: adding a family is the main product's own change. The families are mapped
  onto the *recorded* open-ingest portfolio (`gradient_boosting` becomes xgboost, lightgbm and catboost; `ridge`
  becomes linear_regression): the host intersects the list with its own `open_ingest_families(task)` before
  submitting, because `resolve_families_point` refuses the whole answer when one family is outside it.

### 4. Review and improve: the experiment review and the improve decision points

- **After a run**, on the locked winner's **out-of-fold training predictions**:
  `dclab_core.assess.assess(task, y_oof, p_oof, y_test, p_test, budget=..., costs=..., partial_labels=...)` (the
  three from `assess.threshold_inputs(plan_dict, rows, days)`, whose `note` says when a stated policy could not be
  used; `y_test`/`p_test` are the host's one final evaluation, read only after the threshold is chosen) and `dclab_core.review.review(task, y_oof, p_oof, metric=..., frame=train_frame, cap=..., entities=...)`.
- `decision_threshold(result)` shapes the binary threshold like `select_decision_threshold`'s record: evidence beside
  the host's own threshold, or, for a review budget, a proposal a person records as a chosen operating point
  (`operating_point_service.choose_operating_point`). Its holdout figures never cross (`excluded`).
- `experiment_review(review)` is advice for the experiment critic (`experiment.review`, AI-after, cap L1,
  `ExperimentReviewProposal`): weaknesses as findings with their statements; `verdict`, `cv_metrics` and `confidence`
  are left to the critic and a person (the critic's validator accepts only checks recorded on the reviewed run, so the
  host records the weaknesses as checks first).
- `experiment_changes(review)` is an `ExperimentChangeSet` for `improve.next_action` (cap L1). Only experiments with a
  change kind there cross (class weights); a median loss, a log target, clipping to the training range, entity
  history and merging tiny classes are named with why not. At the commit read, the improve loop (ADR 0007,
  `app/services/improve/`) was proposed and not built; until it is, a person starts a branch with the change set. The
  core's `review.adopt` (a change is kept only if its paired gain over the same folds beats the margin and the
  one-sided 90% t bound) should be compared with ADR 0007's comparison rule before either is used for the other.

### 5. The technical report

`build_technical_run_report` (`apps/api/app/services/technical_run_report.py`), called by `run_finalize`
(`apps/api/app/services/auto_train/finalize.py`) and stored with the run, is where the core's record goes: the brief,
the findings with their implications, the plan's decisions with reasons and the alternatives set aside, the
assessment's parts that have no contract (calibration, per-class figures, intervals and their coverage: listed by name
in `decision_threshold(...)["excluded"]["report_only"]`), and the limits (partial labels make every precision a lower
bound). `engine/reporting/report.py` (`render_markdown`) can render a section from them. dclab_core's own
`SolutionReport` (17.7) is not built yet; when it is, it gets its mapping here in the same package.

## The Advisor to implement over the main product's gateway

dclab_core asks a model only through an `Advisor` the host passes (`dclab_core/advisor.py`):
`ask(purpose: str, evidence: Mapping) -> Mapping | None`. `None` means the deterministic path, which always works; a
failure or an invalid answer is treated as no answer and reported to `on_error`. The roles are
`dclab_core.agents.roles()`: `problem_analyst` and `brief_checker` (understand), `data_investigator` (analyse).

The main product implements it once over `GatewayService.complete(db, CompletionRequest(...))`
(`apps/api/app/agents/gateway/service.py`, `contract.py`):

- **Prompt:** `dclab_core.prompts.text(purpose)` is the system prompt, the evidence (already checked to be a compact
  summary) the input. The prompts ship in the wheel and are pinned by `dclab_core/prompts/HASHES.json` (the first 16
  hex characters of each file's SHA-256). The main product's prompt releases (`apps/api/app/agents/prompt_releases.py`)
  expect `app/agents/prompts/<agent_key>/v<N>.md` and `v<N>.schema.json` with the full SHA-256 as `prompt_digest`: the
  release for a dclab_core role should be made from the installed wheel's file (and its digest checked against
  `HASHES.json`), not from an edited copy, so both products send the words that were measured (18.2, 18.3). The output
  schema of each role is the host's to write for now (the core validates answers with its parse functions); a
  published schema per role is an open item for the core.
- **Request:** a `CompletionRequest` with its required fields: `agent_role`, the role as `agent_key`, the purpose,
  `prompt_release_id` (the release made from the wheel's prompt file), `output_schema` (the host's pydantic model of
  the role's answer), `max_output_tokens`, a `budget` reservation (`GatewayService.reserve`) and the project for
  attribution; plus the decision point it serves (`target.column` or `spec.objective` for the analyst,
  `feature.leakage_suspect` for the investigator), `max_data_class="metadata"` and `outcome_scope="none"`. Commit
  before calling and hold no row locks (the gateway's caller contract).
- **Answer:** `response.output.model_dump()` when `response.ok`; `None` on any `Refusal` (the gateway has already
  written its ledger row). Never raise into the core.
- **Off:** with AI off (the gateway's switches), pass no advisor: outputs are identical to the rules'.

## What never crosses

- **Rows.** No DataFrame, array, long list or table of records reaches an advisor or a finding (`dclab_core.evidence`,
  checked before anything leaves). The adapter's outputs are aggregates, names and decisions.
- **The holdout.** Only the locked training partition enters `analyse` and `review`; `assess` chooses on out-of-fold
  training predictions and reads the holdout once, after the choice, as the host's one final evaluation; the
  adapter never carries a holdout figure into a field.
- **Secrets and credentials.** The core holds none and asks for none; the gateway owns keys and redaction.
- **The main product's code.** It is not copied here and the core never imports it; only its field lists, with the
  commit read.
- **Confidential data.** A replica is invented data; nothing of a person's confidential file is ever a replica or a
  test fixture.

## The tests the main product adds on its side

1. **Holdout isolation.** A spy on every dclab_core call in the auto-train stages asserts that no row index of the
   locked holdout reaches `analyse`, `review` or the choice side of `assess`; permuting the holdout labels changes no
   core output before the final evaluation; the target-free `analyse` before the lock is called with `target=None`.
2. **The mapping against the real models.** `ProblemSpecCreateRequest.model_validate` on `problem_spec(...)["fields"]`
   (with a status; `constraints` and `success_criteria` stay under `PROBLEM_SPEC_JSON_MAX_BYTES`, which the adapter
  checks), `ExperimentPlan.model_validate` on `experiment_plan(...)["fields"]` without the `None` fields,
   `HoldoutPlan.from_dict` and `ValidationPlan.from_dict` on theirs, `parse_objective` on the objective,
   `ExperimentChangeSet.model_validate` on the change set, and a drift test that compares the dataclass and model
   fields with `dclab_core.adapters.main_product.recorded()`: when either side changes a contract, the test names the
   field (then this repository records the new commit and moves the adapter).
3. **Governance.** Each proposal goes through `resolve_plan_point` and its ceilings like the agents' answers; an
   `applied` (L2) plan carrying an L1 answer is refused; an AI-off golden run with no advisor equals the rules.
4. **The benchmark harness.** `benchmarks/harness` (`run.py`, `compare.py`, `tasks.py`; `apps/api/tests/test_benchmark_harness.py`)
   gets an arm where the core's proposals are accepted, compared with the rule-only arm on the same pinned tasks by
   `compare.py`'s tolerance, plus the core's replicas (`dclab_core.replicas`: `delivery_fraud`, `ticket_routing`,
   `delivery_time`) with their acceptance decisions, run against the pinned wheel.
5. **The pin.** The lock file pins the wheel by commit or tag; upgrading it reads `CHANGELOG.md` and reruns 1 to 4.

## Experience: the record of a session (19.1)

The main product adds no table. `dclab_core.adapters.main_product_experience.events(agent_events=..., runs=...,
invocations=..., decisions=..., run_events=...)` reads its rows (plain dicts with the recorded column names) as
`ExperienceEvent`s; `dclab_core.experience.timeline`, `session_card` and `redact` then run on them as they do here.
Where it goes there: a read-only service next to the harness recorder that loads one thread's or one project's rows
and returns the timeline. What its side of 19.2 adds: the request id stored on `agent_events` and
`execution_requests` (additive columns), and the auth session id as the visit. Whether any of it is ever exported for
training is the owner's decision (its ADR 0008); `redact` keeps only what a use allows.

## Consent at write time (23.1)

Every `ExperienceEvent` (v8 since 23.11; v3 added the stamp) and `DecisionRecord` (v2) carries `consent`: the level the record was written under,
`operate` (kept to run the product, for support and audit; never leaves), `improve` or `train`
(`dclab_core.consent.level_of` on the workspace's and the project's switches). An export keeps a record only when its
stamp allows the use (`dclab_core.consent.exportable`) and the switches allow it now, so a later opt-in never
re-labels what was written before it; `consent.changed` events keep the history of the switches with the notice
version shown. Where it goes there: the adapter's `events(..., consent=)` takes the level the host reads from its
workspace settings (`CONSENT_MISSING` says it has none on its rows today); its side adds a `consent_level` column to
the tables it exports from (additive) and stamps it from the same rule when a row is written. A row mapped without a
level is `operate`.

## Sign-in and session events (23.3)

The kinds `auth.sign_in`, `auth.sign_in_failed`, `auth.sign_out`, `auth.session_expired`, `auth.token_created`,
`auth.token_revoked`, `auth.workspace_switched` and `auth.role_changed` are the contract, with
`dclab_core.experience.hash_user_agent` (sixteen hex characters) and `truncate_ip` (the address without its last
part); a token's name is the person's words (`person_text`), everything else meta; never a token, a password or a raw
address. Where it goes there: the sign-in service writes `auth.sign_in` and `auth.sign_in_failed` (a reason code, the
method), the session store writes sign-out and expiry once, the token service its create and revoke, the membership
service the role change with who made it; the rows live in its `auth_events` table (the document's package 2) and the
adapter maps them once that table is in the field lists (`KINDS_MISSING` names each until then).

## The browser's events (23.2)

The kinds `ui.page_viewed`, `ui.action`, `ui.upload_started`, `ui.upload_finished` and `ui.error_shown` are the
contract; `dclab_core.experience.ui_payload(kind, payload)` keeps only each kind's fields and refuses any value that is
not a route, an element's id or data name, a code or a count, so a form's contents, a query string or a message cannot
enter. Where it goes there: the web app batches them (twenty at a time or every two seconds, and on page hide) to a
route of its own under the signed-in person's session, which runs `ui_payload` and writes them with the request's
trace id; a signed-out page sends nothing. The adapter does not read them (`KINDS_MISSING`): they are rows that
route writes. Whether business users' pages are captured is decision D4 of the plan (route and action level, never
contents, is the proposal).

## The conformance gate, and what stays the main product's own (23.12)

`dclab_core.adapters.conformance.problems()` is the gate every package of phase 1 and 2 passes: every contract of the library has
an adapter (`CONTRACT_ADAPTERS`: five read the main product's rows into the library's record, five map the library's contract out
to the main product's own, such as a `ProblemSpec` proposal; `FROM_ROWS` says which) or says why it has none (a library output the
host stores or renders; a value is an existing `module:function` or a reason that starts with "library output"); every event kind is produced by an adapter or listed in `main_product_experience.KINDS_MISSING` with a
reason; every decision point has a name in the main product (`Point.main_product`), is read as one of its decision record types
(`main_product_ledger.DECISION_TYPE_POINTS`) or has a reason in `POINTS_NOT_MAPPED`; every id
of the record is filled or listed in `IDS_MISSING`; and the tables the adapters read are still in the field lists read at the
pinned commit (`main_product_fields.json`, commit `7fa23b9`). The studio's `tests/test_conformance.py` runs it and fails when a
package adds a contract, a kind, a point or an id without a mapping or a reason; the main product's repository runs the same
function in its own tests, and again after it re-reads its commit (the field lists are then refreshed and the lists above shrink).

What each package leaves to that repository, from the owner's integration plan (A.9 of the capture plan): its `auth_events`
table and one audit row per governed action (23.3); `feedback` and `error_events` tables and their routes (23.4, 23.6); the web
app's sender of the UI events (23.2); a `consent_level` column on its event tables (23.1); `trace_id`, `span_id` and `episode_id`
columns on `agent_events`, `llm_invocations`, `ml_run_events`, `project_decision_records` and `data_access_events`, and the
`traceparent` header on its edge (23.11); a per-column sensitivity class on `dataset_columns` (23.7); its own schedule for the
dataset builders and the rebuild after a deletion (23.10); the content vault with per-workspace keys and OpenTelemetry. None of
these is a change to the library: each is read through an adapter once the column exists and the field lists name it.

## Trace ids for a collector (23.11)

`dclab_core.tracing` reads and writes the W3C `traceparent` (`00-<trace id>-<parent span id>-<flags>`: 32 and 16 lower-case hex
characters) and derives a trace id from a request id (`trace_id_for`: the id itself when it already is 32 hex characters, else
the first 32 of its SHA-256, so one request id is always one trace). `Ids` carries `trace`, `span` and `parent_span` beside
`request`. Where it goes there: the edge accepts a `traceparent` (or derives the trace from `X-Request-ID`), binds the trace
and a span for the request, answers with a `traceparent` naming its span, and writes the ids on every event and log line; a job
carries the trace and the request's span and runs in a span of its own; a model request, an agent step and a tool call are
spans inside whatever ran. Here that is `observe.span`, the middleware in `agentic/server.py`, `jobs/worker._acting`, the gateway
and `experience/hooks.from_trace`; the log lines carry `trace_id`, `span_id` and `parent_span_id`, so an OpenTelemetry
collector joins them without a change. The records are read by trace (`trace=` on the log, the finder, `/api/experience/search`,
`search --trace`; PostgreSQL has an indexed `trace_id` column, migration 0019). The main product's rows with a request id are
stamped by `main_product_experience.with_trace(events, request_of)`.

## The lake's shape (23.10)

`dclab_core.datasets.episodes(events, records, text=…)` and `model_calls(events)` build two sets from exported events
(`consent.export_events` here; `main_product_experience.events` with the host's own redaction there) and the ledger's decision
records. An **episode** is a turn: from a person's message to the next, with the project's events of the same window joined by
the project id; its numbers (model calls, tokens, steps, moves, errors) are counts and sums of the events listed in
`event_ids`, its decisions are the records in the window, and without `text=True` it has no free text at all (the improve level).
A **model call** is one `model.request` whose prompt or reply the host kept (never a purpose that was shown cell values), joined
to its check (`model.checked`, same model request id) and to the feedback on the chat message that request produced. Every
`DatasetManifest` (v4) names `scrubber` (`redact.VERSION`), the builder's `commit` and its `files`. `columnar.write_parquet`
writes the same rows as columns (`pip install "dclab-core[parquet]"`; nested values as JSON text). Where it goes there: its
nightly job calls the builders over its adapted events, and a deletion marks the sets stale so the next run rebuilds them;
here `datasets.sweep_due` does both (the worker calls it every minute: stale after a deletion, else once a day where a switch
is on; `DCLAB_DATASETS_NIGHTLY=0` turns it off).

## Steps inside a stage (23.8)

`dclab_core.steps` records what a run did, one `Step` at a time: `with collect() as log:` around a run and `with step(name,
kind, params=…, shape_in=…, fold=…) as s: … s.out(shape=…, metric=…, value=…, produced=array)` around each action (a cleaning
action, a transform, a fold, a fit, a prediction, a metric). Nothing is recorded, and nothing costs, when no `collect()` is
active, so library code calls `step()` freely. `digest_of` hashes at most the first 5000 rows and 200 columns of what a step
produced, rounded to six decimals, so a faithful rerun gives the same digest and a table's values are never kept.
`RunRecord` (v2) carries `steps`; `lineage.compare(original, rerun)` returns `same_steps` and the first step that
differs; `steps.compare` does the same for two lists. Where it goes there: its pipeline code wraps the same actions; its
`ml_run_events` fold and candidate rows already are steps, and `main_product_experience.steps_from_run_events(rows)` reads them
that way (no digest: it keeps none). A recipe is one `transform` step here (its imputation and encoding are inside it, not
separate steps), a metric step's digest is that of its value, and a digest reads a bounded sample (six decimals) plus a checksum of the whole
array, so a change past the sample still moves it. The events `pipeline.step_started` and `pipeline.step_finished` carry each step under
its run's id so a collector can follow a stage while it runs.

## The catalog and the standard questions (23.9)

`dclab_core.catalog.build(emitted_by)` is the contract-derived half of a data catalog: every event kind with the class of
each field, what never leaves, the level an export needs, the decision points and the contracts with their versions. A host
adds where each kind is emitted, its tables and its retention and renders a page; here `python -m dclab_rnd.data_catalog`
writes `docs/DATA_CATALOG.md` and `docs/data_catalog.json` and `--check` (in `make rd-gates`) fails when they drift, so a
new kind, point, audit kind, builder or table cannot be added without being described. `dclab_core.queries` holds the
nine questions support and the owner ask most (what happened in a request, a project's story, where checks refuse most,
failed model calls, overridden decisions, whether approved ones turned out well, spend per week, what is ready for
training, what a deletion removes) as functions over lists of events, records, labels and outcomes: feed them
`main_product_experience.events(...)` and the ledger adapter's records and the answers are the same. A request id opens as
a timeline: the host filters events by `ids.request` (indexed here as `request_id`).

## Column sensitivity (23.7)

`dclab_core.sensitivity.classify(name, values)` gives a column one of `restricted` (a secret, a card number found by the
Luhn check, a national id's or an IBAN's shape), `pii` (an e-mail, a phone number, a name, an address, a date of birth,
an IP address), `sensitive` (health, religion, ethnicity, orientation, politics, income) or `none`, from the tokens of
its name (a count, a flag or a rate about such data is not that data: `email_opens`, `has_phone`) and the shape of up to
200 of its values, with the rule in words and never a value. `strip(doc, class)` removes what carries a column's values
from any description of it: examples, category names, prefixes and shapes for all three classes, and the distribution
(quantiles, histogram, time range, shares) for `restricted` and `pii`. `ColumnCard` carries `sensitivity` and
`sensitivity_why` (the data card is v3; v1 and v2 read as v3), and `data.analysed` carries the column-to-class map.
Where it goes there: the main product is expected to keep a per-column class (`dataset_columns.sensitivity_class`), but no
`dataset_*` table is in the field lists read at the pinned commit, so the mapping is not written and its names are unverified
(`main_product_experience.FIELDS_MISSING`, and a test that fails when the lists gain the table). Until 23.12 reads it, a host
runs `classify` over a table's columns where it profiles one, keeps the rule that a column that is not `none` reaches a model by
name only, and brings an older stored profile or card up with `upgrade_column` / `upgrade_card` (what `DataCard.read` does for a
v1 or v2 card).

## Feedback of every kind, tied to a version (23.6)

`dclab_core.feedback.check(body)` turns a request into the `feedback.given` payload: a `kind` (`thumbs`, `rating` with a
score of 1 to 5, `correction`, `edited_output` with the reply as the person would have it, `override` of a decision, a
proposal or a step), the target as `<kind>:<id>` (answer, message, step, proposal, decision, note or report) and a
reason; `verdict(feedback)` reads the feedback on one message for a training example (an edit is the reply, a thumb
down ends the example, a thumb up marks it). The host resolves the `version` of what was judged: here the release
(`core-<version>/prompts-<digest>`) stamped on the `chat.agent` event that carries the message's id, so a thumb is
tied to the prompts and rules that wrote it. `datasets.conversations` uses the verdicts as the label. Where it goes
there: the web app's buttons post to a route of its own that runs `check` and stamps the version of the message it
finds; `adapters.main_product_experience.feedback_events(project_decision_records rows)` maps a person's accept, reject
and revert of a proposal onto the same kind, so both products' feedback reads alike.

## Outcomes linked to decisions (23.5)

`dclab_core.outcomes.Outcome` (v1) is how a decision turned out: the record it follows, the metric, its value and
interval, the reference it was expected to meet, how it was observed (`holdout`, `promotion`, `business`) and the
verdict `judge(value, reference, higher_is_better)` gives (`well` when the number holds its reference within a
tolerance, `badly` otherwise, `unknown` without a reference). `join(records, outcomes)` gives the current outcome per
decision and `by_point` the counts the Decisions tab shows. Where it goes there: `adapters.main_product_outcomes
.from_experiment(row, decisions, metric, reference=…)` maps an `experiments` row's `result` onto the decisions whose
`experiment_id` is that run; a `model_versions` promotion is mapped once the field lists carry that table
(`FIELDS_MISSING`). The rows belong in a table of their own beside `project_decision_records` (append-only, deleted with
the project), and the decision export carries them as `outcomes` beside `labels`, without a person's note; an outcome is never a label.

## Errors with fingerprints (23.4)

`dclab_core.errors.from_exception(exc)` gives a caught exception its `code` (the type), its `frame` (the innermost
frame inside our own code, `module:function`) and a twelve-character `fingerprint` of the two, so the same failure is
one group wherever its message differs and nothing of a message, a path or a value enters it; a host passes its own
package prefixes (`own=("app", ...)`), or the fingerprint rests on the type alone. `error.raised` carries
`fingerprint`, `frame` and `status`, `stage.failed` carries `fingerprint` and `frame` (all meta). Where it goes there:
the exception handler of the API and the job runner call `from_exception` where they catch, and write the event under
the request's and the job's ids; a rate-limit refusal is an `error.raised` with `status` 429 and the limit's kind as
`where`. The grouping (the last days by fingerprint: count, first and last, the frame, up to three request ids) is a
query of the host's own event table; `dclab_rnd.experience.finder.errors` is the reference.

## The problem card (20.1)

`dclab_core.card.problem_card(brief, words=..., data=...)` returns a `ProblemCard`: the brief, the family, the label
situation, the questions still open (blocking or not) and `ready` with `blocking` reasons. Where it goes there: after
`understand` in the problem-spec flow; the card's `brief` maps onto `ProblemSpec` as before
(`adapters.main_product.problem_spec(card.brief)`); `family` is a proposal at its `spec.objective` decision point and
`outcome` at `target.column`; a spec is locked (`problem_spec_locked`) only from a ready card, and `blocking` is what
its assistant asks next.

## Lineage: where every number comes from (19.5)

The main product adds no table here either. `dclab_core.adapters.main_product_lineage` reads its `experiments`,
`pipeline_stage_runs` and `agent_runs` rows as `RunRecord`s (`dclab_core.lineage`): what a run read (dataset and split
plan ids, config, seed, an agent's context, policy and tool-catalog digests), its parameters, its numbers by path, its
duration and its code (`git_commit`, the runtime, the prompt release). `events(..., experiments=..., stage_runs=...)`
adds each finished run to the session record as `run.recorded` (event contract v2; v1 events still read). Where it goes
there: the technical run report (`services/technical_run_report.py`) can cite, for each number, the run and
`RunRecord.fingerprint`; a rerun of an experiment is checked with `lineage.compare` (same inputs, same code, same
number). What it cannot fill from these tables is listed in `INPUTS_MISSING` (the dataset version's hash, the problem
spec's lock), never guessed.

## The decision ledger (19.6)

`dclab_core.ledger.DecisionRecord` is one decision at a point (`POINTS`: the main product's governed points and Jev's
purposes among them), in a state of bands with no table value, with every answer and the value used;
`DecisionLabel` says what was right (benchmark, blind, measured, user_decision_exposed). The main product adds no
table: `adapters.main_product_ledger.from_semantic_answer(row)` reads a `semantic_decision_answers` row as a record and
its label, and `to_semantic_answer(record, ...)` writes a record back as that row's content, so a decision model
trained in this studio (Part 11) answers there through the same columns, as another answerer beside Jev, shadow first
and promoted only through its own R3 gates. `from_decision_record` reads `project_decision_records` at their points.
What its side adds for 19.7: the state itself (the bands its caller already builds for Jev, kept beside the digest).

## A decision model of this studio in the main product's R3 (22.7)

`adapters.main_product_r3` gives a DCLab answerer (a fitted classifier, `answerers.ClassifierAnswerer`) the shape the
main product's R3 run calls: `R3Answerer(model)(release, cases)` returns one `({"value": ...}, confidence)` per case (a
yes or no as the probability of yes, a choice as its label with its confidence, None when it does not answer), reading
each case's state as the main product sends it for the purpose (`project`: its release's subject and context fields).
Where it goes there: beside `ai_off`, `ScriptedAnswerer` and `port_answerer` in `r3_evaluation_service.py`, as the
answerer of an R3 run with a `dclab:<name>@<version>` candidate; promotion stays its own R3 gates (blind labels, level
caps). What its side changes before any row is written: a classifier makes no model call, and
`semantic_decision_answers.llm_invocation_id` is NOT NULL, so its answer rows need an invocation row of their own or
that column relaxed (ADR 0008). `run` reads an R3-shaped run here (by partition and label source, the ai_off
ablation, the digests as its report's) and `answer_rows` / `label_rows` write its rows' content;
`dclab_rnd.consent.export_main_product` is the only way labelled decisions leave this studio for it (the `train`
consent, Jev purposes only, its label format; DCLab's `measured` labels stay here). `make decision-r3` runs the reading
on generated cases.


## The problem map (24.1)

`dclab_core.problem_map.ProblemMap` (v1) is a problem as parts, sub-problems and how they combine. Each part has its question, unit
and moment; each sub-problem is shaped like a problem card (a family from `bands.FAMILIES`, the label situation, an outcome, what it
needs of the data by name, what it reads of the others, `predict_rank` and `known_rank` for when); a composition is ordered steps
(sequence, fusion, gate, budget), each on sub-problems and the outputs of earlier steps, with the key that joins two units. A small
problem is a map with one part and one sub-problem. `decompose(words, parts=...)` draws a map by rules (an explicit brief with parts
becomes the map's parts; a fraud problem, a routing asked as a team and then an urgency have templates; anything else is one part) and
`validate(map)` judges any map, whoever drew it, and returns every issue in words: an outcome read before it is known is a leak, a
read across units says its key, no cycle, a composition built in order that leaves nothing solved out, a stale fingerprint, the size.
The constructor checks shape, `validate` meaning: a missing unit or moment is a question for the map reviewer (24.2), not an error.

Where it goes there: the main product states one problem per `ProblemSpec` and relates no two.
`adapters.main_product_problem_map.problem_specs(map)` gives one `ProblemSpec` proposal per sub-problem (the task type where it has
one, a reason where it has none, `multiclass` kept) with the sub-problem's place in the map in `constraints["dclab_problem_map"]` (a
free-form key, as `brief_constraints` is) and the composition once; a map that is not sound maps onto nothing. What its side adds:
somewhere to keep the map beside the specs (a document on the project) and, for the composition to run, a pipeline that takes one
project's predictions as another's input (24.5). Whether the main product's `parse_objective` keeps the key was not read at the pinned
commit (the field list names no limit on it): its side checks it when it adopts the package.

## The understanding agents (24.2)

Three roles read what the person means, each in the pattern every role of the library follows (evidence of names and short lines, never a
value; a typed output behind a validator; the rules as the fallback; a prompt file pinned by its hash). The host implements
`dclab_core.advisor.Advisor` over its own gateway, sends `prompts.text(purpose)` as the system prompt and the evidence as the user message, and
the same roles run with the same words. `decomposer` draws a `ProblemMap` from the person's words: every part quotes them or names a rule
template, a unit and a moment are kept only as their words, and a map that `validate` refuses is dropped whole for the rules'. `map_reviewer`
asks what the map leaves unsaid, as questions that rest on the words, the map or the data card; a model's question never blocks (the rules'
do). `data_need` says which table and columns each sub-problem needs; a name the data card does not hold is dropped, and
`mapping.coverage` finds what the tables lack, in code. The rules alone are `problem_map.decompose`, `mapping.review_rules` and
`mapping.fill_needs`. A person changes a map with `add_part`, `remove_part` and `merge_parts`, each refused with the validator's reasons.

Where it goes there: the coordinator's walk gains the state `map` (`coordinator.situation`: `draw_map`, then `confirm_map` when the problem
has several parts; a host that draws no map leaves `Facts.map_size` at 'single' and is not held by it). Its assistant shows the map as the big
picture of the problem with the reviewer's questions; an edit is a move through the validator and a decision at `map.edit` (the drawing is
`map.size`), neither of which has a governed point of that name there (`conformance.POINTS_NOT_MAPPED` says so). A model serves a role only
after a sealed measurement against the rules (`dclab_rnd.agent_eval.complex`: 14 dev and 14 sealed problems, the gate `map_gate_v1`); the
measurement runs through the same `Advisor`, so the main product can run its own. What its side adds: somewhere to keep the map and its
confirmation on the project or its draft (a document), and the build gate (a problem of several parts is built from a map a person confirmed).
`adapters.main_product_problem_map.problem_specs` gives the confirmed map as one `ProblemSpec` proposal per sub-problem.

## The solution router (24.3)

`dclab_core.solutions` is the catalogue of approaches and the rules that route a sub-problem of a map to them. Each of its 16 entries serves one or
more of the 12 families and says what it needs (labels, a binary or many-class or numeric outcome, a long-text column, two columns of place, a time
column, an entity column, several tables, a treatment, a duration, a budget step) and which research track measured it; the entries are the studio's
problem kinds by key, and `review_budgeted` (the scores of other parts fused and cut to a team's budget) is the one that is a composition, not a model.
`route(sub, data_card, map, detected=)` judges every need of every approach for the family as met, unmet or unknown (never guessed: no data card or
no named outcome is unknown), ranks the approaches with none refuted first, chooses the first, and lists the others with what blocks them. A single
problem keeps the kind the host's own detection found. The role `solution_router` may choose among the candidates (a choice outside the catalogue or
one the data card refutes is refused, and a single problem is never asked). `Route` v1 is the stored record.

Where it goes there: the host passes its detected kind for a single problem and a data card of its tables (`datacard.card_of`); the route is a proposal
at the point `solution.route` (the main product has no governed point of that name: `conformance.POINTS_NOT_MAPPED` says so), kept by
`adapters.main_product_problem_map.problem_specs(map, routes=)` in each sub-problem's free-form place. What its side adds: the approach choice screen
(Home shows each part's approach with the others and what blocks them) and, for its own runs, the mapping from an approach to its model families.

## The solution map (24.4)

`dclab_core.solution_map.SolutionMap` (v1) is the problem map answered. It has a block per sub-problem (the approach the router chose, the solution workflow
(20.6) of that leaf and the split it uses), the composition's steps (a sequence, a fusion of scores on a key, a gate, a budget) and a last step that scores the
composed result, and one holdout design for the whole. The rules it holds: every leaf splits on the same keys and the same moment; in a map of several parts no
leaf scores the holdout on its own (each hands its predictions to the composition); the composition's last step reads the holdout once and nothing is chosen on it
(the fusion's weights, a gate's threshold and the budget's cut are chosen on validation before). `validate(map, problem_map)` refuses a leaf split by time beside one
split at random, a leaf that scores the holdout itself, a composition that reads the holdout early or twice, a workflow that does not hold and a step on what
nothing made. A part with no approach is a blocker the map names, not an unsound map. `split_for(data_card)` draws the one split from the card's entities and time.

Where it goes there: the one holdout is a `HoldoutPlan` proposal for every project of the programme
(`adapters.main_product_problem_map.holdout_plan`; its planner has no verified holdout for time and entity together and answers 'unsupported', so a person
decides). Each block's workflow maps as the plan's decisions do (`DECISIONS`), and the approach is a proposal in the sub-problem's place in the map. What its side
adds: the page that draws the solution beside the problem with each block linked to its part, and the run of the composition (24.5).

## The programme (24.5)

`dclab_core.programme.Programme` (v1) is a solution map run. It has a leaf for every block (what each chose on the validation rows, what it read, how many rows it used; names,
counts and scores, never a value of a row), the composition chosen on validation and, once, the holdout result: the composed score, every leaf's, and the composed score minus the
best leaf's, each with an interval from a bootstrap over clusters of rows (rows of one biker or one account move together). The best leaf it must beat is the one that did best
alone on *validation*, taken among every leaf that ran, never the one that did best on the holdout.

The rules it holds. No leaf scores the holdout: each predicts it for the composition. A leaf that reads another leaf's score reads it from the same protocol (fit on `fit`, judge
on `validation`; refit on `train`, predict the `holdout`), and a model learns a confirmed case only from the day it was confirmed. The split follows the design: a design that names
a moment is refused when the table cannot give days, never answered by a random split. The composition is chosen among every leaf alone and the ways to combine them, a tie to the
simpler one, so a combination that does not help is not chosen. `open_issues` keeps the holdout closed until every leaf that was to run has run, the composition rests on at least
five confirmed cases and nothing has read it before. A leaf that cannot run (no confirmed case, no table of accounts, an approach with no runner) is blocked with the reason and stays
a blocker until a person drops it with a reason; a drop is refused once any programme read the holdout, and `replan` carries that count by the split design, because the holdout is
the same rows whatever the routes. The host owns the rest of the rules: a second read of the holdout is a person's written decision and an agent's never; a replay or an export is
refused when anything the run read (the tables, the labels, the budget, the columns kept out) has changed; a table cannot be attached while the programme runs.

Where it goes there: each leaf that runs is an `ExperimentPlan` proposal with the programme's one split (`adapters.main_product_problem_map.programme_experiments`; a split by time
and entity together has no `PlanSplit` there and is left to a person). The main product has nothing that relates experiments, so the composition, the budget cut and the one read of
the holdout stay in the programme document its side keeps; its runs must not let a leaf score the holdout the programme shares. What its side adds: the store of programmes, the run
of the leaves as its own experiments, and the pipeline and code export of the composition. The report is `programme.report` (a `SolutionReport` whose numbers trace to the
programme document), and `programme.markdown` is the plain version.


## The fraud programme's replica and its acceptance (24.6)

`dclab_core.replicas.fraud_programme` is invented data shaped like the owner's complex example: rides, a table of accounts (phones and devices) and a partial, biased list of confirmed cases
with the date each was confirmed. Fake delivery marks are visible in the ride itself; fake orders come in rings of linked accounts and are visible only in the accounts table; some are both;
a family's shared phone, a short delivery next door and a cancelled ride are the honest look-alikes; a team can review 2% of the rides. Its `truth` (which rides were planted) is for tests only.
The acceptance (`tests/test_fraud_programme_acceptance.py`) is a case the main product's side can run against the library it adopts: on three seeds the first sentence becomes four parts, each is
routed to the right approach, the solution has one split and no leaf scores the holdout, no identifier or coordinate reaches a leaf, the composition beats the best leaf with its interval above
zero, and the holdout is read once. The written person that walks the same path through Home (`dclab_rnd/agent_eval/journeys/programme.py`) is this studio's.

## The capture of phase 2 (24.7)

A problem of several parts leaves, in the record a host keeps for the library, what was decided about it. Events (`experience_event` v9): `problem.mapped` when a map is drawn (its fingerprint,
size, the families of its sub-problems), `problem.part_changed` when a person adds, removes, merges, confirms or drops (and why, as person text), `solution.routed` for each sub-problem's
approach (with the candidates and the ones the data or the map refuted), `solution.composed` when the composition is chosen on validation and `programme.built` with the programme's numbers.
Decisions (`ledger`): `map.size`, `map.edit` and `solution.route` from phase 2's first packages, and `solution.compose`, whose measured label (`holdout_vs_best_leaf`) says whether the choice held
up on the holdout. Sets (`datasets`): `problem_maps` and `routes`, built only under the train consent, text redacted as every export, codes and counts for the routes.

Where it goes there: the main product has no map of parts, no routed approach as a row and no composition, so the five kinds are listed in `main_product_experience.KINDS_MISSING` with their
reasons and `solution.compose` in `conformance.POINTS_NOT_MAPPED`; the host that adopts the packages records the events where it draws the map, edits it, routes and runs the programme (the
payloads are in `experience.KINDS`), and builds the two sets with `datasets.problem_maps` and `datasets.routes` over items it assembles (the maps, the edits, the routes, the programme's
outcome). A route is recorded again when the tables change it; a programme's drop of a leaf is a `problem.part_changed`.

## Measurement and switch-on (24.8)

The roles of phase 2 (the decomposer, the map reviewer, the data-need agent and the solution router) are the library's; whether a model serves them is the host's decision, and the
library's rule for it is the one every role here follows: a model serves a role only after a measurement fixed before it ran, on people it was not tuned on, showed it right on at
least as many people as the rules and over the bar. The measurement is `dclab_rnd/agent_eval` in this studio: the decomposer against the rules on 28 written briefs (`complex`, the
sealed 14 run once), and the programme journeys (`journeys/programme.py`: six dev people, ten sealed people written by an agent that was given only the files' columns, the format and
the vocabulary), each person played from the first sentence to the one read of the holdout, or to the reason it stays closed, with two arms on the same people (the rules, and the
roles served by the model). Its parts and its bar are in code (`GATE`); a part that does not apply is not scored; a run needs a euro cap and a priced model, and an arm no model
answered is refused rather than scored against the rules.

Where it goes there: the main product can run the same people against the library it adopts (the sealed file and its hash are plain files; the journeys' `expect` is the vocabulary of
`solutions.CATALOGUE` and `bands.FAMILIES`), and keeps its own switch. In this studio the result of 2026-10-16 is that the decomposer passed its brief gate and the roles arm of the
journeys did not (2 of 10 against a bar of 85%), so `draft.map.roles_passed()` is false and the rules serve; the rules arm itself was also under the bar (2 of 10), and the misses are
listed as open work in the plan.


## The twin: the system and an AI-first agent on one step (25.1)

`dclab_core.twin` is the record of two approaches answering one step on one input: the system (rules, roles, validators) and an AI-first agent (a model solving the step its own
way). A `TwinStep` carries the input's fingerprint on the step and on both answers, so a difference is a difference of approach; `compare` gives each field's `Difference`, `judge`
the verdict against a truth (planted, a person's pick, measured, a label), and `effectiveness` a `TwinMatrix`: per step, each arm's accuracy with its interval, the agreement, the
cost and time, and the mode the evidence recommends by `twin_rule_v1` (software; software reviewed by the AI; the AI checked by the software; the AI; undecided below 10 judged
steps), fixed in the library before any run.

Where it goes there: the main product already has twin steps without the name. `semantic_decision_answers` keeps the rule's answer and Jev's on one question digest, and a label
row says which was right; `adapters.main_product_twin.twin_steps(rows, session)` reads them as `decision:<point>` steps (the rule the system arm, Jev the AI-first arm with its
model and release as the answerer), so `effectiveness` gives the main product the same matrix per governed point. What its rows do not hold (Jev's reasons, the cost, which is in
`llm_invocations`) is empty, never guessed (`NOT_MAPPED`). Running a second agent beside its own steps is that repository's change; the contract and the rule are the library's.

## Twin runs: the current system and Claude on one problem (25.2)

This package is the studio's: `dclab_rnd/twin` runs one problem in two lanes at once (the current system, and Claude as an AI-first agent with the same tools and validator),
each a workspace folder of its own, and writes the comparison as `dclab_core.twin` steps judged against the truth a blind seed plants. Nothing new enters the library. Where it goes
there: the main product can run the same comparison on its own projects, with its pipeline as the system lane and its agent loop as the AI-first lane, and hand each pair of answers
to `twin.step` with the fingerprint of what each lane was given; its own rule-and-Jev pairs already become twin steps through `adapters.main_product_twin` (25.1).

## The expert's record (25.3)

`dclab_core.expert.ExpertTrace` is how an AI-first agent, asked to act as a machine-learning expert, writes down its reading of a problem: the problem, its type, the data, the
exploration, the preparation, the problem's workflow, the algorithms, the evaluation and the solution's workflow, with the changes from version to version and the evidence behind
each. `read` takes a model's parsed answer and never refuses (what is missing is in `problems`); `workflow_problems` checks the workflow on the principles of
`solution_workflow`; `intents` puts its decisions on the ledger's points; `twin_steps` sets a version beside the system's answers. The prompt the studio uses is
`dclab_rnd/prompts/ai_first_expert.md`.

Where it goes there: the main product's agent can be asked for the same record before it acts on a project (through its own gateway, with the Advisor it implements), and keep it
beside its `ExperimentPlan`; `intents` gives the decisions at its governed points through the ledger's names (`POINTS[...].main_product`), so each sits beside the rule's and Jev's
on the same question. No row of the main product maps onto a trace (`CONTRACT_ADAPTERS` says so).

## Claude beside the system on Home, live (25.4)

The studio's: while its Home agent talks with a person, Claude, as the expert of 25.3, answers each Home step from the same conversation and data
in a thread of its own, behind the owner's switch and caps, and each pair of answers is a `dclab_core.twin` step in the twin folder. Where it goes
there: the main product's assistant can run the same arm beside its own wizard through its gateway, with the expert prompt and the twin step as the
record; the steps it writes are read by `twin.effectiveness` exactly as here.

## Side by side on Home, and the understanding panel (25.5)

The studio's page: Claude's lane beside the conversation, the differences per step with the person's pick (a twin step's `person_pick` truth), and
the understanding panel where the person corrects any field in their own words through the draft guard. Where it goes there: the pick is the
library's `Truth(source="person_pick")`; the main product's own page records it on its steps the same way, so its matrix and this studio's agree.

## A twin run from a project (25.6)

The studio's: a project's page starts a twin run of 25.2 and 25.3 as a job, both lanes on the project's table, and shows the comparison and the
expert's story; nothing of the project changes. Where it goes there: the main product can offer the same button on a project, with its pipeline as
one lane and its agent as the other, and keep each pair of answers as a twin step.

## The twin's training sets (25.7)

`dclab_core.datasets.twin_sets` builds, from twin steps and expert records, the sets of phase 3: every step (`twin.steps`), the preference pairs a
truth decided (`twin.preferences`), the expert's records with what became of them (`twin.expert`), and the teacher rows, one set per use
(`twin.teacher.workflow`: routing, scoring and choosing the next move inside the product; `twin.teacher.technical`: a column's role, a leak, the
split, the metric, the family), each with the rule's answer, the teacher's (Claude's) and the truth, and the state the rule decided on when a
ledger record was written before the step (`TEACHER_POINTS` maps a step's field to its point). Where it goes there: its own twin steps and its
`semantic_decision_answers` (through `adapters.main_product_twin`) feed the same builder; the teacher sets are the material for its decision
models of either kind, and a teacher's answer is never a label there either.

## Budgets: a person's month and a draft's Claude (25.10)

The studio's: a person's monthly model limit (15 by default, the owner's own per person), a draft's Claude budget raised within that room, each
change audited and in the session record. Where it goes there: the main product has its own per-person and per-workspace quotas; the rule worth
keeping is that a raise is bounded by the person's room this month and recorded with who, before and after.

## Trusted testers on their own machines (25.11)

The studio's: a tester's local workspace records everything, `make share` sends what changed (and the tables they agree to) to the owner's private
records repository, `make collect` rebuilds each tester's workspace on the owner's side, where the evaluation and the datasets read it. Where it goes
there: the main product serves its users from its own servers and keeps their records there; the rule worth keeping is the bundle with its manifest
(each file's SHA-256, checked before it is applied, never a path outside the person's folder) and the agreement per table.

## Live fixes: Claude's refusal, its thinking, the lane's state (25.12)

The studio's: the expert prompt asks for a solution design (not for a written record of how the model thinks, which
Claude refused), every thinking request asks for a summarized display, a refusal is said as declined, and the lane's
state is kept on the session. Where it goes there: any Claude call the main product makes should map
`stop_reason: "refusal"` to a visible state rather than an empty answer, and ask for `display: "summarized"` when it
keeps the reasoning; measured roles answer without thinking inside their call caps.

## Home that builds: "build it" to a running agent, the data reachable, a fuller EDA (25.13)

The studio's: "build it" (typed, the button, or the Home agent's `build_solution` tool on the person's word) accepts
the audit's proposal, checks the build's blockers, builds the project and hands it to the agent that plans, runs and
checks each stage; a blocker comes back with the step that clears it (confirm the map, bring data). Every table is a
CSV download and a page of rows for the person; the analysis shows every column; the data stage adds the outcome by
category or band of each input, on the training rows only. Where it goes there: the main product's chat should treat
"build" as an action through its own governed run path (never around its validator), and its EDA of outcome against
inputs should read only the rows its locked split leaves for training (`engine.outcome_by_feature` is the rule).

## The training lake (26.1, 26.2, 27.1, 27.3)

The library's: `dclab_core.lake`, the record shapes every DCLab model trains from (`DecisionSample`, `TrainingExample`, `GoldManifest`)
and the rules a gold set passes (`gold_problems`: one split per group, sealed rows only sealed, a teacher model's answer only in
`eval_only`, no holdout key). Where it goes there: the main product's `semantic_decision_answers` and agent records become
`DecisionSample` rows through `adapters/main_product_ledger` (its decision records) and the same builders, under its own consent
levels; its own public-table and synthetic sources may feed the same shapes. Training stays outside both products: the gold sets
and their manifests are what a training run reads.

## Decision models for the workflow (26.3)

The library's: `dclab_core.workflow_labels`, how a workflow decision is labelled from what a written case says is true (the family,
ready to build, the next question, the route of a sub-problem), and the reasons the other workflow points get no classifier; the
classifiers themselves are `decision_models.train` and `decision_gate.verdict`, as for the column points. Where it goes there: the main
product's governed workflow points (its `semantic_decision_answers` of a workflow kind, read through `adapters/main_product_ledger`)
can be labelled the same way from its own written acceptance cases; its R3 answerer (`adapters/main_product_r3`) serves a workflow
classifier like a column one, in shadow until it passes its own sealed gate. The studio's runner (`dclab_rnd/workflow_models.py`) and
its sealed journeys stay here.

## A company's own decision models (26.7)

The library's: `dclab_core.own_models.tune`, a decision point's own model for one company, stacked on DCLab's base classifier (its
answer read as features, never changed), chosen and calibrated by `decision_models.train` on folds grouped by the company's
projects, and judged by `decision_gate.verdict` on its own sealed projects. Where it goes there: the main product's tenant
exports its labelled `semantic_decision_answers` (through `adapters/main_product_ledger`) in the decision sets' shape, the tuned
model is the tenant's R3 answerer (`adapters/main_product_r3`) behind its own routing, in shadow first. The studio's runner
(`dclab_rnd/own_models.py`, `make own-models`) keeps every row in the workspace folder.

## Cleaning and reasoning for training data (27.5, 27.9)

The library's: `dclab_core.clean` (pure states, personal data, near duplicates, evaluation rows, quality, dataset cards) and
`dclab_core.reasoning` (a verified trace from an example's own inputs to its answer, rejected when it states a number or a column
the example does not hold, written as the `<think>` block). Where it goes there: any training set the main product builds from its
records passes the same cleaning before it leaves, and its reasoning traces are built by the same rules from its own records, never
from a model's text.

## Images in the engine (26.8)

The library's: `dclab_core.embeddings.pixel_columns` and `images_of` (an image table's rows as images, in pixel order),
`RandomFeatures` centred by `Centred` on the training images (a local baseline, not pretrained), `Pixels` for near copies, and
`calibrate(..., sources=)`. Where it goes there: the main product's image datasets (a table of pixel columns, or files it turns into
one) are split by their source (a scene, a camera, a patient) with `split`, encoded and scored with `choose` and `score`, and their
near copies across the split reported with `near_duplicates` on `Pixels` vectors; a pretrained encoder is its own injected
`Encoder` when weights are on its machines.

**Its decision points (26.8, dclab-core 0.65.0).** `dclab_core.image_decisions.rule_decisions(images, sources, labels, threshold=,
task=, totals=)` answers `image.near_copy`, `image.label_suspect` and `image.flip_safe` on the images it is given: the main product
gives its training images only, after its split, and writes each answer as a `DecisionRecord` of the point (subject `project`, the key
the rows' positions), with `totals` (counted before any cap) in what a person reads. A number label is asked about near copies only.
The three points have no name in the main product's `semantic_decision_answers` (`adapters.conformance.POINTS_NOT_MAPPED`): they are
read there as decision events until it governs them. `image_decisions.decide(replica, ...)` and the shapes replica's traps
(`shapes(..., reshot=, mislabel=, arrows=)`) build the benchmark sets (`make decisions-gen ARGS=--images`).


## Invented tables for an in-context tabular model (26.6b)

The library's: `dclab_core.priors.sample(seed, prior=None)` (one classification table from a random causal model, random trees or
a noisy linear model, the same table from the same seed) and `learnable(table)`. Where it goes there: nowhere in the main product's
request path; it is a data generator. A team that pretrains or evaluates an in-context tabular model calls it with its own seeds,
or reads DCLab's corpus (`make priors`, `lake/bronze/priors/priors_v1/`); `params.effects_shown` marks the tables whose shown
features include the outcome's effects, for a team that wants none.

## The first three modifiers (30.11, dclab-core 0.79.0)

The library's: `dclab_core.modifiers` (`Facts`, `detect`, `PARTS`). Where it goes there: the main product's dataset profiling
can fill `Facts` from its training rows, show each detected modifier with its reason before training, and apply the ones above
their threshold to its `split.strategy` and `spec.objective` decision points; each answer is a ledger decision on the points
`modifier.*` (this studio's names; the main product has none of its own yet).

## Recipes: a kind plus modifiers (30.10, dclab-core 0.78.0)

The library's: `dclab_core.recipes` (`RecipePart`, `ResolvedRecipe`, `resolve`). Where it goes there: the main product's task
kinds and its expansion pack can each be read as a part (its fields from the kind's own defaults), and its training plan can
record the resolved recipe beside its choices, so every run says which part made each choice and why; its `task.kind`,
`split.strategy` and `training.families_budget` decision points read their values from the recipe's choices.

## Pattern cards and their evaluation (30.8, dclab-core 0.77.0)

The library's: `dclab_core.business_examples.practice_recall`. Where it goes there: the main product can measure its own
examples the same way (practice questions kept out of the index, each expected to find its own example); the owner's eleven
patterns themselves live in the studio's knowledge folder (`dclab_rnd/knowledge/retail_interview_patterns.json`) and reach the
main product as business examples, read through `for_model` like any other.

## The retail returns replica (30.9, dclab-core 0.76.0)

The library's: `dclab_core.replicas.retail_returns`. Where it goes there: the main product's acceptance cases for fraud and
anomaly detection can run on it as they run on the other replicas; its `facts` say what a careful solution decides (the split,
the columns to keep out, the labels to evaluate on, the metric, the review capacity).

## An outcome named but left open, asked once more (28.7, dclab-core 0.74.0)

The library's: `dclab_core.conversation.outcome_again(card, answers, columns, asked)` and `named_columns`. Where it goes
there: wherever the main product's understanding conversation would stop on an unsettled outcome after asking it once,
ask this narrower question with the named columns as choices first; its answer reads as any outcome answer
(`read_answer("outcome", ...)`).

## Business examples (30.5, dclab-core 0.73.0; v2 in 30.7, 0.75.0)

The library's: `dclab_core.business_examples` (`BusinessExample` v1, `search`, `brief`). Where it goes there: the main
product's understanding and planning agents can be given the closest examples to a person's words as context (what to
ask, which trap to look for, which split), once its own measurement shows it helps; every example says where it comes from. v2 (30.7):
only `for_model(examples)` may fill a model's context (a `rules_only` example, such as an owner's private solution, never
does), and an example carries its general pattern, practice questions and the recipe it maps to, which the main product's
planner can read as it reads its own templates.

## A team's walks as training data (28.9, dclab-core 0.70.0)

The library's: `dclab_core.datasets.team_walks` (one example per hand-off: the board before, the node and what it did, the
board after, a family per node) and `DatasetManifest` v7. Where it goes there: once the main product's agents keep a board
per run (28.2's section), its dataset build turns each run's hand-offs into these rows under the same consent as its other
sets, a run in which a model answered kept for evaluation only.

## The auditor before a holdout (28.5, dclab-core 0.69.0)

The library's: `dclab_core.auditor` (`screen`, `AuditVerdict` v1, `verdict`): the columns a solution would read, each alone
against the confirmed cases on the training rows only, a column that separates them almost perfectly named a leak suspect
with its score; the verdict says pass, send back or stop. Where it goes there: the main product's experiment runs the
screen on its train partition before its holdout is scored, shows the suspects to the person, records each column's
answer and the person's decision on its leakage decision point, and reads the holdout only after the person has decided.

## The understanding critic (28.4, dclab-core 0.68.0)

The library's: `dclab_core.understanding_critic` (`concerns`, the role `UNDERSTANDING_CRITIC`, `critique`): the problem card read
against the data card before a solution is drawn, each concern a card field and a question for the person, never an edit of
the card; a model's concern kept only when it names card fields and the tables' own columns. Where it goes there: the main
product's agent asks the critic once its brief is confirmed and before it plans, puts each concern to the person as one more
question (one at a time, a field never twice, at most `ROUNDS` rounds) and, when concerns stand after them, asks the person
whether to go on, recording the decision.

## The store's shapes (32.1, dclab-core 0.98.0)

The library's: `dclab_core.store`, the shapes of everything kept for training (a kept source, a normalised record with
its provenance, the examples of eight model types, a curator's choice, a set's manifest), and `dclab_core.store_rules`,
a capture rule per task with `check`, which flags what a record lacks and never drops it. Where it goes there: when the
main product trains its own models on its records, it writes the same example shapes (a `DecisionExample` from its
`semantic_decision_answers`, a `ChatExample` from its agent runs with their reasoning labelled), so a set built there
and a set built here are one corpus; its capture points are checked by the same rules. Its storage stays its own.

## Ask the workspace (30.21, dclab-core 0.97.0)

The library's: `dclab_core.workspace_chat`, a typed `Computation` run by pandas on one table, its result `masked` before a
model reads it, and `ungrounded`, the answer's numbers no computation returned. Where it goes there: the main product's
workspace chat (its BI assistant over a workspace's datasets) gives its model the tools to list tables, describe columns
(kind, missing share, distinct count, never a value) and compute, runs the loop behind its LLM gateway with its per-person
and per-workspace limits, refuses an answer whose numbers fail `ungrounded`, never offers a private project's table, and
keeps every exchange whole in its audit trail. A personal column (its column sensitivity, 23.7) is never a group.

## Department agents (30.22, dclab-core 0.97.0)

The library's: `dclab_core.department_agent`, a `Policy` (typed actions, hard limits, the approval amount, the level), every
proposal checked by `Agent.consider` before anything is applied, each `Step` logged with the value before and undone
exactly, and levels earned from a `TrackRecord`. Where it goes there: an agent of the main product that would change a
business value (a price, a limit) holds its policy beside its governed decision points; its level is the routing level of
its point (shadow, flag, act with a check, act) and moves only by `level_for` on the person's judgments, recorded in its
ledger; an applied step's undo is its rollback. Nothing acts on a real system from this library: the host applies.

## One data foundation (30.23, dclab-core 0.97.0)

The library's: `dclab_core.foundation`, a `TableEntry` per table (owner, keys, date column, checks run with their results),
`as_of` (a table as it was on a date, never a later row) and `resolve` (the same entity across systems linked by the
matching kind, with the pair F1 and its interval). Where it goes there: its data catalog (23.9) stores each dataset's
entry and shows a failed check on it; a project built on several connected systems reads them `as_of` its cutoff, and a
customer view across systems is a matching project whose links it stores with their measurement, never merged blindly.

## Delivering many projects (30.24, dclab-core 0.97.0)

The library's: `dclab_core.triage`, a `Request` scored on value, readiness, effort and risk with a reason each, `choose`
(K of N, never one without its success number, what they reuse said) and `retire` (a project with no use for a period).
Where it goes there: its portfolio page fills the requests from the problem cards and the workspace's tables, shows the
chosen and why to the person who decides, and reads use from its outcomes (23.5) to flag a project to retire; the choice
stays the person's.

## The knowledge the roles read (30.18, dclab-core 0.95.0)

The library's: `examples=` on `mapping.draw`, `solutions.route_with` and `review.critique`, the closest business examples as
advice in the roles' evidence. Where it goes there: the main product's knowledge base (its own `BusinessExample` records,
`for_model` keeping a private one out) is searched with the person's words and the lines passed to its decomposer, router
and critic only once its own measurement says the roles do better with them (here, the programme journeys' sealed arm,
`examples_passed`), behind a switch it controls.

## Why did this number change (30.20, dclab-core 0.94.0)

The library's: `dclab_core.metric_change`, a question about a number answered from a `SemanticLayer` (approved metrics,
dimensions, factorizations, what is not held) by tested templates run as bound SQL, with the factors that moved it, where,
an action, the query, its tables and dates, or a refusal with what is missing. Where it goes there: the main product's
conversational analytics (its BI chat over a workspace's connected tables) keeps a semantic layer per workspace, approved
by its analysts, and asks `ask` with its own `Advisor` behind its LLM gateway (the `metric_question` prompt: the model
chooses a template and fills it, never writes SQL); the template's SQL is run where the main product's warehouse is
(SQLite here: the same statements, parameters bound), and every answer is stored with its choice, what the rules and the
model each read, its queries and its coverage. Its ProblemSpec has no kind for a question about a number: the adapter
would return the answer beside it, as for the other kinds it lacks.

## The screening cascade (30.17, dclab-core 0.93.0)

The library's: `dclab_core.cascade.run`, a day's rows screened by a wide net (rules, link checks, the anomaly detector),
a queue of the team's capacity with a random audit sample, the confirmed labels fed back into a supervised model, and
recall per stage estimated from the audit (`capacity.audit_recall`, its interval now bounding what the unreviewed rows may
hold). Where it goes there: the main product's review queue for a rare-event project (its alerts and the people who
confirm them) calls `run` with its own `review` (the confirmations as they arrive), its capacity and audit size, and its
case summary through its LLM gateway as `summarize` (advisory, off for a project marked private, kept whole in its
audit trail); it stores the stages' recall estimates and each queued case's risk and reasons with the run, never a
table's row. Its ProblemSpec's review capacity is the K here.

## The matching kind (30.16, dclab-core 0.92.0)

The library's: `dclab_core.matching`, records matched pair by pair with a record and every record it matches on one side
of the split, blocking measured, the exact rule and the single best field as the baselines, the model chosen on
validation records and the holdout read once; the router's `pairs_table` precondition. Where it goes there: the main
product's data foundation (its connectors and catalog) is where duplicate customers or products across systems appear;
its pipeline runs a matching step with `matching.setup` on the two tables and the reviewed pairs, `validate` on the
validation records and `score` once, and stores the chosen model's name, threshold, blocking and fields with the pipeline
version (no row of the tables). Its ProblemSpec has no task kind for pairs: the adapter would return the spec with the
pair metrics beside it, as for the other kinds it lacks.

## The Workflow Run and G4 (30.15, dclab-core 0.91.0)

The library's: `workflow_run.STEPS`, the framework's twelve fixed steps, and `WorkflowRun` v1 (each step's status, check
and the record path of its evidence; a step a host does not have is missing, never assumed done); `GateResult` v1, any
gate's verdict with the phase a failure sends the work back to; `g4` on one run's facts (the holdout read once, the folds
explaining the holdout, nothing too good, the brief's bar, a rule, a monitoring plan). `calibration.fit` chooses and fits
a calibrator on out-of-fold scores only; `monitoring.plan` keeps the training rows' bins and the alert lines and
`monitor(plan, new_rows, scores)` reads a batch against them. Where it goes there: the main product's experiment and
pipeline runs have the steps' evidence in their own tables, so a host maps each of its stages onto `STEPS` (a field list
read at one commit, as the other adapters do) and stores G4 beside the experiment; its model registry stores the
`Calibrator` with the model and serves the calibrated probability beside the score; its deployment writes the
`MonitoringPlan` with the model artifact and runs `monitor` on each scored batch, alerting on `status == "alert"`. The
ledger point `workflow.g4` has no governed decision point there yet (`POINTS_NOT_MAPPED`).

## The Solution Brief and G3 (30.14, dclab-core 0.90.0)

The library's: `SolutionBrief` v1 says what will be built and how it is judged before anything is trained: the approach
level on the ladder (a rule, a template, classical ML, a small model, a frontier model) with why the simpler rungs fail,
the recipe, the baselines, the validation, the success bar (an absolute target or a factor or margin against a named
baseline, with guards), the decision rule, the features kept out, the risks and the alternatives. `fill` drafts one by
rules, `problems` is G3 (no bar, no baseline or no alternative refuses it), `sign` freezes the bar at a person's signature
(`fingerprint`: an edit unsigns it) and `judge` reads the holdout once against it: met, not met, or cannot be judged with
why. Where it goes there: the main product's Objective has a metric and constraints but no bar, so nothing maps onto it
yet (conformance: library output); its spec page should draft the brief after the spec is locked, show G3's problems,
sign it with the spec (D3 here: a signed brief covers the holdout approval), store the verdict beside the experiment's
holdout metrics, and never let a bar change after the read (a new bar needs a new holdout). The same version adds
`coordinator.Facts.open_field` and the step `ask`: a host whose agent is a model sets it to its plan's next field never
asked (while questions are left), and the machine asks it before the build; the main product's coordinator, if it adopts
the machine, fills it from its own question list.

## Problem Card v2 and the fit verdict (30.13, dclab-core 0.89.0)

The library's: `ProblemCard` v2 carries the owner's framework fields (the decision and who owns it, the error costs, the
capacity as K a period, the success numbers, today's baseline, the horizon), each filled or an open field with who can
answer it, never blocking; `DataCard` v4 adds each column's "known at prediction time" and the modifiers the rows show;
`meet.fit` gives G2's three verdicts, with card edits a person accepts or the missing data named. Where it goes there: the
main product's ProblemSpec has no field for most v2 fields, so `adapters/main_product.problem_card` returns them beside
the spec (`card_v2`) and the capacity as a free-form `constraints.review_capacity`; its spec page should show the open
fields with their owners, and its "lock the spec" step should read the fit verdict (lock only on fits, or on fits with
changes once a person accepted them). A stored v1 card and a v3 data card read as the new versions.

## Labels of unequal worth and a team's capacity (30.12, dclab-core 0.88.0)

The library's: `dclab_core.capacity` judges a screening model as a team of K a period works it (the queue, the K-th score
of an average period, precision at K on confirmed labels, recall estimated only from rows reviewed at random within their
stratum and period) and finds the rule behind a noisy source's labels; `modifiers` gains `noisy_labels` and
`review_capacity`; `recipes.certify` gives a part its level from its runs. Where it goes there: the main product's
screening flows (a review queue, an alert budget) should read precision at K and the audit's recall from these functions,
and its label provenance (a rule's flags, an analyst's verdict) should become a label-source column that `noisy_labels`
reads; its R3 promotion of a model trained on such labels should judge it on confirmed labels only. Nothing there calls
them today, and no part is certified yet (the artifact criterion waits for 30.15).

## A committee of answerers (29.16, dclab-core 0.87.0)

The library's: `dclab_core.committee.Committee` answers a decision by a vote of answerers (a rule, a classifier, another
model), each weighted by its measured accuracy on the point (`weight`), its version the fingerprint of its members and
weights. Where it goes there: the main product's R3 could register a committee as one more `Answerer` through
`adapters/main_product_r3.py` once a committee passes a sealed exam better than its best member; on the six table points
here it did not (CMT-001 to CMT-006), so nothing there should route to one yet.

## Truths from a public table's declarations (29.15, dclab-core 0.87.0)

The library's: `dclab_core.declared` reads a public dataset's declarations as decision truths (the row identifier, only in
a dataset that declares one; each column's role from its declared type; the outcome's task from its type and the values
the data holds) and says where a declaration is no truth (an outcome declared numeric with two values, a type that names
no task, an ignored column). Where it goes there: if the main product builds homework for its decision models from public
catalogs, its labels should come from these functions; the states stay each repository's own (here `datacard.card_of`'s
bands). Nothing there calls it today. Here, the real-table sets (`real_homework`) use it; the lake's own OpenML samples
(26.2) still keep their first reading (every dataset's columns for identifiers, the declared levels for the task), so one
table's truth can differ between the lake's gold and `real_v1` until the lake is rebuilt on these functions.

## Labels asked for, kept apart from estimates (29.11, dclab-core 0.85.0)

The library's: `dclab_core.active.select_mixed` orders decisions for a person to label (the least sure and a random one in
turn), and `split_labels` keeps a label chosen that way out of any estimate (a blind label without a sampling weight).
Where it goes there: the main product's labelling queue may offer the order as a person's choice, never its default; its
R3 gates already read only labels with known weights, and the adapter's unweighted blind labels (`BLIND_WEIGHT_NOTE`) are
the same kind: training data, never an estimate.

## A person's answer where a student disagrees (29.10, dclab-core 0.84.0)

The library's: `DecisionLabel` v5 `shown` and `effective_label` reading it: a label from a person who saw the rule's answer
and a student's counts whichever they chose, and may only demote. Where it goes there: where the main product shows a
person its rule's answer beside a model's, its exposed label should name both (`shown`), and R3's promotion gates should
leave such labels out, as this studio's measurement does; `adapters/main_product_ledger.py` reads its labels without
`shown` today (an empty list: the 19.8 rule), so carrying it across is that repository's change.

## One language model for every decision point (29.9, dclab-core 0.83.0)

The library's: `dclab_core.decision_export.normalize` reads any decision row (a workflow decision's too) in one shape,
`chat`/`tabular`/`typed` write it, and `answerers.ModelAnswerer` asks a model any point through the `decision_answer`
prompt (a state of bands, counts and codes); `answerers.compare(..., accepted=)` scores a decision whose truth is several
answers. Where it goes there: the main product's Jev purposes are the typed questions (`typed`), so a tuned model of the
owner's answers its governed decision points through the same request it was trained on; each point is compared with
its rule before it serves, as this studio's `decision_model_compare` does per point.

## Labels measured on validation, only where it tells the options apart (29.3, dclab-core 0.82.0)

The library's: `dclab_core.measured.clear_best(options, higher_is_better)`: among a choice's measured options (each `id`,
`mean`, `std`, and `eligible: false` for one the rule may not choose), the option ahead of every other by more than their
combined fold spread, in the metric's own direction, or None. A host writes it as a `measured` label (`DecisionLabel` v4,
evidence `validation_clear_best`) on the decision the rule made among those options: right where the rule chose it,
wrong where it chose another; inside the noise, nothing. Where it goes there: the main product's experiment selection and
model comparison record their candidates' validation means and spreads; a label from this function on its
`model.family`-like points (`adapters/main_product_ledger.py`) is the same truth this studio writes. The holdout never
labels a tuning here: that needs the default scored on the same holdout read, a call on the holdout-once rule.

## The second opinion on the problem's family (28.6, dclab-core 0.81.0)

The library's: `dclab_core.second_opinion` (`Opinion` v1, `judge_family(reader, rules)`): where a host reads a problem's family
twice (a model's reading of the person's words, and its rules on the words and the data) and the two differ, the person is
asked to choose, once, with both readings as the choices; their choice is the family they stated; agreement, or a single
reading, asks nothing. Where it goes there: the main product reads a problem with one reader today, so nothing changes until
it has two; it then records each verdict on its `problem.family` decision point with both answers and the person's choice
(`adapters/main_product_ledger.py`), and turns the pattern on only where it measured better on its own conversations
(this studio's measurement: `evidence/campaigns/orchestra_v1/`).

## The understanding critic's questions in the records (28.4, dclab-core 0.80.0)

The library's: `experience_event.v11`, whose `chat.agent` carries `question_source` (meta: `critic` when the understanding
critic sent a card field back to the person; v10 events read as v11), and `datasets.conversations`, whose examples list the
critic's turns (`critic`: the turn and the field; the person's answer is the turn after it). Where it goes there: the main
product's clarification messages map onto `chat.agent` as before (`adapters/main_product_experience.py`); when it has a critic
of its own, its question rows set `question_source`, and its conversation sets then hold the critic's questions and the
answers as examples of their own. Nothing to change until then: the field is optional.

## A team of agents: the board, the hand-offs, the record (28.2, dclab-core 0.67.0)

The library's: `dclab_core.orchestra.Board` v1 (what a team knows at one moment: the problem in names and codes, the tables as
counted, the map's parts with their routes and workflow step names, open questions, blockers, spend, hand-offs, interrupts and
the ledger ids of its decisions), `Handoff`, `Interrupt` (a question, a confirmation, an approval), `TeamRecord` v1 (a walk node
by node), `advance(board, node, what, at, **changes)` (the next board, validated, its hand-off recorded) and
`values_in(board, values)` (where a board would hold a table's value); the experience kinds `team.handoff`, `team.interrupt` and `team.recorded`
(`experience_event.v10`). Where it goes there: the main product's agent runs keep a board per run in the same shape whatever
orchestrates them (its own loop or a graph), write each hand-off and pause as an experience event, and refuse a board that holds
a value of the run's tables; the boards and records are the trajectories its solver model is trained on.

## Homework for table-level choices (29.2, dclab-core 0.66.0)

The library's: `dclab_core.benchgen2` (`task_table`, `split_table`, `cases_table`, `dirty_table`: seeded invented tables with the
outcome's kind, the split, a list of known cases and each column's cleaning step planted, traps included) and the state fields
`integer_valued`, `date_columns`, `id_columns`, `repeat_share`, `key_unique`, `reason_like`, `status_constant`,
`name_says_cases`. Where it goes there: the main product's own rules for these choices answer the same tables, and the sets it
builds from them train and examine its decision models exactly as the studio's do.

## The prediction and outcome log (34.9, dclab-core 0.106.0)

The library's: `dclab_core.serving.PredictionRecord` v1 (one row scored: model id and version, batch and position, the row's
key as a salted hash, the score, the class by index, the decision as a code, the threshold, the time) and `OutcomeRecord` v1
(a key's true outcome, coded as the model predicts it, when it became known and when it was recorded); `key_hash`,
`new_key`, `code_outcome`, `read_log` and `join`. The studio's exported scoring service is the working reference: it logs
every `/predict` and `/predict/csv` row to `predictions.jsonl`, takes `POST /outcome` into `outcomes.jsonl`
(`dclab_rnd/studio/service_template/serve_log.py`), and a test scores a batch, posts its outcomes and joins the two logs by key.

Where it goes there: the main product runs customer models, so it writes the records itself. Its scoring path writes one
`PredictionRecord` per row it scores, in the same transaction as the response or on a queue that cannot lose it; model id
and version are its model registry's ids. The key is `key_hash(customer_row_key, secret)` with a secret per workspace kept
in its secret store (never in the record, never in a log line); a request with no row key gets `new_key()` back with each
prediction. Outcomes arrive where its customers report them (an API, a file drop, a connector's sync) and become
`OutcomeRecord`s through `code_outcome` with the model's own labels; a value that is neither label is refused, never read
as a negative. It stores both as rows of two append-only tables (the record's fields as columns, `schema_version` kept),
indexed by `(model_id, key)` and by time, under the workspace's retention and consent rules like its other records; it
never adds a column for an input value. `join` (or the same SQL: the latest outcome per key, the delay from scoring to
knowing) is what monitoring with outcomes (34.10) and a retrain (34.11) read. No table of the main product maps onto these
records at the commit read, so `conformance` lists them as library output.

## Would more rows help? (34.13, dclab-core 0.107.0)

The library's: `dclab_core.data_value.learning_curve` and its record `DataValue` v1. It takes the training rows' labels, their
folds and an injected `fit_predict(fit_rows, valid_rows)` (the host's own trainer, fitted inside each fold), cuts each fold's fit
rows to 25, 50, 75 and 100 % (whole groups for a grouped split, the latest rows for a timed one, within each class otherwise),
scores the cuts on the same validation rows, and returns the score at each size with a 90 % interval (validation rows, groups or
blocks of time and the repeats resampled, every size on the same draw), the last step's gain with its interval, the answer
(`likely_help`, `unlikely_help`, `cannot_tell`, rule `data_value_rule_v1`) with its assumption, and the same per segment where
the out-of-fold errors concentrate. It refuses a fold that names a row past the training rows it was given: the holdout never
enters. The ledger point is `data.more_rows` (technical, a project's, a choice of the three answers). The studio's reference is
`dclab_rnd/studio/data_value.py` (`POST /api/projects/{id}/data-value`, a job; the project's `data_value` field).

Where it goes there: a project's training run, after its model is chosen, passes its training folds and a `fit_predict` that
calls its own trainer with the chosen configuration; the result is stored beside the experiment (the record as JSON,
`schema_version` kept) and shown where the person decides whether to collect or label more rows. A segment names a column's
level of the customer's table, so it stays in the project's record under the project's access rules and never enters a
decision state or an exported event. The answer becomes a `semantic_decision_answers`-style row only when the main product
adds a governed point for it; until then `conformance` lists `data.more_rows` as this studio's point.

## Decisions on top of a model (34.1 to 34.4, dclab-core 0.105.0 to 0.109.0)

The library's: `dclab_core.decide`. A host states what acting on a row is worth and costs as a `DecisionSpec` v1 (a value
per case or a row's value column, a cost per action, a false alarm's and a miss's cost, a capacity as a share or per day)
and passes its own out-of-fold scores; nothing is fitted by the library except a bootstrap.

- `choose_operating_point(y_oof, score_oof, spec, ...)`: the threshold with the highest expected value under the
  capacity, its 90 % interval and, when the host passes its holdout, the holdout read once with a prediction interval
  (0.114.0: from holdout-sized samples of each bootstrap draw; pass `folds`, the fold whose model scored each
  out-of-fold row, so each sample is one model's ranking, as the holdout's is). A capacity per day (0.115.0): pass
  `rows_per_day` (the rows that arrive a day: on a time split the training rows over the training period; on a random
  split every row over the whole period, since the training rows are only part of each day), and, only when the holdout
  holds its days whole (a time split), `days_test` (each holdout row's day) with `day_rows` (each of those days' rows in
  the whole period, for the first day, partly training), so each day fills its own slots; any other holdout is read as
  one pool. The same for `target_by_uplift`. On a time split (0.118.0), pass `sample_rows`, the latest fold's
  out-of-fold rows, so the holdout-sized samples come from the period nearest the holdout. With it (0.120.0), pass
  `sample_scores`: the latest fold's rows scored by several refits of the host's model on resamples of that fold's
  training rows (whole entities when rows are grouped), so the interval holds the model's fit-to-fit spread.
  The main product's `spec.objective` takes the costs through `adapters.main_product.objective_of(spec)`; a value per
  case, a cost per action and a capacity have no field there, and the result's notes say so to the person choosing on
  the operating points page.
- `target_by_uplift(score, treated, outcome, spec, ...)`: whom to treat from an uplift model's scores on validation rows
  with both arms (weights when the arms were not randomised); `pays` says yes, no or cannot tell.
- `choose_actions(values, capacities)`: which of several actions each row gets under each action's capacity, exactly.
- `choose_by_cost_matrix(proba, cost_matrix)`: each row's class with the lowest expected cost.
- `what_if(...)` and `sensitivity(...)`: the decision under changed numbers or a changed base rate, and how far each
  number can move before it changes; nothing is refitted.
- `targeting_what_if(...)` and `actions_what_if(...)` (0.113.0): the same question for whom to treat and for several
  actions: chosen again under a changed value, cost or capacity, the old choice kept valued under the new numbers, and
  the regret of not changing. The main product offers them beside the targeting and the next-best-action results.
- `read_spec(text)` (0.109.0): a DecisionSpec from a person's words, or None when any amount could be a count, a time,
  a share or a total; the main product's intake offers it for confirmation. DCLab's studio adds it to a yes/no solution
  only from the answer to the question that asks for the amounts, as its own audited move; amounts heard elsewhere are
  shown on the Decision page for the person to use or not.

Where it goes in the main product: after its experiment's final model is chosen, beside its operating points page; the
records are plain dicts the host stores with the experiment. Wiring is the main product's own change.

## Honest selection (34.6, dclab-core 0.110.0)

The library's: `dclab_core.selection`. Before a search that tries many candidates (families, settings, feature sets),
the host sets a selection fold aside with `selection_split(n, y=..., groups=..., order=..., share=0.2)` (cut the way
the project splits: the latest rows, whole entities, or by class), scores every candidate by cross-validation on the
search rows only, then calls `choose(search_scores, score_on_selection, metric=...)`: the winner is scored once on the
selection fold and the `SelectionRecord` v1 keeps both scores, the number of attempts and the measured optimism.

- `top_k=1` (the default) only confirms the winner: its selection score is an honest estimate whatever the number of
  attempts (measured on simulated candidates: an optimism of about 0.002 at 5, 50 and 200 attempts, against 0.019,
  0.039 and 0.051 for plain cross-validation's winner).
- `top_k>1` chooses among the top K on the selection fold: a better pick more often, but its score there holds that
  choice's luck (about 0.025 with K=3), and the record says to read it as an upper estimate.

Where it goes in the main product: its experiment runner, when a search runs more than a few candidates; the record is
a plain dict stored with the experiment. Wiring is the main product's own change.

## Monitoring that runs (34.10, dclab-core 0.111.0)

The library's: `dclab_core.live`. The main product runs customer models, so it reads its own logs through
`live.monitor_log(plan, predictions, outcomes, profiles=..., window="day", holdout=...)`: the `PredictionRecord`s and
`OutcomeRecord`s of 34.9, and one `BatchProfile` v1 per scored request, which its scoring path writes with
`live.profile(plan, rows, ...)` (each column's share of the request's rows in each training bin of the model's
`MonitoringPlan`, never a value). The answer, a `LiveReport` v1, reads each window: the score's PSI, the share the rule
flags against its band, the inputs that shifted, and live performance once outcomes known by `as_of` exist, against the
holdout's interval from `live.reference(task, y_holdout, predictions)` (one worse window is a warning, two running an
alert). The host records the alerts as its own events. DCLab's exported service is the working reference:
`profiles.jsonl` beside its two logs and `GET /monitor?window=day`.

## Retrain and champion/challenger (34.11, 34.12, dclab-core 0.111.0)

The library's: `dclab_core.retrain`. `should_retrain(policy, live_report=..., last_trained=..., new_labelled=...)`
says whether a `RetrainPolicy` v1 calls for a retrain now and why (a drift or performance alert, a schedule, never before
`min_new_labelled` new labels). The main product fits its challenger itself (the champion's recipe and settings with the
newer labelled rows), scores both on the latest labelled window neither trained on, and calls
`compare(task, y_window, champion, challenger, policy=...)`: a `ChallengerRecord` v1 with both values, the paired
bootstrap's interval and `promoted` (only when the interval's lower bound is above the margin; an equally good challenger
passes about once in twenty with a margin of zero). It promotes on `promoted` only and keeps every record. DCLab's studio
is the reference: newer rows kept beside a project (`PUT /api/projects/{id}/newer-rows/{name}`), the comparison as a job
(`POST /api/projects/{id}/retrain`), each comparison and live alert proposed as a workspace lesson for review (34.12).

Since dclab-core 0.119.0 (`RetrainPolicy` v2, 2026-10-26): `promote="unless_clearly_worse"` is the default: the challenger,
fitted on the champion's rows and newer ones, is promoted unless the window's 90% upper bound of its gain is below the
margin (v1's rule, `only_clearly_better`, kept champions whose challengers were better later on real time-ordered tables:
ABL-004; the new default was confirmed on other tables before it was adopted: ABL-005, 23 promotions and none worse later).
A host that wants v1's fewer redeploys passes `promote="only_clearly_better"`; the record's `reason` says which rule decided.
Where it goes in the main product: the same call site as `compare`; its stored policy, if any, is read as v2 (the new field
has a default, so a v1 policy without `schema_version` loads unchanged).

## What to collect next (34.14, dclab-core 0.111.0)

The library's: `dclab_core.collect.advise(columns, problem=..., y=..., predict_without=..., metric_fn=..., data_value=...,
data_needs=...)`, a `CollectAdvice` v1 in three parts kept apart: what each column group adds beyond the others (measured:
the host's out-of-fold predictions on its training folds with a group's columns left out or made constant, a paired
bootstrap interval, a group named only when it is above zero), the business domain's usual kinds of data no column
matches by whole word parts (prior knowledge from `collect.SIGNALS`, never measured: worth asking for, and `matched` shows
the columns each kind took so a person can correct them), and where more rows still helped with the open data questions. The main product shows it beside its data requests;
active learning stays an option there too, never the default. DCLab's studio is the reference: `POST
/api/projects/{id}/collect-next` (a job).

## One memory for the agents (35.1, dclab-core 0.124.0)

The library's: `dclab_core.memory`, the contract every agent's memory shares. A `MemoryItem` v1 is one line (at most
300 characters, no control character) with its kind (`fact`, `episode`, `know_how`, `knowledge`; a conversation's working
memory is never stored), its scope (`global`, `workspace`, `person`, `project`, `session`) and the scope's id, a
required source, who wrote it, a status (`draft`, `active`, `retired`), the item it corrects and optional counters and
vector. Its id is the hash of its kind, scope and normalised words (any script), so the same words in the same scope are
one item, and a forged id is refused on read. `memory.check(item, protected)` refuses an item naming a protected column
(a benchmark's, a challenge's, a sealed set's) however it is written; `memory.resolve(items, chain)` gives a reader the
active items of its own (scope, id) pairs, a correction replacing what it corrects, corrections first, then the narrower
scope, then the newest; `memory.select(items, budget)` makes the `Brief` v1 an agent reads at a session's start, under a
token budget, naming how many items it left out; `memory.counted` and `memory.retire` are the only ways counters and
statuses move.

Where it goes in the main product: it has no memory table at the commit its fields were read from. The row it would add
is `dclab_core.adapters.main_product_memory` (`COLUMNS`, `as_row`, `from_row`): counters as one JSON column, the vector
kept in the host's own index (pgvector or a file) and named by `vector_model`, never in the row; `from_row` reads through
`MemoryItem.read`, so a row breaking a rule is refused. The brief belongs in the first user message of an agent's
session, never its system prompt (a host's prompt hashes stay meaningful). DCLab's studio is the reference from 35.2 on;
whether vectors are used at all is decided by the measurement 35.0 (`memory_retrieval_v1`).

## A frozen exam per model type (36.4)

The library's: `dclab_core.exam`. An `Exam` v1 is drawn once per model type from rows sealed in its sets, pinned by its
hash, and never in a training set; an `ExamResult` v1 is one model version's score on it; `no_forgetting(exam, previous,
new)` is the gate that refuses a version which lost a skill (a section's paired difference, upper bound below -0.01; a
section with few groups judged item by item). Where it goes in the main product: nowhere yet, since it trains no model of
its own at the pinned commit. When it does, every version sits its type's exam before it serves, and the host keeps the
results beside each version's card. DCLab's studio is the reference: `dclab_rnd/store/exams.py` (draw, sit, accept, retire)
and `models/tuned.py`, which serves no tuned model whose exam result is refused, retired, missing or unreadable.

## What a person did with what a kind of help produced (36.2, dclab-core 0.135.0)

`dclab_core.track_outcome.read(track, actions)` turns a conversation's ordered action names (what was produced: answer,
table, brief, dashboard; what the person did: save, export, notebook, a yes or no on a guarded step, undo, edit, change, a
thumb up or down) into a `TrackOutcome`: kept, changed, refused, asked again (read by the rules), or open. Names and
counts only. `ExperienceEvent` v16 carries it as `track.outcome`. Where it goes there: the main product has no Home front
door with kinds of help at the pinned commit, so it produces none (`KINDS_MISSING`); when it gets one, keep the action
names per conversation and record the outcome on each change. Only kept or changed confirms the route taken (a person's
label on the exit and the reading); refused and asked again are outcomes, never a guessed right answer.

## Lessons with their gap type (31.5, dclab-core 0.139.0)

`dclab_core.lesson.Lesson` is a lesson drawn from a graded attempt, with the kind of gap it shows (knowledge, reasoning,
decision, rule, capability, data), the route that gap takes and the evidence (pack, trace, grader, code); a rule or
capability gap is acted on only once a person confirmed it. Where it goes there: nowhere yet; the main product runs no
learning loop at the pinned commit. If it adopts one, store lessons beside its decision labels and let only a person
confirm the gaps that lead to code.

## The learning loop's record (31.17, dclab-core 0.138.0)

`dclab_core.loop_record.LoopRecord` is one turn of DCLab's learning loop on its invented challenge packs: the pack (its id
and hashes, never the key), the attempt, the grade, the reflection and the playbook changes, joined by their ids, with
`replay` to check a chain from the records alone and `row` to recount a scoreboard row. Where it goes there: nowhere yet;
the main product runs no learning loop at the pinned commit. If it adopts one, keep one record per attempt and never open
an exam's attempt to training.

## A training source's rights (Training Round 1, dclab-core 0.175.0)

`dclab_core.rights.SourceRights` v1 names a training source's class (synthetic, first_party, public, customer,
human_labelled, commercial_model, open_weights_model), its licence, its allowed use (train, evaluate, restricted, excluded),
its weight and any check still owed. A source with an unknown licence cannot be used to train (the contract refuses it),
and `rights.trainable()` is the one test an export asks. Where it goes there: the main product trains no model of its own
at the pinned commit; when it does, attach one `SourceRights` to every source its training export reads (a customer's
rows under that customer's consent, a provider's model's outputs under that provider's terms) and refuse the rest.

## Trained versions and roll-back (36.7, dclab-core 0.137.0)

`dclab_core.model_version.TrainedVersion` keeps a trained version with the replay round it was trained on, the frozen
exam it sits and a history that only grows (trained, accepted or refused, retired with the roles switched back and
why). Where it goes there: the main product trains no model of its own at the pinned commit; when it does, keep one
record per served model name, and retire in one change: switch every role it serves back first, then mark it retired.

## Replay rounds: a model must not forget (36.5, dclab-core 0.136.0)

`dclab_core.replay.pick(rows, share, salt, round)` draws, stratum by stratum, the share of an earlier round's rows that
comes back in a training round (ceil of the share, by a hash of the salt, the round and the row's id); `ReplayRound` is
the round's record (what it read, every draw per stratum, the hashes of its new rows and of its train set). Where it
goes there: the main product trains no model of its own at the pinned commit; when it does, keep each round's new rows
frozen, draw the replay with `pick` and keep the `ReplayRound` beside the trained version and its exam result (36.4).

## Questions answered from a table (H6, dclab-core 0.127.0)

The library's: `dclab_core.query`. A host that lets a person ask for numbers from their own table (an analysis, a report, a
business question) builds a `QueryPlan` v1, from its own form or from a model shown only column summaries, and calls
`query.validate(plan, frame)`, then `query.execute(plan, frame, floor=5)`. The result is aggregates only: one row per kept
group, every group under the floor removed and counted in `suppressed_groups`; no plan can list rows. `query.exposure(plan)`
names the columns the plan related; keep it beside the conversation, so a later prediction on the same table knows what the
person already looked at. The main product has no such front door at the pinned commit: `QueryPlan` and `QueryResult` are
library output it would store with an answer (no row maps onto them).

## A table prepared on request (H9, dclab-core 0.129.0)

The library's: `dclab_core.recipe`. A host that lets a person clean, filter, join or reshape their own table builds a
`Recipe` v1 of typed steps, from its own form or a model's proposal, and calls `recipe.preview(step, frame, tables)` for each
before applying it: when the preview says `needs_confirmation` (more than 5% of the rows removed, a join that changes the row
count), the host asks the person and applies the step only on a yes. `recipe.apply` works on a copy, so the original table
is never changed; keep the result as a new table. The main product has no such front door at the pinned commit: `Recipe` is
library output it would store beside a dataset (no row maps onto it).

## Why a number changed between two periods (H11, dclab-core 0.130.0)

The library's: `dclab_core.change`. A host answering "why did revenue drop in March compared with February?" calls
`change.best_split(frame, grouping_columns, date_column=..., a=Window(...), b=Window(...), measure=...)` (or `compare` with
one column) on the person's own table, after leaving out identifiers and personal columns. The result is aggregates only:
per segment the change and its volume, mix and rate parts, small segments pooled under the row floor. Say its `caveat`
with any answer built on it: the data shows association, not cause. The main product has no such front door at the pinned
commit: `ChangeResult` is library output it would store with a brief (no row maps onto it).

## KPIs and dashboards (H10, dclab-core 0.131.0)

The library's: `dclab_core.dashboard`. A host that offers dashboards on a person's own table keeps each tile as a `Kpi` (a
`QueryPlan` with a version: a changed definition is a new version) and calls `dashboard.refresh(board, frame, data_version=
the table's hash, at=now)` whenever the table changes or the person asks; every number comes from `query.execute` with its
row floor, and each run is recorded on the board. Log what each tile related (`query.exposure`) beside the conversation, as
an answer's, so a later prediction on the same table knows what was already looked at. The main product has no such front
door at the pinned commit: `Dashboard` is library output it would store beside a dataset.

## Was the holdout already looked at? (H8, dclab-core 0.133.0)

The library's: `dclab_core.exposure`. A host that answered questions from a table (`query.exposure` kept per answer)
and then builds a prediction on the same table calls `exposure.holdout_exposure(carried, time_column, [holdout_first,
holdout_last])` with what the answers covered on that same table (the columns related to the outcome, and the last date
when every answer was bounded on one date column); keep each answer's table hash so another table's answers never count.
Unless the status is `after`, say its `note` beside the holdout number (`exposure.mark_claims`): the number may not be a
first look (rule 2). It never moves a split. The main product has no analysis front door at the pinned commit, so nothing
maps onto it yet; its experiments would carry the note in their holdout result's limits.


## The case file (Phase 13, package 37.1, dclab-core 0.148.0)

The library's: `dclab_core.case`. One `CaseFile` per case is the record every agent reads and writes, from the person's
first sentence to the build. A host keeps it beside its own conversation and calls `case.apply(case, field, fact, by=,
why=)` for every change; each call returns the next version, and a fact that breaks the source rules (a `said` fact whose
quote is not the person's words, a `computed` fact that names nothing it was computed from) raises `CaseRefused` with
the reason for the agent to read. `case.readiness(case)` decides when options may be shown (assumptions never count);
`case.check_options(options, case, columns=, computed=)` decides which. The main product has no case of its own at the
pinned commit: it reads the problem card through `case.to_card(case)` and maps it with the card's adapters as before
(`adapters.main_product.problem_spec`), so a person's correction on the case reaches its ProblemSpec.

## Evaluation results in one shape (DCLab Bench, 2026-11-03)

`dclab_core.bench` (0.153.0) reads any evaluation result into `BenchRow` v1 rows: its verdict (pass, fail or not scored, from
every shape a suite may write), its `[k, n]` counts with their 95% interval, split, gate, cost, model and prompt; `layer_status`
says red, amber, thin, green or empty from the latest result of each track (split and decision point) of each suite. The main
product has no row that maps onto it (`CONTRACT_ADAPTERS`: a library output): it would call `rows_of` on its own evaluation
results (its experiment reviews, its gates) and keep the rows beside them. Nothing crosses between the repositories.

`bench.paired` (0.154.0) compares two arms on the same cases (both means, the signed difference with a bootstrap interval,
wins, losses, ties, McNemar for yes/no): the main product can compare two of its own model versions on one evaluation set
the same way. Nothing crosses.

## Structural task proposals (TP-01B, dclab-core 0.156.0)

Import `TaskGraph` from `dclab_core.task_graph` and `TaskExecutionPlan` from
`dclab_core.task_execution_plan`. Each is an additive v1 contract with an explicit required `schema_version`, frozen
nested models/tuples, bounded IDs/collections, metadata-only source/capability references and published schemas.
Read persisted JSON with `.read`; schema validation alone does not replace the local Python cross-reference checks
or the later semantic/authorization validator. Existing contracts and their schema versions are unchanged.

The main-product field inventory has no TaskGraph or TaskExecutionPlan field. `adapters.conformance.CONTRACT_ADAPTERS`
therefore lists both as library outputs with an explicit reason. There is no new mapping into ExperimentPlan or any
other host contract. Do not persist a new property by guessing a name, and do not treat plan status `ready` as an
execution grant. Adoption needs its own reviewed host field inventory, storage/revision semantics and governed API
integration. This package changes neither the pinned inventory nor the existing adapter field/value outputs.

A host may deserialize and inspect these proposals after pinning 0.156.0. Before future execution it must validate
current source approval, source/fingerprint identity, edge semantics, actual tool/schema/scope authorization,
declared artifact types/evidence, budget limits and original studio/programme guards. Unknown final completion
remains blocked. No tool resolution, scheduling, model request, scoring, retry or database access is implemented in
these contracts. TP-01C supplies separate pure graph/hash validators, described below. The workflow adapter remains
the next package, TP-01D.

## Pure task validation (TP-01C, dclab-core 0.157.0)

The same TaskGraph and TaskExecutionPlan v1 documents now have separate pure validators in
`dclab_core.task_validation` and identity helpers in `dclab_core.task_fingerprints`. A host supplies exactly one
current SolutionWorkflow or SolutionMap, metadata extracted from its real capability registry, and its own
authenticated observed state. No registry callbacks, database objects, table rows or model text belong in these
snapshots. All current and historical contract schemas and adapter field mappings remain unchanged.

Call `validate_graph(graph, source_workflow=..., known_capabilities=..., external_artifacts=...)` before accepting a
graph. Use `source_solution_map=...` instead for an atomic complex programme. Call
`ready_tasks(graph, observed_state, source_workflow=...)` to obtain at most one next action. It raises ValueError on
malformed/stale identities or unverifiable receipts and returns an empty list for a blocked/in-flight/waiting graph.
Call `validate_execution_plan(plan, graph, known_capabilities, source_workflow=..., observed_state=...)` before
considering its intents. Both validation functions return issue strings; an empty list grants no runtime permission.

An existing graph or plan whose computed identity differs is refused, never silently rewritten. A changed graph
revision invalidates its old plans/receipts. Changed artifact hashes invalidate the current inputs and approvals
even when the graph revision is unchanged. Any host integration needs durable attempt reconciliation before retry
and atomic dispatch-time rechecks of current registry authorization, argument schemas, inputs, human approval,
stop/spend controls, original graph/programme guards and the holdout counter. Validation alone cannot make a
check and a later write atomic.

The pinned main-product inventory still has no task fields. This is library-only functionality, so no adapter
property is invented and no route/store is wired in this repository or the main product. The exact snapshot format
and pure/runtime boundary are documented in `docs/guides/TASK_VALIDATION_ACCEPTANCE.md`. The TP-01D host adapter
below supplies the first supported source conversion.

## Binary workflow preview in the R&D host (TP-01D)

`dclab_rnd.tasks.adapter.adapt_workflow(workflow, source_plan, project_metadata, capabilities=..., revision=1)`
returns `(TaskGraph | None, mapping_report)`. It uses the existing core workflow validator, TaskGraph v1, canonical
fingerprints and graph validator. Core version 0.157.0, schemas and adapter field mappings remain unchanged.

The adapter accepts a basic classification workflow, a portable SolutionPlan already represented by the signed
studio solution, and supplied project metadata. Registry membership alone is insufficient: the host explicitly
allows tools when extracting `capability_snapshot(registry, allowed_tools=...)`. The helper copies canonical schema,
scope, move, effect and guard presence. No tool, guard, store, model, table or network request is invoked.

The data action covers class balance, holdout locking and training analysis together. Final covers OOF threshold
selection and the one holdout read together. Human approval is a separate gate. The existing features stage remains
required without inventing a workflow source step. Reports use registered export_notebook and its legacy artifacts;
they do not pretend to be canonical SolutionReport output. Missing proof is not completion.

Source references bind the real current Solution hash, actual derived ProblemCard, portable/source runtime plan,
workflow and dataset identities. A separate `solution` reference named `execution_context` identifies the host's
execution configuration, not a second signed Solution document. It also becomes a required input artifact. It
hashes settings, effective pack, categorical/sensitivity metadata, feature programs, plans, brief, exposure and
adopted changes without returning their raw contents. Runner/code/routing identity and current bytes/permissions
still require dispatch-time host rechecks. Existing solution signature semantics are not changed.

Missing identities or unsupported source variants return no graph plus a blocked report. With identities present,
missing capabilities or unconfirmed source decisions become explicit blocked nodes; their diagnostic graph is not
admitted for readiness. No TaskExecutionPlan, scheduler, store/API integration, execution approval or UI is added.
The supported scope and runnable inspection example are in `docs/guides/TASK_ADAPTER_ACCEPTANCE.md`.

This host adapter is not in the portable wheel and is not automatically reusable in the main product. Its project
metadata/registry/artifact owners are R&D-specific. Main-product adoption still needs its own reviewed field and
capability mapping; the pinned field inventory has no task fields and none are invented here.

## Per-task execution plans in the R&D host (TP-03)

`dclab_rnd.tasks.planner.plan_task` creates the existing `TaskExecutionPlan` v1 for one dependency-ready binary
stage or export. `check_plan` and `resolve_action` recheck supplied current source metadata, capability schemas,
artifact hashes, permissions and execution budget without invoking a tool. Plans bind a policy input hash over
the prompt and model output schema. The optional gateway-backed proposal is off by default and preserves the
deterministic result on refusal. Gates are no-ops requiring owner evidence, never completion claims.

No portable core contract, schema, wheel dependency or main-product field mapping changes. The main product must
retain its own registry, project, permission and artifact owners. It can reuse the frozen core plan/readiness
validators; the R&D metadata adapter/planner is not a new portable dispatcher or an automatic field mapping.
Before future execution, refresh the host inputs, validate resolved arguments, and call the existing guarded
registry and engine. TP-03 adds no task execution or runtime persistence. See
`docs/guides/TASK_EXECUTION_PLANNING_ACCEPTANCE.md` for the supported API, checks and limits.

## Guarded task dispatch in the R&D host (TP-04)

`SolutionTeam(..., task_execution=True)` uses the existing team and checkpoint saver for sequential execution of
the basic binary adapter's plans. `TaskDispatcher.dispatch` refreshes current metadata, actual bytes, permissions,
capability hashes and owner evidence, then resolves arguments and calls the existing guarded registry. Attempts
are durable before effects and associate stage runs through nonsemantic `RunRecord.parent` provenance. Complete
record hashes and the original holdout receipt are checked on resume; unknown effects block without automatic retry.

This changes no frozen portable core contract or adapter field mapping. Task checkpoints are R&D host metadata,
not a new portable task-attempt schema. The main product retains its own project, principal, job, artifact and
checkpoint owners. Adopting this path requires an equivalent reviewed exclusive-turn interface and owner-evidence
mapping; do not copy the R&D store/checkpointer or invent fields absent from the pinned main-product inventory.
Operation completion does not prove scientific acceptance, which remains pending for TP-05. See
`docs/guides/TASK_EXECUTION_ACCEPTANCE.md` for exact bounds, the platform limit and actual file/PostgreSQL checks.

## Independent task verification and recovery (TP-05)

Core 0.158.0 adds pure `task_verification` and `task_recovery` helpers. The host supplies measured training partitions,
class-slot/fold counts and OOF provenance; no row values are needed in the resulting task metadata. The helpers
aggregate measured criteria and compute dependency invalidation. They cannot authorize a write, retry a tool,
confirm a new source revision or consume a holdout. Existing TaskGraph/TaskExecutionPlan schemas remain unchanged.

The R&D host separates `tasks.verifier` from dispatch, reads real owner evidence, preserves verification/attempt
history in the current saver and records existing `agent.step` events. Task-mode export includes a canonical
SolutionReport JSON checked against the actual record context, without model prose or row analysis. A new source
revision needs an explicit source-bound approval through the existing human owner path. Actual effects continue
through the existing guarded registry and engine only. Default product execution is unchanged.

The pinned main-product inventory has no task-verification or retry fields. No adapter invents them. A host adopting
these helpers must map its own current owner records, permission identity, handler-entry evidence, saver and
holdout receipt, then run its own affected conformance/safety cases. Existing event/lineage/ledger adapters still
apply unchanged. Internal R&D verification dictionaries are not a new portable persistence contract.
See `docs/guides/TASK_RECOVERY_ACCEPTANCE.md`; final independent review passed after the focused review follow-up.

## Task planning evaluation (TP-06)

The R&D-only `agent_eval.task_planning` campaign reuses `dclab_core.bench.paired` and existing `BenchRow` readers.
It adds no portable contract, schema version, core dependency or main-product adapter field. Its host fixtures,
fault injection, freeze and internal measurements are evaluation tooling, not an execution interface for the main
product. The main product would need its own source-bound trials and authorization checks before adopting task
execution. In particular, a scripted planning proposal is not evidence that the current dispatcher can execute its
hierarchy, and an unmeasured C arm cannot justify rollout. See [the frozen protocol](TASK_PLANNING_EVALUATION_PROTOCOL.md)
for the numerical gate and the distinction between an offline diagnostic and promotion.

## Read-only Task Plan projection in the R&D host (TP-07)

The default-off `task_plan_preview` setting exposes the R&D project's existing task graph and checkpoint as an
allowlisted read-only progress response. The host reads saved verification and current owner fingerprints without
calling verification writers, reconciliation, saver setup or tools. The endpoint and UI cannot enable execution.
See [preview acceptance and rollback](TASK_PLAN_PREVIEW_ACCEPTANCE.md).

No portable contract, schema or wheel version changes. This projection uses R&D project access, saver and evidence
owners; it is not a main-product adapter. The pinned main-product inventory has no task-progress fields, so no
fields are invented. Adoption there needs its own permission, checkpoint and current-evidence mapping and tests.

## Evidence on name-suspected leak columns (2026-11-19, dclab-core 0.162.0)

`dclab_core.leak_evidence.weigh` decides a column suspected of leakage by its name with evidence from the data, not
the name alone: its timing against the row's own time, whether it alone predicts as well as every other column
together, and the score with and without it. It reads only the rows a build may read before its holdout. The R&D host
calls it in the intern's unattended standard plan (`dclab_rnd/intern/loop.py` `_weigh_suspects`): what it keeps out
joins the solution's forbidden columns with its sentence as the reason, and the session's report lists every
suspect's decision and what keeping it out costs. The result is stored on the session as `leak_evidence`
(`dclab_core.leak_evidence.v1`).

In the main product, the call belongs where an unattended run fixes its features before training, after its own
leakage audit names the suspects: pass the audit's suspects, the features it would train on and its prediction time
column, then store each `ColumnEvidence` beside the governed decision for that column and show its `why`. A person's
answer always wins over this evidence. No main-product field is mapped yet; the wiring is that repository's change.

## Split hints: new entities and the first-known date (2026-11-19, dclab-core 0.163.0)

`dclab_core.split_hints` reads how a holdout should be split when nobody is there to ask. `new_entities(brief)` says
whether the person's words ask the model to serve entities it has not seen (new stores, presses, next year's intake);
`entity_column(frame, columns, noun, exclude)` names the key column for them (named as a key, repeating, the one the
noun names, else the finest). `first_known_time(frame, names)` picks, of several date columns in the same period, the
one known first on almost every row (booked before the appointment). The R&D host uses them in two places: the
planner's facts (`dclab_rnd/tasks/catalog.py` `project_catalog_inputs` sets `entity_key` only on those words), whose
entity split `tasks/path.py` applies only when the engine can split by time and entity at once and asks otherwise; and
the unattended standard plan's time column (`dclab_rnd/intern/loop.py` `found_time_column`), with a note to the person
naming the date chosen. In the main product the calls belong where a run chooses its validation split before training:
pass the problem statement and the training rows, and show the person the choice and its reason. No main-product field
is mapped yet; the wiring is that repository's change.

## Team work: tasks, actions and reports between team agents (2026-11-20, dclab-core 0.164.0)

`dclab_core.team_work` holds what travels between team agents in the collaborative workspace
(`Dev_Plans/Collaborative_Agentic_Workspace_2026-11-20.md`) and the rules that keep it honest. A `TeamTask` is one
question with one accountable owner (`owner_team`), its done criteria, the inputs and tools it may use and its budget; a
delegation is a child task (`delegate`) whose reply returns to the delegating agent. A `TeamAction` is one attempt,
bound to a directory action and its source (`tool:<name>` or `human:<response id>`), with distinct states for planned,
running, denied, timed out, succeeded, failed, skipped and simulated. A `WorkReport` is built only from the action log
and the child reports (`build_report`): it lists only terminal actions, joins each child once, names the children still
out, drops private notes and marks itself simulated when anything in it was. `accept_reply` refuses a reply from
another branch, on an obsolete brief revision, a duplicate (same task and revision) or to a closed parent;
`supersede` links a corrected report to the one it replaces; `may_approve` lets only the decision owner approve a
`TeamDecision`. `AgentConfig` and `DIRECTORY` are the agents' job descriptions (Business, Data Science, ML Engineering,
Sales, Marketing, Project, Problem, Model, Home, Lead, Advisor). Contracts: `team_task`, `team_action`, `work_report`,
`team_decision`, `agent_config` (each `v1`) and `team_work` (`dclab_core.team_work.v1`, one problem's work in one
document).

The R&D host wires them in later packages (W2 teams and membership, W4 the task store with its outbox, W5 the agents).
In the main product the records belong beside its own delegation and job tables: store each task, action and report as
a row keyed by its id (a report by task and revision), call `accept_reply` when a delivery arrives and `validate_transition`
before every status change, and build the report the requester sees with `build_report`, never by hand. No main-product
field is mapped yet: the pinned inventory has no team, task or work-report fields, so no adapter invents them; the
wiring is that repository's change.

## A team's own memory and corrections across teams (2026-11-20, dclab-core 0.165.0)

`dclab_core.memory` v3 (`dclab_core.memory_item.v3`, reading v1 and v2 unchanged) adds the `team` scope between
`person` and `project`, with `team_scope_id(workspace_id, team_id)` as its key. A team's items are its working notes and
draft exceptions (Sales' territory exceptions, for example): only the team's members read them, a shared summary never
holds them, and a team shares a fact with the other teams on purpose, by writing it into the problem's base with a
source naming the team item it came from. `resolve` does not check membership: the host builds each reader's chain from
the teams that person is in, and builds a shared reader's chain without any team.

The R&D host is the reference: `dclab_rnd/memory/scope.py` (`AuthorizedScope.team_ids`, filled from the person's W2
teams; `chain()` and `shared_chain()` name no team, `team_chain(team)` reads one of the person's teams in that team's own conversation; the key uses one fixed stamp, so it survives `storage migrate`), `memory/bases.py` (a team's own editable base, target
`team:<id>`; `share_team_fact`; the problem base's ledger of team work resting on its facts), `memory/summary.py` (a
`team:<id>` summary for members only) and `teamspace/store.py` (`fact_citation`, `record_decision`,
`mark_fact_dependents_stale`). A task cites a problem-base fact in its allowed inputs, a report in an evidence source,
and a decision in its constraint revisions, each as `fact:<entry id>@r<revision>`; correcting the fact marks every task,
report and decision citing the old revision stale (and what rested on them), posts one alert into each requester's
thread, and flags each decision for its owner's review; work that did not cite it is untouched. In the main product
the same rule belongs where its decisions are recorded: keep the fact revision each decision and handoff rested on, and
reopen exactly those when the fact is corrected. No main-product field is mapped: the pinned inventory has no memory
or team tables.

## The work between team agents as records (2026-11-21, dclab-core 0.166.0)

`dclab_core.experience` v18 (`dclab_core.experience_event.v18`, reading every earlier event unchanged) adds the kinds of
the collaborative workspace's work (`dclab_core.team_work`), each written where the work is saved:

| Kind | When | Holds |
|---|---|---|
| `team.task.created` | a task between team agents is saved | the task, its problem, the owning and asking teams, the parent, its status, who asked, the number of inputs, `routed_by` (`requester` or `parent_owner`) |
| `team.task.moved` | a task changes status | the task, its owning team, `from` and `to`, who moved it |
| `team.task.stale` | a corrected fact reaches a task (its requester is told) | the task, its problem, `fact:<entry id>` |
| `team.task.delivered` | a task's delivery to its owner ends | the task, the delivery, the team, `delivered` or `blocked`, the attempts, the fixed reason |
| `team.action.started` / `team.action.ended` | an action is recorded / gets its terminal record | the task, the action's id and name, the actor, its source or terminal status, the output's or failure's reference (never the output) |
| `team.report.written` / `team.report.superseded` | a report is saved / a later revision replaces it | the report, its revision and status, counts of shared evidence, actions and child reports, the answer (`agent_text`) / the old and new report |
| `team.created`, `team.renamed`, `team.removed`, `team.member_added`, `team.member_removed` | the owner changes the teams | the team's id and kind, the member, who did it (a team's name stays in the audit trail, never in an event) |

Every field is `meta`, `count` or, for a report's answer, `agent_text`: never a table's value or a team's private note
(a private evidence reference is not counted). The ledger gains the workflow point `team.task_owner` (which team owns a
task): a top-level task's team is chosen by the asking team's agent (its rules), a child's by the parent's owner (a
person when a person delegates), with the asking team and whether it is a child task as its state.

The R&D host is the reference: `dclab_rnd/teamspace/store.py` (`_w7`, `_routed`; the events after each save, the
routing decision through `ledger/capture.team_task_routed`), `agentic/routers/teams.py` (the team events, and the
owner's new `PATCH` and `DELETE /api/workspace/teams/{team_id}`) and `tests/test_team_acceptance.py` (the owner's seven
acceptance checks, end to end, with these records). In the main product the same events belong where its agents hand
work to each other, once it has a team workspace: until then `adapters/main_product_experience.KINDS_MISSING` lists
every new kind and `conformance.POINTS_NOT_MAPPED` the new point, each with its reason.

## The Lead and Home's way in to the teams (2026-11-21, dclab-core 0.167.0)

`dclab_core.team_work` gains two kinds of agent beside `team_agent` and `specialist`. `AgentConfig` v2 carries them and
reads every v1 configuration unchanged.

- **`coordinator`** (`DIRECTORY["lead"]`, the workspace's Lead) owns a case, hands it to team agents, passes a team's
  question to the person who asked, and joins the teams' reports into one report that says which team answered what. Its
  actions are `check_prerequisites`, `delegate`, `confirm_with_requester` and `review_evidence`.
- **`entry`** (`DIRECTORY["home"]`, the person's Home conversation) opens a case for a coordinator only, relays the Lead's
  question to its person (`confirm_with_person`), and presents the Lead's report (`present_report`).

Three new rules decide who may hand work to whom:

| Rule | What it says |
|---|---|
| `opening_refusal(config, owner)` | A team agent opens a top-level task for a team; the entry only for a coordinator; nothing else opens one. |
| `delegation_refusal(config, owner)` | A coordinator hands work to team agents only; the entry never delegates. |
| `LEAD_ROUTES` / `lead_route(track, question)` | The team agents the Lead asks for each kind of help, in order. Since 0.168.0: a model goes to Data Science and ML Engineering; analyze, report and prepare to Data Science; a model or an analysis about calling or contacting accounts (`OUTREACH`) also to Sales, which plans calls and never contacts anyone. Advice and business decisions are not the Lead's. In the main product, pass the request's words so outreach reaches Sales. |

Both new agents forbid `approve` and `contact_customers`, like every agent.

The R&D host is the reference:

- `dclab_rnd/teamspace/lead.py`: `ask` (Home hands the person's words to the Lead, with the kind of help as the task's one
  `help:<track>` input), `answer` (the person's reply on Home goes down to the team that asked), `to_home_chat` (the Lead's
  question or report as one message in the Home chat) and `refusal` (no project, no words, a kind of help the Lead does not
  take, or a request to approve or contact customers).
- `teamspace/agents.py`: the Lead's and Home's rules (`_lead`, `_requester`).
- `agents/case_agent.py` `case_ask_teams` and `draft/orchestrator.py` `ask_teams`: the lead agent's tool, before and after
  the build.
- `agentic/routers/team_threads.py` `GET /api/workspace/overview`, drawn by the Workspace page (`views/workspace.html`).
- `tests/test_lead_workspace.py`: the round trip, on files and PostgreSQL, and signed in.

In the main product the same split applies once it has a team workspace: its assistant is the entry and its planner the
coordinator, so a person's request never reaches a team without passing a coordinator that joins the replies.

## Who approves a team's decision, and how a write of it is kept (2026-11-23, dclab-core 0.169.0)

A decision a team's agent proposes is the business's to take. Before 0.169.0 the contract said only that the approval
names the decision owner; any person who could write could record that approval for them. Now the write itself is
judged.

`TeamDecision` v2 (`dclab_core.team_decision.v2`; a v1 decision reads unchanged, at revision 1; `TeamWork` v2 carries
it) adds:

| Field | What it holds |
|---|---|
| `revision` | Which accepted write of this decision this is, from 1. The host sets it. |
| `request_id` | The request that made the write: the same request again is the same write. |
| `supersedes` | The earlier decision this one replaces. An approved decision is never edited. |
| `outcome_at`, `outcome_by`, `outcome_measure` | When the outcome was observed, who recorded it, and the measure it was read on, by its name (only with an `outcome`). |
| `policy_ref` | The policy the decision was approved under, by reference. Like the measure it has an id's pattern: a reference, never the policy's words. |

`decision_write(stored, new, actor, may_approve_role)` returns a `DecisionVerdict` (`ok`, `kind`, `reason`, the
`revision` the write gets). `stored` is the record the host holds (None when there is none); `may_approve_role` is the
host's own permission check for the actor.

| Kind | Kept? | When |
|---|---|---|
| `recorded` | yes | a proposal recorded or changed before any approval; a follow-up date after it |
| `approved` | yes | the decision owner, a person holding the permission, approves |
| `outcome` | yes | an outcome is recorded on a decision whose approval was already kept |
| `unchanged` | yes (nothing to write) | the same content again |
| `not_owner`, `agent`, `no_permission` | no | the approval comes from another person, from an agent or a team, or from an owner whose role may not approve |
| `immutable` | no | an approved decision's option, evidence or constraint revisions, policy or approval would change, or what it supersedes would; a recorded outcome would be rewritten or erased |
| `owner_changed`, `other_decision` | no | another owner, or another decision's record |
| `no_approval`, `not_actor` | no | an outcome before (or in the same write as) the approval; an outcome that does not name the actor as its recorder |

What the host owes (the rule is pure and sees only the two records and the actor):

1. Call it under the lock that guards the stored record, so the record it judges is the record the write replaces.
2. Check that a person named as the actor is the signed-in person; an agent acts inside a person's or the workspace's
   authority and is refused every approval by the rule.
3. Compare the revision the writer read with the stored one before calling the rule, and refuse a stale one as a
   conflict; set `revision` from the verdict.
4. Remember the request ids of kept writes, each with a fingerprint of what it wrote: answer the same request again
   with the stored record, without a second write, and refuse the same id on another write.
5. Check that `supersedes` names a decision of the same problem and of the same decision owner (the rule sees one
   decision; a new decision of another person's must not take an approved one over).
   Never store a decision's record by a path that skips the rule.
6. Record what happened: `team.decision.recorded`, `team.decision.approved` or `team.decision.refused`
   (`dclab_core.experience_event.v19`), and the ledger point `team.decision_approve` for an approval (a person's
   answer; its state is how many reports and constraints the decision rests on and whether it replaces an earlier one).

v19 also declares `team.correction.applied` and `team.correction.refused`, and the ledger the point
`team.correction_accept` (`apply`, `duplicate`, `stale_base`), for a correction of a team's answer that names the
revision it is based on. Every field of the five kinds is an id, a state or a count: never the option's words, an
outcome, a table's value or a team's private note.

The rule for such a correction is in `team_work` since 0.170.0 (T2): `correction_revision(snapshot, field, value,
base_revision)` is the corrected input's revision (an explicit zero is a correction, never the base snapshot again),
`read_correction` reads it back, and `accept_correction(current, base, already_applied=)` answers `apply`, `duplicate`
or `stale_base`. A host judges a correction before scoring it: `apply` scores on the new revision and supersedes the
current report; `duplicate` writes nothing; `stale_base` writes no new revision and tells the requester to reconcile
against the current report. The rule can only refuse a late correction that says its base, so a host requires the base
once the first report has been superseded, and re-judges an `apply` whose score another correction on the same base
overtook (it is refused as `stale_base`, never reported as applied). The R&D host: `dclab_rnd/teamspace/tools.py` `judge_correction` and `agents.correct`;
`tests/test_core_team_corrections.py` and `tests/test_teamspace_agents.py`.

The R&D host is the reference: `dclab_rnd/teamspace/store.py` `record_decision(home, scope, decision, *, actor,
expected_revision=None, request_id=None)` and `DecisionRefused`; `dclab_rnd/memory/bases.py` `link_dependents(...,
guard=)` (the rule runs inside the problem base's change, on files and on PostgreSQL, so two approvals at once leave
one); the permission is `approve_decision` in `accounts/roles.py`; `ledger/capture.py` `team_decision_approved` and
`team_correction_accepted`; `tests/test_team_memory_corrections.py` and `tests/test_core_team_work.py`. No migration:
a decision lives in the problem base's document.

In the main product the same rule belongs on the write of its governed approvals once it has a team workspace: its
approval rows already name an approver, and `decision_write` is the check that the approver is the decision's owner and
that an approved record is replaced, never edited. Until then `adapters/main_product_experience.KINDS_MISSING` lists
the five kinds and `conformance.POINTS_NOT_MAPPED` the two points, each with its reason; no main-product field is
mapped, since the pinned inventory has no team tables.

## What the outcome means, before "the data can answer it" (2026-11-23, dclab-core 0.170.0)

"Can the data rank accounts by churn risk?" was answered yes whenever the table had a column called an outcome. That
yes was only true when the person meant what the column records. A renewal table records whether each account renewed
by its contractual date; when Business says only an explicit cancellation counts, the same table cannot answer, because
it holds no cancellation record. 0.170.0 makes both sides records and compares them.

| Record | What it holds |
|---|---|
| `TargetContract` (`target_contract.v1`) | The event the outcome means, as a code, with the person's own words; the entity, prediction time, horizon, label source (by reference) and maturity rule; the brief revision it stands on; who confirmed it and the response that carried it. |
| `LabelDeclaration` (`label_declaration.v1`) | Which event a table's column records, who declared it, and whether its outcomes are known. Declared by whoever knows the table, never read from a column's name ("churn" says nothing). |
| `TeamTask.target` (`team_task.v2`) | The confirmed outcome of a task. A child gets it as a field (`delegate(target=)`), never re-read from a sentence. |

`agreement(contract, declarations)` gives the verdict: `agrees` (a mature column records the event, named in
`column`), `event_mismatch` (only other events are recorded; `missing` is the event that needs a record), `immature`
(the event is recorded but its outcomes are not known yet), `no_label`, `no_target`. `read_event(words, offered)` turns
the person's words into one event code, reading negation; when the words name both events, neither, one both ways, or
hedge, it returns `None` and the outcome stays an open question. That `None` is the one place a host may let a model
read the words; a model's reading is still only an event code that `agreement` checks.

`confirm_target(task, target, by)` is how a task takes its outcome:

1. A first outcome given while the task works stands on the task's brief revision.
2. The same event in other words changes nothing: the work that rested on it stands.
3. Another event, or a first one given after the task answered (or blocked) without one, is a new question: the brief
   revision rises by one (`target_revision` says which), an answered task works again, and its delivered report stays
   until the new one supersedes it. A parent already refuses a child's reply on an older brief revision
   (`accept_reply`).

What the host owes:

1. Keep the person's words whole in the contract, and record only codes, ids and counts elsewhere (`team.target.confirmed`,
   `team.target.mismatch`, `dclab_core.experience_event.v20`; the ledger point `team.target_agreement`).
2. Declare what each label column records from the table's own documentation or its owner; a table with no
   declaration is `no_label`, never a pass.
3. Revise in one transaction every task that carried the earlier answer, and tell each owner (it checks again on the
   new revision); list the reports that rested on it as stale.
4. Block with what is missing, why it matters, who can supply it and which task resumes, never answer with another
   outcome than the one confirmed. `meet.check(card, data, labels=, target=)` raises the same mismatch as the blocking
   question `target_event` before a build.
5. Join a revised child only once it has answered its new revision (`join_status` counts it as outstanding until then),
   and never take a brief's own sentence as the confirmed outcome: ask the person once, whenever the brief blurs the
   outcome or names one.

The R&D host is the reference: `dclab_rnd/teamspace/fixtures.py` (`labels`, `offered`, `terms`, `feasibility(ref,
target)`; the renewal samples declare their outcome columns, one with the CRM's cancellation log and a late feature,
one with outcomes still ahead), `teamspace/tools.py` (`confirmed_outcome`, `save_outcome`, `judge_outcome`: Data
Science's `confirm_target` answer becomes the task's contract, `inspect_schema` and ML Engineering's
`validate_contract` judge the table against it), `teamspace/store.py` `confirm_target` (the revision of every task that
carried the earlier answer, its answer rows and the stale reports in one transaction; `delegate(target_from=)`),
`teamspace/agents.py` (`confirm_outcome`, the person changing the outcome; the blocker reports; the Lead passing the
outcome to ML Engineering), `ledger/capture.py` `team_target_agreement`; `tests/test_core_target_contract.py`,
`tests/test_team_target.py` and `tests/test_lead_workspace.py`. No migration: a task's target lives in its stored row.

In the main product the contract belongs where its semantic decisions confirm a target definition: the confirmed
definition is a `TargetContract`, and a dataset's label column declares its `LabelDeclaration` before any training run
is offered. Until it has a team workspace, `adapters/main_product_experience.KINDS_MISSING` lists the two kinds and
`conformance.POINTS_NOT_MAPPED` the point, each with its reason; no main-product field is mapped, since the pinned
inventory has no team tables.

## Which brain a team agent runs with (2026-11-23, dclab-core 0.171.0)

Every team agent acts through one strict layer: the same tools, the same guard, the same task store and report builder.
Only what chooses its next step differs, its *brain* (`team_brain.ARMS`): `rules` (code chooses every step: the first
release, the default of every role), `helper` (code decides and a model helps at named seats, used only where a code
check passes), `agent` (a model plans and chooses its calls inside the strict layer). The switch is per role
(`team_brain.ROLES`: lead, business, data_science, ml_engineering, sales, marketing), so a host can run a mixed team
(an agent Lead with a rules Sales). A specialist and the person's Home entry always run on the rules.

| Record | What it holds |
|---|---|
| `BrainSetting` (`team_brain_setting.v1`) | One role's arm as a reviewer or the owner set it, the arm it replaced, who, why and since when. |
| `team.brain.answered` (`experience_event.v21`) | Which brain answered a turn: the arm and where it came from (`default`, `stored`, `override`), the arm that acted, the fallback code, the rules' first tool and the model's, whether they agreed, the model request. Codes and ids only. |
| ledger point `team.brain` | The same turn as a decision: the rules' answer always, the model's beside it (the arm, or None with the fallback as its reason). |

What the host owes:

1. One audited change per role: a reviewer or the owner, a reason, the setting and its audit row written together; the
   same arm again changes nothing. `rules` is the default: removing a setting returns the role to it.
2. Read the arm on every turn (`arm_of(settings, role, override)`): a test's or an evaluation's override first, then the
   stored setting, then `rules`. An override that does not parse (`parse_override` raises) must be reported, never
   silently read as another arm.
3. Fall back to the rules whenever a model arm cannot answer (no model, a refused or failed request, a timeout, an
   answer its check refuses) and record why as one of `FALLBACKS`. A turn never stops on its brain.
4. Ask every model with its thinking on and keep the exchange with its thinking summary beside the answer; never ask a
   model to write its reasoning in its reply.

In the R&D studio (`dclab_rnd/teamspace/brains.py`) the switch lives in the workspace's routing document under
`team_brains`, `GET /api/team-brains` reads it and `PUT /api/team-brains/{role}` (the owner's) changes it;
`DCLAB_TEAM_BRAIN` is the override. In B1 a model arm answers in shadow only: asked once per turn beside the rules on the
same state (which tool next), checked, recorded, never acted on. Its request is built before the rules act and sent
after their run ends, outside the delivery and its time limit, so a slow model never holds, fails or repeats a
delivery; a turn that raised is recorded as `stopped` and asks no model. Its seats (B2) and its loop (B3) followed: B3's
acting agent arm replaced the shadow and takes its own delivery deadline, the rules keeping theirs (below).

## The helper arm's seats (2026-11-23, dclab-core 0.172.0)

In the `helper` arm code still decides every step. A model helps at named seats (`team_brain.SEATS`), and its answer is
used only where a code check passes; otherwise the rules' own answer stands and the fallback is recorded. A host gives a
role only the seats `team_brain.ROLE_SEATS` lists for it, and only while that role is switched to `helper`; a role on the
rules reaches no seat and asks nothing.

| Seat | When | What code checks before the answer is used | If the check fails |
|---|---|---|---|
| `read_target` (Lead, Business) | before the team that owns the outcome would ask what it means, and where the keyword reader cannot read the person's answer | the event is one allowed (`check_code`); it equals the keyword reader's event whenever that reads the words; a mature label column records it (`target_contract.agreement`). The model is never shown which event the table records | the rules ask the person, as before |
| `route_teams` (Lead) | before the Lead hands out a request whose words name no outreach | the answer is `sales` or `none`, and Sales answers in this release | the rules' route |
| `word_question` (Data Science) | when the rules must ask | the question id is one the rules allow; `check_question` (one question, no number, no promise, every option still named, short) | the rules' wording |
| `explain_report` (every team, its own reports) | after the turn returned a report | every sentence cites the report, every number is the report's, no production-ready, a word limit (the host's citation check) | nothing is shown; the report is never changed |
| `list_risks` (every team, its own reports) | after the turn returned a report | short sentences, no number the report does not write, no overclaim, no promise | nothing is shown; risks never block or approve |

What the host owes:

1. Ask a before-seat (`BEFORE_SEATS`) before the rules act on that choice, with a bounded wait for the whole turn; when
   the time runs out the rules' answer stands, recorded as `timeout`. A delivery whose turn can wait on a before-seat
   gets those seconds on top of the rules' time limit; every other delivery keeps the rules' limit.
2. Ask the after-seats (`AFTER_SEATS`) after the turn, never in its way.
3. Record one `SeatRecord` per seat reached (the experience kind `team.helper.seat`, the ledger point
   `team.helper_seat`), and keep the model's exchange with its thinking summary; the prompts ask only for the answer's
   fields, never for reasoning.
4. When a reading from the request is used as the task's outcome, say so wherever the outcome is shown (the person did
   not confirm it; they can correct it), and record `read_by: helper` on `team.target.confirmed`.

In the R&D studio (`dclab_rnd/teamspace/seats.py`) the before-seats share `DCLAB_TEAM_HELPER_SEAT_SECONDS` (20) per turn,
`delivery.timeout_seconds` adds them for a helper turn, and the after-seats run on B1's capped background thread; what
passes is posted in the thread where the report is read, marked as the helper's. `critic_gate.py` is not used for the
risks: it recomputes a campaign stage's selection rule, and a team report has none.


## The agent arm acts (2026-11-24, dclab-core 0.173.0)

In the `agent` arm a model runs a team agent's turn inside the strict layer: the same tools, guard, task store and report
builder as the rules. Only the brain changes; the rules stay the default for every role.

What the host owes:

1. **Plan first.** No write runs before the model's plan. The plan is an answer (its steps in order), never its reasoning:
   the reasoning is the API's thinking summary, kept with the exchange. Keep the plan's words whole with the host; record
   its length, steps and SHA-256 (`AgentTurnRecord`).
2. **The same guard.** Every write passes the guard the rules pass (the action directory, permissions, the task state
   machine, only the owner approves, nobody contacts customers); every read asks it too (a team's notes stay in that
   team). A refused call changes nothing and the turn goes on. Code fixes what must not depend on a model's words: a child
   task's name (one per team per task), what it may read (never more than its parent), who opens a new case (its person),
   a report's revision.
3. **Reports.** The model writes findings and a recommendation. Keep a sentence only when every number in it is a number
   of a record (an action's output, a tool result, a returned report, the brief), it claims no action without its terminal
   record (`claimed_actions`, `unrecorded_claims`; `NEVER_RECORDED` actions are always refused), and it neither overclaims
   nor promises an action (`promises_action`). Attach the numbers from the records yourself and build the evidence from the
   action log and the returned reports. Record each report's kept and refused counts and reasons (`REPORT_REFUSALS`; the
   ledger point `team.agent_report`).
4. **Budgets** (steps, seconds, euros per turn), checked by code: when one ends, end the turn with what was done recorded
   (`AGENT_STOPS`).
5. **Fallback before the first write only.** A missing, refused, late, invalid or failing model, or a budget that ends
   before any write, or a plan followed by no write on a task still open: the rules run the turn and the reason is
   recorded (`FALLBACKS`, now with `budget`, `no_action`, and `person_entry` for a turn a person's own message starts).
   Mark the delivery as the rules' whenever they take a turn (and when an earlier attempt ran without the agent arm), so a
   retry never runs a model on top of their writes. Refuse a write whose count could not be recorded. After a write never run the rules on top: end the turn
   (`ended`) and record its partial state.
6. **One turn per delivery.** A retry must not repeat actions. Hold a lease on the delivery while the turn runs (no retry
   starts, a failed attempt waits for the lease's end), count each write on the delivery before it runs, never run again a
   turn cut off after a write, and start nothing for a delivery handed over after its turn ended (`repeat`). Give the
   agent arm's delivery its own time limit (its seconds and a margin); the rules keep theirs.
7. **Records.** One `AgentTurnRecord` per turn (the experience kind `team.agent.turn`), every step an `agent.step`, and
   `team.brain.answered` with `acted: agent` (or the fallback). Codes, ids and measures only.

In the R&D studio (`dclab_rnd/teamspace/agent_arm.py`): the loop is `agents.runtime.run` with the team scope of the one
registry plus `team_plan`, `team_read_task` and `team_read_notes`; the budgets are `DCLAB_TEAM_AGENT_STEPS` (16),
`DCLAB_TEAM_AGENT_SECONDS` (180) and `DCLAB_TEAM_AGENT_EUR` (0.10); the lease is the delivery row's `agent_turn`
(`store.agent_turn_claim`, `agent_turn_mark`); the turn's journal (its plan whole, its steps, its reports' kept and refused
sentences) is `<workspace>/teamspace/agent_turns/<run>.json`. A turn a person's own message starts runs the rules. A
person's answer is recorded and carried only from that person's own words (`tools.answer_words`: the turn's message, or an
answer already recorded on the task it was handed from), and a report's numbers may come from the person's own request
(the top task's question), never from a handed-out task's question, which an agent wrote. A Sales or Marketing tool's
values (a call capacity, an offer's terms) are rebuilt from the member's recorded words (`commercial._from_words`), never
taken from a caller, on both arms. The report's `unblocks` text is checked like its sentences.

Limits of the report check, said plainly: claims and numbers are read by word patterns. Other wordings of a claim are not
caught ("Sales rang the 30 accounts", "The leakage audit is complete"), nor a number glued to a word ("top20", "Q3": read
as an identifier). The check lowers the risk; it does not remove it. The arms' comparison (B4) must score invented numbers
and claimed actions against the action log itself, as hard zeros.


## Intelligence (kpi_analysis, intelligence)

Added in `dclab-core` 0.174.0 (2026-11-24):

- **`dclab_core.kpi_analysis`** computes deterministic business-KPI decompositions over a table (no model calls, no
  `dclab_rnd` imports, pure pandas/numpy plus `dclab_core.change`): `windows`, `revenue_chain`
  (Revenue = Buyers × Orders/Buyer × Order Value), `repeat_rate`, `cohort_retention`, `by_segment` (with the
  anonymity floor `FLOOR` and top-5 cap), `flag_share`, `margin`, `coverage`, `year_ago`, and `run_all`. Every
  function returns `{"name", "text", "data"}` where `text` is a short plain-English summary whose numbers are the
  computed figures.
- **`dclab_core.intelligence`** holds the versioned contract `IntelligenceResult` (`dclab_core.intelligence_result.v1`)
  together with `Evidence`, `Finding`, `RoleReport`, `parse`, `validate`, and `digest`. `validate(findings, evidence,
  said, unsaid=...)` enforces that every evidence id exists, every number in a finding's text comes from the person's
  words or cited evidence texts, and any `fact` without valid evidence is downgraded to a `hypothesis`.
- **Host responsibility:** `dclab_core` has no text-citation dependency of its own, so the host passes its own
  `unsaid(text, sources) -> list[str]` function to `validate` (in this repository, `dclab_rnd.cited.unsaid`), and
  appends only the computed `Evidence` items — never a role's free text — to what the Lead is allowed to cite.

## Few-shot prediction on a table (2026-12-07, dclab-core 0.176.0)

A person uploads a table, names the column to predict and how many labelled rows the model may learn from; the DCLab
GLiNER table model is tuned on those rows and answers for the others. `dclab_core` holds the parts that must not depend
on a model; the model itself runs in the host.

- **`dclab_core.table_text`**: a row as the text the model reads (`fit_bands`, `to_text`), the training lines for the
  k rows (`tune_lines`) and the measured tuning settings (`TUNING_SETTINGS`). It is the same file as the published
  model's `table_text.py` (a test keeps the two equal), so text made here is text the model was trained on.
- **`dclab_core.fewshot`**:
  - `frame_question(column, yes_value=None) -> Framing`: the column as a yes/no question. Two values are used as they
    are; with more values the person names one ("is it X?"); a number becomes "above its middle value?". It raises
    `FramingError` with the reason (and `options`, values to pick) for a column with one value, an identifier, or
    fewer than two rows of either answer.
  - `answers(column, framing)`: each row's answer, missing where the row has no value (a row to predict).
  - `choose_rows(answer, k, seed) -> Rows`: the k rows to learn from (both answers among them, never a row without
    an answer), the check rows a score is computed on (at most `CHECK_ROWS`), and the rows to predict.
  - `FewshotRun` (`dclab_core.fewshot_run.v1`): the record of a run: counts, the question's kind, k, the model, the
    device, the scores and the seconds. Never a cell value.
- **Where the calls go in the main product.** Nothing is wired there (the main product has no GLiNER runtime yet).
  When it gets one: call `frame_question` and `choose_rows` in the request handler, so a refusal is said before any
  work is queued; build the model's input with `table_text` in the worker; run the model in a process of its own and
  kill it on stop; keep a `FewshotRun` beside the predictions. In this repository that is `dclab_rnd/fewshot/`
  (`service.py`, the host; `runner.py`, the script the GLiNER Python runs, which imports nothing of DCLab) and the
  job kind `fewshot`.
- **Host responsibility.** The score shown is one table and one choice of rows: say so wherever it is shown, and show
  a simple yardstick fitted on the same rows beside it (here a random forest). The uploaded table is the person's
  data: it stays in the workspace, is not sent anywhere and is not training data.
- **Licence.** The default model, `ShahriarAILab/dclab-gliner-tables-v1`, was trained partly on tables with
  non-commercial, GPL or share-alike terms. It is fine for testing; before it is sold to customers, switch the host's
  model setting to a licence-clean model or take legal advice.
