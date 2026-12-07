/* GENERATED from the server's OpenAPI schema by `make web` (dclab_rnd/agentic/web/client.py, package 13.1).
   Do not edit: change the route, then rebuild. One function per route under /api: DC.client.<name>(path params…, {query, body, headers}). */

(function () {
  'use strict';

  /** @typedef {Object} Answer
   *  @property {*=} answer
   *  @property {*=} proof
   */
  /** @typedef {Object} AnyObject
   */
  /** @typedef {Object} BaseDraftConfirm
   *  @property {*=} target
   *  @property {*=} problem_id
   *  @property {*=} action
   *  @property {*=} expected_revision
   *  @property {*=} allow_stale
   */
  /** @typedef {Object} BaseFactCorrect
   *  @property {*=} target
   *  @property {*=} problem_id
   *  @property {*=} text
   *  @property {*=} expected_revision
   *  @property {*=} reason
   */
  /** @typedef {Object} BaseFactRetire
   *  @property {*=} target
   *  @property {*=} problem_id
   *  @property {*=} expected_revision
   *  @property {*=} reason
   */
  /** @typedef {Object} BaseFactUpsert
   *  @property {*=} target
   *  @property {*=} problem_id
   *  @property {*=} subject
   *  @property {*=} field
   *  @property {*=} text
   *  @property {*=} source
   *  @property {*=} expected_revision
   *  @property {*=} reason
   */
  /** @typedef {Object} BaseMutationResult
   *  @property {*=} entry
   *  @property {*=} revision
   *  @property {*=} unchanged
   *  @property {(Array<*>|null)=} stale_dependents
   *  @property {*=} solution_note
   */
  /** @typedef {Object} BaseView
   *  @property {*=} scope
   *  @property {*=} scope_id
   *  @property {*=} project_id
   *  @property {*=} problem_id
   *  @property {*=} revision
   *  @property {(Array<*>|null)=} active
   *  @property {(Array<*>|null)=} drafts
   *  @property {(Array<*>|null)=} retired
   */
  /** @typedef {Object} Config
   *  @property {(string|null)=} csrf
   *  @property {(boolean|null)=} api_key_configured
   *  @property {(string|null)=} default_model
   *  @property {(Array<*>|null)=} projects
   *  @property {*=} datasets
   */
  /** @typedef {Object} Doc
   */
  /** @typedef {Object} Draft
   *  @property {*=} id
   *  @property {*=} problem
   *  @property {*=} status
   *  @property {*=} assets
   *  @property {*=} solution
   */
  /** @typedef {Object} DraftCreate
   *  @property {*=} problem
   *  @property {*=} pack
   *  @property {*=} intent
   */
  /** @typedef {Object} FewshotStart
   *  @property {string} target
   *  @property {(string|null)=} yes_value
   *  @property {number=} k
   *  @property {number=} seed
   */
  /** @typedef {Object} Fixes
   *  @property {*=} fixes
   *  @property {*=} findings
   */
  /** @typedef {Object} GateApproval
   *  @property {*=} gate
   *  @property {*=} reason
   */
  /** @typedef {Object} Graph
   *  @property {*=} nodes
   *  @property {*=} current
   *  @property {*=} state
   *  @property {*=} moves
   *  @property {*=} transitions
   */
  /** @typedef {Object} HTTPValidationError
   *  @property {Array<ValidationError>=} detail
   */
  /** @typedef {Object} HandoffHistoryDoc
   *  @property {*=} project_id
   *  @property {*=} problem_id
   *  @property {*=} title
   *  @property {*=} count
   *  @property {(Array<*>|null)=} entries
   *  @property {(Array<*>|null)=} lines
   */
  /** @typedef {Object} InternMessage
   *  @property {*=} text
   */
  /** @typedef {Object} InternStart
   *  @property {*=} task
   *  @property {*=} project_id
   *  @property {*=} budget
   */
  /** @typedef {Object} InternStatus
   *  @property {*=} mode
   *  @property {*=} model
   *  @property {*=} tools
   */
  /** @typedef {Object} Lesson
   *  @property {*=} id
   *  @property {*=} status
   *  @property {*=} claim
   *  @property {*=} scope
   */
  /** @typedef {Object} LessonReview
   *  @property {*=} action
   *  @property {*=} reason
   *  @property {*=} claim
   *  @property {*=} against
   *  @property {*=} next_test
   */
  /** @typedef {Object} Lessons
   *  @property {(Array<*>|null)=} lessons
   *  @property {*=} label
   */
  /** @typedef {Object} MemoryCorrection
   *  @property {*=} text
   *  @property {*=} reason
   *  @property {*=} project_id
   */
  /** @typedef {Object} MemoryItemDoc
   *  @property {*=} id
   *  @property {*=} kind
   *  @property {*=} scope
   *  @property {*=} text
   *  @property {*=} status
   */
  /** @typedef {Object} MemoryProposal
   *  @property {*=} message
   *  @property {*=} source
   */
  /** @typedef {Object} MemoryRetirement
   *  @property {*=} reason
   *  @property {*=} project_id
   */
  /** @typedef {Object} MemoryReview
   *  @property {*=} action
   *  @property {*=} text
   */
  /** @typedef {Object} MemoryView
   *  @property {(Array<*>|null)=} items
   *  @property {(Array<*>|null)=} drafts
   *  @property {(Array<*>|null)=} chain
   */
  /** @typedef {Object} ModelsSummary
   *  @property {*=} tiers
   *  @property {*=} purposes
   *  @property {*=} usage
   *  @property {*=} agreement
   */
  /** @typedef {Object} MoveCheck
   *  @property {*=} move
   *  @property {*=} actor
   *  @property {*=} stage
   *  @property {*=} choice
   *  @property {*=} gate
   *  @property {*=} reuse_reason
   */
  /** @typedef {Object} Page
   */
  /** @typedef {Object} PriceScenario
   *  @property {number} price
   *  @property {number} audience
   *  @property {number} target_revenue
   *  @property {Array<(number|null)>} probabilities
   *  @property {string=} outcome
   *  @property {boolean=} independent
   */
  /** @typedef {Object} ProblemCreate
   *  @property {*=} name
   *  @property {*=} description
   *  @property {*=} draft_id
   */
  /** @typedef {Object} ProblemDoc
   *  @property {*=} problem_id
   *  @property {*=} name
   *  @property {*=} project_id
   *  @property {*=} workspace_id
   *  @property {*=} status
   *  @property {*=} revision
   */
  /** @typedef {Object} ProblemSummaryView
   *  @property {*=} schema_version
   *  @property {*=} project_id
   *  @property {*=} problem_id
   *  @property {*=} project_revision
   *  @property {*=} problem_revision
   *  @property {*=} resume_url
   *  @property {(Array<*>|null)=} active_facts
   *  @property {(Array<*>|null)=} recent_decisions
   *  @property {(Array<*>|null)=} open_questions
   *  @property {(Array<*>|null)=} pending_approvals
   *  @property {(Array<*>|null)=} pending_drafts
   *  @property {*=} next_proposed_action
   *  @property {(Array<*>|null)=} personal_preferences
   *  @property {*=} omitted_count
   *  @property {*=} text
   */
  /** @typedef {Object} ProblemsView
   *  @property {*=} project_id
   *  @property {*=} default_problem_id
   *  @property {(Array<*>|null)=} problems
   */
  /** @typedef {Object} Project
   *  @property {(string|null)=} id
   *  @property {*=} name
   *  @property {*=} goal
   *  @property {*=} industry
   *  @property {*=} data
   *  @property {*=} tables
   *  @property {*=} solution
   *  @property {*=} settings
   *  @property {*=} stages
   *  @property {*=} records
   *  @property {*=} activity
   *  @property {*=} transitions
   *  @property {*=} graph
   *  @property {*=} memory
   *  @property {*=} programme_plan
   */
  /** @typedef {Object} ProjectCreate
   *  @property {*=} name
   *  @property {*=} industry
   *  @property {*=} goal
   */
  /** @typedef {Object} ProjectPatch
   *  @property {*=} name
   *  @property {*=} goal
   *  @property {*=} industry
   *  @property {*=} settings
   *  @property {*=} policy
   */
  /** @typedef {Object} Proposal
   *  @property {*=} target
   *  @property {*=} task
   *  @property {*=} forbidden
   *  @property {*=} identifiers
   */
  /** @typedef {Object} ProposalRequest
   *  @property {*=} target
   *  @property {*=} task
   */
  /** @typedef {Object} Question
   *  @property {*=} question
   */
  /** @typedef {Object} Review
   *  @property {*=} summary
   *  @property {*=} cells
   *  @property {*=} findings
   *  @property {*=} fixes_available
   */
  /** @typedef {Object} RoutingChange
   *  @property {*=} purpose
   *  @property {*=} setting
   *  @property {*=} tier
   *  @property {*=} reason
   *  @property {(number|null)=} cap_eur_month
   *  @property {boolean=} override
   */
  /** @typedef {Object} Run
   *  @property {(string|null)=} id
   *  @property {*=} status
   *  @property {(Array<*>|null)=} events
   */
  /** @typedef {Object} RunRequest
   *  @property {string=} project
   *  @property {string=} goal
   *  @property {Array<string>=} datasets
   *  @property {string=} model
   *  @property {number=} max_experiments
   *  @property {number=} max_rows
   *  @property {number=} repeats
   *  @property {number=} max_minutes
   */
  /** @typedef {Object} SampleChoice
   *  @property {*=} key
   */
  /** @typedef {Object} Session
   *  @property {*=} id
   *  @property {*=} status
   *  @property {*=} task
   *  @property {*=} project_id
   *  @property {*=} steps
   *  @property {*=} trace
   */
  /** @typedef {Object} SolutionBody
   *  @property {*=} target
   *  @property {*=} task
   *  @property {*=} positive_label
   *  @property {*=} prediction_moment
   *  @property {*=} forbidden
   *  @property {*=} identifiers
   *  @property {*=} time_column
   *  @property {*=} group_column
   *  @property {*=} text_columns
   *  @property {*=} metric
   *  @property {*=} notes
   *  @property {*=} label_source_column
   *  @property {*=} capacity_k
   *  @property {*=} capacity_period
   */
  /** @typedef {Object} StageApproval
   *  @property {*=} choice
   */
  /** @typedef {Object} Status
   *  @property {(string|null)=} status
   */
  /** @typedef {Object} StudySpec
   *  @property {number} base_price
   *  @property {number} horizon_days
   *  @property {string} outcome
   *  @property {string} design
   *  @property {string} design_basis
   */
  /** @typedef {Object} TaskPlanConfirm
   *  @property {*=} answer
   */
  /** @typedef {Object} TeamAgentJobDoc
   *  @property {*=} name
   *  @property {*=} kind
   *  @property {*=} identity
   *  @property {*=} responsibility
   *  @property {(Array<*>|null)=} actions
   *  @property {(Array<*>|null)=} required_report
   *  @property {(Array<*>|null)=} report_in_words
   *  @property {(Array<*>|null)=} reads
   *  @property {(Array<*>|null)=} may_never
   *  @property {(Array<*>|null)=} forbidden
   *  @property {*=} text
   */
  /** @typedef {Object} TeamBrainDoc
   *  @property {*=} role
   *  @property {*=} arm
   *  @property {*=} source
   *  @property {*=} setting
   */
  /** @typedef {Object} TeamBrainSet
   *  @property {*=} arm
   *  @property {*=} reason
   */
  /** @typedef {Object} TeamBrainsDoc
   *  @property {(Array<*>|null)=} roles
   *  @property {(Array<*>|null)=} arms
   *  @property {*=} default
   *  @property {*=} override
   *  @property {(Array<*>|null)=} history
   */
  /** @typedef {Object} TeamCreate
   *  @property {*=} name
   *  @property {*=} kind
   */
  /** @typedef {Object} TeamDoc
   *  @property {*=} id
   *  @property {*=} name
   *  @property {*=} kind
   *  @property {*=} kind_label
   *  @property {*=} created
   *  @property {(Array<*>|null)=} members
   */
  /** @typedef {Object} TeamMemberAdd
   *  @property {*=} user_id
   */
  /** @typedef {Object} TeamMembershipDoc
   *  @property {*=} team_id
   *  @property {*=} user_id
   *  @property {*=} since
   *  @property {*=} added
   */
  /** @typedef {Object} TeamMessageDoc
   *  @property {*=} id
   *  @property {*=} thread_id
   *  @property {*=} seq
   *  @property {*=} author
   *  @property {*=} text
   *  @property {*=} handoff
   *  @property {*=} visibility
   *  @property {*=} created_at
   */
  /** @typedef {Object} TeamMessagePost
   *  @property {*=} text
   *  @property {(string|null)=} ask
   *  @property {(string|null)=} task_id
   *  @property {(string|null)=} response_id
   */
  /** @typedef {Object} TeamRename
   *  @property {*=} name
   */
  /** @typedef {Object} TeamTaskView
   *  @property {*=} project_id
   *  @property {*=} task
   *  @property {(Array<*>|null)=} children
   *  @property {(Array<*>|null)=} actions
   *  @property {(Array<*>|null)=} reports
   *  @property {(Array<*>|null)=} child_reports
   *  @property {*=} join
   *  @property {*=} next_owner
   *  @property {(Array<*>|null)=} deliveries
   */
  /** @typedef {Object} TeamThreadDoc
   *  @property {*=} id
   *  @property {*=} project_id
   *  @property {*=} problem_id
   *  @property {*=} team
   *  @property {*=} team_label
   *  @property {*=} created_at
   *  @property {*=} created_by
   *  @property {*=} messages
   *  @property {*=} access
   *  @property {*=} opened
   */
  /** @typedef {Object} TeamThreadOpen
   *  @property {*=} team
   */
  /** @typedef {Object} TeamThreadView
   *  @property {*=} thread
   *  @property {(Array<*>|null)=} messages
   *  @property {*=} access
   */
  /** @typedef {Object} TeamWorkReconciled
   *  @property {(Array<*>|null)=} stale
   *  @property {(Array<*>|null)=} alerts
   */
  /** @typedef {Object} ValidationError
   *  @property {Array<(string|number)>} loc
   *  @property {string} msg
   *  @property {string} type
   *  @property {*=} input
   *  @property {Object=} ctx
   */
  /** @typedef {Object} Verdict
   *  @property {*=} move
   *  @property {*=} status
   *  @property {*=} message
   */
  /** @typedef {Object} Workspace
   *  @property {*=} projects
   *  @property {*=} needs
   *  @property {*=} stats
   */
  /** @typedef {Object} WorkspaceOverview
   *  @property {(Array<*>|null)=} conversations
   *  @property {(Array<*>|null)=} open_tasks
   *  @property {(Array<*>|null)=} projects
   */

  const ROUTES = {
    adminBench: ["GET", "/admin/bench", [], []],
    adminBenchMonitors: ["GET", "/admin/bench/monitors", [], ["days"]],
    adminBenchVersions: ["GET", "/admin/bench/versions", [], []],
    adminControl: ["GET", "/admin/control", [], []],
    adminControlSet: ["POST", "/admin/control", [], []],
    adminResumeModels: ["POST", "/admin/control/resume-models", [], []],
    adminStopJobs: ["POST", "/admin/control/stop-jobs", [], []],
    adminMe: ["GET", "/admin/me", [], []],
    adminPassword: ["POST", "/admin/password", [], []],
    adminSignin: ["POST", "/admin/signin", [], []],
    adminSignout: ["POST", "/admin/signout", [], []],
    me: ["GET", "/auth/me", [], []],
    signIn: ["POST", "/auth/password", [], []],
    signOut: ["POST", "/auth/signout", [], []],
    tokens: ["GET", "/auth/tokens", [], []],
    newToken: ["POST", "/auth/tokens", [], []],
    revokeToken: ["DELETE", "/auth/tokens/{token_id}", ["token_id"], []],
    switchWorkspace: ["POST", "/auth/workspace", [], []],
    myBudget: ["GET", "/budget", [], []],
    configuration: ["GET", "/config", [], []],
    connectorsStatus: ["GET", "/connectors", [], []],
    kaggleSearch: ["POST", "/connectors/kaggle/search", [], []],
    readConsent: ["GET", "/consent", [], []],
    setConsent: ["PUT", "/consent", [], []],
    datasetsCatalog: ["GET", "/datasets", [], []],
    failureCandidates: ["GET", "/datasets/failures", [], []],
    reviewFailure: ["POST", "/datasets/failures/{candidate_id}/review", ["candidate_id"], []],
    datasetsLineage: ["GET", "/datasets/lineage", [], ["path"]],
    decideRoute: ["POST", "/decide", [], []],
    decideChoose: ["POST", "/decide/choose", [], []],
    listDrafts: ["GET", "/drafts", [], []],
    createDraft: ["POST", "/drafts", [], []],
    deleteDraft: ["DELETE", "/drafts/{draft_id}", ["draft_id"], []],
    readDraft: ["GET", "/drafts/{draft_id}", ["draft_id"], []],
    editDraft: ["PATCH", "/drafts/{draft_id}", ["draft_id"], []],
    answersNotebook: ["GET", "/drafts/{draft_id}/answers/notebook", ["draft_id"], []],
    editAnswer: ["POST", "/drafts/{draft_id}/answers/{n}/edit", ["draft_id", "n"], []],
    saveAnswer: ["POST", "/drafts/{draft_id}/answers/{n}/save", ["draft_id", "n"], []],
    downloadAsset: ["GET", "/drafts/{draft_id}/assets/{asset_id}/download", ["draft_id", "asset_id"], []],
    assetRows: ["GET", "/drafts/{draft_id}/assets/{asset_id}/rows", ["draft_id", "asset_id"], ["offset", "limit"]],
    setBrief: ["POST", "/drafts/{draft_id}/brief", ["draft_id"], []],
    build: ["POST", "/drafts/{draft_id}/build", ["draft_id"], []],
    buildAndRun: ["POST", "/drafts/{draft_id}/build/run", ["draft_id"], []],
    draftCard: ["GET", "/drafts/{draft_id}/card", ["draft_id"], []],
    refreshDashboard: ["POST", "/drafts/{draft_id}/dashboard/refresh", ["draft_id"], []],
    upload: ["PUT", "/drafts/{draft_id}/data", ["draft_id"], ["filename"]],
    dataCloud: ["POST", "/drafts/{draft_id}/data/cloud", ["draft_id"], []],
    dataDatabase: ["POST", "/drafts/{draft_id}/data/database", ["draft_id"], []],
    bringTable: ["POST", "/drafts/{draft_id}/data/from-draft", ["draft_id"], []],
    dataHf: ["POST", "/drafts/{draft_id}/data/hf", ["draft_id"], []],
    dataKaggle: ["POST", "/drafts/{draft_id}/data/kaggle", ["draft_id"], []],
    sample: ["POST", "/drafts/{draft_id}/data/sample", ["draft_id"], []],
    syntheticData: ["POST", "/drafts/{draft_id}/data/synthetic", ["draft_id"], []],
    designSynthetic: ["POST", "/drafts/{draft_id}/data/synthetic/design", ["draft_id"], []],
    events: ["GET", "/drafts/{draft_id}/events", ["draft_id"], ["after", "wait"]],
    draftFitAccept: ["POST", "/drafts/{draft_id}/fit/accept", ["draft_id"], []],
    chooseIntent: ["POST", "/drafts/{draft_id}/intent", ["draft_id"], []],
    draftMap: ["GET", "/drafts/{draft_id}/map", ["draft_id"], []],
    drawMap: ["POST", "/drafts/{draft_id}/map", ["draft_id"], []],
    editMap: ["POST", "/drafts/{draft_id}/map/edit", ["draft_id"], []],
    message: ["POST", "/drafts/{draft_id}/messages", ["draft_id"], []],
    draftNoDataSolution: ["POST", "/drafts/{draft_id}/no-data-solution", ["draft_id"], []],
    choosePack: ["POST", "/drafts/{draft_id}/pack", ["draft_id"], []],
    preparedTable: ["GET", "/drafts/{draft_id}/prepared", ["draft_id"], ["format"]],
    draftSettings: ["PUT", "/drafts/{draft_id}/settings", ["draft_id"], []],
    draftSolution: ["PUT", "/drafts/{draft_id}/solution", ["draft_id"], []],
    draftSolutionMap: ["GET", "/drafts/{draft_id}/solution-map", ["draft_id"], []],
    draftProposal: ["POST", "/drafts/{draft_id}/solution/proposal", ["draft_id"], []],
    teamBoard: ["GET", "/drafts/{draft_id}/team", ["draft_id"], []],
    teamWalk: ["POST", "/drafts/{draft_id}/team", ["draft_id"], []],
    twinView: ["GET", "/drafts/{draft_id}/twin", ["draft_id"], []],
    twinBudget: ["POST", "/drafts/{draft_id}/twin/budget", ["draft_id"], []],
    twinMessage: ["POST", "/drafts/{draft_id}/twin/messages", ["draft_id"], []],
    twinPick: ["POST", "/drafts/{draft_id}/twin/pick", ["draft_id"], []],
    editUnderstanding: ["POST", "/drafts/{draft_id}/understanding", ["draft_id"], []],
    evaluationBoard: ["GET", "/evaluation", [], []],
    evidenceLibrary: ["GET", "/evidence", [], []],
    evidenceAsk: ["POST", "/evidence/ask", [], []],
    evidenceRecord: ["GET", "/evidence/{record_id}", ["record_id"], []],
    experienceErrors: ["GET", "/experience/errors", [], ["days"]],
    experienceQuery: ["GET", "/experience/queries/{name}", ["name"], ["request", "project", "draft", "visit", "days"]],
    experienceSearch: ["GET", "/experience/search", [], ["person", "project", "draft", "kind", "text", "code", "since", "until", "limit", "request", "trace"]],
    experienceSessions: ["GET", "/experience/sessions", [], ["limit"]],
    deleteSession: ["DELETE", "/experience/sessions/{visit}", ["visit"], []],
    experienceSession: ["GET", "/experience/sessions/{visit}", ["visit"], ["model_text"]],
    experienceUi: ["POST", "/experience/ui", [], []],
    giveFeedback: ["POST", "/feedback", [], []],
    fewshotRuns: ["GET", "/fewshot/runs", [], []],
    fewshotUpload: ["PUT", "/fewshot/runs", [], ["filename"]],
    fewshotDelete: ["DELETE", "/fewshot/runs/{run_id}", ["run_id"], []],
    fewshotRun: ["GET", "/fewshot/runs/{run_id}", ["run_id"], []],
    fewshotPredictions: ["GET", "/fewshot/runs/{run_id}/predictions.csv", ["run_id"], []],
    fewshotStart: ["POST", "/fewshot/runs/{run_id}/start", ["run_id"], []],
    fewshotStatus: ["GET", "/fewshot/status", [], []],
    internStatus: ["GET", "/intern", [], []],
    internList: ["GET", "/intern/sessions", [], []],
    internStart: ["POST", "/intern/sessions", [], ["wait"]],
    internDelete: ["DELETE", "/intern/sessions/{session_id}", ["session_id"], []],
    internGet: ["GET", "/intern/sessions/{session_id}", ["session_id"], []],
    internMessage: ["POST", "/intern/sessions/{session_id}/message", ["session_id"], ["wait"]],
    listJobs: ["GET", "/jobs", [], ["kind", "active", "limit"]],
    readJob: ["GET", "/jobs/{job_id}", ["job_id"], []],
    retryJob: ["POST", "/jobs/{job_id}/retry", ["job_id"], []],
    stopJob: ["POST", "/jobs/{job_id}/stop", ["job_id"], []],
    problemKinds: ["GET", "/kinds", [], []],
    knowledge: ["GET", "/knowledge", [], []],
    labBenchmarkRoute: ["GET", "/lab/benchmark", [], []],
    labSummaryRoute: ["GET", "/lab/summary", [], []],
    learnPacks: ["GET", "/learn/packs", [], []],
    learnPolicy: ["GET", "/learn/policy", [], []],
    ledgerBlindNext: ["GET", "/ledger/blind/next", [], ["point", "skip"]],
    ledgerBlindLabel: ["POST", "/ledger/blind/{record_id}", ["record_id"], []],
    ledgerQueue: ["GET", "/ledger/queue", [], ["point", "limit", "skip", "order"]],
    ledgerRouting: ["GET", "/ledger/routing", [], []],
    ledgerRoute: ["POST", "/ledger/routing", [], []],
    ledgerSummary: ["GET", "/ledger/summary", [], []],
    listLessons: ["GET", "/lessons", [], ["project_id", "status"]],
    reviewLesson: ["POST", "/lessons/{lesson_id}/review", ["lesson_id"], []],
    memoryView: ["GET", "/memory", [], ["project_id", "problem_id"]],
    memoryPropose: ["POST", "/memory/proposals", [], []],
    memoryCorrect: ["POST", "/memory/{item_id}/correct", ["item_id"], []],
    memoryRetire: ["POST", "/memory/{item_id}/retire", ["item_id"], []],
    memoryReview: ["POST", "/memory/{item_id}/review", ["item_id"], []],
    modelOverview: ["GET", "/models", [], []],
    agentServing: ["GET", "/models/agents", [], []],
    modelRoles: ["GET", "/models/roles", [], []],
    changeRouting: ["POST", "/models/routing", [], []],
    agentScorecard: ["GET", "/models/scorecard", [], []],
    opsEvidenceRecent: ["GET", "/ops/evidence-recent", [], ["limit"]],
    opsJobs: ["GET", "/ops/jobs", [], ["limit"]],
    opsJob: ["GET", "/ops/jobs/{job_id}", ["job_id"], []],
    listPacks: ["GET", "/packs", [], []],
    platformAudit: ["GET", "/platform/audit", [], ["limit", "offset", "kind", "status", "actor", "project"]],
    platformIntegrations: ["GET", "/platform/integrations", [], []],
    platformLimits: ["GET", "/platform/limits", [], []],
    platformPolicies: ["GET", "/platform/policies", [], []],
    platformQuotas: ["GET", "/platform/quotas", [], []],
    listProjects: ["GET", "/projects", [], []],
    createProject: ["POST", "/projects", [], []],
    deleteProject: ["DELETE", "/projects/{project_id}", ["project_id"], []],
    getProject: ["GET", "/projects/{project_id}", ["project_id"], []],
    patchProject: ["PATCH", "/projects/{project_id}", ["project_id"], []],
    approveGate: ["POST", "/projects/{project_id}/approvals", ["project_id"], []],
    askAgent: ["POST", "/projects/{project_id}/ask", ["project_id"], []],
    projectBrief: ["GET", "/projects/{project_id}/brief", ["project_id"], []],
    saveProjectBrief: ["PUT", "/projects/{project_id}/brief", ["project_id"], []],
    getCollectNext: ["GET", "/projects/{project_id}/collect-next", ["project_id"], []],
    collectNext: ["POST", "/projects/{project_id}/collect-next", ["project_id"], ["wait"]],
    uploadData: ["PUT", "/projects/{project_id}/data", ["project_id"], ["filename"]],
    getDataValue: ["GET", "/projects/{project_id}/data-value", ["project_id"], []],
    measureDataValue: ["POST", "/projects/{project_id}/data-value", ["project_id"], ["wait"]],
    useSample: ["POST", "/projects/{project_id}/data/sample", ["project_id"], []],
    getDecision: ["GET", "/projects/{project_id}/decision", ["project_id"], []],
    decisionWhatIf: ["POST", "/projects/{project_id}/decision/what-if", ["project_id"], []],
    projectDecisions: ["GET", "/projects/{project_id}/decisions", ["project_id"], []],
    projectDisagreements: ["GET", "/projects/{project_id}/disagreements", ["project_id"], []],
    projectDisagreementAnswer: ["POST", "/projects/{project_id}/disagreements/{record_id}", ["project_id", "record_id"], []],
    projectEvaluation: ["GET", "/projects/{project_id}/evaluation", ["project_id"], []],
    exportCode: ["GET", "/projects/{project_id}/export/code", ["project_id"], ["check"]],
    exportNotebook: ["GET", "/projects/{project_id}/export/notebook", ["project_id"], []],
    exportReport: ["GET", "/projects/{project_id}/export/report", ["project_id"], []],
    exportSft: ["GET", "/projects/{project_id}/export/sft", ["project_id"], []],
    exportSolutionReport: ["GET", "/projects/{project_id}/export/solution-report", ["project_id"], []],
    projectGraph: ["GET", "/projects/{project_id}/graph", ["project_id"], []],
    checkMove: ["POST", "/projects/{project_id}/graph/check", ["project_id"], []],
    improveProject: ["POST", "/projects/{project_id}/improve", ["project_id"], []],
    adoptImprovement: ["POST", "/projects/{project_id}/improve/adopt", ["project_id"], []],
    getImprovements: ["GET", "/projects/{project_id}/improvements", ["project_id"], []],
    decideLeakageAdvice: ["POST", "/projects/{project_id}/leakage/decide", ["project_id"], []],
    projectLessons: ["POST", "/projects/{project_id}/lessons", ["project_id"], []],
    projectLineage: ["GET", "/projects/{project_id}/lineage", ["project_id"], ["path"]],
    projectMemoryBaseView: ["GET", "/projects/{project_id}/memory/base", ["project_id"], ["target", "problem_id"]],
    projectMemoryBaseUpsert: ["POST", "/projects/{project_id}/memory/base", ["project_id"], []],
    projectMemoryBaseReconcile: ["POST", "/projects/{project_id}/memory/base/reconcile", ["project_id"], ["problem_id"]],
    projectMemoryBaseConfirm: ["POST", "/projects/{project_id}/memory/base/{entry_id}/confirm", ["project_id", "entry_id"], []],
    projectMemoryBaseCorrect: ["POST", "/projects/{project_id}/memory/base/{entry_id}/correct", ["project_id", "entry_id"], []],
    projectMemoryBaseRetire: ["POST", "/projects/{project_id}/memory/base/{entry_id}/retire", ["project_id", "entry_id"], []],
    projectMemorySummary: ["GET", "/projects/{project_id}/memory/summary", ["project_id"], ["problem_id"]],
    removeMemoryNote: ["DELETE", "/projects/{project_id}/memory/{note_id}", ["project_id", "note_id"], []],
    uploadNewerRows: ["PUT", "/projects/{project_id}/newer-rows/{name}", ["project_id", "name"], ["filename"]],
    addOwnCell: ["POST", "/projects/{project_id}/notebook/cells", ["project_id"], []],
    deleteNotebookCell: ["DELETE", "/projects/{project_id}/notebook/cells/{cell_id}", ["project_id", "cell_id"], []],
    answerNotebookCell: ["POST", "/projects/{project_id}/notebook/cells/{cell_id}/answer", ["project_id", "cell_id"], []],
    notebookKernel: ["GET", "/projects/{project_id}/notebook/kernel", ["project_id"], []],
    restartNotebookKernel: ["POST", "/projects/{project_id}/notebook/restart", ["project_id"], []],
    runNotebookCell: ["POST", "/projects/{project_id}/notebook/run", ["project_id"], []],
    writeNotebookCell: ["POST", "/projects/{project_id}/notebook/write", ["project_id"], []],
    recordOutcome: ["POST", "/projects/{project_id}/outcome", ["project_id"], []],
    projectPipeline: ["GET", "/projects/{project_id}/pipeline", ["project_id"], ["path"]],
    rerunPipelineStep: ["POST", "/projects/{project_id}/pipeline/rerun", ["project_id"], ["step", "wait"]],
    getPriceStudy: ["GET", "/projects/{project_id}/price-scenarios", ["project_id"], ["target_revenue", "independent"]],
    priceAssumptions: ["POST", "/projects/{project_id}/price-scenarios/assumptions", ["project_id"], []],
    preparePriceStudy: ["POST", "/projects/{project_id}/price-scenarios/prepare", ["project_id"], []],
    projectProblemsList: ["GET", "/projects/{project_id}/problems", ["project_id"], []],
    projectProblemsCreate: ["POST", "/projects/{project_id}/problems", ["project_id"], []],
    problemHandoffs: ["GET", "/projects/{project_id}/problems/{problem_id}/handoffs", ["project_id", "problem_id"], []],
    openTeamThread: ["POST", "/projects/{project_id}/problems/{problem_id}/team-threads", ["project_id", "problem_id"], []],
    getProgramme: ["GET", "/projects/{project_id}/programme", ["project_id"], []],
    dropProgrammeLeaf: ["POST", "/projects/{project_id}/programme/drop", ["project_id"], []],
    runProgramme: ["POST", "/projects/{project_id}/programme/run", ["project_id"], ["wait"]],
    getRetrains: ["GET", "/projects/{project_id}/retrain", ["project_id"], []],
    retrainProject: ["POST", "/projects/{project_id}/retrain", ["project_id"], ["wait"]],
    reviewProjectNotebook: ["GET", "/projects/{project_id}/review", ["project_id"], []],
    confirmReview: ["POST", "/projects/{project_id}/review", ["project_id"], []],
    reviewProjectFixes: ["POST", "/projects/{project_id}/review/fixes", ["project_id"], []],
    runAll: ["POST", "/projects/{project_id}/run", ["project_id"], ["start", "wait"]],
    saveSolution: ["PUT", "/projects/{project_id}/solution", ["project_id"], []],
    solutionProposal: ["POST", "/projects/{project_id}/solution/proposal", ["project_id"], []],
    approveStage: ["POST", "/projects/{project_id}/stages/{stage}/approve", ["project_id", "stage"], []],
    runStage: ["POST", "/projects/{project_id}/stages/{stage}/run", ["project_id", "stage"], ["wait", "reuse_reason"]],
    projectSteps: ["GET", "/projects/{project_id}/steps", ["project_id"], ["stage", "decision"]],
    uploadTable: ["PUT", "/projects/{project_id}/tables/{name}", ["project_id", "name"], ["filename"]],
    projectTaskPlan: ["GET", "/projects/{project_id}/task-plan", ["project_id"], []],
    confirmTaskPlan: ["POST", "/projects/{project_id}/task-plan/confirm", ["project_id"], []],
    projectTeam: ["GET", "/projects/{project_id}/team", ["project_id"], []],
    projectTeamWalk: ["POST", "/projects/{project_id}/team", ["project_id"], []],
    readTeamTask: ["GET", "/projects/{project_id}/team-tasks/{task_id}", ["project_id", "task_id"], []],
    readTeamThread: ["GET", "/projects/{project_id}/team-threads/{thread_id}", ["project_id", "thread_id"], ["after"]],
    teamThreadEvents: ["GET", "/projects/{project_id}/team-threads/{thread_id}/events", ["project_id", "thread_id"], ["after", "wait"]],
    postTeamMessage: ["POST", "/projects/{project_id}/team-threads/{thread_id}/messages", ["project_id", "thread_id"], []],
    projectTwinRuns: ["GET", "/projects/{project_id}/twin", ["project_id"], []],
    runTwin: ["POST", "/projects/{project_id}/twin", ["project_id"], []],
    projectWorkflowRun: ["GET", "/projects/{project_id}/workflow-run", ["project_id"], []],
    research: ["GET", "/research", [], []],
    researchFile: ["GET", "/research/file", [], ["path"]],
    agentRoles: ["GET", "/roles", [], []],
    runs: ["GET", "/runs", [], []],
    start: ["POST", "/runs", [], []],
    detail: ["GET", "/runs/{run_id}", ["run_id"], []],
    export: ["GET", "/runs/{run_id}/export", ["run_id"], []],
    pause: ["POST", "/runs/{run_id}/pause", ["run_id"], []],
    resume: ["POST", "/runs/{run_id}/resume", ["run_id"], []],
    artifact: ["GET", "/runs/{run_id}/trials/{trial_id}/{filename}", ["run_id", "trial_id", "filename"], []],
    samples: ["GET", "/samples", [], []],
    studentsRegister: ["GET", "/students", [], []],
    studioStatus: ["GET", "/studio", [], []],
    syntheticTemplates: ["GET", "/synthetic/templates", [], []],
    teamAgentJob: ["GET", "/team-agents/{name}", ["name"], []],
    teamBrains: ["GET", "/team-brains", [], []],
    setTeamBrain: ["PUT", "/team-brains/{role}", ["role"], []],
    myTeamThreads: ["GET", "/team-threads", [], ["project_id"]],
    teamSettings: ["GET", "/team/settings", [], []],
    setTeamSettings: ["PUT", "/team/settings", [], []],
    teamWalks: ["GET", "/teams", [], []],
    twinSessions: ["GET", "/twin/sessions", [], ["limit"]],
    twinSettings: ["GET", "/twin/settings", [], []],
    setTwinSettings: ["PUT", "/twin/settings", [], []],
    workspace: ["GET", "/workspace", [], []],
    memberBudgets: ["GET", "/workspace/budgets", [], []],
    setMemberBudget: ["PUT", "/workspace/budgets/{user_id}", ["user_id"], []],
    members: ["GET", "/workspace/members", [], []],
    addMember: ["POST", "/workspace/members", [], []],
    removeMember: ["DELETE", "/workspace/members/{user_id}", ["user_id"], []],
    changeMember: ["PATCH", "/workspace/members/{user_id}", ["user_id"], []],
    workspaceOverview: ["GET", "/workspace/overview", [], ["project_id"]],
    listTeams: ["GET", "/workspace/teams", [], ["user_id"]],
    createTeam: ["POST", "/workspace/teams", [], []],
    deleteTeam: ["DELETE", "/workspace/teams/{team_id}", ["team_id"], []],
    renameTeam: ["PATCH", "/workspace/teams/{team_id}", ["team_id"], []],
    addTeamMember: ["POST", "/workspace/teams/{team_id}/members", ["team_id"], []],
    removeTeamMember: ["DELETE", "/workspace/teams/{team_id}/members/{user_id}", ["team_id", "user_id"], []],
    teamMemoryBaseView: ["GET", "/workspace/teams/{team_id}/memory/base", ["team_id"], []],
    teamMemoryBaseUpsert: ["POST", "/workspace/teams/{team_id}/memory/base", ["team_id"], []],
    teamMemoryBaseCorrect: ["POST", "/workspace/teams/{team_id}/memory/base/{entry_id}/correct", ["team_id", "entry_id"], []],
  };

  function build(name, args) {
    const [, template, params, query] = ROUTES[name];
    let i = 0;
    const path = template.replace(/\{(\w+)\}/g, (_, key) => {
      const value = args[i++];
      if (value === undefined || value === null || value === '') throw new Error(`DC.client.${name} needs ${key}`);
      return encodeURIComponent(value);
    });
    const opts = args[params.length] || {};
    const pairs = [];
    Object.entries(opts.query || {}).forEach(([key, value]) => {
      if (!query.includes(key)) throw new Error(`DC.client.${name} has no query parameter ${key}`);
      if (value !== undefined && value !== null && value !== '') pairs.push(encodeURIComponent(key) + '=' + encodeURIComponent(value));
    });
    return { path: pairs.length ? path + '?' + pairs.join('&') : path, opts };
  }
  function call(name, args) {
    const { path, opts } = build(name, args);
    const { query, ...rest } = opts;
    return window.DC.api(path, Object.assign({}, rest, { method: ROUTES[name][0] }));
  }

  const client = { path: {}, href: {} };
  /** GET /api/admin/bench: Admin Bench
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminBench = (...args) => call('adminBench', args);
  client.path.adminBench = (...args) => build('adminBench', args).path;
  client.href.adminBench = (...args) => '/api' + build('adminBench', args).path;
  /** GET /api/admin/bench/monitors: Admin Bench Monitors
   *  @param {{query?: {days?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminBenchMonitors = (...args) => call('adminBenchMonitors', args);
  client.path.adminBenchMonitors = (...args) => build('adminBenchMonitors', args).path;
  client.href.adminBenchMonitors = (...args) => '/api' + build('adminBenchMonitors', args).path;
  /** GET /api/admin/bench/versions: Admin Bench Versions
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminBenchVersions = (...args) => call('adminBenchVersions', args);
  client.path.adminBenchVersions = (...args) => build('adminBenchVersions', args).path;
  client.href.adminBenchVersions = (...args) => '/api' + build('adminBenchVersions', args).path;
  /** GET /api/admin/control: Admin Control
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminControl = (...args) => call('adminControl', args);
  client.path.adminControl = (...args) => build('adminControl', args).path;
  client.href.adminControl = (...args) => '/api' + build('adminControl', args).path;
  /** POST /api/admin/control: Admin Control Set
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminControlSet = (...args) => call('adminControlSet', args);
  client.path.adminControlSet = (...args) => build('adminControlSet', args).path;
  /** POST /api/admin/control/resume-models: Admin Resume Models
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminResumeModels = (...args) => call('adminResumeModels', args);
  client.path.adminResumeModels = (...args) => build('adminResumeModels', args).path;
  /** POST /api/admin/control/stop-jobs: Admin Stop Jobs
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminStopJobs = (...args) => call('adminStopJobs', args);
  client.path.adminStopJobs = (...args) => build('adminStopJobs', args).path;
  /** GET /api/admin/me: Admin Me
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminMe = (...args) => call('adminMe', args);
  client.path.adminMe = (...args) => build('adminMe', args).path;
  client.href.adminMe = (...args) => '/api' + build('adminMe', args).path;
  /** POST /api/admin/password: Admin Password
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminPassword = (...args) => call('adminPassword', args);
  client.path.adminPassword = (...args) => build('adminPassword', args).path;
  /** POST /api/admin/signin: Admin Signin
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminSignin = (...args) => call('adminSignin', args);
  client.path.adminSignin = (...args) => build('adminSignin', args).path;
  /** POST /api/admin/signout: Admin Signout
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adminSignout = (...args) => call('adminSignout', args);
  client.path.adminSignout = (...args) => build('adminSignout', args).path;
  /** GET /api/auth/me: Me
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.me = (...args) => call('me', args);
  client.path.me = (...args) => build('me', args).path;
  client.href.me = (...args) => '/api' + build('me', args).path;
  /** POST /api/auth/password: Sign In
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.signIn = (...args) => call('signIn', args);
  client.path.signIn = (...args) => build('signIn', args).path;
  /** POST /api/auth/signout: Sign Out
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.signOut = (...args) => call('signOut', args);
  client.path.signOut = (...args) => build('signOut', args).path;
  /** GET /api/auth/tokens: Tokens
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.tokens = (...args) => call('tokens', args);
  client.path.tokens = (...args) => build('tokens', args).path;
  client.href.tokens = (...args) => '/api' + build('tokens', args).path;
  /** POST /api/auth/tokens: New Token
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.newToken = (...args) => call('newToken', args);
  client.path.newToken = (...args) => build('newToken', args).path;
  /** DELETE /api/auth/tokens/{token_id}: Revoke Token
   *  @param {string} token_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.revokeToken = (...args) => call('revokeToken', args);
  client.path.revokeToken = (...args) => build('revokeToken', args).path;
  /** POST /api/auth/workspace: Switch Workspace
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.switchWorkspace = (...args) => call('switchWorkspace', args);
  client.path.switchWorkspace = (...args) => build('switchWorkspace', args).path;
  /** GET /api/budget: My Budget
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.myBudget = (...args) => call('myBudget', args);
  client.path.myBudget = (...args) => build('myBudget', args).path;
  client.href.myBudget = (...args) => '/api' + build('myBudget', args).path;
  /** GET /api/config: Configuration
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Config>} */
  client.configuration = (...args) => call('configuration', args);
  client.path.configuration = (...args) => build('configuration', args).path;
  client.href.configuration = (...args) => '/api' + build('configuration', args).path;
  /** GET /api/connectors: Connectors Status
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.connectorsStatus = (...args) => call('connectorsStatus', args);
  client.path.connectorsStatus = (...args) => build('connectorsStatus', args).path;
  client.href.connectorsStatus = (...args) => '/api' + build('connectorsStatus', args).path;
  /** POST /api/connectors/kaggle/search: Kaggle Search
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.kaggleSearch = (...args) => call('kaggleSearch', args);
  client.path.kaggleSearch = (...args) => build('kaggleSearch', args).path;
  /** GET /api/consent: Read Consent
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.readConsent = (...args) => call('readConsent', args);
  client.path.readConsent = (...args) => build('readConsent', args).path;
  client.href.readConsent = (...args) => '/api' + build('readConsent', args).path;
  /** PUT /api/consent: Set Consent
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.setConsent = (...args) => call('setConsent', args);
  client.path.setConsent = (...args) => build('setConsent', args).path;
  /** GET /api/datasets: Datasets Catalog
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.datasetsCatalog = (...args) => call('datasetsCatalog', args);
  client.path.datasetsCatalog = (...args) => build('datasetsCatalog', args).path;
  client.href.datasetsCatalog = (...args) => '/api' + build('datasetsCatalog', args).path;
  /** GET /api/datasets/failures: Failure Candidates
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.failureCandidates = (...args) => call('failureCandidates', args);
  client.path.failureCandidates = (...args) => build('failureCandidates', args).path;
  client.href.failureCandidates = (...args) => '/api' + build('failureCandidates', args).path;
  /** POST /api/datasets/failures/{candidate_id}/review: Review Failure
   *  @param {string} candidate_id
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.reviewFailure = (...args) => call('reviewFailure', args);
  client.path.reviewFailure = (...args) => build('reviewFailure', args).path;
  /** GET /api/datasets/lineage: Datasets Lineage
   *  @param {{query?: {path?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.datasetsLineage = (...args) => call('datasetsLineage', args);
  client.path.datasetsLineage = (...args) => build('datasetsLineage', args).path;
  client.href.datasetsLineage = (...args) => '/api' + build('datasetsLineage', args).path;
  /** POST /api/decide: Decide Route
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.decideRoute = (...args) => call('decideRoute', args);
  client.path.decideRoute = (...args) => build('decideRoute', args).path;
  /** POST /api/decide/choose: Decide Choose
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.decideChoose = (...args) => call('decideChoose', args);
  client.path.decideChoose = (...args) => build('decideChoose', args).path;
  /** GET /api/drafts: List Drafts
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.listDrafts = (...args) => call('listDrafts', args);
  client.path.listDrafts = (...args) => build('listDrafts', args).path;
  client.href.listDrafts = (...args) => '/api' + build('listDrafts', args).path;
  /** POST /api/drafts: Create Draft
   *  @param {{body: DraftCreate, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.createDraft = (...args) => call('createDraft', args);
  client.path.createDraft = (...args) => build('createDraft', args).path;
  /** DELETE /api/drafts/{draft_id}: Delete Draft
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.deleteDraft = (...args) => call('deleteDraft', args);
  client.path.deleteDraft = (...args) => build('deleteDraft', args).path;
  /** GET /api/drafts/{draft_id}: Read Draft
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.readDraft = (...args) => call('readDraft', args);
  client.path.readDraft = (...args) => build('readDraft', args).path;
  client.href.readDraft = (...args) => '/api' + build('readDraft', args).path;
  /** PATCH /api/drafts/{draft_id}: Edit Draft
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.editDraft = (...args) => call('editDraft', args);
  client.path.editDraft = (...args) => build('editDraft', args).path;
  /** GET /api/drafts/{draft_id}/answers/notebook: Answers Notebook
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.answersNotebook = (...args) => call('answersNotebook', args);
  client.path.answersNotebook = (...args) => build('answersNotebook', args).path;
  client.href.answersNotebook = (...args) => '/api' + build('answersNotebook', args).path;
  /** POST /api/drafts/{draft_id}/answers/{n}/edit: Edit Answer
   *  @param {string} draft_id
   *  @param {string} n
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.editAnswer = (...args) => call('editAnswer', args);
  client.path.editAnswer = (...args) => build('editAnswer', args).path;
  /** POST /api/drafts/{draft_id}/answers/{n}/save: Save Answer
   *  @param {string} draft_id
   *  @param {string} n
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.saveAnswer = (...args) => call('saveAnswer', args);
  client.path.saveAnswer = (...args) => build('saveAnswer', args).path;
  /** GET /api/drafts/{draft_id}/assets/{asset_id}/download: Download Asset
   *  @param {string} draft_id
   *  @param {string} asset_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.downloadAsset = (...args) => call('downloadAsset', args);
  client.path.downloadAsset = (...args) => build('downloadAsset', args).path;
  client.href.downloadAsset = (...args) => '/api' + build('downloadAsset', args).path;
  /** GET /api/drafts/{draft_id}/assets/{asset_id}/rows: Asset Rows
   *  @param {string} draft_id
   *  @param {string} asset_id
   *  @param {{query?: {offset?: *, limit?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.assetRows = (...args) => call('assetRows', args);
  client.path.assetRows = (...args) => build('assetRows', args).path;
  client.href.assetRows = (...args) => '/api' + build('assetRows', args).path;
  /** POST /api/drafts/{draft_id}/brief: Set Brief
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.setBrief = (...args) => call('setBrief', args);
  client.path.setBrief = (...args) => build('setBrief', args).path;
  /** POST /api/drafts/{draft_id}/build: Build
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.build = (...args) => call('build', args);
  client.path.build = (...args) => build('build', args).path;
  /** POST /api/drafts/{draft_id}/build/run: Build And Run
   *  @param {string} draft_id
   *  @param {{body?: (AnyObject|null), headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.buildAndRun = (...args) => call('buildAndRun', args);
  client.path.buildAndRun = (...args) => build('buildAndRun', args).path;
  /** GET /api/drafts/{draft_id}/card: Draft Card
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.draftCard = (...args) => call('draftCard', args);
  client.path.draftCard = (...args) => build('draftCard', args).path;
  client.href.draftCard = (...args) => '/api' + build('draftCard', args).path;
  /** POST /api/drafts/{draft_id}/dashboard/refresh: Refresh Dashboard
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.refreshDashboard = (...args) => call('refreshDashboard', args);
  client.path.refreshDashboard = (...args) => build('refreshDashboard', args).path;
  /** PUT /api/drafts/{draft_id}/data: Upload
   *  @param {string} draft_id
   *  @param {{query?: {filename?: *}, body: Blob, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.upload = (...args) => call('upload', args);
  client.path.upload = (...args) => build('upload', args).path;
  /** POST /api/drafts/{draft_id}/data/cloud: Data Cloud
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.dataCloud = (...args) => call('dataCloud', args);
  client.path.dataCloud = (...args) => build('dataCloud', args).path;
  /** POST /api/drafts/{draft_id}/data/database: Data Database
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.dataDatabase = (...args) => call('dataDatabase', args);
  client.path.dataDatabase = (...args) => build('dataDatabase', args).path;
  /** POST /api/drafts/{draft_id}/data/from-draft: Bring Table
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.bringTable = (...args) => call('bringTable', args);
  client.path.bringTable = (...args) => build('bringTable', args).path;
  /** POST /api/drafts/{draft_id}/data/hf: Data Hf
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.dataHf = (...args) => call('dataHf', args);
  client.path.dataHf = (...args) => build('dataHf', args).path;
  /** POST /api/drafts/{draft_id}/data/kaggle: Data Kaggle
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.dataKaggle = (...args) => call('dataKaggle', args);
  client.path.dataKaggle = (...args) => build('dataKaggle', args).path;
  /** POST /api/drafts/{draft_id}/data/sample: Sample
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.sample = (...args) => call('sample', args);
  client.path.sample = (...args) => build('sample', args).path;
  /** POST /api/drafts/{draft_id}/data/synthetic: Synthetic Data
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.syntheticData = (...args) => call('syntheticData', args);
  client.path.syntheticData = (...args) => build('syntheticData', args).path;
  /** POST /api/drafts/{draft_id}/data/synthetic/design: Design Synthetic
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.designSynthetic = (...args) => call('designSynthetic', args);
  client.path.designSynthetic = (...args) => build('designSynthetic', args).path;
  /** GET /api/drafts/{draft_id}/events: Events
   *  @param {string} draft_id
   *  @param {{query?: {after?: *, wait?: *}, headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.events = (...args) => call('events', args);
  client.path.events = (...args) => build('events', args).path;
  client.href.events = (...args) => '/api' + build('events', args).path;
  /** POST /api/drafts/{draft_id}/fit/accept: Draft Fit Accept
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.draftFitAccept = (...args) => call('draftFitAccept', args);
  client.path.draftFitAccept = (...args) => build('draftFitAccept', args).path;
  /** POST /api/drafts/{draft_id}/intent: Choose Intent
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.chooseIntent = (...args) => call('chooseIntent', args);
  client.path.chooseIntent = (...args) => build('chooseIntent', args).path;
  /** GET /api/drafts/{draft_id}/map: Draft Map
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.draftMap = (...args) => call('draftMap', args);
  client.path.draftMap = (...args) => build('draftMap', args).path;
  client.href.draftMap = (...args) => '/api' + build('draftMap', args).path;
  /** POST /api/drafts/{draft_id}/map: Draw Map
   *  @param {string} draft_id
   *  @param {{body?: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.drawMap = (...args) => call('drawMap', args);
  client.path.drawMap = (...args) => build('drawMap', args).path;
  /** POST /api/drafts/{draft_id}/map/edit: Edit Map
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.editMap = (...args) => call('editMap', args);
  client.path.editMap = (...args) => build('editMap', args).path;
  /** POST /api/drafts/{draft_id}/messages: Message
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.message = (...args) => call('message', args);
  client.path.message = (...args) => build('message', args).path;
  /** POST /api/drafts/{draft_id}/no-data-solution: Draft No Data Solution
   *  @param {string} draft_id
   *  @param {{body?: (AnyObject|null), headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.draftNoDataSolution = (...args) => call('draftNoDataSolution', args);
  client.path.draftNoDataSolution = (...args) => build('draftNoDataSolution', args).path;
  /** POST /api/drafts/{draft_id}/pack: Choose Pack
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.choosePack = (...args) => call('choosePack', args);
  client.path.choosePack = (...args) => build('choosePack', args).path;
  /** GET /api/drafts/{draft_id}/prepared: Prepared Table
   *  @param {string} draft_id
   *  @param {{query?: {format?: *}, headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.preparedTable = (...args) => call('preparedTable', args);
  client.path.preparedTable = (...args) => build('preparedTable', args).path;
  client.href.preparedTable = (...args) => '/api' + build('preparedTable', args).path;
  /** PUT /api/drafts/{draft_id}/settings: Draft Settings
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.draftSettings = (...args) => call('draftSettings', args);
  client.path.draftSettings = (...args) => build('draftSettings', args).path;
  /** PUT /api/drafts/{draft_id}/solution: Draft Solution
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Draft>} */
  client.draftSolution = (...args) => call('draftSolution', args);
  client.path.draftSolution = (...args) => build('draftSolution', args).path;
  /** GET /api/drafts/{draft_id}/solution-map: Draft Solution Map
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.draftSolutionMap = (...args) => call('draftSolutionMap', args);
  client.path.draftSolutionMap = (...args) => build('draftSolutionMap', args).path;
  client.href.draftSolutionMap = (...args) => '/api' + build('draftSolutionMap', args).path;
  /** POST /api/drafts/{draft_id}/solution/proposal: Draft Proposal
   *  @param {string} draft_id
   *  @param {{body?: (AnyObject|null), headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.draftProposal = (...args) => call('draftProposal', args);
  client.path.draftProposal = (...args) => build('draftProposal', args).path;
  /** GET /api/drafts/{draft_id}/team: Team Board
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.teamBoard = (...args) => call('teamBoard', args);
  client.path.teamBoard = (...args) => build('teamBoard', args).path;
  client.href.teamBoard = (...args) => '/api' + build('teamBoard', args).path;
  /** POST /api/drafts/{draft_id}/team: Team Walk
   *  @param {string} draft_id
   *  @param {{body?: (AnyObject|null), headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.teamWalk = (...args) => call('teamWalk', args);
  client.path.teamWalk = (...args) => build('teamWalk', args).path;
  /** GET /api/drafts/{draft_id}/twin: Twin View
   *  @param {string} draft_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.twinView = (...args) => call('twinView', args);
  client.path.twinView = (...args) => build('twinView', args).path;
  client.href.twinView = (...args) => '/api' + build('twinView', args).path;
  /** POST /api/drafts/{draft_id}/twin/budget: Twin Budget
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.twinBudget = (...args) => call('twinBudget', args);
  client.path.twinBudget = (...args) => build('twinBudget', args).path;
  /** POST /api/drafts/{draft_id}/twin/messages: Twin Message
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.twinMessage = (...args) => call('twinMessage', args);
  client.path.twinMessage = (...args) => build('twinMessage', args).path;
  /** POST /api/drafts/{draft_id}/twin/pick: Twin Pick
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.twinPick = (...args) => call('twinPick', args);
  client.path.twinPick = (...args) => build('twinPick', args).path;
  /** POST /api/drafts/{draft_id}/understanding: Edit Understanding
   *  @param {string} draft_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.editUnderstanding = (...args) => call('editUnderstanding', args);
  client.path.editUnderstanding = (...args) => build('editUnderstanding', args).path;
  /** GET /api/evaluation: Evaluation Board
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.evaluationBoard = (...args) => call('evaluationBoard', args);
  client.path.evaluationBoard = (...args) => build('evaluationBoard', args).path;
  client.href.evaluationBoard = (...args) => '/api' + build('evaluationBoard', args).path;
  /** GET /api/evidence: Evidence Library
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.evidenceLibrary = (...args) => call('evidenceLibrary', args);
  client.path.evidenceLibrary = (...args) => build('evidenceLibrary', args).path;
  client.href.evidenceLibrary = (...args) => '/api' + build('evidenceLibrary', args).path;
  /** POST /api/evidence/ask: Evidence Ask
   *  @param {{body: Question, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.evidenceAsk = (...args) => call('evidenceAsk', args);
  client.path.evidenceAsk = (...args) => build('evidenceAsk', args).path;
  /** GET /api/evidence/{record_id}: Evidence Record
   *  @param {string} record_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.evidenceRecord = (...args) => call('evidenceRecord', args);
  client.path.evidenceRecord = (...args) => build('evidenceRecord', args).path;
  client.href.evidenceRecord = (...args) => '/api' + build('evidenceRecord', args).path;
  /** GET /api/experience/errors: Experience Errors
   *  @param {{query?: {days?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.experienceErrors = (...args) => call('experienceErrors', args);
  client.path.experienceErrors = (...args) => build('experienceErrors', args).path;
  client.href.experienceErrors = (...args) => '/api' + build('experienceErrors', args).path;
  /** GET /api/experience/queries/{name}: Experience Query
   *  @param {string} name
   *  @param {{query?: {request?: *, project?: *, draft?: *, visit?: *, days?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.experienceQuery = (...args) => call('experienceQuery', args);
  client.path.experienceQuery = (...args) => build('experienceQuery', args).path;
  client.href.experienceQuery = (...args) => '/api' + build('experienceQuery', args).path;
  /** GET /api/experience/search: Experience Search
   *  @param {{query?: {person?: *, project?: *, draft?: *, kind?: *, text?: *, code?: *, since?: *, until?: *, limit?: *, request?: *, trace?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.experienceSearch = (...args) => call('experienceSearch', args);
  client.path.experienceSearch = (...args) => build('experienceSearch', args).path;
  client.href.experienceSearch = (...args) => '/api' + build('experienceSearch', args).path;
  /** GET /api/experience/sessions: Experience Sessions
   *  @param {{query?: {limit?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.experienceSessions = (...args) => call('experienceSessions', args);
  client.path.experienceSessions = (...args) => build('experienceSessions', args).path;
  client.href.experienceSessions = (...args) => '/api' + build('experienceSessions', args).path;
  /** DELETE /api/experience/sessions/{visit}: Delete Session
   *  @param {string} visit
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.deleteSession = (...args) => call('deleteSession', args);
  client.path.deleteSession = (...args) => build('deleteSession', args).path;
  /** GET /api/experience/sessions/{visit}: Experience Session
   *  @param {string} visit
   *  @param {{query?: {model_text?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.experienceSession = (...args) => call('experienceSession', args);
  client.path.experienceSession = (...args) => build('experienceSession', args).path;
  client.href.experienceSession = (...args) => '/api' + build('experienceSession', args).path;
  /** POST /api/experience/ui: Experience Ui
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.experienceUi = (...args) => call('experienceUi', args);
  client.path.experienceUi = (...args) => build('experienceUi', args).path;
  /** POST /api/feedback: Give Feedback
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.giveFeedback = (...args) => call('giveFeedback', args);
  client.path.giveFeedback = (...args) => build('giveFeedback', args).path;
  /** GET /api/fewshot/runs: Fewshot Runs
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.fewshotRuns = (...args) => call('fewshotRuns', args);
  client.path.fewshotRuns = (...args) => build('fewshotRuns', args).path;
  client.href.fewshotRuns = (...args) => '/api' + build('fewshotRuns', args).path;
  /** PUT /api/fewshot/runs: Fewshot Upload
   *  @param {{query?: {filename?: *}, body: Blob, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.fewshotUpload = (...args) => call('fewshotUpload', args);
  client.path.fewshotUpload = (...args) => build('fewshotUpload', args).path;
  /** DELETE /api/fewshot/runs/{run_id}: Fewshot Delete
   *  @param {string} run_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.fewshotDelete = (...args) => call('fewshotDelete', args);
  client.path.fewshotDelete = (...args) => build('fewshotDelete', args).path;
  /** GET /api/fewshot/runs/{run_id}: Fewshot Run
   *  @param {string} run_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.fewshotRun = (...args) => call('fewshotRun', args);
  client.path.fewshotRun = (...args) => build('fewshotRun', args).path;
  client.href.fewshotRun = (...args) => '/api' + build('fewshotRun', args).path;
  /** GET /api/fewshot/runs/{run_id}/predictions.csv: Fewshot Predictions
   *  @param {string} run_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.fewshotPredictions = (...args) => call('fewshotPredictions', args);
  client.path.fewshotPredictions = (...args) => build('fewshotPredictions', args).path;
  client.href.fewshotPredictions = (...args) => '/api' + build('fewshotPredictions', args).path;
  /** POST /api/fewshot/runs/{run_id}/start: Fewshot Start
   *  @param {string} run_id
   *  @param {{body: FewshotStart, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.fewshotStart = (...args) => call('fewshotStart', args);
  client.path.fewshotStart = (...args) => build('fewshotStart', args).path;
  /** GET /api/fewshot/status: Fewshot Status
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.fewshotStatus = (...args) => call('fewshotStatus', args);
  client.path.fewshotStatus = (...args) => build('fewshotStatus', args).path;
  client.href.fewshotStatus = (...args) => '/api' + build('fewshotStatus', args).path;
  /** GET /api/intern: Intern Status
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<InternStatus>} */
  client.internStatus = (...args) => call('internStatus', args);
  client.path.internStatus = (...args) => build('internStatus', args).path;
  client.href.internStatus = (...args) => '/api' + build('internStatus', args).path;
  /** GET /api/intern/sessions: Intern List
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Session>>} */
  client.internList = (...args) => call('internList', args);
  client.path.internList = (...args) => build('internList', args).path;
  client.href.internList = (...args) => '/api' + build('internList', args).path;
  /** POST /api/intern/sessions: Intern Start
   *  @param {{query?: {wait?: *}, body: InternStart, headers?: Object}} [opts]
   *  @returns {Promise<Session>} */
  client.internStart = (...args) => call('internStart', args);
  client.path.internStart = (...args) => build('internStart', args).path;
  /** DELETE /api/intern/sessions/{session_id}: Intern Delete
   *  @param {string} session_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.internDelete = (...args) => call('internDelete', args);
  client.path.internDelete = (...args) => build('internDelete', args).path;
  /** GET /api/intern/sessions/{session_id}: Intern Get
   *  @param {string} session_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Session>} */
  client.internGet = (...args) => call('internGet', args);
  client.path.internGet = (...args) => build('internGet', args).path;
  client.href.internGet = (...args) => '/api' + build('internGet', args).path;
  /** POST /api/intern/sessions/{session_id}/message: Intern Message
   *  @param {string} session_id
   *  @param {{query?: {wait?: *}, body: InternMessage, headers?: Object}} [opts]
   *  @returns {Promise<Session>} */
  client.internMessage = (...args) => call('internMessage', args);
  client.path.internMessage = (...args) => build('internMessage', args).path;
  /** GET /api/jobs: List Jobs
   *  @param {{query?: {kind?: *, active?: *, limit?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.listJobs = (...args) => call('listJobs', args);
  client.path.listJobs = (...args) => build('listJobs', args).path;
  client.href.listJobs = (...args) => '/api' + build('listJobs', args).path;
  /** GET /api/jobs/{job_id}: Read Job
   *  @param {string} job_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.readJob = (...args) => call('readJob', args);
  client.path.readJob = (...args) => build('readJob', args).path;
  client.href.readJob = (...args) => '/api' + build('readJob', args).path;
  /** POST /api/jobs/{job_id}/retry: Retry Job
   *  @param {string} job_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.retryJob = (...args) => call('retryJob', args);
  client.path.retryJob = (...args) => build('retryJob', args).path;
  /** POST /api/jobs/{job_id}/stop: Stop Job
   *  @param {string} job_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.stopJob = (...args) => call('stopJob', args);
  client.path.stopJob = (...args) => build('stopJob', args).path;
  /** GET /api/kinds: Problem Kinds
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.problemKinds = (...args) => call('problemKinds', args);
  client.path.problemKinds = (...args) => build('problemKinds', args).path;
  client.href.problemKinds = (...args) => '/api' + build('problemKinds', args).path;
  /** GET /api/knowledge: Knowledge
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.knowledge = (...args) => call('knowledge', args);
  client.path.knowledge = (...args) => build('knowledge', args).path;
  client.href.knowledge = (...args) => '/api' + build('knowledge', args).path;
  /** GET /api/lab/benchmark: Lab Benchmark Route
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.labBenchmarkRoute = (...args) => call('labBenchmarkRoute', args);
  client.path.labBenchmarkRoute = (...args) => build('labBenchmarkRoute', args).path;
  client.href.labBenchmarkRoute = (...args) => '/api' + build('labBenchmarkRoute', args).path;
  /** GET /api/lab/summary: Lab Summary Route
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.labSummaryRoute = (...args) => call('labSummaryRoute', args);
  client.path.labSummaryRoute = (...args) => build('labSummaryRoute', args).path;
  client.href.labSummaryRoute = (...args) => '/api' + build('labSummaryRoute', args).path;
  /** GET /api/learn/packs: Learn Packs
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.learnPacks = (...args) => call('learnPacks', args);
  client.path.learnPacks = (...args) => build('learnPacks', args).path;
  client.href.learnPacks = (...args) => '/api' + build('learnPacks', args).path;
  /** GET /api/learn/policy: Learn Policy
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.learnPolicy = (...args) => call('learnPolicy', args);
  client.path.learnPolicy = (...args) => build('learnPolicy', args).path;
  client.href.learnPolicy = (...args) => '/api' + build('learnPolicy', args).path;
  /** GET /api/ledger/blind/next: Ledger Blind Next
   *  @param {{query?: {point?: *, skip?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.ledgerBlindNext = (...args) => call('ledgerBlindNext', args);
  client.path.ledgerBlindNext = (...args) => build('ledgerBlindNext', args).path;
  client.href.ledgerBlindNext = (...args) => '/api' + build('ledgerBlindNext', args).path;
  /** POST /api/ledger/blind/{record_id}: Ledger Blind Label
   *  @param {string} record_id
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.ledgerBlindLabel = (...args) => call('ledgerBlindLabel', args);
  client.path.ledgerBlindLabel = (...args) => build('ledgerBlindLabel', args).path;
  /** GET /api/ledger/queue: Ledger Queue
   *  @param {{query?: {point?: *, limit?: *, skip?: *, order?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.ledgerQueue = (...args) => call('ledgerQueue', args);
  client.path.ledgerQueue = (...args) => build('ledgerQueue', args).path;
  client.href.ledgerQueue = (...args) => '/api' + build('ledgerQueue', args).path;
  /** GET /api/ledger/routing: Ledger Routing
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.ledgerRouting = (...args) => call('ledgerRouting', args);
  client.path.ledgerRouting = (...args) => build('ledgerRouting', args).path;
  client.href.ledgerRouting = (...args) => '/api' + build('ledgerRouting', args).path;
  /** POST /api/ledger/routing: Ledger Route
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.ledgerRoute = (...args) => call('ledgerRoute', args);
  client.path.ledgerRoute = (...args) => build('ledgerRoute', args).path;
  /** GET /api/ledger/summary: Ledger Summary
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.ledgerSummary = (...args) => call('ledgerSummary', args);
  client.path.ledgerSummary = (...args) => build('ledgerSummary', args).path;
  client.href.ledgerSummary = (...args) => '/api' + build('ledgerSummary', args).path;
  /** GET /api/lessons: List Lessons
   *  @param {{query?: {project_id?: *, status?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Lessons>} */
  client.listLessons = (...args) => call('listLessons', args);
  client.path.listLessons = (...args) => build('listLessons', args).path;
  client.href.listLessons = (...args) => '/api' + build('listLessons', args).path;
  /** POST /api/lessons/{lesson_id}/review: Review Lesson
   *  @param {string} lesson_id
   *  @param {{body: LessonReview, headers?: Object}} [opts]
   *  @returns {Promise<Lesson>} */
  client.reviewLesson = (...args) => call('reviewLesson', args);
  client.path.reviewLesson = (...args) => build('reviewLesson', args).path;
  /** GET /api/memory: Memory View
   *  @param {{query?: {project_id?: *, problem_id?: *}, headers?: Object}} [opts]
   *  @returns {Promise<MemoryView>} */
  client.memoryView = (...args) => call('memoryView', args);
  client.path.memoryView = (...args) => build('memoryView', args).path;
  client.href.memoryView = (...args) => '/api' + build('memoryView', args).path;
  /** POST /api/memory/proposals: Memory Propose
   *  @param {{body: MemoryProposal, headers?: Object}} [opts]
   *  @returns {Promise<(MemoryItemDoc|null)>} */
  client.memoryPropose = (...args) => call('memoryPropose', args);
  client.path.memoryPropose = (...args) => build('memoryPropose', args).path;
  /** POST /api/memory/{item_id}/correct: Memory Correct
   *  @param {string} item_id
   *  @param {{body: MemoryCorrection, headers?: Object}} [opts]
   *  @returns {Promise<MemoryItemDoc>} */
  client.memoryCorrect = (...args) => call('memoryCorrect', args);
  client.path.memoryCorrect = (...args) => build('memoryCorrect', args).path;
  /** POST /api/memory/{item_id}/retire: Memory Retire
   *  @param {string} item_id
   *  @param {{body: MemoryRetirement, headers?: Object}} [opts]
   *  @returns {Promise<MemoryItemDoc>} */
  client.memoryRetire = (...args) => call('memoryRetire', args);
  client.path.memoryRetire = (...args) => build('memoryRetire', args).path;
  /** POST /api/memory/{item_id}/review: Memory Review
   *  @param {string} item_id
   *  @param {{body: MemoryReview, headers?: Object}} [opts]
   *  @returns {Promise<MemoryItemDoc>} */
  client.memoryReview = (...args) => call('memoryReview', args);
  client.path.memoryReview = (...args) => build('memoryReview', args).path;
  /** GET /api/models: Model Overview
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<ModelsSummary>} */
  client.modelOverview = (...args) => call('modelOverview', args);
  client.path.modelOverview = (...args) => build('modelOverview', args).path;
  client.href.modelOverview = (...args) => '/api' + build('modelOverview', args).path;
  /** GET /api/models/agents: Agent Serving
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.agentServing = (...args) => call('agentServing', args);
  client.path.agentServing = (...args) => build('agentServing', args).path;
  client.href.agentServing = (...args) => '/api' + build('agentServing', args).path;
  /** GET /api/models/roles: Model Roles
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.modelRoles = (...args) => call('modelRoles', args);
  client.path.modelRoles = (...args) => build('modelRoles', args).path;
  client.href.modelRoles = (...args) => '/api' + build('modelRoles', args).path;
  /** POST /api/models/routing: Change Routing
   *  @param {{body: RoutingChange, headers?: Object}} [opts]
   *  @returns {Promise<ModelsSummary>} */
  client.changeRouting = (...args) => call('changeRouting', args);
  client.path.changeRouting = (...args) => build('changeRouting', args).path;
  /** GET /api/models/scorecard: Agent Scorecard
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.agentScorecard = (...args) => call('agentScorecard', args);
  client.path.agentScorecard = (...args) => build('agentScorecard', args).path;
  client.href.agentScorecard = (...args) => '/api' + build('agentScorecard', args).path;
  /** GET /api/ops/evidence-recent: Ops Evidence Recent
   *  @param {{query?: {limit?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.opsEvidenceRecent = (...args) => call('opsEvidenceRecent', args);
  client.path.opsEvidenceRecent = (...args) => build('opsEvidenceRecent', args).path;
  client.href.opsEvidenceRecent = (...args) => '/api' + build('opsEvidenceRecent', args).path;
  /** GET /api/ops/jobs: Ops Jobs
   *  @param {{query?: {limit?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.opsJobs = (...args) => call('opsJobs', args);
  client.path.opsJobs = (...args) => build('opsJobs', args).path;
  client.href.opsJobs = (...args) => '/api' + build('opsJobs', args).path;
  /** GET /api/ops/jobs/{job_id}: Ops Job
   *  @param {string} job_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.opsJob = (...args) => call('opsJob', args);
  client.path.opsJob = (...args) => build('opsJob', args).path;
  client.href.opsJob = (...args) => '/api' + build('opsJob', args).path;
  /** GET /api/packs: List Packs
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.listPacks = (...args) => call('listPacks', args);
  client.path.listPacks = (...args) => build('listPacks', args).path;
  client.href.listPacks = (...args) => '/api' + build('listPacks', args).path;
  /** GET /api/platform/audit: Platform Audit
   *  @param {{query?: {limit?: *, offset?: *, kind?: *, status?: *, actor?: *, project?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.platformAudit = (...args) => call('platformAudit', args);
  client.path.platformAudit = (...args) => build('platformAudit', args).path;
  client.href.platformAudit = (...args) => '/api' + build('platformAudit', args).path;
  /** GET /api/platform/integrations: Platform Integrations
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.platformIntegrations = (...args) => call('platformIntegrations', args);
  client.path.platformIntegrations = (...args) => build('platformIntegrations', args).path;
  client.href.platformIntegrations = (...args) => '/api' + build('platformIntegrations', args).path;
  /** GET /api/platform/limits: Platform Limits
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.platformLimits = (...args) => call('platformLimits', args);
  client.path.platformLimits = (...args) => build('platformLimits', args).path;
  client.href.platformLimits = (...args) => '/api' + build('platformLimits', args).path;
  /** GET /api/platform/policies: Platform Policies
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.platformPolicies = (...args) => call('platformPolicies', args);
  client.path.platformPolicies = (...args) => build('platformPolicies', args).path;
  client.href.platformPolicies = (...args) => '/api' + build('platformPolicies', args).path;
  /** GET /api/platform/quotas: Platform Quotas
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.platformQuotas = (...args) => call('platformQuotas', args);
  client.path.platformQuotas = (...args) => build('platformQuotas', args).path;
  client.href.platformQuotas = (...args) => '/api' + build('platformQuotas', args).path;
  /** GET /api/projects: List Projects
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Project>>} */
  client.listProjects = (...args) => call('listProjects', args);
  client.path.listProjects = (...args) => build('listProjects', args).path;
  client.href.listProjects = (...args) => '/api' + build('listProjects', args).path;
  /** POST /api/projects: Create Project
   *  @param {{body: ProjectCreate, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.createProject = (...args) => call('createProject', args);
  client.path.createProject = (...args) => build('createProject', args).path;
  /** DELETE /api/projects/{project_id}: Delete Project
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.deleteProject = (...args) => call('deleteProject', args);
  client.path.deleteProject = (...args) => build('deleteProject', args).path;
  /** GET /api/projects/{project_id}: Get Project
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.getProject = (...args) => call('getProject', args);
  client.path.getProject = (...args) => build('getProject', args).path;
  client.href.getProject = (...args) => '/api' + build('getProject', args).path;
  /** PATCH /api/projects/{project_id}: Patch Project
   *  @param {string} project_id
   *  @param {{body: ProjectPatch, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.patchProject = (...args) => call('patchProject', args);
  client.path.patchProject = (...args) => build('patchProject', args).path;
  /** POST /api/projects/{project_id}/approvals: Approve Gate
   *  @param {string} project_id
   *  @param {{body: GateApproval, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.approveGate = (...args) => call('approveGate', args);
  client.path.approveGate = (...args) => build('approveGate', args).path;
  /** POST /api/projects/{project_id}/ask: Ask Agent
   *  @param {string} project_id
   *  @param {{body: Question, headers?: Object}} [opts]
   *  @returns {Promise<Answer>} */
  client.askAgent = (...args) => call('askAgent', args);
  client.path.askAgent = (...args) => build('askAgent', args).path;
  /** GET /api/projects/{project_id}/brief: Project Brief
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectBrief = (...args) => call('projectBrief', args);
  client.path.projectBrief = (...args) => build('projectBrief', args).path;
  client.href.projectBrief = (...args) => '/api' + build('projectBrief', args).path;
  /** PUT /api/projects/{project_id}/brief: Save Project Brief
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.saveProjectBrief = (...args) => call('saveProjectBrief', args);
  client.path.saveProjectBrief = (...args) => build('saveProjectBrief', args).path;
  /** GET /api/projects/{project_id}/collect-next: Get Collect Next
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.getCollectNext = (...args) => call('getCollectNext', args);
  client.path.getCollectNext = (...args) => build('getCollectNext', args).path;
  client.href.getCollectNext = (...args) => '/api' + build('getCollectNext', args).path;
  /** POST /api/projects/{project_id}/collect-next: Collect Next
   *  @param {string} project_id
   *  @param {{query?: {wait?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.collectNext = (...args) => call('collectNext', args);
  client.path.collectNext = (...args) => build('collectNext', args).path;
  /** PUT /api/projects/{project_id}/data: Upload Data
   *  @param {string} project_id
   *  @param {{query?: {filename?: *}, body: Blob, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.uploadData = (...args) => call('uploadData', args);
  client.path.uploadData = (...args) => build('uploadData', args).path;
  /** GET /api/projects/{project_id}/data-value: Get Data Value
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.getDataValue = (...args) => call('getDataValue', args);
  client.path.getDataValue = (...args) => build('getDataValue', args).path;
  client.href.getDataValue = (...args) => '/api' + build('getDataValue', args).path;
  /** POST /api/projects/{project_id}/data-value: Measure Data Value
   *  @param {string} project_id
   *  @param {{query?: {wait?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.measureDataValue = (...args) => call('measureDataValue', args);
  client.path.measureDataValue = (...args) => build('measureDataValue', args).path;
  /** POST /api/projects/{project_id}/data/sample: Use Sample
   *  @param {string} project_id
   *  @param {{body: SampleChoice, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.useSample = (...args) => call('useSample', args);
  client.path.useSample = (...args) => build('useSample', args).path;
  /** GET /api/projects/{project_id}/decision: Get Decision
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.getDecision = (...args) => call('getDecision', args);
  client.path.getDecision = (...args) => build('getDecision', args).path;
  client.href.getDecision = (...args) => '/api' + build('getDecision', args).path;
  /** POST /api/projects/{project_id}/decision/what-if: Decision What If
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.decisionWhatIf = (...args) => call('decisionWhatIf', args);
  client.path.decisionWhatIf = (...args) => build('decisionWhatIf', args).path;
  /** GET /api/projects/{project_id}/decisions: Project Decisions
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectDecisions = (...args) => call('projectDecisions', args);
  client.path.projectDecisions = (...args) => build('projectDecisions', args).path;
  client.href.projectDecisions = (...args) => '/api' + build('projectDecisions', args).path;
  /** GET /api/projects/{project_id}/disagreements: Project Disagreements
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectDisagreements = (...args) => call('projectDisagreements', args);
  client.path.projectDisagreements = (...args) => build('projectDisagreements', args).path;
  client.href.projectDisagreements = (...args) => '/api' + build('projectDisagreements', args).path;
  /** POST /api/projects/{project_id}/disagreements/{record_id}: Project Disagreement Answer
   *  @param {string} project_id
   *  @param {string} record_id
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectDisagreementAnswer = (...args) => call('projectDisagreementAnswer', args);
  client.path.projectDisagreementAnswer = (...args) => build('projectDisagreementAnswer', args).path;
  /** GET /api/projects/{project_id}/evaluation: Project Evaluation
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectEvaluation = (...args) => call('projectEvaluation', args);
  client.path.projectEvaluation = (...args) => build('projectEvaluation', args).path;
  client.href.projectEvaluation = (...args) => '/api' + build('projectEvaluation', args).path;
  /** GET /api/projects/{project_id}/export/code: Export Code
   *  @param {string} project_id
   *  @param {{query?: {check?: *}, headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.exportCode = (...args) => call('exportCode', args);
  client.path.exportCode = (...args) => build('exportCode', args).path;
  client.href.exportCode = (...args) => '/api' + build('exportCode', args).path;
  /** GET /api/projects/{project_id}/export/notebook: Export Notebook
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.exportNotebook = (...args) => call('exportNotebook', args);
  client.path.exportNotebook = (...args) => build('exportNotebook', args).path;
  client.href.exportNotebook = (...args) => '/api' + build('exportNotebook', args).path;
  /** GET /api/projects/{project_id}/export/report: Export Report
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.exportReport = (...args) => call('exportReport', args);
  client.path.exportReport = (...args) => build('exportReport', args).path;
  client.href.exportReport = (...args) => '/api' + build('exportReport', args).path;
  /** GET /api/projects/{project_id}/export/sft: Export Sft
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.exportSft = (...args) => call('exportSft', args);
  client.path.exportSft = (...args) => build('exportSft', args).path;
  client.href.exportSft = (...args) => '/api' + build('exportSft', args).path;
  /** GET /api/projects/{project_id}/export/solution-report: Export Solution Report
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.exportSolutionReport = (...args) => call('exportSolutionReport', args);
  client.path.exportSolutionReport = (...args) => build('exportSolutionReport', args).path;
  client.href.exportSolutionReport = (...args) => '/api' + build('exportSolutionReport', args).path;
  /** GET /api/projects/{project_id}/graph: Project Graph
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Graph>} */
  client.projectGraph = (...args) => call('projectGraph', args);
  client.path.projectGraph = (...args) => build('projectGraph', args).path;
  client.href.projectGraph = (...args) => '/api' + build('projectGraph', args).path;
  /** POST /api/projects/{project_id}/graph/check: Check Move
   *  @param {string} project_id
   *  @param {{body: MoveCheck, headers?: Object}} [opts]
   *  @returns {Promise<Verdict>} */
  client.checkMove = (...args) => call('checkMove', args);
  client.path.checkMove = (...args) => build('checkMove', args).path;
  /** POST /api/projects/{project_id}/improve: Improve Project
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.improveProject = (...args) => call('improveProject', args);
  client.path.improveProject = (...args) => build('improveProject', args).path;
  /** POST /api/projects/{project_id}/improve/adopt: Adopt Improvement
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.adoptImprovement = (...args) => call('adoptImprovement', args);
  client.path.adoptImprovement = (...args) => build('adoptImprovement', args).path;
  /** GET /api/projects/{project_id}/improvements: Get Improvements
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.getImprovements = (...args) => call('getImprovements', args);
  client.path.getImprovements = (...args) => build('getImprovements', args).path;
  client.href.getImprovements = (...args) => '/api' + build('getImprovements', args).path;
  /** POST /api/projects/{project_id}/leakage/decide: Decide Leakage Advice
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.decideLeakageAdvice = (...args) => call('decideLeakageAdvice', args);
  client.path.decideLeakageAdvice = (...args) => build('decideLeakageAdvice', args).path;
  /** POST /api/projects/{project_id}/lessons: Project Lessons
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Lessons>} */
  client.projectLessons = (...args) => call('projectLessons', args);
  client.path.projectLessons = (...args) => build('projectLessons', args).path;
  /** GET /api/projects/{project_id}/lineage: Project Lineage
   *  @param {string} project_id
   *  @param {{query?: {path?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectLineage = (...args) => call('projectLineage', args);
  client.path.projectLineage = (...args) => build('projectLineage', args).path;
  client.href.projectLineage = (...args) => '/api' + build('projectLineage', args).path;
  /** GET /api/projects/{project_id}/memory/base: Project Memory Base View
   *  @param {string} project_id
   *  @param {{query?: {target?: *, problem_id?: *}, headers?: Object}} [opts]
   *  @returns {Promise<BaseView>} */
  client.projectMemoryBaseView = (...args) => call('projectMemoryBaseView', args);
  client.path.projectMemoryBaseView = (...args) => build('projectMemoryBaseView', args).path;
  client.href.projectMemoryBaseView = (...args) => '/api' + build('projectMemoryBaseView', args).path;
  /** POST /api/projects/{project_id}/memory/base: Project Memory Base Upsert
   *  @param {string} project_id
   *  @param {{body: BaseFactUpsert, headers?: Object}} [opts]
   *  @returns {Promise<BaseMutationResult>} */
  client.projectMemoryBaseUpsert = (...args) => call('projectMemoryBaseUpsert', args);
  client.path.projectMemoryBaseUpsert = (...args) => build('projectMemoryBaseUpsert', args).path;
  /** POST /api/projects/{project_id}/memory/base/reconcile: Project Memory Base Reconcile
   *  @param {string} project_id
   *  @param {{query?: {problem_id?: *}, headers?: Object}} [opts]
   *  @returns {Promise<TeamWorkReconciled>} */
  client.projectMemoryBaseReconcile = (...args) => call('projectMemoryBaseReconcile', args);
  client.path.projectMemoryBaseReconcile = (...args) => build('projectMemoryBaseReconcile', args).path;
  /** POST /api/projects/{project_id}/memory/base/{entry_id}/confirm: Project Memory Base Confirm
   *  @param {string} project_id
   *  @param {string} entry_id
   *  @param {{body: BaseDraftConfirm, headers?: Object}} [opts]
   *  @returns {Promise<BaseMutationResult>} */
  client.projectMemoryBaseConfirm = (...args) => call('projectMemoryBaseConfirm', args);
  client.path.projectMemoryBaseConfirm = (...args) => build('projectMemoryBaseConfirm', args).path;
  /** POST /api/projects/{project_id}/memory/base/{entry_id}/correct: Project Memory Base Correct
   *  @param {string} project_id
   *  @param {string} entry_id
   *  @param {{body: BaseFactCorrect, headers?: Object}} [opts]
   *  @returns {Promise<BaseMutationResult>} */
  client.projectMemoryBaseCorrect = (...args) => call('projectMemoryBaseCorrect', args);
  client.path.projectMemoryBaseCorrect = (...args) => build('projectMemoryBaseCorrect', args).path;
  /** POST /api/projects/{project_id}/memory/base/{entry_id}/retire: Project Memory Base Retire
   *  @param {string} project_id
   *  @param {string} entry_id
   *  @param {{body: BaseFactRetire, headers?: Object}} [opts]
   *  @returns {Promise<BaseMutationResult>} */
  client.projectMemoryBaseRetire = (...args) => call('projectMemoryBaseRetire', args);
  client.path.projectMemoryBaseRetire = (...args) => build('projectMemoryBaseRetire', args).path;
  /** GET /api/projects/{project_id}/memory/summary: Project Memory Summary
   *  @param {string} project_id
   *  @param {{query?: {problem_id?: *}, headers?: Object}} [opts]
   *  @returns {Promise<ProblemSummaryView>} */
  client.projectMemorySummary = (...args) => call('projectMemorySummary', args);
  client.path.projectMemorySummary = (...args) => build('projectMemorySummary', args).path;
  client.href.projectMemorySummary = (...args) => '/api' + build('projectMemorySummary', args).path;
  /** DELETE /api/projects/{project_id}/memory/{note_id}: Remove Memory Note
   *  @param {string} project_id
   *  @param {string} note_id
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.removeMemoryNote = (...args) => call('removeMemoryNote', args);
  client.path.removeMemoryNote = (...args) => build('removeMemoryNote', args).path;
  /** PUT /api/projects/{project_id}/newer-rows/{name}: Upload Newer Rows
   *  @param {string} project_id
   *  @param {string} name
   *  @param {{query?: {filename?: *}, body: Blob, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.uploadNewerRows = (...args) => call('uploadNewerRows', args);
  client.path.uploadNewerRows = (...args) => build('uploadNewerRows', args).path;
  /** POST /api/projects/{project_id}/notebook/cells: Add Own Cell
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.addOwnCell = (...args) => call('addOwnCell', args);
  client.path.addOwnCell = (...args) => build('addOwnCell', args).path;
  /** DELETE /api/projects/{project_id}/notebook/cells/{cell_id}: Delete Notebook Cell
   *  @param {string} project_id
   *  @param {string} cell_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.deleteNotebookCell = (...args) => call('deleteNotebookCell', args);
  client.path.deleteNotebookCell = (...args) => build('deleteNotebookCell', args).path;
  /** POST /api/projects/{project_id}/notebook/cells/{cell_id}/answer: Answer Notebook Cell
   *  @param {string} project_id
   *  @param {string} cell_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.answerNotebookCell = (...args) => call('answerNotebookCell', args);
  client.path.answerNotebookCell = (...args) => build('answerNotebookCell', args).path;
  /** GET /api/projects/{project_id}/notebook/kernel: Notebook Kernel
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.notebookKernel = (...args) => call('notebookKernel', args);
  client.path.notebookKernel = (...args) => build('notebookKernel', args).path;
  client.href.notebookKernel = (...args) => '/api' + build('notebookKernel', args).path;
  /** POST /api/projects/{project_id}/notebook/restart: Restart Notebook Kernel
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.restartNotebookKernel = (...args) => call('restartNotebookKernel', args);
  client.path.restartNotebookKernel = (...args) => build('restartNotebookKernel', args).path;
  /** POST /api/projects/{project_id}/notebook/run: Run Notebook Cell
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.runNotebookCell = (...args) => call('runNotebookCell', args);
  client.path.runNotebookCell = (...args) => build('runNotebookCell', args).path;
  /** POST /api/projects/{project_id}/notebook/write: Write Notebook Cell
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.writeNotebookCell = (...args) => call('writeNotebookCell', args);
  client.path.writeNotebookCell = (...args) => build('writeNotebookCell', args).path;
  /** POST /api/projects/{project_id}/outcome: Record Outcome
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.recordOutcome = (...args) => call('recordOutcome', args);
  client.path.recordOutcome = (...args) => build('recordOutcome', args).path;
  /** GET /api/projects/{project_id}/pipeline: Project Pipeline
   *  @param {string} project_id
   *  @param {{query?: {path?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectPipeline = (...args) => call('projectPipeline', args);
  client.path.projectPipeline = (...args) => build('projectPipeline', args).path;
  client.href.projectPipeline = (...args) => '/api' + build('projectPipeline', args).path;
  /** POST /api/projects/{project_id}/pipeline/rerun: Rerun Pipeline Step
   *  @param {string} project_id
   *  @param {{query?: {step?: *, wait?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.rerunPipelineStep = (...args) => call('rerunPipelineStep', args);
  client.path.rerunPipelineStep = (...args) => build('rerunPipelineStep', args).path;
  /** GET /api/projects/{project_id}/price-scenarios: Get Price Study
   *  @param {string} project_id
   *  @param {{query?: {target_revenue?: *, independent?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.getPriceStudy = (...args) => call('getPriceStudy', args);
  client.path.getPriceStudy = (...args) => build('getPriceStudy', args).path;
  client.href.getPriceStudy = (...args) => '/api' + build('getPriceStudy', args).path;
  /** POST /api/projects/{project_id}/price-scenarios/assumptions: Price Assumptions
   *  @param {string} project_id
   *  @param {{body: PriceScenario, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.priceAssumptions = (...args) => call('priceAssumptions', args);
  client.path.priceAssumptions = (...args) => build('priceAssumptions', args).path;
  /** POST /api/projects/{project_id}/price-scenarios/prepare: Prepare Price Study
   *  @param {string} project_id
   *  @param {{body: StudySpec, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.preparePriceStudy = (...args) => call('preparePriceStudy', args);
  client.path.preparePriceStudy = (...args) => build('preparePriceStudy', args).path;
  /** GET /api/projects/{project_id}/problems: Project Problems List
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<ProblemsView>} */
  client.projectProblemsList = (...args) => call('projectProblemsList', args);
  client.path.projectProblemsList = (...args) => build('projectProblemsList', args).path;
  client.href.projectProblemsList = (...args) => '/api' + build('projectProblemsList', args).path;
  /** POST /api/projects/{project_id}/problems: Project Problems Create
   *  @param {string} project_id
   *  @param {{body: ProblemCreate, headers?: Object}} [opts]
   *  @returns {Promise<ProblemDoc>} */
  client.projectProblemsCreate = (...args) => call('projectProblemsCreate', args);
  client.path.projectProblemsCreate = (...args) => build('projectProblemsCreate', args).path;
  /** GET /api/projects/{project_id}/problems/{problem_id}/handoffs: Problem Handoffs
   *  @param {string} project_id
   *  @param {string} problem_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<HandoffHistoryDoc>} */
  client.problemHandoffs = (...args) => call('problemHandoffs', args);
  client.path.problemHandoffs = (...args) => build('problemHandoffs', args).path;
  client.href.problemHandoffs = (...args) => '/api' + build('problemHandoffs', args).path;
  /** POST /api/projects/{project_id}/problems/{problem_id}/team-threads: Open Team Thread
   *  @param {string} project_id
   *  @param {string} problem_id
   *  @param {{body: TeamThreadOpen, headers?: Object}} [opts]
   *  @returns {Promise<TeamThreadDoc>} */
  client.openTeamThread = (...args) => call('openTeamThread', args);
  client.path.openTeamThread = (...args) => build('openTeamThread', args).path;
  /** GET /api/projects/{project_id}/programme: Get Programme
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.getProgramme = (...args) => call('getProgramme', args);
  client.path.getProgramme = (...args) => build('getProgramme', args).path;
  client.href.getProgramme = (...args) => '/api' + build('getProgramme', args).path;
  /** POST /api/projects/{project_id}/programme/drop: Drop Programme Leaf
   *  @param {string} project_id
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.dropProgrammeLeaf = (...args) => call('dropProgrammeLeaf', args);
  client.path.dropProgrammeLeaf = (...args) => build('dropProgrammeLeaf', args).path;
  /** POST /api/projects/{project_id}/programme/run: Run Programme
   *  @param {string} project_id
   *  @param {{query?: {wait?: *}, body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.runProgramme = (...args) => call('runProgramme', args);
  client.path.runProgramme = (...args) => build('runProgramme', args).path;
  /** GET /api/projects/{project_id}/retrain: Get Retrains
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.getRetrains = (...args) => call('getRetrains', args);
  client.path.getRetrains = (...args) => build('getRetrains', args).path;
  client.href.getRetrains = (...args) => '/api' + build('getRetrains', args).path;
  /** POST /api/projects/{project_id}/retrain: Retrain Project
   *  @param {string} project_id
   *  @param {{query?: {wait?: *}, body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.retrainProject = (...args) => call('retrainProject', args);
  client.path.retrainProject = (...args) => build('retrainProject', args).path;
  /** GET /api/projects/{project_id}/review: Review Project Notebook
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Review>} */
  client.reviewProjectNotebook = (...args) => call('reviewProjectNotebook', args);
  client.path.reviewProjectNotebook = (...args) => build('reviewProjectNotebook', args).path;
  client.href.reviewProjectNotebook = (...args) => '/api' + build('reviewProjectNotebook', args).path;
  /** POST /api/projects/{project_id}/review: Confirm Review
   *  @param {string} project_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.confirmReview = (...args) => call('confirmReview', args);
  client.path.confirmReview = (...args) => build('confirmReview', args).path;
  /** POST /api/projects/{project_id}/review/fixes: Review Project Fixes
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Fixes>} */
  client.reviewProjectFixes = (...args) => call('reviewProjectFixes', args);
  client.path.reviewProjectFixes = (...args) => build('reviewProjectFixes', args).path;
  /** POST /api/projects/{project_id}/run: Run All
   *  @param {string} project_id
   *  @param {{query?: {start?: *, wait?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.runAll = (...args) => call('runAll', args);
  client.path.runAll = (...args) => build('runAll', args).path;
  /** PUT /api/projects/{project_id}/solution: Save Solution
   *  @param {string} project_id
   *  @param {{body: SolutionBody, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.saveSolution = (...args) => call('saveSolution', args);
  client.path.saveSolution = (...args) => build('saveSolution', args).path;
  /** POST /api/projects/{project_id}/solution/proposal: Solution Proposal
   *  @param {string} project_id
   *  @param {{body: ProposalRequest, headers?: Object}} [opts]
   *  @returns {Promise<Proposal>} */
  client.solutionProposal = (...args) => call('solutionProposal', args);
  client.path.solutionProposal = (...args) => build('solutionProposal', args).path;
  /** POST /api/projects/{project_id}/stages/{stage}/approve: Approve Stage
   *  @param {string} project_id
   *  @param {string} stage
   *  @param {{body?: (StageApproval|null), headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.approveStage = (...args) => call('approveStage', args);
  client.path.approveStage = (...args) => build('approveStage', args).path;
  /** POST /api/projects/{project_id}/stages/{stage}/run: Run Stage
   *  @param {string} project_id
   *  @param {string} stage
   *  @param {{query?: {wait?: *, reuse_reason?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.runStage = (...args) => call('runStage', args);
  client.path.runStage = (...args) => build('runStage', args).path;
  /** GET /api/projects/{project_id}/steps: Project Steps
   *  @param {string} project_id
   *  @param {{query?: {stage?: *, decision?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectSteps = (...args) => call('projectSteps', args);
  client.path.projectSteps = (...args) => build('projectSteps', args).path;
  client.href.projectSteps = (...args) => '/api' + build('projectSteps', args).path;
  /** PUT /api/projects/{project_id}/tables/{name}: Upload Table
   *  @param {string} project_id
   *  @param {string} name
   *  @param {{query?: {filename?: *}, body: Blob, headers?: Object}} [opts]
   *  @returns {Promise<Project>} */
  client.uploadTable = (...args) => call('uploadTable', args);
  client.path.uploadTable = (...args) => build('uploadTable', args).path;
  /** GET /api/projects/{project_id}/task-plan: Project Task Plan
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectTaskPlan = (...args) => call('projectTaskPlan', args);
  client.path.projectTaskPlan = (...args) => build('projectTaskPlan', args).path;
  client.href.projectTaskPlan = (...args) => '/api' + build('projectTaskPlan', args).path;
  /** POST /api/projects/{project_id}/task-plan/confirm: Confirm Task Plan
   *  @param {string} project_id
   *  @param {{body: TaskPlanConfirm, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.confirmTaskPlan = (...args) => call('confirmTaskPlan', args);
  client.path.confirmTaskPlan = (...args) => build('confirmTaskPlan', args).path;
  /** GET /api/projects/{project_id}/team: Project Team
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.projectTeam = (...args) => call('projectTeam', args);
  client.path.projectTeam = (...args) => build('projectTeam', args).path;
  client.href.projectTeam = (...args) => '/api' + build('projectTeam', args).path;
  /** POST /api/projects/{project_id}/team: Project Team Walk
   *  @param {string} project_id
   *  @param {{body?: (AnyObject|null), headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.projectTeamWalk = (...args) => call('projectTeamWalk', args);
  client.path.projectTeamWalk = (...args) => build('projectTeamWalk', args).path;
  /** GET /api/projects/{project_id}/team-tasks/{task_id}: Read Team Task
   *  @param {string} project_id
   *  @param {string} task_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<TeamTaskView>} */
  client.readTeamTask = (...args) => call('readTeamTask', args);
  client.path.readTeamTask = (...args) => build('readTeamTask', args).path;
  client.href.readTeamTask = (...args) => '/api' + build('readTeamTask', args).path;
  /** GET /api/projects/{project_id}/team-threads/{thread_id}: Read Team Thread
   *  @param {string} project_id
   *  @param {string} thread_id
   *  @param {{query?: {after?: *}, headers?: Object}} [opts]
   *  @returns {Promise<TeamThreadView>} */
  client.readTeamThread = (...args) => call('readTeamThread', args);
  client.path.readTeamThread = (...args) => build('readTeamThread', args).path;
  client.href.readTeamThread = (...args) => '/api' + build('readTeamThread', args).path;
  /** GET /api/projects/{project_id}/team-threads/{thread_id}/events: Team Thread Events
   *  @param {string} project_id
   *  @param {string} thread_id
   *  @param {{query?: {after?: *, wait?: *}, headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.teamThreadEvents = (...args) => call('teamThreadEvents', args);
  client.path.teamThreadEvents = (...args) => build('teamThreadEvents', args).path;
  client.href.teamThreadEvents = (...args) => '/api' + build('teamThreadEvents', args).path;
  /** POST /api/projects/{project_id}/team-threads/{thread_id}/messages: Post Team Message
   *  @param {string} project_id
   *  @param {string} thread_id
   *  @param {{body: TeamMessagePost, headers?: Object}} [opts]
   *  @returns {Promise<TeamMessageDoc>} */
  client.postTeamMessage = (...args) => call('postTeamMessage', args);
  client.path.postTeamMessage = (...args) => build('postTeamMessage', args).path;
  /** GET /api/projects/{project_id}/twin: Project Twin Runs
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectTwinRuns = (...args) => call('projectTwinRuns', args);
  client.path.projectTwinRuns = (...args) => build('projectTwinRuns', args).path;
  client.href.projectTwinRuns = (...args) => '/api' + build('projectTwinRuns', args).path;
  /** POST /api/projects/{project_id}/twin: Run Twin
   *  @param {string} project_id
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.runTwin = (...args) => call('runTwin', args);
  client.path.runTwin = (...args) => build('runTwin', args).path;
  /** GET /api/projects/{project_id}/workflow-run: Project Workflow Run
   *  @param {string} project_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.projectWorkflowRun = (...args) => call('projectWorkflowRun', args);
  client.path.projectWorkflowRun = (...args) => build('projectWorkflowRun', args).path;
  client.href.projectWorkflowRun = (...args) => '/api' + build('projectWorkflowRun', args).path;
  /** GET /api/research: Research
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.research = (...args) => call('research', args);
  client.path.research = (...args) => build('research', args).path;
  client.href.research = (...args) => '/api' + build('research', args).path;
  /** GET /api/research/file: Research File
   *  @param {{query?: {path?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.researchFile = (...args) => call('researchFile', args);
  client.path.researchFile = (...args) => build('researchFile', args).path;
  client.href.researchFile = (...args) => '/api' + build('researchFile', args).path;
  /** GET /api/roles: Agent Roles
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.agentRoles = (...args) => call('agentRoles', args);
  client.path.agentRoles = (...args) => build('agentRoles', args).path;
  client.href.agentRoles = (...args) => '/api' + build('agentRoles', args).path;
  /** GET /api/runs: Runs
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Run>>} */
  client.runs = (...args) => call('runs', args);
  client.path.runs = (...args) => build('runs', args).path;
  client.href.runs = (...args) => '/api' + build('runs', args).path;
  /** POST /api/runs: Start
   *  @param {{body: RunRequest, headers?: Object}} [opts]
   *  @returns {Promise<Run>} */
  client.start = (...args) => call('start', args);
  client.path.start = (...args) => build('start', args).path;
  /** GET /api/runs/{run_id}: Detail
   *  @param {string} run_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Run>} */
  client.detail = (...args) => call('detail', args);
  client.path.detail = (...args) => build('detail', args).path;
  client.href.detail = (...args) => '/api' + build('detail', args).path;
  /** GET /api/runs/{run_id}/export: Export
   *  @param {string} run_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.export = (...args) => call('export', args);
  client.path.export = (...args) => build('export', args).path;
  client.href.export = (...args) => '/api' + build('export', args).path;
  /** POST /api/runs/{run_id}/pause: Pause
   *  @param {string} run_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Status>} */
  client.pause = (...args) => call('pause', args);
  client.path.pause = (...args) => build('pause', args).path;
  /** POST /api/runs/{run_id}/resume: Resume
   *  @param {string} run_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Status>} */
  client.resume = (...args) => call('resume', args);
  client.path.resume = (...args) => build('resume', args).path;
  /** GET /api/runs/{run_id}/trials/{trial_id}/{filename}: Artifact
   *  @param {string} run_id
   *  @param {string} trial_id
   *  @param {string} filename
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<*>} */
  client.artifact = (...args) => call('artifact', args);
  client.path.artifact = (...args) => build('artifact', args).path;
  client.href.artifact = (...args) => '/api' + build('artifact', args).path;
  /** GET /api/samples: Samples
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.samples = (...args) => call('samples', args);
  client.path.samples = (...args) => build('samples', args).path;
  client.href.samples = (...args) => '/api' + build('samples', args).path;
  /** GET /api/students: Students Register
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.studentsRegister = (...args) => call('studentsRegister', args);
  client.path.studentsRegister = (...args) => build('studentsRegister', args).path;
  client.href.studentsRegister = (...args) => '/api' + build('studentsRegister', args).path;
  /** GET /api/studio: Studio Status
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.studioStatus = (...args) => call('studioStatus', args);
  client.path.studioStatus = (...args) => build('studioStatus', args).path;
  client.href.studioStatus = (...args) => '/api' + build('studioStatus', args).path;
  /** GET /api/synthetic/templates: Synthetic Templates
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.syntheticTemplates = (...args) => call('syntheticTemplates', args);
  client.path.syntheticTemplates = (...args) => build('syntheticTemplates', args).path;
  client.href.syntheticTemplates = (...args) => '/api' + build('syntheticTemplates', args).path;
  /** GET /api/team-agents/{name}: Team Agent Job
   *  @param {string} name
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<TeamAgentJobDoc>} */
  client.teamAgentJob = (...args) => call('teamAgentJob', args);
  client.path.teamAgentJob = (...args) => build('teamAgentJob', args).path;
  client.href.teamAgentJob = (...args) => '/api' + build('teamAgentJob', args).path;
  /** GET /api/team-brains: Team Brains
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<TeamBrainsDoc>} */
  client.teamBrains = (...args) => call('teamBrains', args);
  client.path.teamBrains = (...args) => build('teamBrains', args).path;
  client.href.teamBrains = (...args) => '/api' + build('teamBrains', args).path;
  /** PUT /api/team-brains/{role}: Set Team Brain
   *  @param {string} role
   *  @param {{body: TeamBrainSet, headers?: Object}} [opts]
   *  @returns {Promise<TeamBrainDoc>} */
  client.setTeamBrain = (...args) => call('setTeamBrain', args);
  client.path.setTeamBrain = (...args) => build('setTeamBrain', args).path;
  /** GET /api/team-threads: My Team Threads
   *  @param {{query?: {project_id?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Array<TeamThreadDoc>>} */
  client.myTeamThreads = (...args) => call('myTeamThreads', args);
  client.path.myTeamThreads = (...args) => build('myTeamThreads', args).path;
  client.href.myTeamThreads = (...args) => '/api' + build('myTeamThreads', args).path;
  /** GET /api/team/settings: Team Settings
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.teamSettings = (...args) => call('teamSettings', args);
  client.path.teamSettings = (...args) => build('teamSettings', args).path;
  client.href.teamSettings = (...args) => '/api' + build('teamSettings', args).path;
  /** PUT /api/team/settings: Set Team Settings
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.setTeamSettings = (...args) => call('setTeamSettings', args);
  client.path.setTeamSettings = (...args) => build('setTeamSettings', args).path;
  /** GET /api/teams: Team Walks
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.teamWalks = (...args) => call('teamWalks', args);
  client.path.teamWalks = (...args) => build('teamWalks', args).path;
  client.href.teamWalks = (...args) => '/api' + build('teamWalks', args).path;
  /** GET /api/twin/sessions: Twin Sessions
   *  @param {{query?: {limit?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.twinSessions = (...args) => call('twinSessions', args);
  client.path.twinSessions = (...args) => build('twinSessions', args).path;
  client.href.twinSessions = (...args) => '/api' + build('twinSessions', args).path;
  /** GET /api/twin/settings: Twin Settings
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.twinSettings = (...args) => call('twinSettings', args);
  client.path.twinSettings = (...args) => build('twinSettings', args).path;
  client.href.twinSettings = (...args) => '/api' + build('twinSettings', args).path;
  /** PUT /api/twin/settings: Set Twin Settings
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.setTwinSettings = (...args) => call('setTwinSettings', args);
  client.path.setTwinSettings = (...args) => build('setTwinSettings', args).path;
  /** GET /api/workspace: Workspace
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Workspace>} */
  client.workspace = (...args) => call('workspace', args);
  client.path.workspace = (...args) => build('workspace', args).path;
  client.href.workspace = (...args) => '/api' + build('workspace', args).path;
  /** GET /api/workspace/budgets: Member Budgets
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.memberBudgets = (...args) => call('memberBudgets', args);
  client.path.memberBudgets = (...args) => build('memberBudgets', args).path;
  client.href.memberBudgets = (...args) => '/api' + build('memberBudgets', args).path;
  /** PUT /api/workspace/budgets/{user_id}: Set Member Budget
   *  @param {string} user_id
   *  @param {{body?: *, headers?: Object}} [opts]
   *  @returns {Promise<Page>} */
  client.setMemberBudget = (...args) => call('setMemberBudget', args);
  client.path.setMemberBudget = (...args) => build('setMemberBudget', args).path;
  /** GET /api/workspace/members: Members
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<Array<Doc>>} */
  client.members = (...args) => call('members', args);
  client.path.members = (...args) => build('members', args).path;
  client.href.members = (...args) => '/api' + build('members', args).path;
  /** POST /api/workspace/members: Add Member
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.addMember = (...args) => call('addMember', args);
  client.path.addMember = (...args) => build('addMember', args).path;
  /** DELETE /api/workspace/members/{user_id}: Remove Member
   *  @param {string} user_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.removeMember = (...args) => call('removeMember', args);
  client.path.removeMember = (...args) => build('removeMember', args).path;
  /** PATCH /api/workspace/members/{user_id}: Change Member
   *  @param {string} user_id
   *  @param {{body: AnyObject, headers?: Object}} [opts]
   *  @returns {Promise<Doc>} */
  client.changeMember = (...args) => call('changeMember', args);
  client.path.changeMember = (...args) => build('changeMember', args).path;
  /** GET /api/workspace/overview: Workspace Overview
   *  @param {{query?: {project_id?: *}, headers?: Object}} [opts]
   *  @returns {Promise<WorkspaceOverview>} */
  client.workspaceOverview = (...args) => call('workspaceOverview', args);
  client.path.workspaceOverview = (...args) => build('workspaceOverview', args).path;
  client.href.workspaceOverview = (...args) => '/api' + build('workspaceOverview', args).path;
  /** GET /api/workspace/teams: List Teams
   *  @param {{query?: {user_id?: *}, headers?: Object}} [opts]
   *  @returns {Promise<Array<TeamDoc>>} */
  client.listTeams = (...args) => call('listTeams', args);
  client.path.listTeams = (...args) => build('listTeams', args).path;
  client.href.listTeams = (...args) => '/api' + build('listTeams', args).path;
  /** POST /api/workspace/teams: Create Team
   *  @param {{body: TeamCreate, headers?: Object}} [opts]
   *  @returns {Promise<TeamDoc>} */
  client.createTeam = (...args) => call('createTeam', args);
  client.path.createTeam = (...args) => build('createTeam', args).path;
  /** DELETE /api/workspace/teams/{team_id}: Delete Team
   *  @param {string} team_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.deleteTeam = (...args) => call('deleteTeam', args);
  client.path.deleteTeam = (...args) => build('deleteTeam', args).path;
  /** PATCH /api/workspace/teams/{team_id}: Rename Team
   *  @param {string} team_id
   *  @param {{body: TeamRename, headers?: Object}} [opts]
   *  @returns {Promise<TeamDoc>} */
  client.renameTeam = (...args) => call('renameTeam', args);
  client.path.renameTeam = (...args) => build('renameTeam', args).path;
  /** POST /api/workspace/teams/{team_id}/members: Add Team Member
   *  @param {string} team_id
   *  @param {{body: TeamMemberAdd, headers?: Object}} [opts]
   *  @returns {Promise<TeamMembershipDoc>} */
  client.addTeamMember = (...args) => call('addTeamMember', args);
  client.path.addTeamMember = (...args) => build('addTeamMember', args).path;
  /** DELETE /api/workspace/teams/{team_id}/members/{user_id}: Remove Team Member
   *  @param {string} team_id
   *  @param {string} user_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<null>} */
  client.removeTeamMember = (...args) => call('removeTeamMember', args);
  client.path.removeTeamMember = (...args) => build('removeTeamMember', args).path;
  /** GET /api/workspace/teams/{team_id}/memory/base: Team Memory Base View
   *  @param {string} team_id
   *  @param {{headers?: Object}} [opts]
   *  @returns {Promise<BaseView>} */
  client.teamMemoryBaseView = (...args) => call('teamMemoryBaseView', args);
  client.path.teamMemoryBaseView = (...args) => build('teamMemoryBaseView', args).path;
  client.href.teamMemoryBaseView = (...args) => '/api' + build('teamMemoryBaseView', args).path;
  /** POST /api/workspace/teams/{team_id}/memory/base: Team Memory Base Upsert
   *  @param {string} team_id
   *  @param {{body: BaseFactUpsert, headers?: Object}} [opts]
   *  @returns {Promise<BaseMutationResult>} */
  client.teamMemoryBaseUpsert = (...args) => call('teamMemoryBaseUpsert', args);
  client.path.teamMemoryBaseUpsert = (...args) => build('teamMemoryBaseUpsert', args).path;
  /** POST /api/workspace/teams/{team_id}/memory/base/{entry_id}/correct: Team Memory Base Correct
   *  @param {string} team_id
   *  @param {string} entry_id
   *  @param {{body: BaseFactCorrect, headers?: Object}} [opts]
   *  @returns {Promise<BaseMutationResult>} */
  client.teamMemoryBaseCorrect = (...args) => call('teamMemoryBaseCorrect', args);
  client.path.teamMemoryBaseCorrect = (...args) => build('teamMemoryBaseCorrect', args).path;

  // A route this server does not have (the open edition leaves some out) answers like a 404, a rejected promise the
  // page's DC.states shows, never a TypeError thrown before the page can catch it.
  const missing = name => Object.assign(new Error('This part of DCLab is not in this edition'), { status: 404, missing: name });
  window.DC.client = new Proxy(client, { get: (target, name) => (name in target || typeof name !== 'string')
    ? target[name] : () => Promise.reject(missing(name)) });
})();
