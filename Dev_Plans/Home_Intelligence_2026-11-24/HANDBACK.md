# Hand-back notes

The model that builds tasks T1 to T7 of [BUILD_GUIDE.md](BUILD_GUIDE.md) writes here after each task: what it built,
which tests pass, and anything it was unsure about or could not do.


## T1. Analysis functions (`dclab_core/kpi_analysis.py`)

- **Built:** `dclab_core/kpi_analysis.py` (`windows`, `revenue_chain`, `repeat_rate`, `cohort_retention`, `by_segment`, `flag_share`, `margin`, `coverage`, `year_ago`, `run_all`) using only stdlib (`math`, `typing`), `numpy`, `pandas`, and `dclab_core.change`. Added `tests/test_kpi_analysis.py` covering all 9 required tests (written first in TDD red -> green order).
- **Tests passed:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_kpi_analysis test_core_contracts` -> 36 tests OK (`test_kpi_analysis.py`: 9, `test_core_contracts.py`: 27).
- **Notes / uncertainties:**
  - `windows(frame, date_column, days=90)` uses inclusive calendar windows of exact length `days` (`end_b - (days - 1)` to `end_b` for B, and the `days` days directly before B for A), matching `change._rows`'s inclusive `start`/`end` semantics.
  - `year_ago` shifts A and B back with `pd.DateOffset(years=1)` and sets `data["available"] = False` whenever the earliest date in the frame is after the shifted A start date or either prior-year window has no rows.
  - `by_segment` returns `name = f"by_segment:{by}"` and `flag_share` returns `name = f"flag_share:{flag_column}"` so multiple `by_columns`/`flag_columns` remain distinct in `run_all`.

## T2. Invented test data with a known cause (`dclab_core/replicas/orders_decline.py`)

- **Built:** `dclab_core/replicas/orders_decline.py` (`CAUSES`, `CATEGORIES`, `Replica`, `generate`, `save`) generating ~1,500-customer, 24-month orders tables with one planted cause (`order_value`, `repeat_purchases`, `stockouts`, `margin`, `seasonal_only`, `no_change`, `data_gap`) using `numpy.random.default_rng(seed)`. Added `tests/test_orders_decline.py` covering all 7 causes via `kpi_analysis.run_all`, seed determinism, and pack-vs-key separation.
- **Tests passed:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_orders_decline test_kpi_analysis` -> 18 tests OK (`test_orders_decline.py`: 9, `test_kpi_analysis.py`: 9).
- **Notes / uncertainties:**
  - Because `order_value` is both a cause name and one of the required CSV/schema column names, `test_the_pack_folder_never_holds_the_cause` checks that `columns.json` is byte-for-byte identical across all 7 causes, never contains `"cause"` or `"planted"`, and that no non-column cause name appears in any file inside `pack_dir`.
  - Customers join in two stationary cohorts (months 1..6 and months 13..16 = 8–11 months before end), keeping both A/B and year-ago A_prev/B_prev free of acquisition-growth drift.

## T3. Contracts and claim-checking rules (`dclab_core/intelligence.py`)

- **Built:** `dclab_core/intelligence.py` (`FINDING_TYPES`, `MAX_FINDINGS`, `Evidence`, `Finding`, `RoleReport`, `IntelligenceResult` as `dclab_core.intelligence_result.v1`, `parse`, `validate`, `digest`), registered in `dclab_core/schemas.py` and `dclab_core/adapters/conformance.py`, bumped `dclab_core` to `0.174.0` (`pyproject.toml`, `__init__.py`, `CHANGELOG.md`), generated `dclab_core/schemas/intelligence_result.json` and `dclab_core/schemas/baseline/dclab_core.intelligence_result.v1.json`. Added `tests/test_intelligence_contracts.py` (written first in TDD red -> green order).
- **Tests passed:**
  - `DCLAB_NO_LIVE_MODELS=1 make core-schemas` -> OK
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_intelligence_contracts test_core_contracts` -> 34 tests OK (`test_intelligence_contracts.py`: 7, `test_core_contracts.py`: 27)
  - `DCLAB_NO_LIVE_MODELS=1 make core-wheel-check` -> `status: passed` (`dclab_core-0.174.0-py3-none-any.whl`)
- **Notes / uncertainties:** None.

## T4. Three roles and the runner (`dclab_rnd/home_intelligence/`)

- **Built:** `dclab_rnd/home_intelligence/` (`__init__.py`, `settings.py`, `roles.py`, `run.py`) and `dclab_rnd/prompts/case_intelligence.md`. Registered the `case_intelligence` purpose in `dclab_rnd/models/settings.py`, `dclab_rnd/agents/harness.py`, `dclab_rnd/store/coverage.py`, and `dclab_rnd/store/sets/llm.py`. Added `tests/test_home_intelligence.py` (8 tests, including the AST import check proving nothing in `dclab_rnd/home_intelligence` imports `teamspace`).
- **Tests passed:**
  - `DCLAB_NO_LIVE_MODELS=1 make agent-eval` -> `AEV-139_judgment_v1_scripted.json` (0 errors)
  - `DCLAB_NO_LIVE_MODELS=1 make harness-eval` -> `HRN-149.json` (17 of 17 pass)
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_agent_harness test_prompt_gate test_harness_gate` -> 28 tests OK (`test_home_intelligence.py`: 8, `test_agent_harness.py`: 15, `test_prompt_gate.py`: 4, `test_harness_gate.py`: 1).
- **Notes / uncertainties:**
  - `framing` and `business` receive only the question, case summary, and table summary (never computed evidence texts), while `analyst` receives the computed evidence items; `run.py` passes `said` (only the person's own words) to `validate()`, which checks each finding's numbers against `said` plus only the evidence items that finding cites.

## T5. Give the tool to the Lead (`case_agent.py`, `case_session.py`, `case_home.py`)

- **Built:** Added `"intelligence"` to `TOOLS`, `MOVES`, `BOOKKEEPING`, `CaseState` (`intelligence_client`, `intelligence`, `intelligence_calls`), `_intelligence`, `register`, and `offered()` (used in all three `Policy` places, plus `_spent(state.intelligence_client)` in turn spend tracking) in `dclab_rnd/agents/case_agent.py`. Added `intelligence` and `intelligence_calls` to `snapshot`/`restore` in `dclab_rnd/agents/case_session.py`, wired `state.intelligence_client` in `dclab_rnd/draft/case_home.py`, updated `tests/test_agents_runtime.py` (`test_case_agent.py` line 183 already compares against `A.TOOL_NAMES`), and added `IntelligenceToolTests` (8 tests) to `tests/test_home_intelligence.py` (written first in TDD red -> green order).
- **Tests passed:**
  - `DCLAB_NO_LIVE_MODELS=1 make agent-eval` -> `AEV-140_judgment_v1_scripted.json` (0 errors)
  - `DCLAB_NO_LIVE_MODELS=1 make harness-eval` -> `HRN-150.json` (17 of 17 pass)
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_case_agent test_agents_runtime test_agent_harness test_prompt_gate test_harness_gate` -> 178 tests OK (`test_home_intelligence.py`: 16, `test_case_agent.py`: 115, `test_agents_runtime.py`: 27, `test_agent_harness.py`: 15, `test_prompt_gate.py`: 4, `test_harness_gate.py`: 1)
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py --pg test_home_intelligence test_case_agent` -> 131 tests OK (`test_home_intelligence.py`: 16, `test_case_agent.py`: 115).
- **Notes / uncertainties:**
  - `dclab_core.intelligence.digest()` returns `list[Finding]` without role labels, so `_intelligence` maps each digested `(type, text)` back to its originating role in `result["reports"]` to build `by="intel:<role>"`.
  - Also included `_spent(state.intelligence_client)` in `turn()`'s before/after spend calculation so role calls count toward `state.spent_eur`.

## T6. Settings, capture proof, records

- **Built:** Documented `DCLAB_HOME_INTELLIGENCE` in `.env.example`, added `"Intelligence (kpi_analysis, intelligence)"` to `docs/guides/CORE_INTEGRATION.md`, added `CaptureTests` (`test_every_role_call_is_kept_as_an_exchange_with_its_purpose`, `test_a_failed_role_call_is_kept_too`) to `tests/test_home_intelligence.py`, created `research/llm-fine-tuning/experiments/dev_trajectories/records/home-intelligence-thin-slice.json`, and ran `DCLAB_NO_LIVE_MODELS=1 make sft-dev` (`7720 examples from 720 packages`).
- **Fixes from `make check-quick` (4 failures caused by T2–T4 changes, all fixed and re-verified):**
  1. `test_prompt_audit.py`: `dclab_rnd/prompts/case_intelligence.md` line 12 (`Do not include chain-of-thought or explain your reasoning`) matched `ASKS_REASONING`; replaced with `Output the JSON object only, with no prose before or after it.` and refreshed `make agent-eval` (`AEV-141_judgment_v1_scripted.json`) and `make harness-eval` (`HRN-151.json`, 17 of 17 pass).
  2. `test_model_data_limits.py`: added `test_case_intelligence_sees_aggregates_and_top_segments_within_limit` and registered `"case_intelligence"` in `tested`.
  3. `test_business_examples.py`: regenerated `evidence/business_examples/` via `DCLAB_NO_LIVE_MODELS=1 make business-examples` to include the new `orders_decline` replica.
  4. `test_data_catalog.py` & `rd-gates` (`dclab_rnd.data_catalog --check`): regenerated `docs/DATA_CATALOG.md` and `docs/data_catalog.json` via `DCLAB_NO_LIVE_MODELS=1 make catalog` to include `dclab_core.intelligence_result.v1`.
- **Other `make check-quick` failures (6 unrelated / parallel-load timeouts, left untouched per guide):**
  1. `test_teamspace_delivery.py::PgDeliveryTests.test_a_tasks_rows_are_delivered_oldest_first` (`'delivered' != 'pending'`, teamspace)
  2. `test_teamspace_store.py::PgTeamWorkTests.test_concurrent_writers_lose_nothing_and_one_budget_is_spent_once` (`subprocess.TimeoutExpired` after 180s under 10-way parallel load, teamspace)
  3. `test_team_helper.py::FileTeamHelperTests.test_a_helper_turn_gets_the_seats_seconds_on_top_of_the_delivery_limit_and_the_rules_keep_theirs` (teamspace)
  4. `test_team_helper.py::PgTeamHelperTests.test_a_helper_turn_gets_the_seats_seconds_on_top_of_the_delivery_limit_and_the_rules_keep_theirs` (teamspace)
  5. `test_draft_flow.py::ApiTests.test_build_it_in_the_chat_builds_the_project_and_the_agent_carries_out_the_plan` (`wait()` timed out under 10-way parallel load)
  6. `test_service_export.py::AlertHistoryTests.test_concurrent_processes_converge_to_one_alert_row` (`subprocess.TimeoutExpired` after 20s under 10-way parallel load)
  - Note: all 5 end-to-end flows (`upload`, `upload-team`, `no-data`, `synthetic`, `log-file`) in `make check-quick` passed.
- **Tests passed after fixes:**
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_prompt_audit test_model_data_limits test_business_examples test_data_catalog` -> 82 tests OK
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.data_catalog --check` -> `data catalog is fresh`
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_config test_thinking_everywhere test_prompt_gate test_harness_gate test_prompt_audit` -> 54 tests OK (`test_home_intelligence.py`: 18, `test_config.py`: 10, `test_thinking_everywhere.py`: 18, `test_prompt_gate.py`: 4, `test_harness_gate.py`: 1, `test_prompt_audit.py`: 3).
- **Notes / uncertainties:**
  - `CaptureTests` binds `Gateway(usage=FileUsage(home / "model_usage.jsonl"), ...)` so `_exchange_home` resolves to the temp workspace for both successful and failed role calls.
  - `.env.example` had a pre-existing unrelated unstaged hunk around line 266; only the `DCLAB_HOME_INTELLIGENCE` hunk was staged and committed for T6.

## T7. The comparison harness (build only; NOT run live)

- **Built:** `dclab_rnd/agent_eval/home_intelligence/` (`cases.py`, `arms.py`, `reader.py`, `score.py`, `gate.py`, `__init__.py`, `__main__.py`, and pinned `gate_v1.sha256` = `563f34b7ff838935484d9d3661fde7e9f134e0e0818b6105a3c71c40cbd8238b`) plus `tests/test_home_intelligence_eval.py` (11 tests, scripted transports only, written first in TDD red -> green order).
- **Commands & tests passed:**
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.agent_eval.home_intelligence pin` -> pinned `563f34b7...`
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.agent_eval.home_intelligence plan` -> 28 cases, 4 arms (`model`, `lead`, `tools`, `roles`), 112 plays, 392 estimated model calls, `gate_pinned: true`, `spent_eur: 0.0`
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence_eval test_home_intelligence` -> 29 tests OK (`test_home_intelligence_eval.py`: 11, `test_home_intelligence.py`: 18).
- **Notes / uncertainties:**
  - The `run` subcommand was **never executed** (only unit-tested for its `--yes`, `--cap-eur <= 0.5`, and blocked-model refusal guards).
  - `gate.fingerprint()` hashes both `TERMS` and the SHA-256 digests of `cases.py`, `arms.py`, `reader.py`, `score.py`, `gate.py`, and `__init__.py`.
  - In `run`, the `reader` call currently uses purpose `case_specialist` with `--reader-model` (or `--model`). If a dedicated eval purpose is preferred before the live dev run, update `_cmd_run` and re-pin `gate_v1.sha256` before starting the live run.

## F1. Privacy: column arguments and shown names

- **Built:** Added `data["names"]` (excluding `change.OTHER`) in `dclab_core/kpi_analysis.py:by_segment`; renamed `_compute_evidence` to `compute` (keeping `_compute_evidence` alias), added `raw_evidence` parameter and per-role `client.request_cells = bool(role == "analyst" and has_names)` in `dclab_rnd/home_intelligence/run.py`; added personal-column refusal, `<= 3` `by_columns` guard, `data_tools.plan_of` identifier refusal, `MAX_NAMES` enforcement (`state.group_names`), and `"groups_not_shown": 0` marker on `by_segment` entries in `state.computed` inside `dclab_rnd/agents/case_agent.py:_intelligence`. Added `PrivacyTests` (7 tests) to `tests/test_home_intelligence.py` (TDD red -> green).
- **Tests passed:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_kpi_analysis test_case_agent test_model_data_limits` -> 197 tests OK (`test_home_intelligence.py`: 25, `test_kpi_analysis.py`: 9, `test_case_agent.py`: 115, `test_model_data_limits.py`: 48).
- **Notes / uncertainties:** Tool JSON schema was not changed (enforced `<= 3` in handler), so no prompt/harness gate refresh was needed.

## F2. No crash, and a clear error for wrong columns

- **Built:** Hardened `dclab_rnd/agents/case_agent.py:_intelligence` to reject missing/unknown `date_column` or `value_column` with the table's real `columns` list, reject non-numeric (or boolean) `value_column`, and wrap `HI.compute`/`HI.run` in `try/except Exception` returning a structured error with `columns` without incrementing `state.intelligence_calls` or mutating `state.group_names`. Updated `dclab_core/kpi_analysis.py` (`_dates`, `_slice`, `by_segment`) to parse mixed-timezone date strings via `utc=True` fallback and naive normalization so `by_segment` and `windows` never crash on mixed time zones. Added `RobustnessTests` (5 tests) to `tests/test_home_intelligence.py` (TDD red -> green).
- **Tests passed:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_case_agent` -> 145 tests OK (`test_home_intelligence.py`: 30, `test_case_agent.py`: 115).
- **Notes / uncertainties:** None.

## F3. Correct analysis on real-looking data (`dclab_core` `0.174.1`)

- **Built:** Updated `dclab_core/kpi_analysis.py` with `periods(a, b)` as `E1`, `too_few_rows` guard when valid orders in either period `< FLOOR`, total-revenue calculation including guest orders without customer ID (`without_customer`, `"orders_without_customer"` driver, `revenue_change_pct` + `revenue_pct`), and `caution="data_gap"` on `revenue_chain` when `coverage.longest_empty_run_b >= 7`. Bumped `dclab_core` to `0.174.1` (`pyproject.toml`, `__init__.py`, `CHANGELOG.md`). Added 5 new tests in `tests/test_kpi_analysis.py`, updated `test_data_gap_cause` in `tests/test_orders_decline.py`, and updated `tests/test_home_intelligence.py` lookups to select `revenue_chain` by name rather than index `0`.
- **Tests passed:**
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_kpi_analysis test_orders_decline test_home_intelligence test_home_intelligence_eval test_core_contracts test_business_examples` -> 105 tests OK
  - `DCLAB_NO_LIVE_MODELS=1 make core-wheel-check` -> `status: passed` (`dclab_core-0.174.1-py3-none-any.whl`).
- **Notes / uncertainties:** Kept both `revenue_pct` and `revenue_change_pct` in `revenue_chain`'s `data` dict for backwards compatibility. Added `without_customer["rows_total"]` and `longest_empty_run_b` to `revenue_chain["data"]` so every number printed in `text` is backed in `data`.

## F4. A role's claim is a view, not a confirmed fact

- **Built:** Replaced `cited.unsaid` with `_unsaid` in `dclab_rnd/home_intelligence/run.py` checking digits (`cited.unsaid`), magnitude words (`cited.number_words - spoken`), and spelled-out count quantities (`cited.COUNT_WORD`, skipping bare whole numbers `<= 10` without units). Updated `_INTEL_KIND_MAP["fact"] = "assumption"` and the `"next"` guidance text in `dclab_rnd/agents/case_agent.py:_intelligence`. Added `RoleViewTests` (2 tests) to `tests/test_home_intelligence.py` (TDD red -> green).
- **Tests passed:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_case_agent` -> 147 tests OK (`test_home_intelligence.py`: 32, `test_case_agent.py`: 115).
- **Notes / uncertainties:** `cited.number_words` only matches magnitude words (`half`, `twice`, `million`, etc.) while `cited.COUNT_WORD` matches spelled-out quantities like `"twenty-two percent"`; checking both ensures both forms are caught.

## F5. Proof that the thinking is kept

- **Built:** Added `test_a_role_that_sees_no_cells_keeps_its_exchange_whole_with_its_thinking` and `test_the_analyst_exchange_with_segment_names_is_not_kept_whole_on_a_real_table` to `CaptureTests` in `tests/test_home_intelligence.py`, and updated all `CaptureTests` methods to pass `transport=lambda tier, purpose: transport` directly to `Gateway(...)` (no reliance on patching `gw._transport`).
- **Tests passed:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_thinking_everywhere` -> 52 tests OK (`test_home_intelligence.py`: 34, `test_thinking_everywhere.py`: 18).
- **Notes / uncertainties:** Confirmed end-to-end that `framing` and `business` exchanges are kept `whole=True` with full `thinking` payload, while `analyst` with `by_columns=["category"]` on a non-invented table is kept with `whole=False`.

## F6. The gate: roles must also beat today's Lead, and a cut run gets no verdict

- **Built:** Updated `dclab_rnd/agent_eval/home_intelligence/gate.py` to `home_intelligence_gate_v2` (`cases_per_arm = 28`, integer `correct_count` comparisons, requiring `roles` to beat both `tools` and `lead` by `>= 3` cases with positive paired lower bounds, and returning `winner="incomplete"` whenever any of `lead`/`tools`/`roles` does not have exactly 28 scored cases). Updated `dclab_rnd/agent_eval/home_intelligence/score.py:summary` to emit `correct_count` per arm and `paired["roles_minus_lead"]`. Added 3 F6 tests to `tests/test_home_intelligence_eval.py` (TDD red -> green).
- **Tests passed:** `test_roles_worse_than_the_lead_are_never_kept`, `test_a_run_with_missing_cases_gets_no_verdict`, `test_three_extra_correct_cases_pass_and_two_do_not`, `test_the_gate_keeps_the_simpler_way_on_a_tie` -> 4/4 OK.
- **Notes / uncertainties:** Per `FIX_GUIDE.md`, `gate_v1.sha256` will be re-pinned once at the end of F9.

## F7. A safe run: cap holds, failures never scored, resume & full exchange capture

- **Built:** Ordered `cases.dev_cases()` seed-first then cause so any cut run covers all 7 causes; added `reader.ReaderFailed` so transport/provider failures raise instead of scoring `"other"`; updated `arms.play` to catch Lead/model exceptions and fail any `"roles"` play where any specialist report has `status == "failed"`; rebuilt `dclab_rnd/agent_eval/home_intelligence/__init__.py` with `run_gateway` (`mark_invented_tables`, `gw.home = out_dir`, `gw.shadows = None`), `harness_ablation.owner_allows(cap)`, `run_eval(..., gateway=None, resume=None)` enforcing `run_limit_eur` on every client (including reader after play), counting reader spend toward `cap_eur`, stopping with exit code 3 and logging to `failed.jsonl` on play or reader failure, writing `run.json` (`gate_fingerprint`, `git_commit`, `thinking_kept`, `answered_exchanges`, `status`), `--resume` skipping scored `(case, arm)` pairs and refusing changed fingerprints, `"fable"` in `BLOCKED_TOKENS`, and `report()` refusing mismatched fingerprints and omitting verdicts for incomplete runs. Added `RunSafetyTests` (10 tests) to `tests/test_home_intelligence_eval.py` (TDD red -> green).
- **Tests passed:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m unittest tests.test_home_intelligence_eval.RunSafetyTests` -> 10/10 OK.
- **Notes / uncertainties:** None.

## F8. A fair protocol and the right purposes

- **Built:** Updated `dclab_rnd/agent_eval/home_intelligence/arms.py` so every Lead arm always plays two turns (opening + `"Please go ahead with what you have and tell me the main cause."`), joins both replies with a blank line, and returns `"turns"`, `"intelligence_calls"`, and `"roles"` (`[{role, status}]`). Added `discount_pct` to `TABLE_VIEW` in `cases.py`. Updated `__init__.py` to use `exam_plain` for the `model` arm and `exam_judge` for the reader (keeping `case_agent`/`case_specialist`/`case_intelligence` for the Lead arms). Updated `score.py` so `invented` checks only `[opening]` for `model` and `[opening] + played["computed"]` for Lead arms (no longer adding `kpi_analysis.run_all` texts). Added `ProtocolAndPurposeTests` (4 tests) to `tests/test_home_intelligence_eval.py` (TDD red -> green).
- **Tests passed:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m unittest tests.test_home_intelligence_eval.ProtocolAndPurposeTests tests.test_home_intelligence_eval.RunSafetyTests` -> 14/14 OK.
- **Notes / uncertainties:** None.

## F9. A pin that covers everything the result depends on

- **Built:** Expanded `dclab_rnd/agent_eval/home_intelligence/gate.py` `CODE_FILES` / `fingerprint()` to cover the 6 harness files plus `dclab_core/replicas/orders_decline.py`, `dclab_core/kpi_analysis.py`, `dclab_core/intelligence.py`, `dclab_rnd/cited.py`, all `.py` files in `dclab_rnd/home_intelligence/`, and `dclab_rnd/prompts/case_intelligence.md`. Added scored-run guard in `pin(replace=True)` refusing replacement once any `agent_runs/live_tests/*-home-intelligence-dev/scores.jsonl` exists (advising a new `TERMS["name"]` version). Added `PinCoverageTests` (2 tests) to `tests/test_home_intelligence_eval.py` (TDD red -> green). Re-pinned `gate_v1.sha256` once to `530f8f7483dd3e52433189b6890e2fdae35c7db62b9a4432e3569dc00641015f`.
- **Commands & tests passed:**
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.agent_eval.home_intelligence pin --replace` -> `530f8f74...`
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.agent_eval.home_intelligence plan` -> `home_intelligence_gate_v2`, `gate_pinned: true`, 28 cases, 112 plays, €0.00
  - `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence_eval test_home_intelligence` -> 64 tests OK (`test_home_intelligence_eval.py`: 30, `test_home_intelligence.py`: 34).
- **Notes / uncertainties:** None.

## Final wrap-up after F1–F9

- **Built:** Updated `research/llm-fine-tuning/experiments/dev_trajectories/records/home-intelligence-thin-slice.json` with all 18 reviewer findings (`R1`–`R18`), regenerated `research/llm-fine-tuning/experiments/sft/out_dev/*` via `DCLAB_NO_LIVE_MODELS=1 make sft-dev` (`7736 examples from 720 packages`, 0 refusals), corrected the T4 note above, and regenerated `docs/DATA_CATALOG.md` and `docs/data_catalog.json` via `DCLAB_NO_LIVE_MODELS=1 make catalog`.
- **Verification:**
  - `DCLAB_NO_LIVE_MODELS=1 make check-quick`: **6,247 / 6,248** tests across 475 files passed and **5 / 5** E2E flows passed (`upload`, `upload-team`, `no-data`, `synthetic`, `log-file`). The only failure was `test_data_catalog.py` / `dclab_rnd.data_catalog --check` (stale after `dclab_core` `0.174.1` and `sft/out_dev` updates).
  - After `DCLAB_NO_LIVE_MODELS=1 make catalog`: `dclab_rnd.data_catalog --check` (`data catalog is fresh`) and `test_data_catalog`, `test_home_intelligence`, `test_home_intelligence_eval`, `test_prompt_audit`, `test_prompt_gate`, `test_harness_gate` -> **89 / 89 OK**.
  - Zero `teamspace` changes across all commits, `gate_v1.sha256` pinned (`530f8f74...`), and zero `agent_runs/live_tests/*-home-intelligence-dev` folders created. Ready for second review.

## G1-G6 and the third review (2026-11-30, built by Claude at the owner's request)

- **G1:** `gate.ROOT = HERE.parents[2]` (the repository), keys relative to it, `_digest` raises on a missing file,
  `dclab_core/change.py` covered, `LIVE_TESTS` inside the repository, `pin()` refused after a scored run also without
  `--replace`. Six `GateRootTests` on the real ROOT, no mocked digest.
- **G2:** `run(names_seen, names)`: every role request is marked as holding cells when group names were seen before or
  appear (in any capitals) in the question, case or table text; the analyst also when the evidence holds names.
- **G3:** `arms._Watched` keeps every role-call error; any error fails the play.
- **G4:** `PlayBudget`: one remainder across a play's clients and its reader; `spent_eur_total` over every session;
  resume refused when model, reader model or arms differ.
- **G5:** a numeric or true/false `date_column` is refused before the call is counted; the data-gap text leads with the
  caution and names no driver (dclab-core 0.174.2).
- **G6:** an arm counts distinct case ids; `judge` is incomplete unless lead, tools and roles hold the same 28 ids once.
- **Third review (3 findings, all fixed):** a refused retry of an empty reply was scored (PlayBudget now raises on
  `retry_refused`); a resume could join plays of two lead agents (run.json keeps the lead's code digests, `LEAD_CODE`);
  a crashed session lost its spend (an error out of a play is a failed play; totals written after every play).
