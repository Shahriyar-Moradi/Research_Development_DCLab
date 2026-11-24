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
  - `framing` and `business` receive only the question, case summary, and table summary (never computed evidence texts), while `analyst` receives the computed evidence items; `validate()` is called with `unsaid=cited.unsaid` and `sources=[e.text for e in evidence] + [question] + list(said)`.
