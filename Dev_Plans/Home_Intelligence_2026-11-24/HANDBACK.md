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
