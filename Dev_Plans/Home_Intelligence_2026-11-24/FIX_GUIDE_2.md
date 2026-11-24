# Home intelligence: second round of fixes

**24 November 2026 · Reviewed at `a63ca3c9` · For the model that built T1 to T7 and F1 to F9**

The second review checked the 18 problems of [FIX_GUIDE.md](FIX_GUIDE.md): **14 are fixed, 3 partly, 1 not fixed**,
and it found 7 new problems. This guide has 6 small tasks, G1 to G6. The rules of [BUILD_GUIDE.md](BUILD_GUIDE.md) Part 2
and the transport rule of FIX_GUIDE.md still apply. **Pin only once, at the end of G6.**

Still true until this round is reviewed: `DCLAB_HOME_INTELLIGENCE` stays off, and `run` is never used.

| # | Problem | Example | Fixed in |
|---|---|---|---|
| B | The pin points outside the repository | `gate.py` line 11: `ROOT = HERE.parents[3]` is `.../MyStartUp`, not `.../R&D`. Every product file in `CODE_FILES` "does not exist", so its digest is `None`; the `home_intelligence/*.py` search finds nothing; `LIVE_TESTS` is outside the repo, so the "no replace after a scored run" guard never sees a run; the keys hold `R&D/...`, so the pin fails in any checkout with another folder name. The tests pass because they mock `_digest` and pass their own folder. | G1 |
| A | Role requests that hold group names are kept whole | After a first call with `by_columns=["category"]`, the case file holds "Sports fell the most". On the second call, all three role requests contain "sports" but are marked `request_cells=False`. | G2 |
| D | A failed role is hidden by a second tool call | The business role fails on call 1, call 2 succeeds: the play is scored as if nothing failed. | G3 |
| F | The cap holds per client, not per play | Roles arm, EUR 0.15 a call, cap EUR 0.50: one play spent EUR 1.20. | G4 |
| C | Resume can mix models and loses the spend | `--resume` with another `--model` is accepted; spend recorded as EUR 0.25 when EUR 0.38 was spent. | G4 |
| E | A number column passes as the date | `date_column="cost"` gives dates in 1969 and uses one call. | G5 |
| G | The gate counts rows, not cases | 14 cases each scored twice count as 28: winner "roles". | G6 |
| 8 | The data-gap text still names a driver first | "main driver: orders per buyer. Caution: ... missing data" | G5 |

---

### G1. The pin must see the real files (most important)

**Change `dclab_rnd/agent_eval/home_intelligence/gate.py`:**
- `ROOT = HERE.parents[2]`. Check it: `ROOT / "dclab_core"` and `ROOT / "dclab_rnd"` must exist.
- Store every key **relative to `ROOT`** (for example `dclab_core/kpi_analysis.py`), never with the repository's folder
  name in it.
- `_digest(path)` raises `FileNotFoundError` when the file does not exist. Never return `None`.
- Add `dclab_core/change.py` to `CODE_FILES` (`by_segment` calls it).
- `LIVE_TESTS = ROOT / "agent_runs" / "live_tests"`, now inside the repository.
- `pin()` **without** `--replace` also refuses when a scored run exists and the pin file is missing.

**Tests** (do not mock `_digest`, and use the real `ROOT`):
- `test_root_is_the_repository` (`(gate.ROOT / "dclab_core" / "kpi_analysis.py").exists()`)
- `test_every_code_file_exists_and_has_a_digest`
- `test_the_home_intelligence_package_files_are_all_covered` (the `.py` files of `dclab_rnd/home_intelligence/` are all
  in the fingerprint)
- `test_no_key_holds_the_repository_folder_name`
- `test_the_scored_run_guard_looks_inside_the_repository` (`gate.LIVE_TESTS` is under `gate.ROOT`)
- `test_a_missing_pin_cannot_be_written_again_after_a_scored_run` (use a temporary folder passed in, as the other tests
  do, but also assert the default is the real one)

---

### G2. Mark every role request that holds group names

**Change `dclab_rnd/home_intelligence/run.py`:** `run(...)` takes a new argument `names_seen: bool = False`. Before
each role call:
```python
text = " ".join([question, case_text, table_text])
named = names_seen or has_names or any(n and n in text for n in (names or ()))
client.request_cells = bool(named) if role != "analyst" else bool(named or has_names)
```
`names` is a new optional argument: the case's group names.

**Change `_intelligence` in `case_agent.py`:** pass `names_seen=bool(state.group_names)` and
`names=state.group_names` to `HI.run`.

**Tests:**
- `test_after_segment_names_were_shown_every_role_request_is_marked` (two tool calls; record `request_cells` at each
  role call of the second)
- `test_a_case_with_no_group_names_keeps_role_requests_unmarked`

---

### G3. A failed role always fails the play

**Change `dclab_rnd/agent_eval/home_intelligence/arms.py`:** wrap the intelligence client in a small class whose
`complete` calls the real one and, when it raises, appends the error to a list, then raises again. After the play, if
the list is not empty, return `{"failed": "a role call failed: <first error>"}`.

**Test:** `test_a_role_failure_on_the_first_call_fails_the_play_even_if_the_second_call_succeeds`

---

### G4. One budget per play, and a safe resume

**Change `dclab_rnd/agent_eval/home_intelligence/__init__.py`:**
1. **One shared budget.** A small class `PlayBudget(cap_left, clients)`. Before each request of any client, it sets
   that client's `run_limit_eur = client.spent_eur + (cap_left - sum of every client's spent_eur)`. Wrap each client's
   `complete` so this runs first. When nothing is left, the request is refused by the gateway, and the play stops as a
   failed play (not scored).
2. **Spend across sessions.** `run.json` keeps `spent_eur_total`, the sum over every session of the run. On
   `--resume`, read it, add this session's spend, and write the new total. The cap still applies to this session only.
3. **Resume must match.** On `--resume`, refuse when `--model`, `--reader-model` or `--arms` differ from `run.json`.

**Tests:**
- `test_a_play_cannot_spend_past_what_is_left_across_its_clients` (prices of EUR 0.15 a call, cap 0.50: total spent
  stays at or below 0.50 plus one call)
- `test_resume_keeps_the_total_spend_of_every_session`
- `test_resume_with_another_model_is_refused`
- `test_resume_with_other_arms_is_refused`

---

### G5. Small analysis fixes

**Change `_intelligence` in `case_agent.py`:** refuse a `date_column` whose type is numeric or boolean
(`pandas.api.types.is_numeric_dtype` or `is_bool_dtype`): return
`{"error": "<name> is not a date column", "columns": [...]}`, and do not count the call.

**Change `dclab_core/kpi_analysis.py`:** when the revenue chain has `caution == "data_gap"`, the text says the caution
**first** and does not name a driver: "Caution: the later period has <n> days in a row with no orders, so the change may
be missing data, not a real drop. Revenue changed ...". `data["main_driver"]` stays as computed, so a test can read it.

**Also:** bump `dclab_core` by one patch step, add a CHANGELOG entry, and run `make core-wheel-check`.

**Tests:**
- `test_a_number_column_is_refused_as_the_date`
- `test_a_data_gap_text_leads_with_the_caution_and_names_no_driver`

---

### G6. The gate counts distinct cases

**Change `gate.py` and `score.py`:** an arm's count is the number of **distinct case ids** it scored correct. `judge`
returns `"incomplete"` unless each of `lead`, `tools` and `roles` holds exactly the same 28 case ids, each once.

**Tests:**
- `test_the_same_case_scored_twice_counts_once`
- `test_arms_with_different_case_ids_get_no_verdict`

**Then, once:**
```bash
DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.agent_eval.home_intelligence pin --replace
DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.agent_eval.home_intelligence plan
```

---

## The end

1. Run:
   ```bash
   DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_home_intelligence_eval test_kpi_analysis test_orders_decline test_case_agent test_core_contracts
   DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py --pg test_home_intelligence test_case_agent test_home_intelligence_eval
   DCLAB_NO_LIVE_MODELS=1 make check-quick
   ```
2. Add findings B, A, D, F, C, E, G and 8 to the development record `home-intelligence-thin-slice.json`, then
   `DCLAB_NO_LIVE_MODELS=1 make sft-dev` and `DCLAB_NO_LIVE_MODELS=1 make catalog`.
3. Notes in `HANDBACK.md`. One commit per task. **Stop. Do not use `run`.** Ask for the third review.

## Low notes (no task now)

- `report()` skips the fingerprint check when `run.json` is missing.
- Fraction words ("a quarter", "a fifth") are not checked as numbers in role findings.
- The too-few-rows floor is 5 rows per period, which is low for a revenue comparison.
