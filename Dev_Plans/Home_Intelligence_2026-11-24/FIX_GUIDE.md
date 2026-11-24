# Home intelligence: fixes after the review

**24 November 2026 · Code reviewed at `7803af08` · For the model that built T1 to T7**

Two independent reviews of tasks T1 to T7 found 18 problems. This guide turns them into 9 small fix tasks, F1 to F9.
The rules of [BUILD_GUIDE.md](BUILD_GUIDE.md) Part 2 still apply (never touch `teamspace`, never a live model, stage
files one by one, write the test first, one commit per task, notes in [HANDBACK.md](HANDBACK.md)).

**Until every task here is done and reviewed again:** `DCLAB_HOME_INTELLIGENCE` stays off, and the `run` command of the
comparison is never used.

**One more rule, learned in the review.** A test that removes `DCLAB_NO_LIVE_MODELS` from the environment must pass its
scripted transport to `Gateway(...)` **as an argument**. Patching `gw._transport` alone does nothing, because the
default is bound when the class is defined. A reviewer copied the recipe without the argument and reached a live
model. In new tests, pass `transport=` every time.

## What the review found, in one table

| # | Problem | Example | Fixed in |
|---|---|---|---|
| 1 | A personal or identifier column can be a grouping column | `by_columns=["email"]` puts "u1200@mail.example +785" in the evidence text sent to the model | F1 |
| 2 | Shown segment names are not counted or marked | The Lead's request is saved as if it held no cell values | F1 |
| 3 | A wrong column crashes the whole Home turn | `date_column="category"` raises `ValueError`, nothing catches it | F2 |
| 4 | Wrong or missing columns give empty evidence and still use one of the two calls | `date_column="date"` when the column is `order_date` | F2 |
| 5 | Orders without a customer id are dropped from revenue | Evidence says "+1.7%, no main driver"; revenue really fell 29.5% | F3 |
| 6 | No minimum number of rows per period | One order in a period gives "average order value +3673%" | F3 |
| 7 | The compared periods are never stated | The Lead cannot say "last 90 days against the 90 before" | F3 |
| 8 | A data gap reads as a real drop | "main driver: orders per buyer" when 20 days of data are missing | F3 |
| 9 | A role's "fact" is only checked for digits | "fell by twenty-two percent, entirely caused by price cuts" is kept as a fact | F4 |
| 10 | No test proves the role's thinking text is kept | Only `thinking_asked` is asserted | F5 |
| 11 | The gate can keep roles when roles are worse than today's Lead | lead 71%, tools 39%, roles 57% → winner "roles" | F6 |
| 12 | A cut run still gets a verdict; float comparison misfires | 2 cases → winner "tools"; `0.6 - 0.5 >= 0.10` is False | F6 |
| 13 | The spending cap does not hold | `--cap-eur 0.5` spent EUR 1.00: the reader is never counted | F7 |
| 14 | A failed model call is scored as a wrong answer | A provider refusal becomes label "other", the run goes on | F7 |
| 15 | No resume, no run record, records not kept whole | 112 plays can never finish at EUR 0.5 a run | F7 |
| 16 | The protocol may score a plan as the answer | The follow-up is sent only after `case_ask` | F8 |
| 17 | Product purposes used for evaluation calls; lenient `invented` for the model arm | The reader is filed as `case_specialist` | F8 |
| 18 | The pin does not cover the cases' generator or the analysis code | They could change after pinning | F9 |

---

## Part A. The product path

### F1. Privacy: column arguments and shown names

**Goal:** the tool obeys the same rules as the Lead's `query` tool: no personal column, no identifier as a group, and
every shown group name is counted.

**Read first:** `dclab_rnd/agents/data_tools.py` lines 24 to 58 (`MAX_NAMES`, `plan_of`: how a query refuses a personal
or identifier-like column); `dclab_rnd/agents/case_agent.py`: `_data` (how `state.group_names` and `state.exposure` are
used), `_Cells._mark` (near line 1904), `_consult` (the `plain` filter), and your `_intelligence`.

**Change `dclab_rnd/home_intelligence/run.py`:**
- Rename `_compute_evidence` to `compute` (public). Keep `_compute_evidence = compute` so nothing else breaks.
- Give `run` one new optional argument, `raw_evidence: Optional[list[dict]] = None`. When it is given, `run` uses it
  and does not compute again.
- Before each role call, set whether that request holds cell values:
  ```python
  has_names = any(str(e.get("name", "")).startswith("by_segment") for e in raw_evidence)
  try:
      client.request_cells = bool(role == "analyst" and has_names)
  except AttributeError:
      pass
  ```

**Change `dclab_core/kpi_analysis.py`:** `by_segment` adds `data["names"]`: the list of segment names that appear in
its `text` (never the "other (small groups)" label).

**Change `_intelligence` in `case_agent.py`** (do these checks before anything is computed; a refused call is **not**
counted in `state.intelligence_calls`):

1. Collect every column argument given: `date_column`, `value_column`, `customer_column`, `cost_column`, and each item
   of `by_columns` and `flag_columns`.
2. If any of them is in `state.personal`: return
   `{"error": "<names> holds personal data: DCLab does not answer with it. Use another column."}`.
3. If `by_columns` has more than 3 items: return `{"error": "group by at most 3 columns"}`.
4. For each by-column, call `data_tools.plan_of(state.frame, group_by=[column], personal=state.personal)`. If its third
   return value has an `"error"`, return that error (this refuses identifier-like columns exactly as `query` does).
5. Compute: `raw = HI.compute(frame, columns)`.
6. Names: `names = set()` of every `data["names"]` of the `by_segment` items in `raw`. If
   `len(state.group_names | names) > data_tools.MAX_NAMES`: remove the `by_segment` items from `raw`, and remember to
   add `"note": "segment results were left out: the case has already been shown its limit of group names"` to the
   tool's result. Otherwise `state.group_names |= names`.
7. Call `HI.run(..., raw_evidence=raw)`.
8. When you append an evidence item to `state.computed`: for a `by_segment` item, append
   `json.dumps({**e, "groups_not_shown": 0}, default=str)`. That key is the marker `_consult` already uses to keep
   group names away from the specialists. Other items are appended as before.

**Tests** (class `PrivacyTests` in `tests/test_home_intelligence.py`):
- `test_a_personal_column_is_refused_and_the_call_is_not_counted`
- `test_an_identifier_column_is_refused_as_a_group` (use `customer_id` as a by-column)
- `test_more_than_three_group_columns_are_refused`
- `test_shown_segment_names_are_added_to_the_cases_group_names`
- `test_past_the_name_limit_segment_results_are_left_out` (fill `state.group_names` with 39 names first)
- `test_the_analyst_request_is_marked_as_holding_cells_and_the_others_are_not` (record `client.request_cells` at each
  call in a fake client)
- `test_a_specialist_is_not_shown_the_segment_evidence` (after the tool ran, the `plain` list built as in `_consult`
  holds no `by_segment` item)

**Run:**
```bash
DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_kpi_analysis test_case_agent test_model_data_limits
DCLAB_NO_LIVE_MODELS=1 make agent-eval
DCLAB_NO_LIVE_MODELS=1 make harness-eval
```
The two `make` commands are needed only if you changed the tool's schema (for example `maxItems`).

**Done when:** all pass.

---

### F2. No crash, and a clear error for wrong columns

**Goal:** a wrong column gives the model a helpful error. It never crashes the turn, and it never uses up a call.

**Change `_intelligence`:**
- If `state.frame` is not `None` and `date_column` or `value_column` is missing or is not a real column: return
  `{"error": "pass the table's real column names for date_column and value_column", "columns": [<the real names>]}`.
  (With no table at all, the tool still runs without evidence, as now.)
- If the value column is not numeric (`pandas.api.types.is_numeric_dtype`): return
  `{"error": "<name> is not a number column", "columns": [...]}`.
- Wrap `HI.compute(...)` and `HI.run(...)` in `try / except Exception as error` and return
  `{"error": f"the analysis could not run: {str(error)[:200]}", "columns": [...]}`.
- None of these three count in `state.intelligence_calls`.

**Tests** (class `RobustnessTests`):
- `test_a_date_column_that_holds_no_dates_gives_an_error_not_a_crash` (`date_column="category"`)
- `test_unknown_column_names_give_the_real_names_and_use_no_call`
- `test_a_text_value_column_is_refused`
- `test_dates_with_mixed_time_zones_do_not_crash` (strings such as `"2026-01-05T10:00:00+04:00"` and
  `"2026-01-06T10:00:00+00:00"`)
- `test_a_full_turn_survives_a_bad_call` (a `Script` where the Lead first calls the tool with a bad column, then
  answers)

**Run:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_case_agent`

---

### F3. Correct analysis on real-looking data

**Goal:** the evidence is right when some orders have no customer, when a period has almost no rows, and when data is
missing. The evidence also says which periods were compared.

**Change `dclab_core/kpi_analysis.py`:**

1. **`periods`** (new function, and the first item of `run_all`, so it is `E1`):
   `periods(a, b) -> {"name": "periods", "text": "Compared periods: earlier 2026-01-02 to 2026-04-01 (90 days), later 2026-04-02 to 2026-06-30 (90 days).", "data": {...}}`.
   Every other item's id moves up by one. Update the tests that name an id.

2. **Too few rows.** In `run_all`, count the rows with a valid date and a valid value in A and in B. If either count is
   below `FLOOR`, return only two items: `periods`, and
   `{"name": "too_few_rows", "text": "Too few orders to compare: <n> in the earlier period and <m> in the later one.", "data": {...}}`.

3. **Orders without a customer** in `revenue_chain`:
   - Total revenue for A and B is the sum over **all** rows with a value. `data["revenue_a"]`, `data["revenue_b"]` and
     `data["revenue_change_pct"]` use these totals, and the text leads with them.
   - Buyers, orders per buyer and average order value are computed on the rows that have a customer, as now.
   - `data["without_customer"] = {"rows_a", "rows_b", "revenue_a", "revenue_b"}`.
   - When rows without a customer exist, the text adds: "<n> orders have no customer id; buyers and orders per buyer
     use the rest."
   - `main_driver`: `"none"` when the **total** revenue changed by less than 3%. Otherwise, if the absolute revenue
     change of the rows without a customer is larger than the absolute change of the rows with one, it is
     `"orders_without_customer"`. Otherwise the rule you already have.

4. **A data gap is a caution, not a driver.** In `run_all`, compute `coverage` first (keep its place in the output
   order). If `longest_empty_run_b >= 7`: set `data["caution"] = "data_gap"` on the `revenue_chain` item and add to its
   text: " Caution: the later period has <n> days in a row with no orders, so this may be missing data, not a real
   drop."

**Tests** (`tests/test_kpi_analysis.py` and `tests/test_orders_decline.py`):
- `test_the_first_evidence_states_both_periods_with_their_dates`
- `test_one_order_in_a_period_gives_too_few_rows_and_no_percentages`
- `test_a_stray_future_date_gives_too_few_rows` (one row dated 2099)
- `test_guest_orders_that_stop_are_named_as_the_driver` (30% of rows have no customer id in A and none in B)
- `test_total_revenue_counts_orders_without_a_customer`
- In `test_orders_decline.py`, the `data_gap` test also asserts `caution == "data_gap"` on the revenue chain.
- Keep `test_every_number_in_a_text_is_in_its_data` passing for the new texts.

**Also:** bump `dclab_core` by one patch step and add a CHANGELOG entry.

**Run:**
```bash
DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_kpi_analysis test_orders_decline test_home_intelligence test_home_intelligence_eval test_core_contracts test_business_examples
DCLAB_NO_LIVE_MODELS=1 make core-wheel-check
```
If `test_business_examples` fails because the replica's output changed, run `DCLAB_NO_LIVE_MODELS=1 make business-examples`.

---

### F4. A role's claim is a view, not a confirmed fact

**Goal:** numbers written as words are checked too, and the Lead is not told that a role's sentence is confirmed.

**Read first:** `dclab_rnd/cited.py` lines 111 to 116 (`words_of`, `number_words`).

**Change `dclab_rnd/home_intelligence/run.py`:** pass this function to `validate` instead of `cited.unsaid`:
```python
def _unsaid(text, sources):
    spoken = set().union(*(cited.words_of(s) for s in sources)) if sources else set()
    return list(cited.unsaid(text, sources)) + sorted(cited.number_words(text) - spoken)
```

**Change `_intelligence` in `case_agent.py`:**
- `_INTEL_KIND_MAP`: `"fact"` maps to `"assumption"` (a role's sentence never enters the case file as a fact; the
  computed evidence is the fact).
- The result's `"next"` text becomes: "The evidence items are computed and may be stated as facts. The specialists'
  findings are views: use them to choose what to say, and say what is only a hypothesis."

**Tests:**
- `test_a_number_written_in_words_that_no_evidence_holds_is_dropped` ("fell by twenty-two percent")
- `test_a_role_fact_enters_the_case_file_as_an_assumption`

**Run:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_case_agent`

---

### F5. Proof that the thinking is kept

**Goal:** a test proves the role's thinking text is stored, not only that it was asked for.

**Read first:** `tests/test_thinking_everywhere.py` (how a scripted transport returns thinking, and what a kept
exchange holds); CLAUDE.md rule 8.

**Add to `CaptureTests`:**
- `test_a_role_that_sees_no_cells_keeps_its_exchange_whole_with_its_thinking`: the scripted reply carries a thinking
  text; with model text allowed for the workspace, the stored exchange of the `framing` role has `whole` true and holds
  that thinking text.
- `test_the_analyst_exchange_with_segment_names_is_not_kept_whole_on_a_real_table`: with `by_columns` given and the
  table not marked invented, the analyst's stored exchange is not whole.

Pass `transport=` to `Gateway(...)` as an argument in both.

**Run:** `DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence test_thinking_everywhere`

---

## Part B. The comparison harness (`dclab_rnd/agent_eval/home_intelligence/`)

Do F6 to F9 in order. **Pin only once, at the end of F9.**

### F6. The gate: roles must also beat today's Lead, and a cut run gets no verdict

**Change `gate.py`:**
```python
TERMS = {
  "name": "home_intelligence_gate_v2",
  "cases_per_arm": 28,
  "keep_roles_if":  {"extra_correct_cases_over_tools_at_least": 3, "extra_correct_cases_over_lead_at_least": 3,
                     "paired_lower_bound_over_tools_above": 0.0, "paired_lower_bound_over_lead_above": 0.0,
                     "invented_in_roles": 0, "false_cause_roles_not_above_tools": True,
                     "mean_seconds_roles_at_most": 240, "mean_euros_roles_at_most": 0.06},
  "keep_tools_if":  {"extra_correct_cases_over_lead_at_least": 3, "paired_lower_bound_over_lead_above": 0.0,
                     "invented_in_tools": 0},
  "tie": "the simpler way wins: lead before tools before roles",
}
```
- Compare **counts of correct cases** (integers), never rates.
- `judge` returns `{"winner": "incomplete", "why": ...}` unless the arms `lead`, `tools` and `roles` each have exactly
  `cases_per_arm` scored cases.

**Change `score.py`:** `summary` also gives each arm's `correct_count`, and the paired lower bounds for
`roles_minus_tools`, `roles_minus_lead` and `tools_minus_lead`.

**Tests** (`tests/test_home_intelligence_eval.py`):
- `test_roles_worse_than_the_lead_are_never_kept` (lead 20 correct, tools 11, roles 16 of 28 → winner is not "roles")
- `test_a_run_with_missing_cases_gets_no_verdict`
- `test_three_extra_correct_cases_pass_and_two_do_not`

---

### F7. A safe run: the cap holds, failures are never scored, the run can resume, records are kept

**Read first:** `dclab_rnd/agent_eval/harness_ablation/__init__.py` lines 552 to 580 (`run_gateway`, `owner_allows`);
`dclab_rnd/agent_eval/team_arms/play.py` lines 35 to 75 (`FORBIDDEN`, the provider failure words) and
`team_arms/__init__.py` (how `--resume` and a stopped run work). Copy the ideas; do not import from `team_arms`.

**Change `__init__.py` (`_cmd_run`) and add small helpers:**

1. **Gateway for the run** (CLAUDE.md rule 9):
   ```python
   from dclab_rnd.models.gateway import Gateway, mark_invented_tables
   gw = mark_invented_tables(Gateway(FileUsage(out_dir / "usage.jsonl")), "home intelligence dev: invented orders tables")
   gw.home = out_dir
   gw.shadows = None
   ```
   Make the gateway a parameter of the run function (`gateway=None`), so a test can pass one with a scripted transport.
   Before sending anything, call `harness_ablation.owner_allows(cap)` and refuse when it returns a reason.

2. **The cap holds.** Before every play: `left = cap - spent`; if `left <= 0`, stop. Set `client.run_limit_eur = left`
   on every client of the play, the reader's too. After the play, `spent` is the sum of `spent_eur` over **all** the
   clients, the reader's included.

3. **A failure is never scored.**
   - `reader.read` raises `ReaderFailed` when the model call raises. It still returns `"other"` for a reply that
     arrived but is not valid.
   - `arms.play` catches an exception from the Lead and returns `{"failed": "<reason>"}`.
   - For the `roles` arm, a play whose `state.intelligence` holds a report with status `"failed"` is failed too.
   - A failed play is written to `failed.jsonl`, is **not** scored, and the run stops: it prints why and how to resume,
     writes `"stopped"` in `run.json`, and exits with code 3.

4. **Resume.** `run --resume <run folder>`: plays whose `(case, arm)` is already in `scores.jsonl` are skipped. Refuse
   when `gate.fingerprint()` differs from the one in the folder's `run.json`.

5. **`run.json`**, written at the start: the model ids, the arms, the gate fingerprint, the git commit
   (`git rev-parse HEAD`), the start time, the cap.

6. **Order.** Play the cases ordered by seed first, then cause, so a cut run still covers every cause.

7. **`BLOCKED_TOKENS`** gains `"fable"`.

8. **After the run:** read `out_dir/model_exchanges/**/*.jsonl` and print how many answered exchanges hold their
   thinking (`thinking kept in X of Y`). Write the same numbers into `run.json`.

9. `report` prints `judge`'s verdict only when it is not `"incomplete"`, and refuses when the folder's fingerprint is
   not the pinned one.

**Tests** (scripted transport, passed to the gateway as an argument):
- `test_the_readers_spend_counts_toward_the_cap`
- `test_the_run_stops_before_a_play_when_the_cap_is_used`
- `test_a_reader_failure_stops_the_run_and_scores_nothing`
- `test_a_failed_role_makes_the_roles_play_failed_not_a_tools_play`
- `test_a_lead_failure_is_written_to_failed_and_not_scored`
- `test_resume_skips_scored_plays_and_refuses_changed_code`
- `test_the_run_record_holds_the_fingerprint_and_the_commit`
- `test_cases_are_played_by_seed_so_a_cut_run_covers_every_cause`
- `test_a_fable_model_id_is_refused`
- `test_every_exchange_of_a_run_is_kept_whole_under_the_run_folder`

---

### F8. A fair protocol and the right purposes

**Change `arms.py`:**
- The three Lead arms always play **two turns**: the opening, then the fixed message "Please go ahead with what you
  have and tell me the main cause." The scored answer is the two replies joined with a blank line.
- `play` also returns: `"turns"` (each reply's text), `"intelligence_calls"` (`state.intelligence_calls`), and
  `"roles"` (the list of `{role, status}` from `state.intelligence`, or `[]`).
- `TABLE_VIEW` lists every column of the replica, `discount_pct` too.

**Change `__init__.py`:** the `model` arm's client uses the purpose `exam_plain`, and the reader's client uses
`exam_judge` (both exist in `dclab_rnd/models/settings.py`). The Lead arms keep `case_agent`, `case_specialist` and
`case_intelligence`: they are the product under test.

**Change `score.py`:** the sources allowed for `invented` are: for the `model` arm, the opening only; for the Lead
arms, the opening and `played["computed"]`. The texts of `kpi_analysis.run_all` are no longer added.

**Tests:**
- `test_a_lead_arm_always_plays_two_turns_and_both_are_scored`
- `test_a_play_records_whether_the_tool_was_called_and_each_roles_status`
- `test_the_model_arm_may_not_use_numbers_it_never_saw`
- `test_the_reader_and_the_model_arm_use_exam_purposes`

---

### F9. A pin that covers everything the result depends on

**Change `gate.py`:** `CODE_FILES` also lists `dclab_core/replicas/orders_decline.py`, `dclab_core/kpi_analysis.py`,
`dclab_core/intelligence.py`, `dclab_rnd/cited.py`, every `.py` file of `dclab_rnd/home_intelligence/`, and
`dclab_rnd/prompts/case_intelligence.md`. `pin(replace=True)` is refused when any folder
`agent_runs/live_tests/*-home-intelligence-dev` holds a `scores.jsonl`; its message says to change `TERMS["name"]` to
a new version instead.

**Then, once:**
```bash
DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.agent_eval.home_intelligence pin --replace
DCLAB_NO_LIVE_MODELS=1 .venv/bin/python -m dclab_rnd.agent_eval.home_intelligence plan
```

**Tests:**
- `test_a_change_in_the_replica_or_the_analysis_changes_the_fingerprint`
- `test_the_pin_cannot_be_replaced_once_a_run_has_scores`
- `test_the_committed_pin_matches_the_terms_and_code`

**Run for F6 to F9:**
```bash
DCLAB_NO_LIVE_MODELS=1 .venv/bin/python tests/run_parallel.py test_home_intelligence_eval test_home_intelligence
```

---

## The end

1. `DCLAB_NO_LIVE_MODELS=1 make check-quick`. Fix what your changes caused; list the rest in `HANDBACK.md`.
2. Update the development record `home-intelligence-thin-slice.json`: add the 18 findings of this guide to its
   `findings` (each with its scenario, cause, fix and test; `severity` is one of `behaviour`, `latent`, `gap`, `flaky`,
   `privacy`, `leakage`), then `DCLAB_NO_LIVE_MODELS=1 make sft-dev`.
3. Correct the T4 note in `HANDBACK.md` (it says `validate` gets all evidence texts and the question as sources; the
   code passes only the person's words, which is right).
4. **Stop. Do not use `run`.** Ask for the second review.

## What the reviewer checks next time

- Each row of the table at the top has a test that fails without its fix.
- `by_columns=["email"]` on a table with a personal column is refused, and the names never reach a model request.
- A simulated run with a scripted transport: the cap holds with the reader counted; a refused call stops the run and
  scores nothing; `--resume` finishes it; every exchange is under the run folder, whole, with its thinking.
- `judge` on (lead 20, tools 11, roles 16) does not return "roles"; on a cut run it returns "incomplete".
- The pin matches, and no `*-home-intelligence-dev` folder exists.
