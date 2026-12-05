# Live Home smoke test — 2026-12-04

## Scope

This was a synthetic smoke test of DCLab Home's backend draft flow using the locally hosted `qwen3.8:27b-mlx` model through Ollama on MLX. It called the same Home API and `Gateway` used by the app. It did not automate browser clicks, use a real customer file, run GLiNER, or measure a churn classifier.

The selected built-in Home example has the internal runner key `churn`, but its actual question is renewal-risk ranking: identify accounts likely not to renew seven days before expiry. It is not the Telco Customer Churn CSV experiment. The demo prompt contains no attached table.

## Results

| Attempt | Result |
|---|---|
| First connection attempt | The sandbox could not reach local Ollama. Gateway logged three failed attempts, zero input/output tokens and no model response. |
| Local Ollama attempt | Gateway received one Qwen response after 376.79 seconds (7,531 input tokens; 2,362 output tokens). The full prompt, raw reasoning and tool-call request were captured. `case_note` passed; `case_start` was logged as an error. The model also requested `case_design_solution_without_data`, but no result or final Home message was recorded. |

The Home flow produced no user-facing answer or follow-up turn. The isolated process was interrupted after more than 16 minutes while the app was still shutting down. This attempt is an **incomplete live test**, not a pass. It has no precision, recall, or other predictive score because no labeled table was evaluated.

## Capture and use

Both attempts are marked `evaluation_only`. Their workspace records, including the successful exchange's complete raw reasoning, were checked against an archive receipt and are in `training_records/snapshots/20261204T111252Z/`. The source workspaces are under `agent_runs/live_tests/20261204T064411Z-practice-home/` and `agent_runs/live_tests/20261204T105247Z-practice-home/`. No real or customer data was used.

## What the next live check needs

1. Correct Home's route for a prediction prompt with no table: it should use the no-data design path and return a visible reply, or require a table before attempting `case_start`.
2. Run the renewal-risk example again and verify a user-facing answer, evidence limits, and a six-call capacity follow-up.
3. Test Telco churn as its own case with the Telco table attached and its label window defined. Measure precision and recall only after fixing the prediction cutoff, time split, threshold-selection rule and untouched evaluation set.

The [20-case offline runner](README.md) checks invented reference outputs. Those checks do not establish that Home or Lead completes the live conversation successfully.
