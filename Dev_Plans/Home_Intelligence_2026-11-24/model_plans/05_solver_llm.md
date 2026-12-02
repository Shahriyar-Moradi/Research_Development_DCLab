# M5 · Analysis and coding language model

**First decision.** Does training improve the number of analyses that execute and give the right business answer on fresh data? Round 1 has 8,295 training turns from 1,063 trajectories. The earlier smoke lacks a completion receipt.

## Build the dataset

For every repair, collect the task, schema, cutoff, environment lock, failing code, observed error, accepted patch and an independently written test. Include the verified numerical interpretation and its units. For a retention campaign, a duplicate contact row can multiply revenue after a join. Provide one fixture exposing the error and a second unseen fixture with different counts. Include repairs whose code runs successfully but still answers the wrong question.

## Run the comparison

1. Recreate both the failure and the fix in a clean environment. Keep the task, its mutations and retries in one project split. Remove expected answers and future tool output from the model input.
2. After M4 review, smoke the bundle's `solver_llm` launcher and confirm reload. Compare base and adapter with the same tool access, time limit and retry budget.
3. Run each candidate on the visible fixture and independent fixture. Record exit status, test result, metrics, runtime and the final interpretation.

## Test and decide

Use duplicate joins, missing evidence, unseen categories and post-cutoff features. Check analytical semantics and unsupported causal claims in addition to execution. Report first-pass and repaired success with all timeouts counted. Deliver runnable reproductions and a failure breakdown. Apply the LLM retention gate. If visible tests improve while held-out fixtures regress, add independently authored cases and revisit example selection.
