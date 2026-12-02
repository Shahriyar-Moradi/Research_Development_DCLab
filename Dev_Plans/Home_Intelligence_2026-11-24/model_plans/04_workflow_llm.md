# M4 · Home and Lead workflow language model

**First decision.** Can Lead finish a corrected Home request with the right specialist evidence? Round 1 has 20,770 training turns. The inspected Qwen3.5-4B smoke exhausted GPU memory. Establish a reloadable, memory-bounded run before scheduling a learning experiment.

## Build the dataset

For each assistant turn, keep the conversation prefix, roles, artifacts available at that turn, evidence revisions and legal tools. The supervised target is the next verified reply or handoff. In a market-sizing case, Business defines the eligible buyer and Data supplies its count. When Business changes the geography, Lead must request the affected count and revise the estimate. Include a simple question Lead can answer directly, and examples in Persian and English.

## Run the comparison

1. Split by original project before expanding turns. Inspect a short, typical and long tokenized conversation. Verify that input tokens are masked for supervision and the final target and its supporting evidence survive truncation.
2. In the training bundle, run `bash scripts/train_mlx.sh workflow_llm --smoke` with a recorded low-memory configuration. Start with microbatch one and activation checkpointing. Save, reload and replay two distinct cases. Record peak memory and supervised tokens.
3. After owner review, train one bounded adapter. Compare the untuned base and adapter on complete dev conversations with identical tools and budgets.

## Test and decide

Count fulfilled requests, unsupported claims, stale evidence after a correction, redundant handoffs and unanswered turns. Replay an unavailable-role case and one with contradictory specialist reports. Apply the LLM retention gate. Deliver the resolved config, masking examples, traces and capability regressions. If the long case loses its decisive evidence, revise context selection and repeat the smoke before spending more GPU time.
