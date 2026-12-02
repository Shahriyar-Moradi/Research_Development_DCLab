# Decision LLM · One adapter across technical decision points

**First decision.** Is the saved step-1,050 adapter more accurate than its exact base on legal decision options? Run `20261202T192733Z` used Qwen3-4B-Instruct-2507 and ended with a Metal interactivity error before the planned 1,500 steps. Evaluate that checkpoint before allocating another training slot.

## Prepare the comparison

Pin the base revision, tokenizer, adapter file hash, option-scoring configuration and dev sampling manifest. Verify the loader actually selects the numbered checkpoint. Use the same questions, option strings and legal sets for the base, adapter, rule and available per-point classifiers. Record which points have comparisons for every answerer. For an identifier case, vary the metadata while keeping the numeric appearance constant.

## Run and inspect

1. Use the training module's `score-options --run RUN_DIR` for the adapter and `score-options --base BASE_REPO` for the exact base. Preserve any existing outputs. Confirm identical dev IDs before pairing scores. Record missing answers.
2. Report paired accuracy, class recall, option margins, abstention coverage and interval by independent table group. Break out independently labelled cases and disagreements with the rule.
3. Use `try-decision` to show the owner an improvement, a regression and an uncertain choice. If more training is warranted, create a new run ID. Describe a restart from adapter weights as a warm start unless optimizer and schedule restoration are verified.

## Test and decide

Test save/reload consistency, missing metadata, one legal option and option-order changes where choices remain equivalent. Deliver a checkpoint-specific comparison and an error list. The pinned Decision LLM gate requires a positive lower bound on paired dev gain over the rule and a sealed pass. If the checkpoint cannot load, report the specific missing artifact or incompatibility and resolve that before drawing a quality conclusion.
