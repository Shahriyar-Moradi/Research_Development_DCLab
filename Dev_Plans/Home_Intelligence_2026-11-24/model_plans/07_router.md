# M7 · Home request routing

**First decision.** Is there enough independent evidence to improve routing in Persian and English? The classifier export contains 784 training rows. Five remain in the export excluding commercial-provider examples. The GLiNER input has a different population, so compare candidates on shared dev requests.

## Build the dataset

Record user wording, the minimum preceding context, available roles, language and independently accepted destinations. Include direct answer, clarification and multi-intent requests. Pair “why did customers leave?” with “which customers should receive an offer?” and author natural Persian versions. Preserve all translations and paraphrases of a case in one family. Label ambiguous requests with acceptable clarification or destination sets.

## Run the comparison

1. Reconcile the six classifier export points with the seven GLiNER input folders. Record selected points, class support, provenance and requests evaluable by every baseline.
2. Replay current routing and the text classifier. Collect more examples for unsupported routes. If viable, smoke `bash scripts/train_routing_gliner.sh --smoke` in the bundle using its pinned CPU stack, then fit the GLiNER adapter.
3. Compare on the same request IDs. Include unavailable specialists, a conversation that changes intent and a direct-answer request that needs no handoff.

## Test and decide

Report macro recall, worst point drop, language slices, abstentions and additional handoffs. The pinned routing gate requires nonnegative macro recall improvement, worst point drop at most 0.05 and a sealed pass. Deliver route confusion pairs and source-ablation counts. If commercial-excluded evidence is too sparse to compare fairly, record the uncertainty and prioritize original labelled requests.
