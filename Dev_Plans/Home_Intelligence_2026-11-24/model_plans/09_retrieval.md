# M8 · Evidence retrieval and citation

**First decision.** Can DCLab retrieve the applicable source when a similar but superseded record is present? The dated check retained 61 of 138 raw training rows across two skipped sets. Start by measuring existing retrieval and collecting passage judgments.

## Build the dataset

Each example needs the query, corpus version, workspace access scope, effective date, relevant passage IDs, graded relevance and plausible distractors. For market sizing, ask for the eligible region under the current contract. Supply the current definition, an obsolete version and an unrelated policy with similar wording. Include questions with no supporting document. Obtain independent review for borderline relevance and record the disagreement.

## Proposed pilot

1. Freeze the corpus snapshot and split original questions and their paraphrases together. Track documents common to train and dev and add a held-out document-family slice.
2. Measure existing lexical retrieval first. Compare available frozen embeddings on identical permitted candidates. If the gap comes from ordering passages, pilot a reranker using query, relevant passage and hard negative triples.
3. Evaluate retrieval separately from the answer writer. Trace each citation to its passage, revision and permitted scope.

## Test and decide

Report recall at a preregistered k, rank of the first relevant passage, unsupported-answer rate and latency. Test a revoked document, a future version and a cross-workspace match. Any unauthorized retrieval fails the proposed access check. Deliver the judged query set, corpus digest and per-query baseline comparison. Set the quality margin and access tests before fitting. Keep existing retrieval if data volume or paired uncertainty prevents a decision.
