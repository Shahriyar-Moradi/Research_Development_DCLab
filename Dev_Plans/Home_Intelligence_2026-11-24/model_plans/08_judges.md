# M7 · Evidence and output judges

**First decision.** Can independent reviewers consistently distinguish a supported answer from a plausible error? Round 1 has 3,797 surviving training rows from 12,440 raw. One review set has a 99.8% majority label. Start with adjudication and a dataset report.

## Build the dataset

Show two blinded reviewers the same task, allowed evidence and candidate answer. Capture accept, reject or tie for paired candidates, the applicable rubric, the first checkable error, and the supporting record or executable result. Have a third reviewer resolve disagreement where possible. Pair a correct unconventional analysis with a polished answer containing a wrong denominator. Include both-good and both-bad pairs. Randomize candidate order and conceal author identity.

## Proposed pilot

1. Publish counts by rubric, outcome, source, reviewer agreement and original case family. Keep variants together. Set aside independent tasks with verified outcomes.
2. Compare majority vote, existing deterministic checks and a simple calibrated classifier on the same judgments. Use pairwise training only for examples carrying genuine preference labels.
3. Choose an operating threshold on dev using the separately declared cost of accepting a wrong answer and rejecting a correct one.

## Test and decide

Reverse pair order, paraphrase a correct answer and insert one unsupported number. Count false acceptance, false rejection, ties and abstentions by rubric. Preserve ties rather than fabricating a preference. Deliver an adjudicated sample and an error-cost table for owner review. Define and pin a promotion gate before any sealed evaluation. Defer fitting for a rubric that lacks independent examples of both outcomes.
