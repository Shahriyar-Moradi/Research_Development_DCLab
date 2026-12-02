# M6 · Next-step prediction

**First decision.** Do better local choices help a whole episode finish? The export contains 145,441 training steps and five fitted point models. A long episode can contribute many labels, and the action a past agent took can itself have been a mistake.

## Build the dataset

Export `m6_stepwise_decisions`. Save the episode prefix through the last observed result, available actions, remaining budget and verified downstream outcome. Record acceptable alternative next actions separately. For a code verification timeout, include recoverable and exhausted-budget variants. Use the retry limit and tool status visible at that moment to distinguish retry from stop.

## Run the comparison

1. Group retries, branches and replayed variants by original episode before expanding steps. Check that terminal status and the next tool response cannot enter the current prefix.
2. Score the five saved fits beside the current policy and a most-frequent legal action learned on training cases. Report both per-step and equal-weight-per-episode results.
3. Replay from identical initial states. On candidate divergence, execute the new action in the fixture or mark that branch unevaluable. Reusing the recorded response to a different action invalidates the comparison.

## Test and decide

Exercise repeated failures, loops, a valid early stop and two equally valid moves. Measure completion, illegal moves, retries, budget overruns and coverage of replayable branches. Deliver one successful recovery and one regression with the first divergent state. Apply the classifier gate when the point has the required baseline and evaluation evidence. A gain in next-action agreement alone warrants further replay rather than a serving switch.
