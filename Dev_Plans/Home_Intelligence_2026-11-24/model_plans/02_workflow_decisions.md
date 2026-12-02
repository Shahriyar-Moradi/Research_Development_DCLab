# M2 · Workflow decision classifiers

**First decision.** Can a classifier choose a better next question or transition than the current workflow rule? Seventeen of 23 points have fits. The Round 1 report attributes about 99% of labels to rules, so the largest evidence gap concerns occasions when the rule was wrong.

## Build the dataset

Export `m2_workflow_decisions`. For each choice, save the open blockers, confirmed goal, legal transitions, remaining budget and project revision. Record the human correction and the subsequent verified progress as labels. For a retention request with no intervention budget, include the original case and a sibling with the budget supplied. Have a reviewer specify which question, transition or direct answer is acceptable in each. Keep siblings in one split.

## Run the comparison

1. Begin with `workflow.move`. Review failures from the rule and existing student, including unnecessary questions, premature builds and loops.
2. Collect cases where waiting, asking, resuming and stopping each make sense. Have an independent reviewer adjudicate disagreements without seeing which answerer proposed a move.
3. Fit the registered per-point classifier. Replay the current rule and candidate from identical starting states using the workflow validator.

## Test and decide

Measure legal-action rate, completed journeys and questions per completed journey alongside paired per-point accuracy. Repeat with a blocker added after a correction. The proposed integration test fails if the candidate builds with that blocker open. Deliver a table of corrected and newly broken journeys. Apply the classifier gate before shadow. If accuracy improves only on rule-derived labels, acquire more independent corrections.
