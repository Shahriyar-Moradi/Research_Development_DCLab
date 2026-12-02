# M1 · Technical decision classifiers

**First decision.** Determine which individual technical questions already have a student worth shadowing. The Round 1 export covers 55 points. Its fit summary has 46 fitted points. Start with identifier detection so the owner can inspect what changed on a real decision.

## Build the dataset

Export `m1_students`. For each point, retain the state available at the decision, the legal answers, the table family and the origin of the label. Pair an integer customer ID with a legitimate near-unique measurement. Record the data dictionary or planted generator truth that distinguishes them. When the available bands make the two indistinguishable, mark the case ambiguous and measure the value of falling back to the rule.

## Run the comparison

1. Inventory fitted, skipped and single-class points. Join each existing fit to its matching export hash.
2. Score the existing rule and student on the same independently labelled dev tables. Report rule-labelled examples separately.
3. Refit the registered classifier recipe only where errors justify it. Group by table family and fit encoders inside the folds. Coordinate shared point IDs with M3 so one underlying table cannot count twice as independent evidence.

## Test and decide

Test unseen column names, repeated identifiers and rare valid measurements. Report per-class recall, accepted coverage, missed classes and paired improvement by table group. Publish a card per point with three inspectable disagreements and their truth source. A strong identifier result earns review for that point alone. Apply the classifier gate in the index. If labels are too sparse for an interval, request examples of the missing class before another fit.
