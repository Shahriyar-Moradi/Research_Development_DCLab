# M3 · Machine learning decision classifiers

**First decision.** Can the studio catch a feature that arrives after prediction time while keeping a legitimate feature with a similar name? The inspected export covers 32 points and 29 have fits. Start with `feature.leakage_suspect` and `column.is_identifier`, where independent dev labels already exist.

## Build the dataset

Export `m3_ml_decisions`. Before viewing scores, write down the entity, unit of prediction, cutoff, outcome horizon and grouping requirement. For a fraud score produced at order submission, pair a refund timestamp observed later with an order timestamp available at submission. Record the source and availability witness. Include repeated entities, revised records, a misleading feature name and cases where feature availability is unknown.

## Run the comparison

1. Freeze table families, prediction contracts and splits. Keep paired variants together. Reserve a different family for dev.
2. Compare rule and saved fit on identical decisions. Tabulate missed leaks, dropped legitimate features and invalid split choices by family.
3. Fit only where the errors and available inputs support an improvement. Keep every transformation inside the training fold. Give an unavailable timing signal its own review outcome.

## Test and decide

Move a field's availability across the cutoff while keeping its name fixed. Verify that a group split keeps repeated entities together where the contract requires it. Report paired uncertainty and class-level errors with denominators. Deliver the cases, witnesses and candidate card for each point. Apply the classifier gate. If the decisive timing information is absent from the input contract, fix data capture before retraining.
