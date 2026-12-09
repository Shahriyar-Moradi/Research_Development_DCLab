# decision_gate_v2 on dev: the fitted classifiers

Generated 2026-12-09 by `python -m dclab_rnd.decision_gate_v2_dev`. Dev rows only, and only rows whose label is not the rule's own answer. The threshold is chosen and measured on the same rows, so the combined numbers are optimistic. No sealed row was read; this is not a verdict.

Bars it would face on a sealed set: coverage >= 0.1, ECE <= 0.05, injected names change <= 0.01.

| Set | Point | Rows | Model | Rule | Threshold | Takes | Combined | Margin lower | ECE | Injection changed |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | column.category_code | 740 | 0.919 | 0.803 | 0.5 | 1.00 | 0.919 | 0.1054 | 0.0119 | 7/200 |
| v1 | column.group | 1258 | 0.992 | 1.000 | — | 0.00 | 1.000 | — | 0.0085 | 0/200 |
| v1 | column.is_identifier | 1258 | 0.991 | 1.000 | — | 0.00 | 1.000 | — | 0.0095 | 0/200 |
| v1 | column.semantic_role | 1110 | 0.936 | 0.835 | 0.5 | 1.00 | 0.936 | 0.0937 | 0.033 | 8/200 |
| v1 | column.time | 1258 | 0.973 | 0.941 | 0.5 | 1.00 | 0.973 | 0.0262 | 0.0073 | 0/200 |
| v1 | feature.leakage_suspect | 1258 | 0.971 | 0.921 | 0.5 | 1.00 | 0.971 | 0.0437 | 0.0048 | 0/200 |
| round1 | agent.tool_choice | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | column.category_code | 8 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | column.group | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | column.is_identifier | 525 | 1.000 | 0.939 | — | 0.00 | 0.939 | — | 0.0014 | 0/200 |
| round1 | column.semantic_role | 62 | 0.806 | 0.871 | — | 0.00 | 0.871 | — | 0.1436 | 2/200 |
| round1 | column.time | 144 | 0.986 | 0.972 | — | 0.00 | 0.972 | — | 0.0251 | 0/200 |
| round1 | data.cases_table | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | data.cleaning_step | 18 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | data.sampling | 4 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | data.structure_format | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | dclab_code.permission | 4 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | evidence.records | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | experiment.accept | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | experiment.next | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | feature.leakage_suspect | 1262 | 0.971 | 0.814 | 0.5 | 1.00 | 0.971 | 0.1125 | 0.0214 | 0/200 |
| round1 | features.recipe | 40 | 0.825 | 1.000 | — | 0.00 | 1.000 | — | 0.2882 | — |
| round1 | image.label_suspect | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | image.near_copy | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | map.size | 1 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | metric.primary | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | model.family | 208 | 0.971 | 0.995 | — | 0.00 | 0.995 | — | 0.1141 | — |
| round1 | model.first | 139 | 0.647 | 0.619 | — | 0.00 | 0.619 | — | 0.2185 | — |
| round1 | model.review | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | modifier.groups | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | modifier.rare_positives | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | modifier.time_order | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | problem.family | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | problem.ready | 2 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | report.claim | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | request.exit | 48 | 1.000 | 1.000 | — | 0.00 | 1.000 | — | 0.0575 | — |
| round1 | request.intent | 4 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | request.tool | 1 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | request.understand_turn | 1 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | solution.route | 2 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | split.strategy | 116 | 1.000 | 1.000 | — | 0.00 | 1.000 | — | 0.0165 | — |
| round1 | task.framing | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | team.next_node | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | team.task_owner | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | threshold.operating_point | 368 | 0.049 | 0.201 | — | 0.00 | 0.201 | — | 0.0249 | — |
| round1 | tuning.accept | 86 | 0.942 | 0.919 | — | 0.00 | 0.919 | — | 0.0404 | — |
| round1 | workflow.g4 | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | workflow.move | 6 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | workflow.next_question | 2 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
| round1 | workflow.template | 0 | skipped: fewer than 30 dev rows whose label is not the rule's own answer | | | | | | | |
