# Training reports

One report per milestone of DCLab's model training, newest last. Each report is an HTML page with its PDF beside it
(the PDF is printed from the HTML with headless Chrome). The owner asked on 2026-12-03 that every training report is
kept here, in the repository.

**Every training in one place:** [TRAINING_LEDGER.md](TRAINING_LEDGER.md) lists each model trained so far, how it was
trained, its failures and its result, with links to the run folders and reports. It is updated the day a training
starts and the day it is scored.

| Date | Report | What it covers |
|---|---|---|
| 2026-12-03 | [Round 1, report 1](2026-12-03_round1_report_01.html) ([PDF](2026-12-03_round1_report_01.pdf)) | Everything from the start of Training Round 1: the data brought back from the ADATA drive, the checks, the exports, the classifiers, the GPU setup, option scoring, the first GPU tests and the decision model's run |
| 2026-12-03 | [Round 1, report 2](2026-12-03_round1_report_02.html) ([PDF](2026-12-03_round1_report_02.pdf)) | Every model in detail: its goal, kind and use, its data and label sources, every training setting, how it is tested and what counts as useful, the classifiers' results beside the rule and the majority, and the decision LLM's run so far |
| 2026-12-03 | [Round 1, report 3](2026-12-03_round1_report_03.html) ([PDF](2026-12-03_round1_report_03.pdf)) | The decision LLM's first test: before and after training on the same 1,210 dev questions, beside the rule and the most common answer, decision by decision; leakage in detail; why some decisions failed; calibration and answering only when sure; examples; an honest verdict and the command to try it |
| 2026-12-03 | [Round 1, report 4](2026-12-03_round1_report_04.html) ([PDF](2026-12-03_round1_report_04.pdf)) | GLiNER as a table classifier (research track `table-text-classifier`): rows written as text, GLiNER trained per table and Qwen behind it, against gradient boosting and logistic regression on six tables (the owner's Telco and HyperAck included), scored once on test rows; the training collapse and the Qwen cache bug fixed before scoring; the 1,306 public tables collected for stage 2 |

**The look.** Every report shares one style, `report_style.css` (a cover, key-number cards, a contents list, numbered
sections, framed tables, coloured notes, a dark mode on screen, A4 for print). Write a new report in plain HTML with the
same classes, then run `python3 reports/training/restyle.py <report>.html --pdf`: it copies the style in, builds the
cover and the contents, and prints the PDF. It never changes the report's words, and running it again is safe.
