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
| 2026-12-04 | [Round 1, report 5](2026-12-04_round1_report_05.html) ([PDF](2026-12-04_round1_report_05.pdf)) | The last two days in simple words: every training (T1 to T9), GLiNER stage 2 hour by hour, all results and tests so far (pool and validation rows only, no test label read), the problems and fixes, the lessons, a conclusion and the plan; the final stage 2 result follows in report 6 |
| 2026-12-04 | [Round 1, report 6](2026-12-04_round1_report_06.html) ([PDF](2026-12-04_round1_report_06.pdf)) | GLiNER stage 2's final result, scored once on 500 test rows of 31 unseen tables: the gate failed (ours 0.695 vs TabICL 0.774 at 50 rows; the 622-table training helps, +0.061); every model on all 11 metrics at 50 and 200 rows; the complete per-table table with and without the three ⚠ tables; the preview against the test; why it fell short; the score-summary bug and its fix; stage 2b's plan |
| 2026-12-07 | [Round 1, report 7](2026-12-07_round1_report_07.html) ([PDF](2026-12-07_round1_report_07.pdf)) | The GLiNER table model explained in simple words for a pitch: the idea, the three steps, how it is measured, the honest average (0.740 against the forest's 0.757 and TabPFN's 0.769 at 50 rows), where it wins and loses by kind of table, 12 examples explained one by one (8 wins, 4 losses), the mix with TabPFN (0.774), 20 tables side by side, and what to say and not to say; selection tables only, built by `build_report_07.py` |
| 2026-12-09 | [Round 1, report 8](2026-12-09_round1_report_08.html) ([PDF](2026-12-09_round1_report_08.pdf)) | 24 hours of tests (8 Dec 14:00 → 9 Dec 14:00): lr3, the 54 tables out, S1 (reader + comparer), S2 (trained comparer, KEEP), D1/D2 (LoRA on clean rows; rows over method), forest blends, S4 (numbers + meaning, ties the forest; blend 0.763), the 1B reader's dev pass, GLiDE's first timing, D3 started; lessons, problems, cost, next |
| 2026-12-09 | [Round 1, report 9](2026-12-09_round1_report_09_day.html) ([PDF](2026-12-09_round1_report_09_day.pdf)) | The whole of 9 December, short: every test from 07:45 to 22:05 with its verdict, the scoreboard (S4 on D3b 0.761 ties the forest; S2b 0.747 candidate; 1B gate passed; D3b lost tuned), lessons, problems, cost, the three 1B runs next |

**The look.** Every report shares one style, `report_style.css` (a cover, key-number cards, a contents list, numbered
sections, framed tables, coloured notes, a dark mode on screen, A4 for print). Write a new report in plain HTML with the
same classes, then run `python3 reports/training/restyle.py <report>.html --pdf`: it copies the style in, builds the
cover and the contents, and prints the PDF. It never changes the report's words, and running it again is safe.
