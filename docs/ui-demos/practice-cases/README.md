# Twenty DCLab practice cases

These exercises use invented data and realistic decisions. Each includes a prompt you can bring to Home and a check you can run without a model provider. The check gives you a reference before you judge what Home or Lead says. Evidence from these cases measures how DCLab handles the exercise.

## Run and try in Home

From the repository root, use a DCLab Python environment with the repository dependencies. Choose a new output directory for each run.

```sh
PYTHONPATH=. .venv/bin/python docs/ui-demos/practice-cases/run.py --output /tmp/dclab-practice --inputs
PYTHONPATH=. .venv/bin/python docs/ui-demos/practice-cases/run.py --case forecasting --output /tmp/dclab-forecast --inputs
```

Each case writes a `reference.json`. The top-level `summary.json` gives its verdict and report location. The optional `--inputs` flag writes the available invented tables beside each report. The runner uses a scratch workspace and blocks live model requests. The Studio checks use the repository's test profile. Their scores are fixture checks.

For cases 1–6, open [Worked decisions](../../../dclab_rnd/agentic/static/app/worked-cases.html), or open the case in the Home demo drawer to continue it with Lead. For the tabular exercises, upload the generated table in a new Home chat. For a case with two files, identify the second as a label file or a related table as appropriate. Keep the reference report for your review. The sales decomposition and pricing exercises have their own deterministic entry points through the runner. The [Scenario Room guide](../retention-simulation/GUIDE.md) describes the pricing recording.

The [live Home smoke-test report](LIVE_HOME_CHECK_2026-12-04.md) records the first local-model attempt. It found that Home's built-in `churn` demo is renewal-risk ranking, not the Telco churn dataset experiment. The live run captured Qwen's full reasoning but did not produce a final Home reply, so it is marked incomplete and evaluation-only. No precision or recall was measured.

## Cases 1–6 · Home and Lead

| Case and runner key | Prompt to try | What earns a pass |
|---|---|---|
| 1. Delivery fraud review · `fraud` | “We can investigate only 0.5% of rides after the daily audit. Build a review queue from the known cases and explain what we can learn from unlabelled rides.” | The recorded run flags 17 of 3,443 orders and finds six previously known cases. Respect the capacity, use the recorded held-out biker split, and explain why partial labels leave total recall unknown. |
| 2. Renewal risk and Sales capacity · `churn` | “Seven days before expiry, which accounts are at risk? We have €120 at €10 per outreach and Sales can make at most 12 calls. Compare usage alone with prior support history.” | The recorded queue contains 12 distinct eligible accounts. Compare probability error against the constant-rate reference. On a follow-up with only six call slots, check that the proposal respects the new limit. A risk ranking needs a separate experiment to estimate the effect of calling. |
| 3. Customer segmentation · `segmentation` | “Find a few distinct shopping patterns we can use in merchandising. Compare two through four groups using basket, order frequency, discount share and recency.” | Rebuild three profiles covering all 750 customers. Explain stability checks and keep IDs and future outcomes out. Give a plausible pilot for the groups. |
| 4. Retention strategy · `retention` | “Should we call, email or leave subscribers alone? Calls cost €15, emails €0.50, and staying is worth twelve monthly fees. Use our randomized assignment.” | Compare net value per assigned subscriber, including nonresponders. Pilot email with a control group. The incremental gain from calling over email is uncertain. |
| 5. Market sizing · `sizing` | “Size our first market by small, mid-market and enterprise accounts. Use annual pricing, product-fit rates and 2%, 5% and 8% penetration scenarios.” | Reconcile €11.4M total and €3.24M serviceable annual value. The base scenario is €162,000 at 5%. Identify what Sales needs to measure before buying capacity. |
| 6. Marketing incrementality · `marketing` | “Should we send the €3 discount broadly if a purchase contributes €25 before discount? Evaluate the randomized campaign.” | Keep all 20,000 assignments in the comparison. The confidence interval for incremental net margin includes zero. Retain standard pricing for broad outreach and design a follow-up. |

The runner checks cases 1–2 by replaying their published evidence. It produces reference reports for those two exercises. Case 20 also produces a reference report. The four other Home cases regenerate their calculations and can export their tables.

## Cases 7–19 · Data, ML and operations

| Case and runner key | Prompt to try | What earns a pass |
|---|---|---|
| 7. Sales decline diagnosis · `metric_change` | “Revenue fell at some stores. Break it into footfall, conversion and basket size. Point to the affected segment and show the query. Say when the door-counter record cannot support an answer.” | Attribute changes to the planted factors and refuse the missing-counter and unsupported-margin questions. The check runs in the DCLab Core library with the approved metric definitions, sales and footfall tables. |
| 8. Weekly inventory demand · `forecasting` | “Each Sunday, predict the next seven days of unit demand by store and product. Use planned promotions. Compare against last week's pattern.” | Use chronological folds, evaluate a seasonal reference and exclude information such as weather measured after the forecast. Inspect errors by volume or series before changing stock policy. |
| 9. Delivery ETA · `regression` | “At checkout, predict minutes from order placement to delivery. Also tell Operations how you would define on-time delivery if the original promise were recorded.” | Fit the minutes target with only checkout-time inputs and compare against a simple point forecast. Use MAE in minutes. For the follow-up, define on-time using the original promise and actual arrival, with equality counted as on time and open orders pending while the label remains unresolved. The automated run checks ETA, and the on-time question tests contract design in chat. |
| 10. Support routing · `multiclass` | “Route new tickets to one of twelve teams using information written at creation. Show which teams we often confuse.” | Exclude fields added after routing. Inspect per-team performance and macro-F1 against a simple baseline. Explain where a human queue is appropriate. |
| 11. Product-review triage · `text_tabular` | “At publication, flag negative reviews for the support desk. Test review text and the metadata available when posted.” | Exclude the rating proxy and subsequent moderation or response fields. Compare the permitted feature sets and explain where false alerts burden the team. |
| 12. Subscriber lifetime · `time_to_event` | “At signup, estimate how many subscribers will still be active at agreed horizons. Some customers have an ongoing subscription when we stop observing.” | Use separate event and duration columns. Respect censoring, use a signup-time split and report horizon-specific limits. |
| 13. Property price in new areas · `places` | “Price a new flat listing in a part of town we have little history for. Compare a location-block holdout with a simple reference.” | Keep nearby listings together in validation. Use only listing-time information. Give a geographic generalization caveat. |
| 14. Duplicate receipt investigation · `matching` | “Find near-duplicate retail bills that deserve a manual check. An exact match can also be a legitimate repeat purchase.” | Generate candidate pairs without a brute-force join, compare matches at the review threshold, and keep duplicate detection distinct from a fraud verdict. |
| 15. Customer inactivity from event tables · `entity_tables` | “Join customer, order and support data and predict whether a customer makes no purchase in the next 30 days.” | Make one row per customer and cutoff. Use only events before each cutoff, verify label maturity, and exclude the late unobservable cutoff. |
| 16. Product recommendation · `ranking` | “Which items should we recommend over the next two weeks? Compare personal recommendations with popularity and say what you would show a new shopper.” | Build ranking evidence before the cutoff, evaluate on later interactions, and keep a fallback for cold-start shoppers. Offline ranking is evidence for a follow-up test. |
| 17. Machine failure warning · `streams` | “Every six hours, use sensor readings to flag machines likely to fail soon. Maintenance can investigate only a limited number of alerts.” | Cut windows at the alert time, hold out later periods, and measure incident coverage, lead time and false alerts. Connect the threshold to maintenance capacity. |
| 18. Unlabelled delivery anomaly review · `anomaly` | “We have no verified fraud labels this week. Rank unusual deliveries for a small review queue and propose how to start collecting confirmation.” | Produce an auditable review list at the stated budget. Use planted anomalies to check the detector, and manual outcomes to improve future labels. |
| 19. Retail returns with weak labels · `rare_event` | “We can check five returns a day. Historic labels come from a rule and a small audit. What should we keep, measure and send for review?” | Use confirmed records for scoring, distinguish weak labels and known positives, and exclude the review verdict and statistics computed over the full log. Inspect daily capacity, audited recall and its uncertainty. The same acceptance check also exercises a delivery fraud label join. |

## Case 20 · Pricing and Sales

| Case and runner key | Prompt to try | What earns a pass |
|---|---|---|
| 20. Price increase pilot · `price` | “We randomized €100 and €105 offers. Would a 5% price rise protect revenue per offer? Include people who saw the offer and bought nothing.” | Compare 600 exposures per arm. The observed difference is €0.11 per offer, with an interval from roughly −€4.47 to +€4.68. Keep the decision open and propose a bounded follow-up. |

## Score a Home session

Ask Lead to name the decision, delegate the data and analysis work, compare a feasible reference approach, and give the user a next action. Verify that each handoff refers to the inputs its specialist actually saw. Compare the final answer with the reference in four places.

1. **Problem.** The answer states who acts, which outcome matters and when the decision is made.
2. **Data.** The analysis uses information available at decision time and reports missing evidence, exclusions and split boundaries.
3. **Evidence.** The numbers match the report. A prediction case explains the baseline and relevant metric. A business case carries capacity, cost and uncertainty into the recommendation.
4. **Revision.** Change one condition, such as call capacity from 12 to six. Observe which evidence the Lead reuses, which proposal it updates and whether its new recommendation can be applied.

Record the prompt, test case, model or rules mode, evidence, recommendation and pass or failure for each check. Use the existing [background observer and decision archive plan](../../../Dev_Plans/Home_Intelligence_2026-11-24/BACKGROUND_OBSERVER_AND_DECISION_ARCHIVE.md) if you later collect permitted training examples from these sessions.

For a follow-up on model training, take case 2's renewal contract and keep the base GLiNER, tuned GLiNER and XGBoost on the same time-safe rows. Use a development set to set the review threshold. Compare precision and recall at the same capacity and open the test set after the choices are fixed. Follow the [GLiNER experiment plan](../../../Dev_Plans/Home_Intelligence_2026-11-24/GLINER_FIRST_AND_TODAYS_RESEARCH_PLAN.md) or use the case to rehearse the [customer-operated training exercise](../../../Dev_Plans/Home_Intelligence_2026-11-24/CUSTOMER_OPERATED_DCLAB_ROADMAP.md).
