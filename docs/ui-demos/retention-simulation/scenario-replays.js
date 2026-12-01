const scenarioReplays = [
  {
    "scenario": "delivery",
    "limit": 6,
    "model": "qwen/qwen3.8-flash",
    "events": [
      {
        "team": "Business",
        "action": "scope",
        "task": "Send the decision brief to Data Science, Sales and Marketing",
        "reason": "No tasks have been completed yet and the only available task is to send the decision brief to relevant teams, which is a natural starting step before any modeling work begins.",
        "result": "What delivery time can we quote when a dinner order is dispatched?",
        "evidence": {
          "target": "Minutes from dispatch to arrival"
        },
        "handoff": "The target metric (minutes from dispatch to arrival) is only observable after dispatch, so any ETA model must be validated against ground-truth data that arrives retrospectively, and a point estimate risks understating delays on busy evenings."
      },
      {
        "team": "Data Science",
        "action": "audit",
        "task": "Verify the outcome and exclude information known too late",
        "reason": "The trap and scope handoff both flag that actual arrival time is only known after dispatch, so the critical next step is to verify the outcome column and exclude any information unavailable at prediction time before proceeding.",
        "result": "Actual courier arrival and final trip duration are only available after dispatch.",
        "evidence": {
          "allowed_target": "Minutes from dispatch to arrival"
        },
        "handoff": "The target metric — minutes from dispatch to arrival — is only observable after the order has been delivered, so any ETA model must be validated against retrospective ground-truth data."
      },
      {
        "team": "Machine Learning",
        "action": "simple",
        "task": "Estimate travel time from route distance",
        "reason": "After scope and audit confirmed the target and which features are available at dispatch, the natural next modeling step is to build a baseline estimate from route distance before enriching with additional features like kitchen queue.",
        "result": "Estimate travel time from route distance",
        "evidence": {
          "route_km": 5.5,
          "queue_minutes_at_dispatch": 9,
          "estimated_minutes": 27.7,
          "validation_mae_minutes": 3.7,
          "baseline_mae_minutes": 6.59,
          "validation_orders": 300
        },
        "handoff": "Incorporating the kitchen queue (average 9 minutes at dispatch) alongside route-distance travel time reduces validation MAE from 6.59 to 3.7 minutes across 300 orders, confirming that the queue is a material and observable-at-dispatch component of the ETA."
      },
      {
        "team": "Machine Learning",
        "action": "enriched",
        "task": "Include the kitchen queue known at dispatch",
        "reason": "The simple baseline's handoff explicitly confirmed the kitchen queue is material and observable at dispatch (MAE dropped from 6.59 to 3.7), making the enriched model the natural next step before considering capacity or customer-facing terms.",
        "result": "Include the kitchen queue known at dispatch",
        "evidence": {
          "route_km": 5.5,
          "queue_minutes_at_dispatch": 9,
          "estimated_minutes": 30.5,
          "validation_mae_minutes": 2.35,
          "baseline_mae_minutes": 6.59,
          "validation_orders": 300
        },
        "handoff": "Adding the kitchen queue (avg 9 min at dispatch) to the route-distance estimate reduced validation MAE from 3.7 to 2.35 minutes across 300 orders, roughly halving the remaining error after the distance-only baseline."
      },
      {
        "team": "Marketing",
        "action": "terms",
        "task": "Review the customer-facing time estimate",
        "reason": "The enriched model already achieves a validation MAE of 2.35 minutes, so the modeling work is sufficiently complete; the natural next step is to review the customer-facing time estimate before operationalizing the result.",
        "result": "Marketing requires an estimated arrival time with the validation error disclosed.",
        "evidence": {},
        "handoff": "The enriched ETA model (route distance + kitchen queue) produces a point estimate of 30.5 minutes for a typical dinner order with a validation MAE of 2.35 minutes across 300 orders; Marketing should disclose this error band alongside any customer-facing quote."
      },
      {
        "team": "Sales",
        "action": "capacity",
        "task": "Check available couriers",
        "reason": "With the model validated and customer-facing terms reviewed, checking available couriers is the remaining operational step needed to confirm that quoted ETAs are realistic during peak dinner-rush demand when capacity constraints could cause delays beyond the model's point estimate.",
        "result": "Sales confirmed the operating limit.",
        "evidence": {
          "couriers on shift": 6
        },
        "handoff": "The enriched model (MAE 2.35 min) captures route travel and kitchen queue but not courier dispatch delay; with only 6 couriers confirmed on shift, busy-evening courier scarcity can add unmodeled wait time before a driver accepts the order."
      },
      {
        "team": "Business",
        "action": "brief",
        "task": "Return a decision with evidence and limits to the business owner",
        "reason": "All modeling, operational, and review tasks (scope through capacity) are completed, so the only remaining step is to return the final decision with evidence and known limits to the business owner.",
        "result": "A point estimate can understate delays on busy evenings.",
        "evidence": {
          "operating_limit": 6,
          "estimated_minutes": 30.5,
          "validation_mae_minutes": 2.35
        },
        "handoff": "The enriched model (MAE 2.35 min on 300 orders) captures route travel and kitchen queue but not courier dispatch delay; with only 6 couriers on shift, busy-evening scarcity can add unmodeled wait time that pushes actual arrival beyond the quoted point estimate."
      },
      {
        "team": "Business owner",
        "action": "approve",
        "result": "Approved the simulated plan.",
        "evidence": {},
        "handoff": ""
      }
    ]
  },
  {
    "scenario": "renewal",
    "limit": 18,
    "model": "qwen/qwen3.8-flash",
    "events": [
      {
        "team": "Business",
        "action": "scope",
        "task": "Send the decision brief to Data Science, Sales and Marketing",
        "reason": "The only available task is sending the decision brief to the relevant teams, which is the necessary next step to move the workflow forward.",
        "result": "Which accounts should Sales call this week?",
        "evidence": {
          "target": "Non-renewal by expiry, scored seven days earlier"
        },
        "handoff": "Risk scores must be available seven days before contract expiry, because that is the lead time Sales needs to act on the calling list."
      },
      {
        "team": "Data Science",
        "action": "audit",
        "task": "Verify the outcome and exclude information known too late",
        "reason": "The scenario's trap explicitly flags that cancellation reason is known only after the decision point, so the next step must verify the outcome definition and exclude any late-known information before building or scoring the risk model.",
        "result": "Cancellation reason appears after the decision. Non-renewal and explicit cancellation are different outcomes.",
        "evidence": {
          "allowed_target": "Non-renewal by expiry, scored seven days earlier"
        },
        "handoff": "Non-renewal (contract lapses at expiry) and explicit cancellation are different outcomes; the model must target only non-renewal by expiry, not conflated churn events."
      },
      {
        "team": "Machine Learning",
        "action": "simple",
        "task": "Fit a usage-only risk model",
        "reason": "After scoping the decision and auditing the target to exclude late-known information, the immediate next step is to build the baseline risk model using usage features only, which is what the investigation explicitly prescribes.",
        "result": "Fit a usage-only risk model",
        "evidence": {
          "highest_risk_eligible": [
            "R-022",
            "R-094",
            "R-027",
            "R-100",
            "R-004",
            "R-044",
            "R-021",
            "R-073",
            "R-057",
            "R-059",
            "R-120",
            "R-065"
          ],
          "eligible_accounts": 96,
          "validation_contracts": 300,
          "training_contracts": 900,
          "features": 1,
          "model_brier": 0.1721,
          "baseline_brier": 0.2304
        },
        "handoff": "The usage-only model beats the baseline (Brier 0.1721 vs 0.2304), but a high risk score only indicates elevated probability of non-renewal by expiry; it does not establish that a Sales call will prevent that outcome."
      },
      {
        "team": "Machine Learning",
        "action": "enriched",
        "task": "Test whether earlier support tickets improve the risk model",
        "reason": "The baseline usage-only model has been fitted and validated, so the natural next step in the modeling pipeline is to test whether additional features (earlier support tickets) improve the risk score before moving to operational decisions like capacity or offers.",
        "result": "Test whether earlier support tickets improve the risk model",
        "evidence": {
          "highest_risk_eligible": [
            "R-094",
            "R-004",
            "R-044",
            "R-027",
            "R-120",
            "R-065",
            "R-086",
            "R-069",
            "R-100",
            "R-073",
            "R-029",
            "R-021"
          ],
          "eligible_accounts": 96,
          "validation_contracts": 300,
          "training_contracts": 900,
          "features": 2,
          "model_brier": 0.1577,
          "baseline_brier": 0.2304
        },
        "handoff": "Adding earlier support tickets as a second feature reduced the Brier score from 0.1721 to 0.1577, a modest improvement over the usage-only model, though both remain well above the baseline of 0.2304."
      },
      {
        "team": "Sales",
        "action": "capacity",
        "task": "Confirm weekly calling capacity",
        "reason": "The model is validated and ready, but the handoff explicitly warns that a high risk score does not establish a call will prevent churn, so before any calling list is generated Sales must first confirm how many accounts can actually be called this week.",
        "result": "Sales confirmed the operating limit.",
        "evidence": {
          "call slots": 18
        },
        "handoff": "Sales has confirmed a weekly calling capacity of 18 slots, which matches the enriched model's top-12 highest-risk eligible accounts plus remaining headroom from the 96 eligible accounts."
      },
      {
        "team": "Marketing",
        "action": "terms",
        "task": "Reserve retention credit",
        "reason": "All prior tasks (scope, audit, simple, enriched, capacity) are complete and 'Reserve retention credit' is the only remaining available task to finalize the outreach plan.",
        "result": "Marketing can reserve €120 at €10 per offer.",
        "evidence": {},
        "handoff": "Marketing can reserve €120 in retention credits (€10 per offer), but the risk model only flags elevated probability of non-renewal—it does not establish that an offer will prevent churn. A €10 credit given to a genuinely at-risk account may not change the outcome, so the spend cannot be justified by model scores alone."
      },
      {
        "team": "Business",
        "action": "brief",
        "task": "Return a decision with evidence and limits to the business owner",
        "reason": "All prior tasks (scope, audit, simple, enriched, capacity, terms) are complete and 'brief' is the only remaining available task to deliver the final decision with evidence and limits back to the business owner.",
        "result": "A high risk score does not establish that a call will prevent churn.",
        "evidence": {
          "operating_limit": 18,
          "max_funded_calls": 12,
          "ranking": "enriched",
          "proposed_call_list": [
            "R-094",
            "R-004",
            "R-044",
            "R-027",
            "R-120",
            "R-065",
            "R-086",
            "R-069",
            "R-100",
            "R-073",
            "R-029",
            "R-021"
          ]
        },
        "handoff": "The enriched model ranks 12 accounts for this week's list, fully funded by the €120 credit budget, but the model only predicts elevated probability of non-renewal by expiry—it does not establish that a Sales call will prevent that outcome. Teams should not treat a high risk score as proof that intervention works."
      },
      {
        "team": "Data Science",
        "action": "consult",
        "task": "Answer the owner's question",
        "result": "Can the evidence tell us which customers will be persuaded by a call?",
        "evidence": {},
        "handoff": "The enriched model predicts the probability of non-renewal by expiry seven days before contract end. It does not estimate whether a Sales call changes that probability for any individual account."
      },
      {
        "team": "Business owner",
        "action": "approve",
        "result": "Approved the simulated plan.",
        "evidence": {},
        "handoff": ""
      }
    ]
  },
  {
    "scenario": "price",
    "limit": 150,
    "model": "qwen/qwen3.8-flash",
    "events": [
      {
        "team": "Business",
        "action": "scope",
        "task": "Send the decision brief to Data Science, Sales and Marketing",
        "reason": "It is the only available task, and with no prior events or owner notes recorded, sending the decision brief to the relevant teams is the necessary next step to move the price experiment case forward.",
        "result": "Can a 5% increase protect revenue per offer?",
        "evidence": {
          "target": "Revenue per exposed customer in a randomized pilot"
        },
        "handoff": "If non-buyers are excluded from the revenue calculation, the 5% price increase may appear to protect revenue while actually hiding a drop in demand. The metric must be revenue per exposed customer, not per purchaser."
      },
      {
        "team": "Data Science",
        "action": "audit",
        "task": "Verify the outcome and exclude information known too late",
        "reason": "The scope handoff explicitly warns that excluding non-buyers (information known too late) would make the 5% increase appear to protect revenue while hiding a drop in demand, so the audit task to verify the outcome and exclude too-late information directly follows.",
        "result": "Keep non-buyers in each arm. Purchase-only averages hide changes in demand.",
        "evidence": {
          "allowed_target": "Revenue per exposed customer in a randomized pilot"
        },
        "handoff": "The correct metric is revenue per exposed customer across the randomized pilot, not revenue per purchaser; excluding non-buyers would make a 5% price increase appear revenue-neutral while masking a true demand drop."
      },
      {
        "team": "Machine Learning",
        "action": "simple",
        "task": "Compare revenue per exposure",
        "reason": "With scope defining the question and audit establishing that revenue per exposed customer (not per purchaser) is the correct metric, the next logical step is to compute that primary comparison.",
        "result": "Compare revenue per exposure",
        "evidence": {
          "exposures_per_arm": 600,
          "control_revenue_per_offer": 19.67,
          "test_revenue_per_offer": 19.77,
          "difference_eur": 0.11
        },
        "handoff": "Revenue per exposed customer differs by only €0.11 (test €19.77 vs control €19.67) across 600 exposures per arm, a margin small enough that sampling uncertainty could reverse the apparent advantage."
      },
      {
        "team": "Machine Learning",
        "action": "enriched",
        "task": "Estimate uncertainty around the revenue difference",
        "reason": "The simple comparison found only a €0.11 margin and the handoff explicitly warns that sampling uncertainty could reverse the advantage, so estimating uncertainty around the revenue difference is the direct next step.",
        "result": "Estimate uncertainty around the revenue difference",
        "evidence": {
          "exposures_per_arm": 600,
          "control_revenue_per_offer": 19.67,
          "test_revenue_per_offer": 19.77,
          "difference_eur": 0.11,
          "interval_95_eur": [
            -4.47,
            4.68
          ]
        },
        "handoff": "The 95% confidence interval for the revenue difference per exposed customer is [-€4.47, €4.68], meaning the true effect of the 5% price increase is statistically indistinguishable from zero at the current pilot size of 600 exposures per arm."
      },
      {
        "team": "Sales",
        "action": "capacity",
        "task": "Confirm the pilot exposure limit",
        "reason": "The enriched step revealed a 95% CI of [-€4.47, €4.68] that is too wide to distinguish the effect from zero, so confirming whether the pilot exposure limit allows more data is the direct next step to reduce the sampling uncertainty flagged as the key risk.",
        "result": "Sales confirmed the operating limit.",
        "evidence": {
          "future pilot exposures": 150
        },
        "handoff": "The confirmed operating limit of 150 future exposures per arm is well below the 600 already used, which produced a confidence interval of [-€4.47, €4.68]; a pilot at 150 exposures will be even less able to detect whether a 5% increase protects revenue."
      },
      {
        "team": "Marketing",
        "action": "terms",
        "task": "Review pricing and customer consent",
        "reason": "The capacity task confirmed only 150 future exposures are available—far too few to shrink the [-€4.47, €4.68] confidence interval—so the decision now hinges on whether the 5% increase is even permissible under pricing terms and customer consent requirements before any further experiment is justified.",
        "result": "Marketing cleared a limited randomized pilot at €100 and €105.",
        "evidence": {},
        "handoff": "The confirmed operating limit of 150 future exposures per arm is well below the 600 already used, which itself produced a 95% CI of [-€4.47, €4.68]; a pilot at 150 exposures will not be able to detect whether the 5% increase protects revenue."
      },
      {
        "team": "Business",
        "action": "brief",
        "task": "Return a decision with evidence and limits to the business owner",
        "reason": "All investigative steps are complete, the confidence interval is too wide to distinguish the effect from zero, and the 150-exposure limit makes further data collection futile, so the only remaining action is to return the decision brief with evidence and limits to the business owner.",
        "result": "Sampling uncertainty can reverse the apparent revenue advantage.",
        "evidence": {
          "operating_limit": 150,
          "exposures_per_arm": 600,
          "control_revenue_per_offer": 19.67,
          "test_revenue_per_offer": 19.77,
          "difference_eur": 0.11,
          "interval_95_eur": [
            -4.47,
            4.68
          ]
        },
        "handoff": "The 95% confidence interval for the revenue difference per exposed customer is [-€4.47, €4.68], indistinguishable from zero, and the confirmed operating limit of 150 future exposures per arm is far too small to close this gap, so the pilot cannot determine whether the 5% increase protects revenue."
      },
      {
        "team": "Business owner",
        "action": "approve",
        "result": "Approved the simulated plan.",
        "evidence": {},
        "handoff": ""
      }
    ]
  }
];
