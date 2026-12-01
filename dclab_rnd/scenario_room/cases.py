"""Allowed handoffs and reproducible evidence. The language model never calculates a metric."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error


@dataclass(frozen=True)
class Case:
    title: str
    question: str
    target: str
    trap: str
    investigation: str
    alternative: str
    capacity: str
    offer: str
    risk: str


CASES = {
    "renewal": Case(
        "Renewal outreach",
        "Which accounts should Sales call this week?",
        "Non-renewal by expiry, scored seven days earlier",
        "Cancellation reason appears after the decision. Non-renewal and explicit cancellation are different outcomes.",
        "Fit a usage-only risk model",
        "Test whether earlier support tickets improve the risk model",
        "Confirm weekly calling capacity",
        "Reserve retention credit",
        "A high risk score does not establish that a call will prevent churn.",
    ),
    "delivery": Case(
        "Dinner rush ETA",
        "What delivery time can we quote when a dinner order is dispatched?",
        "Minutes from dispatch to arrival",
        "Actual courier arrival and final trip duration are only available after dispatch.",
        "Estimate travel time from route distance",
        "Include the kitchen queue known at dispatch",
        "Check available couriers",
        "Review the customer-facing time estimate",
        "A point estimate can understate delays on busy evenings.",
    ),
    "price": Case(
        "Price experiment",
        "Can a 5% increase protect revenue per offer?",
        "Revenue per exposed customer in a randomized pilot",
        "Keep non-buyers in each arm. Purchase-only averages hide changes in demand.",
        "Compare revenue per exposure",
        "Estimate uncertainty around the revenue difference",
        "Confirm the pilot exposure limit",
        "Review pricing and customer consent",
        "Sampling uncertainty can reverse the apparent revenue advantage.",
    ),
}

TEAM = {
    "scope": "Business",
    "audit": "Data Science",
    "simple": "Machine Learning",
    "enriched": "Machine Learning",
    "capacity": "Sales",
    "terms": "Marketing",
    "brief": "Business",
}


def options(case_id, completed):
    case = CASES[case_id]
    done = set(completed)
    if "scope" not in done:
        return {"scope": "Send the decision brief to Data Science, Sales and Marketing"}
    choices = {}
    if "audit" not in done:
        choices["audit"] = "Verify the outcome and exclude information known too late"
    if "capacity" not in done:
        choices["capacity"] = case.capacity
    if "terms" not in done:
        choices["terms"] = case.offer
    if "audit" in done:
        for action, description in (
            ("simple", case.investigation),
            ("enriched", case.alternative),
        ):
            if action not in done:
                choices[action] = description
    if (
        {"audit", "capacity", "terms"} <= done
        and done & {"simple", "enriched"}
        and "brief" not in done
    ):
        choices["brief"] = (
            "Return a decision with evidence and limits to the business owner"
        )
    return {} if "brief" in done else choices


def evidence(case_id, enriched):
    rng = np.random.default_rng(417)
    n = 1200
    if case_id == "price":
        # Random assignment is independent of the response draws. Non-buyers have zero revenue.
        treated = rng.permutation(n) < n // 2
        price = np.where(treated, 105.0, 100.0)
        purchased = rng.random(n) < np.where(treated, 0.185, 0.20)
        revenue = purchased * price
        control, test = revenue[~treated], revenue[treated]
        delta = test.mean() - control.mean()
        result = {
            "exposures_per_arm": len(test),
            "control_revenue_per_offer": round(control.mean(), 2),
            "test_revenue_per_offer": round(test.mean(), 2),
            "difference_eur": round(delta, 2),
        }
        if enriched:
            margin = 1.96 * math.sqrt(
                test.var(ddof=1) / len(test) + control.var(ddof=1) / len(control)
            )
            result.update(
                interval_95_eur=[round(delta - margin, 2), round(delta + margin, 2)]
            )
        return result
    x = rng.uniform(size=(n, 2))
    features = x if enriched else x[:, :1]
    if case_id == "delivery":
        distance = 1 + 9 * x[:, 0]
        queue = 12 * x[:, 1]
        times = 8 + 2.5 * distance + queue + rng.normal(0, 3, n)
        estimator = LinearRegression().fit(features[:900], times[:900])
        predictions = estimator.predict(features[900:])
        current = np.array([[0.5, 0.75]])[:, : features.shape[1]]
        return {
            "route_km": 5.5,
            "queue_minutes_at_dispatch": 9,
            "estimated_minutes": round(estimator.predict(current)[0], 1),
            "validation_mae_minutes": round(
                mean_absolute_error(times[900:], predictions), 2
            ),
            "baseline_mae_minutes": round(
                np.abs(times[900:] - times[:900].mean()).mean(), 2
            ),
            "validation_orders": 300,
        }
    outcomes = rng.random(n) < 1 / (1 + np.exp(3.4 - 3.5 * x[:, 0] - 1.7 * x[:, 1]))
    estimator = LogisticRegression().fit(features[:900], outcomes[:900])
    prob = estimator.predict_proba(features[900:])[:, 1]
    upcoming = rng.uniform(size=(120, 2))
    eligible = np.flatnonzero(rng.random(120) < 0.8)
    risk = estimator.predict_proba(upcoming[:, : features.shape[1]])[:, 1]
    ranked = eligible[np.argsort(-risk[eligible], kind="stable")][:12]
    return {
        "highest_risk_eligible": [f"R-{i + 1:03}" for i in ranked],
        "eligible_accounts": len(eligible),
        "validation_contracts": 300,
        "training_contracts": 900,
        "features": features.shape[1],
        "model_brier": round(brier_score_loss(outcomes[900:], prob), 4),
        "baseline_brier": round(
            np.mean((outcomes[900:] - outcomes[:900].mean()) ** 2), 4
        ),
    }


def execute(case_id, action, limit, history):
    case = CASES[case_id]
    if action == "scope":
        return case.question, {"target": case.target}
    if action == "audit":
        return case.trap, {"allowed_target": case.target}
    if action in ("simple", "enriched"):
        return options_description(case, action), evidence(
            case_id, action == "enriched"
        )
    if action == "capacity":
        unit = {
            "delivery": "couriers on shift",
            "renewal": "call slots",
            "price": "future pilot exposures",
        }[case_id]
        return "Sales confirmed the operating limit.", {unit: limit}
    if action == "terms":
        return {
            "renewal": "Marketing can reserve €120 at €10 per offer.",
            "delivery": "Marketing requires an estimated arrival time with the validation error disclosed.",
            "price": "Marketing cleared a limited randomized pilot at €100 and €105.",
        }[case_id], {}
    models = [
        (e["action"], e["evidence"])
        for e in history
        if e["action"] in ("simple", "enriched")
    ]
    result = {"operating_limit": limit}
    if case_id == "renewal":
        mode, best = min(models, key=lambda m: m[1]["model_brier"])
        result.update(
            max_funded_calls=min(limit, 12),
            ranking=mode
            if best["model_brier"] < best["baseline_brier"]
            else "constant baseline",
        )
        # Only eligible synthetic accounts can enter the list. A constant model cannot rank them.
        if result["ranking"] != "constant baseline" and "highest_risk_eligible" in best:
            result["proposed_call_list"] = best["highest_risk_eligible"][
                : result["max_funded_calls"]
            ]
    if case_id == "delivery":
        _, best = min(models, key=lambda m: m[1]["validation_mae_minutes"])
        result.update(
            estimated_minutes=best["estimated_minutes"],
            validation_mae_minutes=best["validation_mae_minutes"],
        )
    if case_id == "price":
        result.update(models[-1][1])
        for _, metrics in models:
            if "interval_95_eur" in metrics:
                result["interval_95_eur"] = metrics["interval_95_eur"]
    return case.risk, result


def options_description(case, action):
    return case.investigation if action == "simple" else case.alternative
